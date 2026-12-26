//! Background command list/detail and subagent list/detail overlays.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, List, ListItem, ListState, Paragraph, Scrollbar,
    ScrollbarOrientation, ScrollbarState, Wrap,
};
use unicode_width::UnicodeWidthStr;

use crate::state::{
    AgentDetailView, AppState, BashCommandStatus, CommandDetailView, CommandViewItem,
    truncate_inline,
};
use super::{list_highlight_style, render_scrolled_lines_with_follow, surface_style};
use super::super::{
    ALT_ARROWS_COMPACT, SPINNER, c_accent, c_accent_alt, c_border_focus, c_border_subtle,
    c_code_bg, c_code_fg, c_err, c_muted, c_ok, c_surface_bg, c_surface_fg, c_think_border,
    c_think_fg, c_tool_accent, c_user_bg, c_user_fg, c_warn, context_meter_bar, theme_generation,
};
use super::super::format::{
    fmt_tokens, sanitize_terminal_multiline, sanitize_terminal_text, truncate_display, wrap_plain,
};
use super::super::transcript::render_markdown_rows;

pub(super) fn draw_commands_list_overlay(frame: &mut Frame, popup: Rect, state: &AppState, selected: usize) {
    let items = state.command_summaries();
    let total = items.len();
    let ongoing = items.iter().filter(|i| i.is_ongoing()).count();
    let title = if total == 0 {
        " Commands (Ctrl+B / Esc close) ".to_string()
    } else if ongoing > 0 {
        format!(
            " Commands ({}/{total} · {ongoing} running) · Enter expand · x stop bg · c copy · Esc close ",
            selected.min(total - 1) + 1
        )
    } else {
        format!(
            " Commands ({}/{total}) · Enter expand · c copy · Esc close ",
            selected.min(total - 1) + 1
        )
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if ongoing > 0 {
            c_tool_accent()
        } else {
            c_border_focus()
        }))
        .style(surface_style());

    if items.is_empty() {
        frame.render_widget(
            Paragraph::new(
                "No bash commands have run in this session yet.\n\
                 When Entropy runs shell commands (or background jobs), they appear here with live output.",
            )
            .style(Style::default().fg(c_muted()))
            .wrap(Wrap { trim: false })
            .block(block),
            popup,
        );
        return;
    }

    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let inner_w = popup.width.saturating_sub(4) as usize;
    let list_items: Vec<ListItem> = items
        .iter()
        .map(|cmd| {
            let (icon, col) = command_status_icon(cmd, spin);
            let bg_badge = if cmd.bg_id.is_some() { " [bg]" } else { "" };
            let status_label = command_status_label(cmd);
            let meta_right = format!("  {} · {}", status_label, cmd.elapsed_display());
            let cmd_one_line = sanitize_terminal_text(
                &cmd.command
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ; "),
            );
            let label = cmd.label();
            let cmd_budget = inner_w
                .saturating_sub(meta_right.width() + label.width() + bg_badge.width() + 9)
                .max(12);
            let mut spans = vec![
                Span::styled(
                    format!("{icon} "),
                    Style::default().fg(col).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("[{label}]"),
                    Style::default().fg(c_tool_accent()),
                ),
            ];
            if !bg_badge.is_empty() {
                spans.push(Span::styled(
                    bg_badge,
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                ));
            }
            spans.push(Span::styled(
                format!(" $ {}", truncate_display(&cmd_one_line, cmd_budget)),
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(if cmd.is_ongoing() {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ));
            spans.push(Span::styled(meta_right, Style::default().fg(c_muted())));
            ListItem::new(Line::from(spans))
        })
        .collect();

    let list = List::new(list_items)
        .block(block)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ")
        .scroll_padding(popup.height.saturating_sub(2) as usize / 2);
    let mut list_state = ListState::default();
    list_state.select(Some(selected.min(total.saturating_sub(1))));
    frame.render_stateful_widget(list, popup, &mut list_state);
}

fn command_status_icon(cmd: &CommandViewItem, spin: &'static str) -> (&'static str, Color) {
    if cmd.awaiting_approval {
        ("?", c_warn())
    } else {
        match cmd.status {
            BashCommandStatus::Running => (spin, c_tool_accent()),
            BashCommandStatus::Done => ("✓", c_ok()),
            BashCommandStatus::Failed => ("✗", c_err()),
            BashCommandStatus::Backgrounded => ("↗", c_warn()),
            BashCommandStatus::Cancelled => ("⊘", c_warn()),
        }
    }
}

fn command_status_label(cmd: &CommandViewItem) -> String {
    if cmd.awaiting_approval {
        return "awaiting approval".into();
    }
    if cmd.status == BashCommandStatus::Running {
        return "running".into();
    }
    if let Some(summary) = &cmd.exit_summary {
        return sanitize_terminal_text(summary);
    }
    match cmd.status {
        BashCommandStatus::Running => "running".into(),
        BashCommandStatus::Done => "done".into(),
        BashCommandStatus::Failed => "failed".into(),
        BashCommandStatus::Backgrounded => "backgrounded".into(),
        BashCommandStatus::Cancelled => "stopped".into(),
    }
}

fn build_command_lines(cmd: &CommandViewItem, wrap_w: usize) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    if let Some(desc) = cmd
        .description
        .as_deref()
        .map(sanitize_terminal_text)
        .filter(|s| !s.is_empty())
    {
        for line in wrap_plain(&format!("# {desc}"), wrap_w.saturating_sub(2).max(12)) {
            out.push(Line::from(Span::styled(
                format!("  {line}"),
                Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
            )));
        }
    }
    if let Some(cwd) = cmd
        .cwd
        .as_deref()
        .map(sanitize_terminal_text)
        .filter(|s| !s.is_empty())
    {
        out.push(Line::from(Span::styled(
            format!("  # cwd: {}", truncate_display(&cwd, wrap_w.saturating_sub(10).max(12))),
            Style::default().fg(c_muted()),
        )));
    }
    let clean_cmd = sanitize_terminal_multiline(&cmd.command);
    let text_w = wrap_w.saturating_sub(4).max(12);
    let wrapped = wrap_plain(&clean_cmd, text_w);
    for (idx, line) in wrapped.into_iter().enumerate() {
        let prefix = if idx == 0 { "  $ " } else { "    " };
        out.push(Line::from(vec![
            Span::styled(
                prefix,
                Style::default()
                    .fg(c_tool_accent())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                line,
                Style::default().fg(c_code_fg()).add_modifier(Modifier::BOLD),
            ),
        ]));
    }
    out
}

fn build_command_output_lines(
    output: &str,
    awaiting_approval: bool,
    is_ongoing: bool,
    wrap_w: usize,
) -> Vec<Line<'static>> {
    let clean = sanitize_terminal_multiline(output);
    if clean.trim().is_empty() {
        let msg = if awaiting_approval {
            "  Waiting for tool approval before running…"
        } else if is_ongoing {
            "  Waiting for command output…"
        } else {
            "  (no output captured)"
        };
        return vec![Line::from(Span::styled(
            msg,
            Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
        ))];
    }
    let text_w = wrap_w.saturating_sub(2).max(12);
    let mut out = Vec::new();
    for raw_line in clean.lines() {
        let wrapped = wrap_plain(raw_line, text_w);
        for seg in wrapped {
            out.push(Line::from(Span::styled(
                format!("  {seg}"),
                Style::default().fg(c_surface_fg()),
            )));
        }
    }
    out
}

fn fast_str_hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(super) fn draw_command_detail_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    view: &CommandDetailView,
) {
    let items = state.command_summaries();
    if items.is_empty() {
        draw_commands_list_overlay(frame, popup, state, 0);
        return;
    }
    let idx = items
        .iter()
        .position(|i| i.id == view.id)
        .unwrap_or(0);
    let cmd = &items[idx];
    let total = items.len();
    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let (icon, status_color) = command_status_icon(cmd, spin);
    let status_lbl = command_status_label(cmd);
    let bg_tag = if cmd.bg_id.is_some() { " [bg]" } else { "" };
    let count_tag = if total > 1 {
        format!("  ({}/{total})", idx + 1)
    } else {
        String::new()
    };
    let title = format!(
        " {icon} {}{bg_tag} · {status_lbl} · {}{count_tag} ",
        cmd.label(),
        cmd.elapsed_display()
    );

    let mut footer_parts = vec!["↑↓ scroll"];
    if view.follow && cmd.is_ongoing() {
        footer_parts.push("● live");
    } else {
        footer_parts.push("End live");
    }
    if total > 1 {
        footer_parts.push("Tab/1-9");
    }
    if cmd.bg_id.is_none() && cmd.is_ongoing() {
        footer_parts.push("b bg");
    } else if cmd.bg_id.is_some() && cmd.is_ongoing() {
        footer_parts.push("x stop");
    }
    footer_parts.push(if view.unified_scroll {
        "f pin"
    } else {
        "f full"
    });
    if total > 1 {
        footer_parts.push("l list");
    }
    footer_parts.push("c/C copy");
    footer_parts.push(if view.return_to_list {
        "Esc back"
    } else {
        "Esc close"
    });
    let footer = format!(" {} ", footer_parts.join(" · "));

    let block = Block::default()
        .title_top(Line::from(Span::styled(
            title,
            Style::default()
                .fg(status_color)
                .add_modifier(Modifier::BOLD),
        )))
        .title_bottom(Line::from(Span::styled(footer, Style::default().fg(c_muted()))))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if cmd.is_ongoing() {
            c_tool_accent()
        } else {
            c_border_focus()
        }))
        .style(surface_style());

    let outer_inner = block.inner(popup);
    frame.render_widget(block, popup);
    if outer_inner.width < 6 || outer_inner.height < 3 {
        state.overlay_max_scroll.set(0);
        return;
    }

    // When multiple commands exist (e.g., concurrent background jobs), render a compact switcher
    // tab strip at the top so the user can see all active/recent commands and jump with Tab or 1-9.
    let inner = if total > 1 && outer_inner.height >= 5 {
        let tab_rect = Rect {
            height: 1,
            ..outer_inner
        };
        let mut tab_spans: Vec<Span<'static>> = vec![Span::raw(" ")];
        let mut used_w = 1usize;
        let max_w = outer_inner.width.saturating_sub(1) as usize;
        // Center/window the visible tabs around `idx` if there are many commands.
        let start = if idx >= 4 { idx.saturating_sub(2) } else { 0 };
        if start > 0 {
            let prefix = "◀ ";
            tab_spans.push(Span::styled(prefix, Style::default().fg(c_muted())));
            used_w += prefix.width();
        }
        for (i, item) in items.iter().enumerate().skip(start) {
            let (t_icon, t_col) = command_status_icon(item, spin);
            let num = if i < 9 {
                format!("{}:", i + 1)
            } else {
                String::new()
            };
            let tab_name = if let Some(bg_id) = &item.bg_id {
                let cmd_snippet = sanitize_terminal_text(
                    item.command.lines().find(|l| !l.trim().is_empty()).unwrap_or(""),
                );
                if cmd_snippet.is_empty() {
                    bg_id.clone()
                } else {
                    format!("{bg_id} {}", truncate_display(cmd_snippet.trim(), 12))
                }
            } else if let Some(desc) = item.description.as_deref().filter(|s| !s.trim().is_empty()) {
                sanitize_terminal_text(desc.trim())
            } else {
                sanitize_terminal_text(
                    item.command
                        .lines()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("bash")
                        .trim(),
                )
            };
            let short_lbl = truncate_display(&tab_name, 18);
            let chip = format!(" {num}{short_lbl} {t_icon} ");
            let chip_w = chip.width() + 1;
            if used_w + chip_w > max_w && i > start {
                let rem = total.saturating_sub(i);
                let more = format!("+{rem}▶");
                if used_w + more.width() <= max_w {
                    tab_spans.push(Span::styled(more, Style::default().fg(c_muted())));
                }
                break;
            }
            if i == idx {
                tab_spans.push(Span::styled(
                    chip,
                    list_highlight_style().add_modifier(Modifier::BOLD),
                ));
            } else {
                tab_spans.push(Span::styled(
                    format!(" {num}{short_lbl} "),
                    Style::default().fg(c_muted()),
                ));
                tab_spans.push(Span::styled(format!("{t_icon} "), Style::default().fg(t_col)));
            }
            tab_spans.push(Span::raw(" "));
            used_w += chip_w;
        }
        frame.render_widget(Paragraph::new(Line::from(tab_spans)), tab_rect);
        Rect {
            y: outer_inner.y + 1,
            height: outer_inner.height - 1,
            ..outer_inner
        }
    } else {
        outer_inner
    };

    let content_w = inner.width.saturating_sub(1) as usize;
    let cmd_lines = build_command_lines(cmd, content_w);
    let output_epoch = state.command_output_epoch_for_id(&cmd.id);
    let theme_gen = super::super::theme_generation();
    {
        let mut cache = state.command_detail_cache.borrow_mut();
        // Fast O(1) cache-hit check before copying or hashing up to 64 KiB of command output.
        let fast_hit = cache.valid
            && cache.id == cmd.id
            && cache.output_epoch == output_epoch
            && cache.wrap_w == content_w
            && cache.theme_gen == theme_gen
            && cache.awaiting_approval == cmd.awaiting_approval
            && cache.is_ongoing == cmd.is_ongoing();
        if !fast_hit {
            let output_text = state.command_output_for_id(&cmd.id, 64 * 1024);
            let output_hash = fast_str_hash(&output_text);
            let content_hit = cache.valid
                && cache.id == cmd.id
                && cache.output_len == output_text.len()
                && cache.output_hash == output_hash
                && cache.wrap_w == content_w
                && cache.theme_gen == theme_gen
                && cache.awaiting_approval == cmd.awaiting_approval
                && cache.is_ongoing == cmd.is_ongoing();
            if !content_hit {
                cache.lines = build_command_output_lines(
                    &output_text,
                    cmd.awaiting_approval,
                    cmd.is_ongoing(),
                    content_w,
                );
                cache.id.clear();
                cache.id.push_str(&cmd.id);
                cache.output_len = output_text.len();
                cache.output_hash = output_hash;
                cache.wrap_w = content_w;
                cache.theme_gen = theme_gen;
                cache.awaiting_approval = cmd.awaiting_approval;
                cache.is_ongoing = cmd.is_ongoing();
                cache.valid = true;
            }
            cache.output_epoch = output_epoch;
        }
    }
    let cache_borrow = state.command_detail_cache.borrow();
    let out_lines: &[Line<'static>] = &cache_borrow.lines;

    let make_divider = |w: usize| -> Line<'static> {
        let right_label = if cmd.is_ongoing() {
            if view.follow {
                " ● following live output "
            } else {
                " ⏸ paused (End to follow) "
            }
        } else {
            " latest output "
        };
        let left_label = "── Latest output ";
        let fill = w.saturating_sub(left_label.width() + right_label.width());
        Line::from(vec![
            Span::styled(
                left_label,
                Style::default()
                    .fg(c_tool_accent())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("─".repeat(fill), Style::default().fg(c_border_subtle())),
            Span::styled(
                right_label,
                Style::default().fg(if cmd.is_ongoing() && view.follow {
                    c_ok()
                } else {
                    c_muted()
                }),
            ),
        ])
    };

    if view.unified_scroll {
        let mut header_lines = Vec::with_capacity(cmd_lines.len() + 3);
        header_lines.push(Line::from(Span::styled(
            "── Full command ",
            Style::default()
                .fg(c_tool_accent())
                .add_modifier(Modifier::BOLD),
        )));
        header_lines.extend(cmd_lines);
        header_lines.push(Line::default());
        header_lines.push(make_divider(content_w));

        let total_len = header_lines.len() + out_lines.len();
        let view_h = inner.height as usize;
        let max_scroll = total_len.saturating_sub(view_h);
        state.overlay_max_scroll.set(max_scroll);
        let scroll_top = if view.follow {
            max_scroll
        } else {
            view.scroll.min(max_scroll)
        };
        let has_sb = max_scroll > 0 && inner.width > 2;
        let text_area = if has_sb {
            Rect {
                width: inner.width.saturating_sub(1),
                ..inner
            }
        } else {
            inner
        };
        let visible: Vec<Line<'static>> = header_lines
            .iter()
            .chain(out_lines.iter())
            .skip(scroll_top)
            .take(view_h)
            .cloned()
            .collect();
        frame.render_widget(Paragraph::new(visible), text_area);
        if has_sb {
            let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
            let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .thumb_symbol("┃")
                .thumb_style(Style::default().fg(c_border_subtle()));
            frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
        }
        return;
    }

    // Pinned mode: keep the full command visible at the top (capped at 45% height so output is
    // always visible) and stream/scroll latest output below.
    let inner_h = inner.height as usize;
    let max_cmd_h = ((inner_h * 45) / 100).max(3).min(inner_h.saturating_sub(3).max(1));
    let cmd_truncated = cmd_lines.len() > max_cmd_h;
    let cmd_panel_h = cmd_lines.len().min(max_cmd_h);

    let mut top_lines: Vec<Line<'static>> = if cmd_truncated {
        let keep = cmd_panel_h.saturating_sub(1);
        let omitted = cmd_lines.len() - keep;
        let mut v: Vec<Line<'static>> = cmd_lines.into_iter().take(keep).collect();
        v.push(Line::from(Span::styled(
            format!(
                "  … +{omitted} more command line{} (press f to scroll full command)",
                if omitted == 1 { "" } else { "s" }
            ),
            Style::default().fg(c_warn()).add_modifier(Modifier::ITALIC),
        )));
        v
    } else {
        cmd_lines
    };
    let top_rect = Rect {
        height: cmd_panel_h as u16,
        ..inner
    };
    let bg_fill = c_code_bg();
    if bg_fill != Color::Reset {
        for line in &mut top_lines {
            line.style = line.style.bg(bg_fill);
        }
    }
    frame.render_widget(
        Paragraph::new(top_lines).style(Style::default().bg(bg_fill)),
        top_rect,
    );

    let div_y = inner.y + cmd_panel_h as u16;
    if div_y < inner.y + inner.height {
        let div_rect = Rect {
            x: inner.x,
            y: div_y,
            width: inner.width,
            height: 1,
        };
        frame.render_widget(Paragraph::new(make_divider(inner.width as usize)), div_rect);
    }

    let out_y = div_y.saturating_add(1);
    let out_h = (inner.y + inner.height).saturating_sub(out_y);
    if out_h == 0 {
        state.overlay_max_scroll.set(0);
        return;
    }
    let out_rect = Rect {
        x: inner.x,
        y: out_y,
        width: inner.width,
        height: out_h,
    };
    render_scrolled_lines_with_follow(frame, out_rect, state, out_lines, view.scroll, view.follow);
}

pub(super) fn draw_agents_list_overlay(frame: &mut Frame, popup: Rect, state: &AppState, selected: usize) {
    let total = state.subagent_order.len();
    let title = if total == 0 {
        " Sub-agents (Enter inspect · x cancel · X stop all · Esc close) ".to_string()
    } else {
        format!(
            " Sub-agents ({}/{total}) · Enter inspect · x cancel · X stop all · Esc close ",
            selected.min(total - 1) + 1
        )
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_accent()))
        .style(surface_style());

    if state.subagent_order.is_empty() {
        frame.render_widget(
            Paragraph::new("No sub-agents have run in this session yet.\nWhen Entropy delegates read-only research, sub-agents appear here.")
                .style(Style::default().fg(c_muted()))
                .wrap(Wrap { trim: false })
                .block(block),
            popup,
        );
        return;
    }

    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let inner_w = popup.width.saturating_sub(4) as usize;
    let items: Vec<ListItem> = state
        .subagent_order
        .iter()
        .filter_map(|id| state.active_subagents.get(id))
        .map(|sub| {
            let (icon, col) = if sub.is_running() {
                (spin, c_accent())
            } else if sub.status == "done" {
                ("✓", c_ok())
            } else if sub.status == "cancelled" {
                ("⊘", c_warn())
            } else {
                ("✗", c_err())
            };
            let steps_str = if sub.max_steps > 0 {
                format!("{}/{} steps", sub.steps.len(), sub.max_steps)
            } else {
                format!(
                    "{} step{}",
                    sub.steps.len(),
                    if sub.steps.len() == 1 { "" } else { "s" }
                )
            };
            let elapsed = sub.elapsed_display();
            let ctx_str = if let Some((used, win, est)) = sub.effective_context_usage() {
                let pct = ((used.saturating_mul(100)) / win.max(1)).min(100);
                let tilde = if est { "~" } else { "" };
                format!("ctx {pct}% ({tilde}{}/{})", fmt_tokens(used), fmt_tokens(win))
            } else if sub.tokens > 0 {
                format!("{} tok", fmt_tokens(sub.tokens))
            } else {
                "—".into()
            };
            let meta_right = format!(
                "  {} · {} · {} · {}",
                truncate_inline(&sub.model, 22),
                steps_str,
                elapsed,
                ctx_str
            );
            let (patch_badge, patch_col) = match (&sub.patch_path, sub.patch_status.as_deref()) {
                (Some(_), Some("applied")) => (" [applied]", c_ok()),
                (Some(_), Some("discarded")) => (" [discarded]", c_muted()),
                (Some(_), Some("applying…")) => (" [applying…]", c_accent()),
                (Some(_), _) if sub.patch_exists => (" [patch]", c_warn()),
                _ => ("", c_muted()),
            };
            let clean_role = sanitize_terminal_text(&sub.role);
            let title_budget = inner_w
                .saturating_sub(meta_right.width() + clean_role.width() + patch_badge.width() + 8);
            let mut spans = vec![
                Span::styled(format!("{icon} "), Style::default().fg(col).add_modifier(Modifier::BOLD)),
                Span::styled(format!("[{clean_role}] "), Style::default().fg(c_accent_alt())),
                Span::styled(
                    truncate_inline(&sub.title, title_budget.max(12)),
                    Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                ),
            ];
            if !patch_badge.is_empty() {
                spans.push(Span::styled(
                    patch_badge,
                    Style::default().fg(patch_col).add_modifier(Modifier::BOLD),
                ));
            }
            spans.push(Span::styled(meta_right, Style::default().fg(c_muted())));
            ListItem::new(Line::from(spans))
        })
        .collect();

    let list = List::new(items)
        .block(block)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ")
        .scroll_padding(popup.height.saturating_sub(2) as usize / 2);
    let mut list_state = ListState::default();
    list_state.select(Some(selected.min(state.subagent_order.len().saturating_sub(1))));
    frame.render_stateful_widget(list, popup, &mut list_state);
}

pub(super) fn draw_agent_detail_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    view: &AgentDetailView,
) {
    let total = state.subagent_order.len();
    if total == 0 {
        return;
    }
    let Some(idx) = view.resolve_index(&state.subagent_order) else {
        return;
    };
    let sub_id = &state.subagent_order[idx];
    let Some(sub) = state.active_subagents.get(sub_id) else {
        return;
    };

    let parent_label = truncate_inline(&state.chat.title, 28);
    let sub_label = truncate_inline(&format!("[{}] {}", sub.role, sub.title), 36);
    let sibling_tag = if total > 1 {
        format!(" ({}/{total})", idx + 1)
    } else {
        String::new()
    };
    let running_count = state
        .active_subagents
        .values()
        .filter(|s| s.is_running())
        .count();
    let cancel_hint = if running_count > 1 {
        " · x cancel · X stop all"
    } else if sub.is_running() {
        " · x cancel"
    } else {
        ""
    };
    let has_live_patch = sub.patch_path.is_some() && sub.patch_exists && sub.patch_status.is_none();
    let patch_hint = if has_live_patch {
        " · d diff · y apply · D discard"
    } else if sub.patch_path.is_some() && sub.patch_exists {
        " · d diff"
    } else {
        ""
    };
    let title = format!(
        " {parent_label} › {sub_label}{sibling_tag} · Enter/e expand · a all{patch_hint} · {ALT_ARROWS_COMPACT} siblings{cancel_hint} · Esc back "
    );

    let block = Block::default()
        .title(truncate_display(&title, popup.width.saturating_sub(2) as usize))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if sub.is_running() { c_accent() } else { c_ok() }))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let width = inner.width.saturating_sub(2).max(16) as usize;
    let mut header_lines: Vec<Line<'static>> = Vec::with_capacity(4);

    // Breadcrumb & telemetry strip (always fresh so elapsed time ticks cleanly).
    let status_color = if sub.is_running() {
        c_accent()
    } else if sub.status == "done" {
        c_ok()
    } else if sub.status == "cancelled" {
        c_warn()
    } else {
        c_err()
    };
    header_lines.push(Line::from(vec![
        Span::styled("Parent ", Style::default().fg(c_muted())),
        Span::styled(sanitize_terminal_text(&parent_label), Style::default().fg(c_surface_fg())),
        Span::styled(" › ", Style::default().fg(c_accent())),
        Span::styled(
            format!(
                "Sub-agent [{}] {}",
                sanitize_terminal_text(&sub.role),
                sanitize_terminal_text(&sub.title)
            ),
            Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD),
        ),
    ]));
    let steps_label = if sub.max_steps > 0 {
        format!("{}/{}", sub.steps.len(), sub.max_steps)
    } else {
        sub.steps.len().to_string()
    };
    let total_tokens_label = if let Some(cap) = sub.max_tokens {
        if sub.tokens > 0 {
            format!("{} / {}", fmt_tokens(sub.tokens), fmt_tokens(cap))
        } else {
            format!("0 / {}", fmt_tokens(cap))
        }
    } else if sub.tokens > 0 {
        fmt_tokens(sub.tokens)
    } else {
        "—".into()
    };
    let mut status_spans = vec![
        Span::styled("Status: ", Style::default().fg(c_muted())),
        Span::styled(
            sanitize_terminal_text(&sub.status),
            Style::default().fg(status_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" · Model: ", Style::default().fg(c_muted())),
        Span::styled(sanitize_terminal_text(&sub.model), Style::default().fg(c_surface_fg())),
        Span::styled(" · Steps: ", Style::default().fg(c_muted())),
        Span::styled(steps_label, Style::default().fg(c_surface_fg())),
        Span::styled(" · Elapsed: ", Style::default().fg(c_muted())),
        Span::styled(sub.elapsed_display(), Style::default().fg(c_surface_fg())),
        Span::styled(" · Total: ", Style::default().fg(c_muted())),
        Span::styled(total_tokens_label, Style::default().fg(c_surface_fg())),
    ];
    if let Some(tps) = sub.live_tok_per_sec() {
        status_spans.push(Span::styled(" · ", Style::default().fg(c_muted())));
        status_spans.push(Span::styled(
            format!("⚡{tps:.0} tok/s"),
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
        ));
    }
    header_lines.push(Line::from(status_spans));

    // Dedicated sub-agent context window meter (each sub-agent has its own context window).
    if let Some((used, win, est)) = sub.effective_context_usage() {
        let pct = ((used.saturating_mul(100)) / win.max(1)).min(100) as usize;
        let bar_color = if pct >= 85 {
            c_err()
        } else if pct >= 65 {
            c_warn()
        } else {
            c_ok()
        };
        let bar = context_meter_bar(pct as u64, 10);
        let tilde = if est { "~" } else { "" };
        let mut ctx_spans = vec![
            Span::styled("Context: ", Style::default().fg(c_muted())),
            Span::styled(bar, Style::default().fg(bar_color)),
            Span::styled(
                format!(" {pct:>3}% "),
                Style::default().fg(bar_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({tilde}{} / {})", fmt_tokens(used), fmt_tokens(win)),
                Style::default().fg(c_surface_fg()),
            ),
        ];
        if sub.turn > 0 {
            ctx_spans.push(Span::styled(
                format!(" · Turn {}", sub.turn),
                Style::default().fg(c_muted()),
            ));
        }
        if sub.pruned_epochs > 0 {
            ctx_spans.push(Span::styled(
                format!(" · pruned ×{}", sub.pruned_epochs),
                Style::default().fg(c_warn()),
            ));
        }
        header_lines.push(Line::from(ctx_spans));
    }
    if let Some(patch_path) = &sub.patch_path {
        let fname = patch_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("patch");
        let (label, color) = match sub.patch_status.as_deref() {
            Some("applied") => (
                format!("Worktree patch applied ({fname}) · press d to inspect diff"),
                c_ok(),
            ),
            Some("discarded") => ("Worktree patch discarded".to_string(), c_muted()),
            Some("applying…") => (format!("Applying worktree patch ({fname})…"), c_accent()),
            _ if sub.patch_exists => (
                format!("Worktree patch ready ({fname}) · d view diff · y apply to workspace · D discard"),
                c_warn(),
            ),
            _ => (format!("Worktree patch no longer on disk ({fname})"), c_muted()),
        };
        header_lines.push(Line::from(vec![
            Span::styled("Patch: ", Style::default().fg(c_muted())),
            Span::styled(label, Style::default().fg(color).add_modifier(Modifier::BOLD)),
        ]));
    }
    header_lines.push(Line::from(Span::styled(
        "─".repeat(width),
        Style::default().fg(c_border_subtle()),
    )));

    // Cache heavy body sections (prompt wrap, step outputs, live streaming wrap, and Markdown
    // result highlighting) across 80ms spinner ticks and scroll events.
    let steps_done_or_failed = sub
        .steps
        .iter()
        .filter(|s| matches!(s.status.as_str(), "done" | "failed"))
        .count();
    let steps_output_bytes: usize = sub.steps.iter().map(|s| s.output.len()).sum();
    let live_text_gen = sub.live_text_gen;
    let live_thinking_gen = sub.live_thinking_gen;
    let result_len = sub.result.as_deref().map_or(0, str::len);
    let focused_step = view.focused_step.min(sub.steps.len().saturating_sub(1));
    let mut expanded_steps: Vec<usize> = view.expanded_steps.iter().copied().collect();
    expanded_steps.sort_unstable();
    let spinner_glyph = SPINNER[(state.tick as usize) % SPINNER.len()];
    let theme_gen = theme_generation();

    {
        let mut cache = state.agent_detail_cache.borrow_mut();
        let hit = cache.valid
            && cache.sub_id == *sub_id
            && cache.status == sub.status
            && cache.steps_len == sub.steps.len()
            && cache.steps_done_or_failed == steps_done_or_failed
            && cache.steps_output_bytes == steps_output_bytes
            && cache.live_text_gen == live_text_gen
            && cache.live_thinking_gen == live_thinking_gen
            && cache.context_tokens == sub.context_tokens
            && cache.context_estimated == sub.context_estimated
            && cache.result_len == result_len
            && cache.focused_step == focused_step
            && cache.expand_all == view.expand_all
            && cache.expanded_steps == expanded_steps
            && cache.width == width
            && cache.theme_gen == theme_gen;
        if !hit {
            let mut body: Vec<Line<'static>> = Vec::new();
            let mut running_spinner_rows: Vec<usize> = Vec::new();
            // Prompt section.
            if !sub.prompt.is_empty() {
                body.push(Line::from(Span::styled(
                    "Task Prompt",
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                )));
                for l in wrap_plain(&sub.prompt, width) {
                    body.push(Line::from(Span::styled(l, Style::default().fg(c_user_fg()))));
                }
                body.push(Line::default());
            }

            // Tool steps with expandable outputs.
            if !sub.steps.is_empty() {
                body.push(Line::from(Span::styled(
                    format!(
                        "Steps ({}) — Tab/n/p focus · Enter/e toggle output · a toggle all",
                        sub.steps.len()
                    ),
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                )));
                for (s_idx, step) in sub.steps.iter().enumerate() {
                    let focused = s_idx == focused_step;
                    let expanded = view.expand_all || view.expanded_steps.contains(&s_idx);
                    let (mark, col, is_running_step) = match step.status.as_str() {
                        "done" => ("✓", c_ok(), false),
                        "failed" => ("✗", c_err(), false),
                        _ => (spinner_glyph, c_accent(), true),
                    };
                    let arrow = if expanded { "▾" } else { "▸" };
                    let row_bg = if focused { c_user_bg() } else { c_surface_bg() };
                    let out_line_count = if step.output.is_empty() {
                        0
                    } else {
                        step.output.lines().count()
                    };
                    let count_hint = if out_line_count == 0 {
                        String::new()
                    } else {
                        format!(" ({out_line_count} lines)")
                    };
                    if is_running_step {
                        running_spinner_rows.push(body.len());
                    }
                    body.push(Line::from(vec![
                        Span::styled(format!("{arrow} "), Style::default().fg(c_accent()).bg(row_bg)),
                        Span::styled(
                            format!("#{:<2} ", s_idx + 1),
                            Style::default().fg(c_muted()).bg(row_bg),
                        ),
                        Span::styled(format!("{mark} "), Style::default().fg(col).bg(row_bg)),
                        Span::styled(
                            truncate_display(&step.label(), width.saturating_sub(24)),
                            Style::default()
                                .fg(if focused { c_user_fg() } else { c_surface_fg() })
                                .bg(row_bg)
                                .add_modifier(if focused {
                                    Modifier::BOLD
                                } else {
                                    Modifier::empty()
                                }),
                        ),
                        Span::styled(count_hint, Style::default().fg(c_muted()).bg(row_bg)),
                    ]));

                    if !step.output.is_empty() {
                        let trimmed_out = step.output.trim_end();
                        if expanded {
                            let mut shown = 0usize;
                            let mut total_trimmed = 0usize;
                            for raw_line in trimmed_out.lines() {
                                total_trimmed += 1;
                                if shown < 200 {
                                    body.push(Line::from(Span::styled(
                                        format!(
                                            "    {}",
                                            truncate_display(raw_line, width.saturating_sub(4))
                                        ),
                                        Style::default().fg(c_muted()),
                                    )));
                                    shown += 1;
                                }
                            }
                            if total_trimmed > 200 {
                                body.push(Line::from(Span::styled(
                                    format!("    … ({} more lines)", total_trimmed - 200),
                                    Style::default().fg(c_muted()),
                                )));
                            }
                        } else if let Some(first) = trimmed_out.lines().next() {
                            body.push(Line::from(Span::styled(
                                format!("    {}", truncate_display(first, width.saturating_sub(4))),
                                Style::default().fg(c_muted()),
                            )));
                        }
                    }
                }
                body.push(Line::default());
            }

            // Live thinking (reasoning), streaming output, or animated waiting state.
            let has_live_thinking = sub
                .live_thinking
                .as_deref()
                .is_some_and(|t| !t.trim().is_empty());
            let has_live_text = sub
                .live_text
                .as_deref()
                .is_some_and(|t| !t.trim().is_empty());
            if let Some(thinking) = &sub.live_thinking
                && !thinking.trim().is_empty()
            {
                body.push(Line::from(vec![
                    Span::styled("┊ ", Style::default().fg(c_think_border())),
                    Span::styled(
                        "✦ Thinking",
                        Style::default()
                            .fg(c_think_border())
                            .add_modifier(Modifier::BOLD | Modifier::ITALIC),
                    ),
                ]));
                for l in wrap_plain(thinking, width.saturating_sub(2).max(12)) {
                    body.push(Line::from(vec![
                        Span::styled("┊ ", Style::default().fg(c_think_border())),
                        Span::styled(
                            l,
                            Style::default().fg(c_think_fg()).add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                }
                body.push(Line::default());
            }
            if let Some(live) = &sub.live_text
                && !live.trim().is_empty()
            {
                body.push(Line::from(Span::styled(
                    "Streaming Output",
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                )));
                for l in wrap_plain(live, width) {
                    body.push(Line::from(Span::styled(
                        l,
                        Style::default().fg(c_surface_fg()),
                    )));
                }
                body.push(Line::default());
            }
            if sub.is_running()
                && !has_live_thinking
                && !has_live_text
                && !sub.steps.iter().any(|s| s.status == "running")
            {
                let phase_label = if let Some((used, _, _)) = sub.effective_context_usage()
                    && used > 0
                {
                    format!("Waiting on model (prefilling ~{} prompt tokens)…", fmt_tokens(used))
                } else {
                    "Waiting on model response…".to_string()
                };
                running_spinner_rows.push(body.len());
                body.push(Line::from(vec![
                    Span::raw(""),
                    Span::raw(""),
                    Span::styled(format!("{spinner_glyph} "), Style::default().fg(c_accent())),
                    Span::styled(
                        phase_label,
                        Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
                    ),
                ]));
                body.push(Line::default());
            }
            if let Some(result) = &sub.result
                && !result.trim().is_empty()
            {
                body.push(Line::from(Span::styled(
                    "Final Summary",
                    Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
                )));
                for row in render_markdown_rows(result, width) {
                    let adapted: Vec<Span<'static>> = row
                        .into_iter()
                        .map(|mut sp| {
                            if sp.style.fg.is_none() || sp.style.fg == Some(Color::Reset) {
                                sp.style = sp.style.fg(c_surface_fg());
                            }
                            sp
                        })
                        .collect();
                    body.push(Line::from(adapted));
                }
            }

            cache.valid = true;
            cache.sub_id.clear();
            cache.sub_id.push_str(sub_id);
            cache.status.clear();
            cache.status.push_str(&sub.status);
            cache.steps_len = sub.steps.len();
            cache.steps_done_or_failed = steps_done_or_failed;
            cache.steps_output_bytes = steps_output_bytes;
            cache.live_text_gen = live_text_gen;
            cache.live_thinking_gen = live_thinking_gen;
            cache.context_tokens = sub.context_tokens;
            cache.context_estimated = sub.context_estimated;
            cache.result_len = result_len;
            cache.focused_step = focused_step;
            cache.expand_all = view.expand_all;
            cache.expanded_steps = expanded_steps;
            cache.width = width;
            cache.theme_gen = theme_gen;
            cache.running_spinner_rows = running_spinner_rows;
            cache.body_lines = body;
        }
    }

    let cache = state.agent_detail_cache.borrow();
    let total_lines = header_lines.len() + cache.body_lines.len();
    let max_scroll = total_lines.saturating_sub(inner.height as usize);
    state.overlay_max_scroll.set(max_scroll);
    let scroll_top = view.scroll.min(max_scroll);
    let visible_end = (scroll_top + inner.height as usize).min(total_lines);
    let mut visible: Vec<Line<'static>> = Vec::with_capacity(visible_end.saturating_sub(scroll_top));
    let header_len = header_lines.len();
    if scroll_top < header_len {
        let header_end = visible_end.min(header_len);
        visible.extend(header_lines[scroll_top..header_end].iter().cloned());
    }
    if visible_end > header_len {
        let body_start = scroll_top.saturating_sub(header_len);
        let body_end = visible_end - header_len;
        for (body_idx, cached_line) in cache.body_lines[body_start..body_end]
            .iter()
            .enumerate()
            .map(|(offset, l)| (body_start + offset, l))
        {
            let mut line = cached_line.clone();
            if cache.running_spinner_rows.binary_search(&body_idx).is_ok()
                && let Some(sp) = line.spans.get_mut(2)
            {
                sp.content = format!("{spinner_glyph} ").into();
            }
            visible.push(line);
        }
    }
    drop(cache);
    frame.render_widget(Paragraph::new(visible), inner);
    if max_scroll > 0 && inner.width > 2 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(c_border_subtle()));
        frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
    }
}
