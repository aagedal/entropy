//! Interactive multi-thread overview modal (`Opt+T` / `Alt+T` / `/threads`).

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, List, ListItem, ListState, Paragraph};
use unicode_width::UnicodeWidthStr;

use crate::state::{AppState, ThreadConfirmAction, ThreadStatus, truncate_inline};

use super::super::format::{fmt_relative_age, sanitize_terminal_text, truncate_display};
use super::super::{
    c_accent, c_accent_alt, c_badge_fg, c_border_focus, c_border_subtle, c_err, c_muted, c_ok,
    c_sel_bg, c_surface_fg, c_user_fg, c_warn,
};
use super::{list_highlight_style, surface_style};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub(super) fn draw_threads_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    selected: usize,
    tab: usize,
    archived: &[entropy::ChatSummary],
    confirm_action: Option<&ThreadConfirmAction>,
) {
    let open_items = state.open_thread_summaries();
    let counts = state.thread_counts();

    let title = if tab == 0 {
        let mut parts = Vec::new();
        if counts.working > 0 {
            parts.push(format!("{} working", counts.working));
        }
        if counts.asking > 0 {
            parts.push(format!("{} asking", counts.asking));
        }
        if counts.idle > 0 {
            parts.push(format!("{} idle", counts.idle));
        }
        format!(
            " Threads — {} open ({}) ",
            counts.total,
            parts.join(" · ")
        )
    } else {
        format!(" Threads — Archived ({}) ", archived.len())
    };

    let bottom_hint = match confirm_action {
        Some(ThreadConfirmAction::Close(_)) => Span::styled(
            " Thread is running — press c again to stop & close · Esc cancels ",
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ),
        Some(ThreadConfirmAction::Archive(_)) => Span::styled(
            " Thread is running — press a again to stop & archive · Esc cancels ",
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ),
        Some(ThreadConfirmAction::DeleteArchived(_)) => Span::styled(
            " Press d again to permanently delete archived thread · Esc cancels ",
            Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
        ),
        None if tab == 0 => {
            let text = if popup.width >= 100 {
                " Enter/1-9 switch · n new · s stop · c close · a archive · Tab archived · Esc close "
            } else {
                " Enter switch · n new · s stop · c close · a archive · Tab · Esc "
            };
            Span::styled(text, Style::default().fg(c_muted()))
        }
        None => Span::styled(
            " Enter/u unarchive & open · d delete · n new · Tab open threads · Esc close ",
            Style::default().fg(c_muted()),
        ),
    };

    let border_col = if confirm_action.is_some() || counts.asking > 0 {
        c_warn()
    } else {
        c_border_focus()
    };

    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(bottom_hint)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border_col))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(1)])
        .split(inner);

    // Header Row 0: Open / Archived tabs + live summary counts
    let active_tab_style = if c_sel_bg() == Color::Reset {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .fg(c_user_fg())
            .bg(c_sel_bg())
            .add_modifier(Modifier::BOLD)
    };
    let inactive_tab_style = Style::default().fg(c_muted());
    let mut tab_spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(" Open ({}) ", open_items.len()),
            if tab == 0 { active_tab_style } else { inactive_tab_style },
        ),
        Span::raw("  "),
        Span::styled(
            format!(" Archived ({}) ", archived.len()),
            if tab == 1 { active_tab_style } else { inactive_tab_style },
        ),
    ];
    if counts.asking > 0 {
        tab_spans.push(Span::raw("   "));
        tab_spans.push(Span::styled(
            format!(" ! {} asking for input ", counts.asking),
            Style::default()
                .fg(c_badge_fg())
                .bg(c_warn())
                .add_modifier(Modifier::BOLD),
        ));
    }

    let sub_line = if tab == 0 {
        Line::from(Span::styled(
            "  Switch threads without stopping background turns · close keeps history, archive moves to Archived.",
            Style::default().fg(c_muted()),
        ))
    } else {
        Line::from(Span::styled(
            "  Archived threads are hidden from open threads & /sessions · press Enter or u to restore.",
            Style::default().fg(c_muted()),
        ))
    };

    let header_lines = vec![
        Line::from(tab_spans),
        sub_line,
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    let inner_w = chunks[1].width.saturating_sub(4) as usize;
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if tab == 0 {
        if open_items.is_empty() {
            frame.render_widget(
                Paragraph::new("  No open threads. Press `n` to start a new thread.")
                    .style(Style::default().fg(c_muted())),
                chunks[1],
            );
            return;
        }
        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
        let sel_idx = selected.min(open_items.len().saturating_sub(1));
        let (win_start, win_end) =
            super::super::centered_scroll_window(open_items.len(), sel_idx, chunks[1].height as usize);
        let list_items: Vec<ListItem<'static>> = open_items[win_start..win_end]
            .iter()
            .enumerate()
            .map(|(offset, item)| {
                let idx = win_start + offset;
                let num_tag = if idx < 9 {
                    format!("{} ", idx + 1)
                } else {
                    "  ".to_string()
                };
                let (marker, marker_col) = if item.is_active {
                    ("● ", c_ok())
                } else if item.unread {
                    ("◆ ", c_warn())
                } else {
                    ("  ", c_muted())
                };
                let (badge_txt, badge_style) = match item.status {
                    ThreadStatus::AskingInput => (
                        "⚠ ASKING ".to_string(),
                        Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                    ),
                    ThreadStatus::Working => (
                        format!("{spin} WORKING"),
                        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                    ),
                    ThreadStatus::Idle => (
                        "○ IDLE   ".to_string(),
                        Style::default().fg(c_muted()),
                    ),
                };

                let elapsed_str = match (item.status, item.elapsed_secs) {
                    (ThreadStatus::Working | ThreadStatus::AskingInput, Some(s)) if s > 0 => {
                        format!(" ({s}s)")
                    }
                    _ => String::new(),
                };
                let harness_part = format!("  [{}]", sanitize_terminal_text(&item.harness_label));
                let detail_part = format!(
                    "{}{elapsed_str}",
                    sanitize_terminal_text(&item.activity_detail)
                );

                let fixed_w = num_tag.width() + 2 + 10 + harness_part.width().min(28);
                let rem_w = inner_w.saturating_sub(fixed_w);
                let title_budget = (rem_w * 55 / 100).max(14);
                let detail_budget = rem_w.saturating_sub(title_budget);
                let clean_title = sanitize_terminal_text(&item.title);
                let title_disp = truncate_display(&clean_title, title_budget);
                // `truncate_inline` trims leading whitespace, so add the title separator afterwards.
                let detail_disp = if detail_budget >= 8 {
                    let inner = truncate_inline(&detail_part, detail_budget - 2);
                    if inner.is_empty() {
                        inner
                    } else {
                        format!("  {inner}")
                    }
                } else {
                    String::new()
                };
                let harness_disp = if inner_w >= 64 {
                    truncate_display(&harness_part, 28)
                } else {
                    String::new()
                };

                let title_style = if item.is_active {
                    Style::default()
                        .fg(c_accent())
                        .add_modifier(Modifier::BOLD)
                } else if item.status == ThreadStatus::AskingInput {
                    Style::default()
                        .fg(c_warn())
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(c_surface_fg())
                };
                let detail_col = if item.has_error {
                    c_err()
                } else if item.status == ThreadStatus::AskingInput {
                    c_warn()
                } else {
                    c_muted()
                };

                let mut spans = vec![
                    Span::styled(num_tag, Style::default().fg(c_muted())),
                    Span::styled(marker, Style::default().fg(marker_col)),
                    Span::styled(badge_txt, badge_style),
                    Span::raw("  "),
                    Span::styled(title_disp, title_style),
                ];
                if !detail_disp.is_empty() {
                    spans.push(Span::styled(detail_disp, Style::default().fg(detail_col)));
                }
                if !harness_disp.is_empty() {
                    spans.push(Span::styled(harness_disp, Style::default().fg(c_accent_alt())));
                }
                ListItem::new(Line::from(spans))
            })
            .collect();

        let list = List::new(list_items)
            .highlight_style(list_highlight_style())
            .highlight_symbol("▸ ");
        let mut list_state = ListState::default();
        list_state.select(Some(sel_idx.saturating_sub(win_start)));
        frame.render_stateful_widget(list, chunks[1], &mut list_state);
    } else {
        if archived.is_empty() {
            frame.render_widget(
                Paragraph::new(
                    "  No archived threads in this workspace yet.\n  Press `a` on any open thread to archive it.",
                )
                .style(Style::default().fg(c_muted())),
                chunks[1],
            );
            return;
        }
        let sel_idx = selected.min(archived.len().saturating_sub(1));
        let (win_start, win_end) =
            super::super::centered_scroll_window(archived.len(), sel_idx, chunks[1].height as usize);
        let list_items: Vec<ListItem<'static>> = archived[win_start..win_end]
            .iter()
            .map(|c| {
                let meta = format!(
                    "  {}m · {}",
                    c.message_count,
                    fmt_relative_age(now_secs, c.updated)
                );
                let title_budget = inner_w.saturating_sub(14 + meta.width()).max(12);
                let spans = vec![
                    Span::styled("  [archived] ", Style::default().fg(c_muted())),
                    Span::styled(
                        truncate_display(&sanitize_terminal_text(&c.title), title_budget),
                        Style::default().fg(c_surface_fg()),
                    ),
                    Span::styled(meta, Style::default().fg(c_muted())),
                ];
                ListItem::new(Line::from(spans))
            })
            .collect();
        let list = List::new(list_items)
            .highlight_style(list_highlight_style())
            .highlight_symbol("▸ ");
        let mut list_state = ListState::default();
        list_state.select(Some(sel_idx.saturating_sub(win_start)));
        frame.render_stateful_widget(list, chunks[1], &mut list_state);
    }
}
