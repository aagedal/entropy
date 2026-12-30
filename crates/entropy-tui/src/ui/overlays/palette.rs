//! Fuzzy command palette overlay (`Ctrl+P` / `/palette`).

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph};
use unicode_width::UnicodeWidthStr;

use crate::state::{AppState, CommandPaletteState, PaletteKind, PaletteTarget};

use super::super::format::{sanitize_terminal_text, truncate_display};
use super::super::{
    c_accent, c_accent_alt, c_border_focus, c_key_bg, c_muted, c_surface_fg,
    centered_scroll_window, render_scrollbar,
};
use super::{draw_filter_bar, list_highlight_style, surface_style};

/// Width of the left-hand kind tag column (`action`, `cmd`, `skill`, …).
const KIND_COL_W: usize = 7;

pub(super) fn draw_command_palette(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    palette: &CommandPaletteState,
) {
    let indices = palette.filtered_indices();
    let sel_idx = palette.selected.min(indices.len().saturating_sub(1));
    let title = if indices.is_empty() {
        " Command Palette ".to_string()
    } else {
        format!(" Command Palette ({}/{}) ", sel_idx + 1, indices.len())
    };
    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " Enter run · ↑↓ select · Ctrl+U clear · Esc close ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(super::super::border_type(state))
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(inner);
    draw_filter_bar(
        frame,
        chunks[0],
        &palette.filter,
        palette.entries.len(),
        indices.len(),
    );

    let list_area = chunks[1];
    if indices.is_empty() {
        frame.render_widget(
            Paragraph::new(format!(
                "No commands or actions match \"{}\".",
                sanitize_terminal_text(&palette.filter)
            ))
            .style(Style::default().fg(c_muted())),
            list_area,
        );
        return;
    }

    let rows = list_area.height as usize;
    let (win_start, win_end) = centered_scroll_window(indices.len(), sel_idx, rows);
    let max_scroll = indices.len().saturating_sub(rows);
    let has_scrollbar = max_scroll > 0 && list_area.width > 2;
    let text_area = if has_scrollbar {
        Rect {
            width: list_area.width.saturating_sub(1),
            ..list_area
        }
    } else {
        list_area
    };
    let highlight_symbol = if state.accessible_mode { "> " } else { "▸ " };
    // Row width available after the highlight symbol column.
    let row_w = (text_area.width as usize).saturating_sub(highlight_symbol.width());

    let items: Vec<ListItem> = indices[win_start..win_end]
        .iter()
        .filter_map(|&idx| palette.entries.get(idx))
        .map(|entry| {
            let keys = sanitize_terminal_text(&entry.keys);
            let keys_chip = if keys.is_empty() {
                String::new()
            } else {
                format!(" {keys} ")
            };
            let right_w = keys_chip.width();
            let left_budget = row_w.saturating_sub(right_w + usize::from(right_w > 0));

            let mut spans: Vec<Span<'static>> = Vec::with_capacity(6);
            let mut used = 0usize;
            let mut push = |spans: &mut Vec<Span<'static>>, text: String, style: Style| {
                let remaining = left_budget.saturating_sub(used);
                if remaining == 0 || text.is_empty() {
                    return;
                }
                let clipped = truncate_display(&text, remaining);
                used += clipped.width();
                spans.push(Span::styled(clipped, style));
            };

            let kind_style = Style::default().fg(match entry.kind {
                PaletteKind::Action => c_accent_alt(),
                _ => c_muted(),
            });
            push(
                &mut spans,
                format!("{:<KIND_COL_W$}", entry.kind.label()),
                kind_style,
            );
            push(
                &mut spans,
                sanitize_terminal_text(&entry.label),
                Style::default()
                    .fg(if entry.kind == PaletteKind::Action {
                        c_surface_fg()
                    } else {
                        c_accent()
                    })
                    .add_modifier(Modifier::BOLD),
            );
            let hint = sanitize_terminal_text(&entry.hint);
            if !hint.is_empty() {
                push(
                    &mut spans,
                    format!(" {hint}"),
                    Style::default().fg(c_muted()),
                );
            }
            let desc = sanitize_terminal_text(&entry.description);
            if !desc.is_empty() {
                push(
                    &mut spans,
                    format!("  {desc}"),
                    Style::default().fg(c_muted()),
                );
            }
            if right_w > 0 {
                let pad = row_w.saturating_sub(used + right_w);
                spans.push(Span::raw(" ".repeat(pad)));
                spans.push(Span::styled(
                    keys_chip,
                    Style::default()
                        .fg(c_accent_alt())
                        .bg(c_key_bg())
                        .add_modifier(Modifier::BOLD),
                ));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();

    let list = List::new(items)
        .highlight_style(list_highlight_style())
        .highlight_symbol(highlight_symbol);
    let mut list_state = ListState::default();
    list_state.select(Some(sel_idx.saturating_sub(win_start)));
    frame.render_stateful_widget(list, text_area, &mut list_state);
    if has_scrollbar {
        render_scrollbar(frame, list_area, max_scroll, win_start, rows);
    }

    // Footer: what Enter does for the highlighted row (also helps screen readers).
    if let Some(entry) = indices
        .get(sel_idx)
        .and_then(|&idx| palette.entries.get(idx))
    {
        let action = match &entry.target {
            PaletteTarget::Action(id) => format!("Enter runs `{id}`"),
            PaletteTarget::Run(cmd) => format!("Enter runs `{}`", sanitize_terminal_text(cmd)),
            PaletteTarget::Insert(text) => format!(
                "Enter inserts `{}` into the composer",
                sanitize_terminal_text(text.trim_end())
            ),
        };
        let footer_w = chunks[2].width as usize;
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    truncate_display(&action, footer_w.saturating_sub(1)),
                    Style::default().fg(c_muted()),
                ),
            ])),
            chunks[2],
        );
    }
}
