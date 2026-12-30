//! Searchable `/settings` overlay: fuzzy-filtered list of common scalar settings with their
//! effective value and source, plus a detail pane with description, scope, and inline input.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap};
use unicode_width::UnicodeWidthStr;

use entropy::{SETTINGS, SettingApply, SettingSource, SettingValue};

use crate::state::{AppState, SettingsOverlayState};

use super::super::format::{sanitize_terminal_text, truncate_display};
use super::super::{
    c_accent, c_accent_alt, c_border_focus, c_border_subtle, c_err, c_muted, c_ok, c_surface_fg,
    c_user_fg, c_warn,
};
use super::{draw_filter_bar, list_highlight_style, surface_style};

fn source_color(source: SettingSource) -> Color {
    match source {
        SettingSource::Default => c_muted(),
        SettingSource::User => c_ok(),
        SettingSource::Project => c_warn(),
        SettingSource::Cli => c_accent_alt(),
        SettingSource::Session => c_accent(),
    }
}

fn value_text(value: Option<&SettingValue>, default: &str) -> String {
    value
        .map(SettingValue::display)
        .unwrap_or_else(|| default.to_string())
}

pub(super) fn draw_settings_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    st: &SettingsOverlayState,
) {
    let filtered = st.filtered();
    let sel_idx = st.selected.min(filtered.len().saturating_sub(1));
    let pos_tag = if filtered.is_empty() {
        String::new()
    } else {
        format!(" ({}/{})", sel_idx + 1, filtered.len())
    };
    let hints = if st.input.is_some() {
        " Enter save · Esc cancel · Ctrl+U clear "
    } else {
        " type to search · Enter/Space toggle·edit · ←→ cycle · Del reset · Ctrl+E $EDITOR · Esc close "
    };
    let block = Block::default()
        .title(Span::styled(
            format!(" Settings{pos_tag} "),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(hints, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(super::super::border_type(state))
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.height < 3 || inner.width < 10 {
        return;
    }

    let detail_h = if inner.height >= 18 {
        8
    } else {
        (inner.height / 3).max(2)
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(detail_h),
        ])
        .split(inner);
    draw_filter_bar(frame, chunks[0], &st.filter, SETTINGS.len(), filtered.len());

    if filtered.is_empty() {
        frame.render_widget(
            Paragraph::new(
                "No settings match the search. Press Ctrl+E to edit config.toml directly.",
            )
            .style(Style::default().fg(c_muted())),
            chunks[1],
        );
    } else {
        draw_settings_list(frame, chunks[1], st, &filtered, sel_idx);
    }
    draw_settings_detail(frame, chunks[2], st, filtered.get(sel_idx).copied());
}

fn draw_settings_list(
    frame: &mut Frame,
    area: Rect,
    st: &SettingsOverlayState,
    filtered: &[usize],
    sel_idx: usize,
) {
    let view_h = area.height as usize;
    let (win_start, win_end) =
        super::super::centered_scroll_window(filtered.len(), sel_idx, view_h);
    let has_scrollbar = filtered.len() > view_h && area.width > 4;
    let list_area = if has_scrollbar {
        Rect {
            width: area.width - 1,
            ..area
        }
    } else {
        area
    };
    // Reserve 2 columns for the `▸ ` highlight symbol.
    let row_w = (list_area.width as usize).saturating_sub(2);
    let label_w = SETTINGS
        .iter()
        .map(|d| d.label.width())
        .max()
        .unwrap_or(20)
        .min(row_w * 45 / 100)
        .max(8);
    let value_w = (row_w.saturating_sub(label_w + 2) * 55 / 100).clamp(4, 28);

    let items: Vec<ListItem> = filtered[win_start..win_end]
        .iter()
        .map(|&idx| {
            let d = &SETTINGS[idx];
            let row = st.row(idx);
            let source = row.map(|r| r.source).unwrap_or(SettingSource::Default);
            let value =
                sanitize_terminal_text(&value_text(row.and_then(|r| r.value.as_ref()), d.default));
            let label = truncate_display(d.label, label_w);
            let value = truncate_display(&value, value_w);
            let mut spans = vec![
                Span::styled(
                    format!(
                        "{label}{} ",
                        " ".repeat(label_w.saturating_sub(label.width()))
                    ),
                    Style::default().fg(c_surface_fg()),
                ),
                Span::styled(
                    format!(
                        "{value}{} ",
                        " ".repeat(value_w.saturating_sub(value.width()))
                    ),
                    Style::default()
                        .fg(if source == SettingSource::Default {
                            c_muted()
                        } else {
                            c_user_fg()
                        })
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(source.label(), Style::default().fg(source_color(source))),
            ];
            if d.apply == SettingApply::Restart {
                spans.push(Span::styled(" · restart", Style::default().fg(c_warn())));
            }
            if row.is_some_and(|r| r.project_withheld) {
                spans.push(Span::styled(
                    " · project withheld",
                    Style::default().fg(c_warn()),
                ));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();
    let list = List::new(items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ");
    let mut list_state = ListState::default();
    list_state.select(Some(sel_idx.saturating_sub(win_start)));
    frame.render_stateful_widget(list, list_area, &mut list_state);
    if has_scrollbar {
        super::super::render_scrollbar(
            frame,
            area,
            filtered.len().saturating_sub(view_h),
            win_start,
            view_h,
        );
    }
}

fn draw_settings_detail(
    frame: &mut Frame,
    area: Rect,
    st: &SettingsOverlayState,
    selected: Option<usize>,
) {
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(c_border_subtle()));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut lines: Vec<Line<'static>> = Vec::new();
    if let Some(idx) = selected {
        let d = &SETTINGS[idx];
        let row = st.row(idx);
        let mut head = vec![
            Span::styled(
                d.key.to_string(),
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" · {}", d.category), Style::default().fg(c_muted())),
            match d.apply {
                SettingApply::Live => Span::styled(" · applies live", Style::default().fg(c_ok())),
                SettingApply::Restart => {
                    Span::styled(" · needs restart", Style::default().fg(c_warn()))
                }
            },
        ];
        if d.sensitive {
            head.push(Span::styled(
                " · project value needs /trust",
                Style::default().fg(c_muted()),
            ));
        }
        lines.push(Line::from(head));

        let mut layers = vec![Span::styled(
            format!("{} · default {}", d.kind.summary(), d.default),
            Style::default().fg(c_muted()),
        )];
        if let Some(r) = row {
            let user = r
                .user
                .as_ref()
                .map(SettingValue::display)
                .unwrap_or_else(|| "unset".into());
            layers.push(Span::styled(
                format!(" · user {}", sanitize_terminal_text(&user)),
                Style::default().fg(c_muted()),
            ));
            if let Some(p) = r.project.as_ref() {
                let note = if r.project_withheld {
                    " (withheld until /trust)"
                } else {
                    " (overrides user)"
                };
                layers.push(Span::styled(
                    format!(" · project {}{note}", sanitize_terminal_text(&p.display())),
                    Style::default().fg(c_warn()),
                ));
            }
        }
        lines.push(Line::from(layers));
        lines.push(Line::from(Span::styled(
            d.description.to_string(),
            Style::default().fg(c_surface_fg()),
        )));
    }

    if let Some(input) = st.input.as_ref() {
        lines.push(Line::from(vec![
            Span::styled(format!("{} › ", input.key), Style::default().fg(c_accent())),
            Span::styled(
                sanitize_terminal_text(&input.buffer),
                Style::default()
                    .fg(c_user_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("▏", Style::default().fg(c_accent())),
        ]));
        if let Some(err) = input.error.as_deref() {
            lines.push(Line::from(Span::styled(
                format!("✗ {}", sanitize_terminal_text(err)),
                Style::default().fg(c_err()),
            )));
        }
    } else if let Some((msg, is_err)) = st.status.as_ref() {
        let (glyph, color) = if *is_err {
            ("✗", c_err())
        } else {
            ("✓", c_ok())
        };
        lines.push(Line::from(Span::styled(
            format!("{glyph} {}", sanitize_terminal_text(msg)),
            Style::default().fg(color),
        )));
    } else if let Some(err) = st.load_error.as_deref() {
        lines.push(Line::from(Span::styled(
            format!("✗ Read-only: {}", sanitize_terminal_text(err)),
            Style::default().fg(c_err()),
        )));
    }

    // Keep the input / status line visible: drop description lines from the top if needed.
    let width = inner.width.max(1) as usize;
    let wrapped_h = |l: &Line<'_>| l.width().div_ceil(width).max(1);
    while lines.len() > 1 && lines.iter().map(wrapped_h).sum::<usize>() > inner.height as usize {
        let desc_idx = if lines.len() > 3 { 2 } else { 0 };
        lines.remove(desc_idx);
    }
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}
