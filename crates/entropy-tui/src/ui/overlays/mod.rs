//! Modal overlays: help, shortcuts, model/provider/session/skill pickers, rewind, agents, and diff viewer.

mod agents_commands;
mod mcp;
mod palette;
mod settings;
mod stats_copy_diff;
mod status_context;
mod threads;
mod tools;

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap,
};
use unicode_width::UnicodeWidthStr;

use crate::state::{
    AppState, Overlay, filtered_models, filtered_providers, truncate_inline,
};
use super::{
    ALT_P_LABEL, c_accent, c_accent_alt, c_border_focus, c_border_subtle, c_branch,
    c_diff_add_bg, c_diff_del_bg, c_err, c_muted, c_ok, c_sel_bg, c_surface_bg, c_surface_fg,
    c_think_border, c_think_fg, c_tool_accent, c_tool_bg, c_tool_border, c_user_fg, c_warn,
    context_meter_bar,
};
use super::format::{
    fmt_relative_age, fmt_tokens, sanitize_terminal_multiline, sanitize_terminal_text,
    truncate_display,
};

use agents_commands::{
    draw_agent_detail_overlay, draw_agents_list_overlay, draw_command_detail_overlay,
    draw_commands_list_overlay,
};
use mcp::draw_mcp_overlay;
use palette::draw_command_palette;
use settings::draw_settings_overlay;
use stats_copy_diff::{
    draw_copy_overlay, draw_diff_overlay, draw_entropy_overlay, draw_provider_api_key_prompt,
    draw_shortcuts_overlay, draw_skill_detail_overlay, draw_stats_overlay,
};
use status_context::{draw_context_overlay, draw_status_overlay};
use threads::draw_threads_overlay;
use tools::{
    draw_external_tool_inspector, draw_external_tools_overlay, draw_tool_payload_inspector,
    draw_tools_overlay, draw_web_tools_confirm_overlay,
};

/// Surface style for elevated modal overlays (always sets BOTH `fg` and `bg` so `/theme light`
/// on a dark terminal or `/theme dark` on a light terminal stays 100% readable).
#[inline]
fn surface_style() -> Style {
    Style::default().fg(c_surface_fg()).bg(c_surface_bg())
}

/// Highlight style for selected rows in list overlays (uses `REVERSED` in `mono`/`NO_COLOR` mode
/// so the active row always remains clearly visible even with no background color).
fn list_highlight_style() -> Style {
    if c_sel_bg() == ratatui::style::Color::Reset {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .bg(c_sel_bg())
            .add_modifier(Modifier::BOLD)
    }
}

pub(super) fn draw_overlay(frame: &mut Frame, area: Rect, state: &AppState, overlay: &Overlay) {
    if let Overlay::ThemeEditor(editor) = overlay {
        super::theme_editor::draw_theme_editor(frame, area, editor);
        return;
    }
    let split_active = area.width >= 110 && area.height >= 8;
    let popup = match overlay {
        Overlay::Diff { split_pane: true, .. } if split_active => {
            // Side-by-side split-pane diff docked on the right half so the live chat remains visible.
            let body_top = 1u16.min(area.height.saturating_sub(1));
            let body_h = area.height.saturating_sub(body_top + 1).max(1);
            let split_w = (area.width / 2).max(52).min(area.width);
            Rect {
                x: area.x + area.width.saturating_sub(split_w),
                y: area.y + body_top,
                width: split_w,
                height: body_h,
            }
        }
        Overlay::Agents { .. }
        | Overlay::Commands { .. }
        | Overlay::Diff { .. }
        | Overlay::Status { .. }
        | Overlay::Context { .. }
        | Overlay::Stats { .. }
        | Overlay::Threads { .. }
        | Overlay::Tools { .. }
        | Overlay::Mcp(_)
        | Overlay::Skills { detail_scroll: Some(_), .. } => centered_rect(88, 82, area),
        Overlay::Providers {
            endpoint_editor: Some(_),
            ..
        } => centered_rect(84, 72, area),
        Overlay::Providers {
            api_key_prompt: Some(_),
            ..
        } => centered_rect(72, 42, area),
        Overlay::Providers { .. }
        | Overlay::Shortcuts { .. }
        | Overlay::Search { .. }
        | Overlay::HistorySearch { .. }
        | Overlay::Settings(_)
        | Overlay::Copy { .. } => {
            centered_rect(84, 78, area)
        }
        Overlay::Palette(_) => centered_rect(76, 72, area),
        Overlay::Entropy { fullscreen: true, .. } => area,
        Overlay::Entropy {
            fullscreen: false, ..
        } => {
            let w = 52u16.min(area.width.saturating_sub(4).max(1));
            let h = 13u16.min(area.height.saturating_sub(2).max(1));
            Rect {
                x: area.x + area.width.saturating_sub(w) / 2,
                y: area.y + area.height.saturating_sub(h) / 2,
                width: w,
                height: h,
            }
        }
        _ => centered_rect(74, 68, area),
    }
    .intersection(area);
    if popup.width == 0 || popup.height == 0 {
        return;
    }
    frame.render_widget(Clear, popup);

    match overlay {
        Overlay::Agents { selected, detail } => {
            if let Some(view) = detail {
                draw_agent_detail_overlay(frame, popup, state, view);
            } else {
                draw_agents_list_overlay(frame, popup, state, *selected);
            }
        }
        Overlay::Commands { selected, detail } => {
            if let Some(view) = detail {
                draw_command_detail_overlay(frame, popup, state, view);
            } else {
                draw_commands_list_overlay(frame, popup, state, *selected);
            }
        }
        Overlay::Diff { id, title, lines, scroll, split_pane, .. } => {
            draw_diff_overlay(
                frame,
                popup,
                state,
                *id,
                title,
                lines,
                *scroll,
                *split_pane && split_active,
                split_active,
            );
        }
        Overlay::Status { tab, scroll } => {
            draw_status_overlay(frame, popup, state, *tab, *scroll);
        }
        Overlay::Context { breakdown, scroll } => {
            draw_context_overlay(frame, popup, state, breakdown, *scroll);
        }
        Overlay::Stats {
            summary,
            selected,
            cost_prompt,
            tab,
            range,
        } => {
            draw_stats_overlay(
                frame,
                popup,
                summary,
                *selected,
                cost_prompt.as_ref(),
                *tab,
                *range,
            );
        }
        Overlay::Rewind { turns, selected } => {
            let title_pos = if turns.is_empty() {
                " Rewind / Fork ".to_string()
            } else {
                format!(" Rewind / Fork ({}/{}) ", (*selected).min(turns.len() - 1) + 1, turns.len())
            };
            let block = Block::default()
                .title(Span::styled(title_pos, Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Enter fork+edit · r rewind+restore · f fork · c compact before · Esc close ", Style::default().fg(c_muted())))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            let inner_w = popup.width.saturating_sub(4) as usize;
            let list_items: Vec<ListItem> = turns
                .iter()
                .map(|t| {
                    let turn_tag = format!("Turn #{:<2}", t.turn_number);
                    let ckpt_w =
                        if t.has_checkpoint { 7 } else { 0 } + if t.compacted { 12 } else { 0 };
                    let preview = truncate_inline(
                        &t.prompt,
                        inner_w.saturating_sub(turn_tag.len() + ckpt_w + 4),
                    );
                    let mut spans = vec![Span::styled(
                        turn_tag,
                        Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD),
                    )];
                    if t.has_checkpoint {
                        spans.push(Span::styled(" [ckpt]", Style::default().fg(c_ok())));
                    }
                    if t.compacted {
                        spans.push(Span::styled(" [compacted]", Style::default().fg(c_muted())));
                    }
                    spans.push(Span::raw("  "));
                    spans.push(Span::styled(preview, Style::default().fg(c_surface_fg())));
                    ListItem::new(Line::from(spans))
                })
                .collect();
            let list = List::new(list_items)
                .block(block)
                .highlight_style(list_highlight_style())
                .highlight_symbol("▸ ")
                .scroll_padding(popup.height.saturating_sub(2) as usize / 2);
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(turns.len().saturating_sub(1))));
            frame.render_stateful_widget(list, popup, &mut list_state);
        }
        Overlay::Threads {
            selected,
            tab,
            archived,
            confirm_action,
        } => {
            draw_threads_overlay(
                frame,
                popup,
                state,
                *selected,
                *tab,
                archived,
                confirm_action.as_ref(),
            );
        }
        Overlay::Sessions {
            items,
            filter,
            selected,
            worktrees,
            show_worktrees,
        } => {
            if *show_worktrees {
                let q = filter.trim().to_ascii_lowercase();
                let visible: Vec<&crate::state::WorktreeSessionEntry> = worktrees
                    .iter()
                    .filter(|wt| {
                        q.is_empty()
                            || wt
                                .branch
                                .as_deref()
                                .is_some_and(|b| b.to_ascii_lowercase().contains(&q))
                            || wt.path.to_string_lossy().to_ascii_lowercase().contains(&q)
                            || wt
                                .latest_session
                                .as_ref()
                                .is_some_and(|s| s.title.to_ascii_lowercase().contains(&q))
                    })
                    .collect();
                let title_pos = if visible.is_empty() {
                    " Worktrees ".to_string()
                } else {
                    format!(
                        " Worktrees ({}/{}) · Tab: Sessions ",
                        (*selected).min(visible.len() - 1) + 1,
                        visible.len()
                    )
                };
                let bottom_hint = Span::styled(
                    " Enter jump to worktree · Tab sessions · Esc close ",
                    Style::default().fg(c_muted()),
                );
                let block = Block::default()
                    .title(Span::styled(
                        title_pos,
                        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                    ))
                    .title_bottom(bottom_hint)
                    .borders(Borders::ALL)
                    .border_type(BorderType::Rounded)
                    .border_style(Style::default().fg(c_border_focus()))
                    .style(surface_style());
                let inner = block.inner(popup);
                frame.render_widget(block, popup);
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Length(1), Constraint::Min(1)])
                    .split(inner);
                draw_filter_bar(frame, chunks[0], filter, worktrees.len(), visible.len());
                if visible.is_empty() {
                    frame.render_widget(
                        Paragraph::new("No matching git worktrees.")
                            .style(Style::default().fg(c_muted())),
                        chunks[1],
                    );
                    return;
                }
                let inner_w = chunks[1].width.saturating_sub(2) as usize;
                let sel_idx = (*selected).min(visible.len().saturating_sub(1));
                let (win_start, win_end) =
                    super::centered_scroll_window(visible.len(), sel_idx, chunks[1].height as usize);
                let list_items: Vec<ListItem> = visible[win_start..win_end]
                    .iter()
                    .map(|wt| {
                        let active = if wt.is_current { "● " } else { "  " };
                        let branch = wt
                            .branch
                            .as_deref()
                            .or(wt.head_short.as_deref())
                            .unwrap_or("detached");
                        let sess_badge = if wt.session_count == 0 {
                            " · no sessions".to_string()
                        } else if wt.session_count == 1 {
                            " · 1 session".to_string()
                        } else {
                            format!(" · {} sessions", wt.session_count)
                        };
                        let path_str = wt.path.display().to_string();
                        let path_budget = inner_w.saturating_sub(
                            2 + branch.width() + sess_badge.width() + 3,
                        );
                        let spans = vec![
                            Span::styled(
                                active,
                                Style::default().fg(if wt.is_current { c_ok() } else { c_muted() }),
                            ),
                            Span::styled(
                                branch.to_string(),
                                Style::default()
                                    .fg(if wt.is_current { c_accent() } else { c_branch() })
                                    .add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                format!("  {}", truncate_display(&path_str, path_budget.max(12))),
                                Style::default().fg(c_surface_fg()),
                            ),
                            Span::styled(sess_badge, Style::default().fg(c_muted())),
                        ];
                        ListItem::new(Line::from(spans))
                    })
                    .collect();
                let list = List::new(list_items)
                    .highlight_style(
                        Style::default()
                            .bg(c_accent())
                            .fg(c_surface_bg())
                            .add_modifier(Modifier::BOLD),
                    );
                let mut list_state = ListState::default();
                list_state.select(Some(sel_idx.saturating_sub(win_start)));
                frame.render_stateful_widget(list, chunks[1], &mut list_state);
                return;
            }
            state.session_tree_cache.borrow_mut().ensure(items, filter);
            let tree_cache = state.session_tree_cache.borrow();
            let rows = &tree_cache.rows;
            let wt_hint = if worktrees.len() > 1 {
                format!(" · Tab worktrees ({})", worktrees.len())
            } else {
                String::new()
            };
            let bottom_hint = if state.confirm_delete_session.is_some() {
                Span::styled(
                    " Press Ctrl+D again to confirm delete · any other key cancels ",
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                )
            } else {
                Span::styled(
                    format!(" Enter resume · Ctrl+N new · Ctrl+D delete{wt_hint} · Esc close "),
                    Style::default().fg(c_muted()),
                )
            };
            let title_pos = if rows.is_empty() {
                " Sessions ".to_string()
            } else {
                format!(" Sessions ({}/{}) ", (*selected).min(rows.len() - 1) + 1, rows.len())
            };
            let block = Block::default()
                .title(Span::styled(title_pos, Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)))
                .title_bottom(bottom_hint)
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);
            draw_filter_bar(frame, chunks[0], filter, items.len(), rows.len());
            if rows.is_empty() {
                let msg = if items.is_empty() {
                    "No saved sessions in this workspace yet.\nPress Ctrl+N to start a new chat."
                } else {
                    "No sessions match the filter."
                };
                frame.render_widget(Paragraph::new(msg).style(Style::default().fg(c_muted())), chunks[1]);
                return;
            }
            let inner_w = chunks[1].width.saturating_sub(2) as usize;
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let sel_idx = (*selected).min(rows.len().saturating_sub(1));
            let (win_start, win_end) =
                super::centered_scroll_window(rows.len(), sel_idx, chunks[1].height as usize);
            let list_items: Vec<ListItem> = rows[win_start..win_end]
                .iter()
                .map(|row| {
                    let c = &items[row.item_idx];
                    let is_active = c.id == state.chat.id;
                    let active = if is_active { "● " } else { "  " };
                    let fork_tag = if row.orphaned_branch {
                        " [branch]".to_string()
                    } else if let Some(at) = c.forked_at {
                        format!(" [@#{at}]")
                    } else {
                        String::new()
                    };
                    let meta = format!(
                        "  {}m · {}",
                        c.message_count,
                        fmt_relative_age(now_secs, c.updated)
                    );
                    let title_budget = inner_w
                        .saturating_sub(2 + row.prefix.width() + fork_tag.width() + meta.width());
                    let mut spans = vec![
                        Span::styled(
                            active,
                            Style::default().fg(if is_active { c_ok() } else { c_muted() }),
                        ),
                        Span::styled(row.prefix.clone(), Style::default().fg(c_border_subtle())),
                        Span::styled(
                            truncate_display(&c.title, title_budget.max(10)),
                            Style::default()
                                .fg(if is_active { c_accent() } else { c_surface_fg() })
                                .add_modifier(if is_active || row.depth == 0 {
                                    Modifier::BOLD
                                } else {
                                    Modifier::empty()
                                }),
                        ),
                    ];
                    if !fork_tag.is_empty() {
                        spans.push(Span::styled(fork_tag, Style::default().fg(c_branch())));
                    }
                    spans.push(Span::styled(meta, Style::default().fg(c_muted())));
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
        Overlay::Search {
            query,
            hits,
            selected,
            searching,
        } => {
            let block = Block::default()
                .title(Span::styled(
                    " Search Sessions ",
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(
                    " Enter resume · ↑↓ navigate · Ctrl+U clear · Esc close ",
                    Style::default().fg(c_muted()),
                ))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);

            let bar_spans = if query.is_empty() {
                vec![
                    Span::styled(" ⌕ ", Style::default().fg(c_accent())),
                    Span::styled("▏", Style::default().fg(c_accent())),
                    Span::styled(
                        "Type keywords to search saved sessions…",
                        Style::default().fg(c_muted()),
                    ),
                ]
            } else {
                let status_text = if *searching {
                    "  (searching…)".to_string()
                } else {
                    format!(
                        "  ({} {})",
                        hits.len(),
                        if hits.len() == 1 { "session" } else { "sessions" }
                    )
                };
                vec![
                    Span::styled(" ⌕ ", Style::default().fg(c_accent())),
                    Span::styled(
                        query.clone(),
                        Style::default().fg(c_user_fg()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("▏", Style::default().fg(c_accent())),
                    Span::styled(status_text, Style::default().fg(c_muted())),
                ]
            };
            frame.render_widget(Paragraph::new(Line::from(bar_spans)), chunks[0]);

            if query.trim().is_empty() {
                frame.render_widget(
                    Paragraph::new(
                        "Full-text search across all saved sessions in this workspace.\n\
                         Matches titles, user/assistant turns, tool outputs, and compaction summaries.",
                    )
                    .style(Style::default().fg(c_muted()))
                    .wrap(Wrap { trim: false }),
                    chunks[1],
                );
                return;
            }
            if hits.is_empty() {
                let empty_msg = if *searching {
                    format!("Searching saved sessions for \"{query}\"…")
                } else {
                    format!("No saved sessions match \"{query}\".")
                };
                frame.render_widget(
                    Paragraph::new(empty_msg).style(Style::default().fg(c_muted())),
                    chunks[1],
                );
                return;
            }

            let inner_w = chunks[1].width.saturating_sub(2) as usize;
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let list_items: Vec<ListItem> = hits
                .iter()
                .map(|hit| {
                    let is_active = hit.chat_id == state.chat.id;
                    let active = if is_active { "● " } else { "  " };
                    let role_badge = format!(" [{}]", sanitize_terminal_text(&hit.role));
                    let meta = format!(
                        "  {} hit{} · {}m · {}",
                        hit.match_count,
                        if hit.match_count == 1 { "" } else { "s" },
                        hit.message_count,
                        fmt_relative_age(now_secs, hit.updated)
                    );
                    let title_budget = inner_w
                        .saturating_sub(2 + role_badge.width() + meta.width());
                    let header = Line::from(vec![
                        Span::styled(
                            active,
                            Style::default().fg(if is_active { c_ok() } else { c_muted() }),
                        ),
                        Span::styled(
                            truncate_display(&hit.title, title_budget.max(10)),
                            Style::default()
                                .fg(if is_active { c_accent() } else { c_surface_fg() })
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(role_badge, Style::default().fg(c_accent_alt())),
                        Span::styled(meta, Style::default().fg(c_muted())),
                    ]);
                    let snippet = Line::from(vec![
                        Span::raw("    "),
                        Span::styled(
                            truncate_display(&hit.snippet, inner_w.saturating_sub(4).max(16)),
                            Style::default().fg(c_muted()),
                        ),
                    ]);
                    ListItem::new(vec![header, snippet])
                })
                .collect();
            let list = List::new(list_items)
                .highlight_style(list_highlight_style())
                .highlight_symbol("▸ ")
                .scroll_padding(chunks[1].height as usize / 2);
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(hits.len().saturating_sub(1))));
            frame.render_stateful_widget(list, chunks[1], &mut list_state);
        }
        Overlay::Palette(palette) => {
            draw_command_palette(frame, popup, state, palette);
        }
        Overlay::HistorySearch { query, selected } => {
            let match_indices = state.cached_history_search_indices(query);
            let block = Block::default()
                .title(Span::styled(
                    " Reverse History Search (Ctrl+R) ",
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(
                    " Enter load · Ctrl+R/↑↓ cycle · Ctrl+U/W clear · Esc close ",
                    Style::default().fg(c_muted()),
                ))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);

            let bar_spans = if query.is_empty() {
                vec![
                    Span::styled(" ⌕ ", Style::default().fg(c_accent())),
                    Span::styled("▏", Style::default().fg(c_accent())),
                    Span::styled(
                        format!("Filter {} past prompts…", match_indices.len()),
                        Style::default().fg(c_muted()),
                    ),
                ]
            } else {
                vec![
                    Span::styled(" ⌕ ", Style::default().fg(c_accent())),
                    Span::styled(
                        query.clone(),
                        Style::default().fg(c_user_fg()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("▏", Style::default().fg(c_accent())),
                    Span::styled(
                        format!(
                            "  ({} {})",
                            match_indices.len(),
                            if match_indices.len() == 1 { "match" } else { "matches" }
                        ),
                        Style::default().fg(c_muted()),
                    ),
                ]
            };
            frame.render_widget(Paragraph::new(Line::from(bar_spans)), chunks[0]);

            if match_indices.is_empty() {
                frame.render_widget(
                    Paragraph::new(format!("No prompt history matching \"{query}\"."))
                        .style(Style::default().fg(c_muted())),
                    chunks[1],
                );
                return;
            }
            let max_w = chunks[1].width.saturating_sub(4).max(16) as usize;
            let list_items: Vec<ListItem> = match_indices
                .iter()
                .map(|&idx| {
                    let entry = &state.composer.history[idx];
                    let single_line = if entry.contains('\n') {
                        std::borrow::Cow::Owned(entry.replace('\n', " ⏎ "))
                    } else {
                        std::borrow::Cow::Borrowed(entry.as_str())
                    };
                    ListItem::new(Line::from(vec![
                        Span::styled("  ", Style::default()),
                        Span::styled(
                            truncate_display(&single_line, max_w),
                            Style::default().fg(c_surface_fg()),
                        ),
                    ]))
                })
                .collect();
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(match_indices.len().saturating_sub(1))));
            let list = List::new(list_items)
                .highlight_style(list_highlight_style())
                .highlight_symbol("▸ ")
                .scroll_padding(chunks[1].height as usize / 2);
            frame.render_stateful_widget(list, chunks[1], &mut list_state);
        }
        Overlay::Models { items, filter, selected, loading, error } => {
            let filtered = filtered_models(items, filter);
            let pos_tag = if filtered.is_empty() {
                String::new()
            } else {
                format!(" ({}/{})", (*selected).min(filtered.len() - 1) + 1, filtered.len())
            };
            let block = Block::default()
                .title(Span::styled(
                    format!(" Models · {}{pos_tag} ", sanitize_terminal_text(&state.connection.source_label)),
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(" Enter select · Ctrl+R refresh · Esc close ", Style::default().fg(c_muted())))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            if *loading && items.is_empty() {
                frame.render_widget(
                    Paragraph::new("Loading `/v1/models`…")
                        .style(Style::default().fg(c_muted()))
                        .block(block),
                    popup,
                );
                return;
            }
            if let Some(err) = error {
                let clean_err = sanitize_terminal_multiline(err);
                frame.render_widget(
                    Paragraph::new(format!(
                        "Could not fetch models:\n{clean_err}\n\nPress Ctrl+R to retry, or {ALT_P_LABEL} (`/provider`) to switch provider."
                    ))
                    .style(Style::default().fg(c_err()))
                    .wrap(Wrap { trim: false })
                    .block(block),
                    popup,
                );
                return;
            }
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);
            draw_filter_bar(frame, chunks[0], filter, items.len(), filtered.len());
            if filtered.is_empty() {
                let msg = if items.is_empty() {
                    "Server returned no loaded models.\nLoad a model and press Ctrl+R to refresh."
                } else {
                    "No models match the filter."
                };
                frame.render_widget(Paragraph::new(msg).style(Style::default().fg(c_muted())), chunks[1]);
                return;
            }
            let sel_idx = (*selected).min(filtered.len().saturating_sub(1));
            let (win_start, win_end) =
                super::centered_scroll_window(filtered.len(), sel_idx, chunks[1].height as usize);
            let list_items: Vec<ListItem> = filtered[win_start..win_end]
                .iter()
                .map(|m| {
                    let is_active = m.id == state.connection.model;
                    let active = if is_active { "● " } else { "  " };
                    let ctx = m
                        .context_window
                        .map(|c| format!("  {}", fmt_tokens(c)))
                        .unwrap_or_default();
                    let mut spans = vec![
                        Span::styled(active, Style::default().fg(if is_active { c_ok() } else { c_muted() })),
                        Span::styled(
                            sanitize_terminal_text(&m.id),
                            Style::default().fg(if is_active { c_accent() } else { c_surface_fg() }),
                        ),
                    ];
                    if let Some(status) = m.load_status {
                        let badge_col = match status {
                            entropy::ModelLoadStatus::Loaded => c_ok(),
                            entropy::ModelLoadStatus::Loading
                            | entropy::ModelLoadStatus::Downloading => c_warn(),
                            entropy::ModelLoadStatus::Unloaded
                            | entropy::ModelLoadStatus::Sleeping => c_muted(),
                            entropy::ModelLoadStatus::Failed => c_err(),
                        };
                        spans.push(Span::styled(
                            format!(" [{}]", status.label()),
                            Style::default().fg(badge_col),
                        ));
                    }
                    if let Some(label) = m.label.as_deref().filter(|s| !s.is_empty()) {
                        let clean_label = sanitize_terminal_text(label);
                        let label_col = if clean_label.eq_ignore_ascii_case("preset") {
                            c_accent_alt()
                        } else {
                            c_muted()
                        };
                        spans.push(Span::styled(
                            format!(" · {clean_label}"),
                            Style::default().fg(label_col),
                        ));
                    }
                    if !ctx.is_empty() {
                        spans.push(Span::styled(ctx, Style::default().fg(c_muted())));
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
        }
        Overlay::Providers {
            items,
            filter,
            selected,
            api_key_prompt,
            endpoint_editor,
            confirm_delete_profile,
        } => {
            if let Some(editor) = endpoint_editor {
                super::draw_endpoint_editor(frame, popup, editor);
                return;
            }
            if let Some(prompt) = api_key_prompt {
                draw_provider_api_key_prompt(frame, popup, prompt);
                return;
            }
            let filtered = filtered_providers(items, filter);
            let sel_idx = (*selected).min(filtered.len().saturating_sub(1));
            let sel_item = filtered.get(sel_idx).copied();
            let title_pos = if filtered.is_empty() {
                " Providers & Profiles ".to_string()
            } else {
                format!(
                    " Providers & Profiles ({}/{}) ",
                    sel_idx + 1,
                    filtered.len()
                )
            };
            let bottom_hint = if let Some(pending_del) = confirm_delete_profile.as_deref() {
                format!(
                    " Press Ctrl+D again to delete profile `{}` · Esc cancel ",
                    sanitize_terminal_text(pending_del)
                )
            } else {
                match sel_item.map(|p| &p.kind) {
                    Some(crate::state::ProviderTarget::AddCustom) => {
                        " Enter add custom endpoint · Esc close ".to_string()
                    }
                    Some(crate::state::ProviderTarget::Harness(_)) => {
                        " Enter switch (external CLI harness; some Entropy features unavailable) · Ctrl+S pin · Esc close ".to_string()
                    }
                    Some(crate::state::ProviderTarget::Profile(_)) => {
                        " Enter switch · Ctrl+A add · Ctrl+E edit · Ctrl+D del · Ctrl+K key · Ctrl+S pin · Esc close ".to_string()
                    }
                    _ => {
                        " Enter switch · Ctrl+A add · Ctrl+E customize · Ctrl+K key · Ctrl+S pin · Esc close ".to_string()
                    }
                }
            };
            let bottom_style = if confirm_delete_profile.is_some() {
                Style::default().fg(c_warn()).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(c_muted())
            };
            let block = Block::default()
                .title(Span::styled(title_pos, Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(
                    truncate_display(&bottom_hint, popup.width.saturating_sub(2) as usize),
                    bottom_style,
                ))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);
            draw_filter_bar(frame, chunks[0], filter, items.len(), filtered.len());
            if filtered.is_empty() {
                frame.render_widget(
                    Paragraph::new(
                        "No providers or profiles match the filter.\nPress Ctrl+A to add a custom local or remote API endpoint.",
                    )
                        .style(Style::default().fg(c_muted())),
                    chunks[1],
                );
                return;
            }
            let inner_w = chunks[1].width.saturating_sub(2) as usize;
            let (win_start, win_end) =
                super::centered_scroll_window(filtered.len(), sel_idx, chunks[1].height as usize);
            let list_items: Vec<ListItem> = filtered[win_start..win_end]
                .iter()
                .map(|p| {
                    let active = if p.is_active { "● " } else { "  " };
                    let cat_color = match p.category {
                        "Profile" => c_branch(),
                        "Custom" => c_accent(),
                        "Local" => c_ok(),
                        "Harness" => c_warn(),
                        _ => c_accent_alt(),
                    };
                    let status_color = if p.category == "Custom" {
                        c_accent()
                    } else if p.key_ready {
                        c_ok()
                    } else {
                        c_warn()
                    };
                    let clean_label = sanitize_terminal_text(&p.label);
                    let status_text = format!(" [{}]", sanitize_terminal_text(&p.status));
                    let detail_budget = inner_w
                        .saturating_sub(clean_label.width() + p.category.len() + status_text.width() + 10);
                    ListItem::new(Line::from(vec![
                        Span::styled(active, Style::default().fg(c_ok())),
                        Span::styled(
                            format!("[{:<7}] ", p.category),
                            Style::default().fg(cat_color),
                        ),
                        Span::styled(
                            clean_label,
                            Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("  {}", truncate_display(&p.detail, detail_budget.max(8))),
                            Style::default().fg(c_muted()),
                        ),
                        Span::styled(status_text, Style::default().fg(status_color)),
                    ]))
                })
                .collect();
            let list = List::new(list_items)
                .highlight_style(list_highlight_style())
                .highlight_symbol("▸ ");
            let mut list_state = ListState::default();
            list_state.select(Some(sel_idx.saturating_sub(win_start)));
            frame.render_stateful_widget(list, chunks[1], &mut list_state);
        }
        Overlay::Skills {
            items,
            selected,
            detail_scroll,
        } => {
            if let Some(scroll) = detail_scroll
                && !items.is_empty()
            {
                draw_skill_detail_overlay(frame, popup, state, items, *selected, *scroll);
                return;
            }
            let auto_tag = if state.config.auto_load_skills_enabled() {
                "auto-load: on"
            } else {
                "slash-only · /skills auto on"
            };
            let title_pos = if items.is_empty() {
                format!(" Skills ({auto_tag}) ")
            } else {
                format!(
                    " Skills ({}/{}) · {auto_tag} ",
                    (*selected).min(items.len() - 1) + 1,
                    items.len()
                )
            };
            let block = Block::default()
                .title(Span::styled(title_pos, Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Space/→ read · Enter insert `/skill` · Esc close ", Style::default().fg(c_muted())))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            if items.is_empty() {
                frame.render_widget(
                    Paragraph::new(
                        "No SKILL.md files found.\nAdd skills in `.entropy/skills/<name>/SKILL.md` or `~/.config/entropy/skills/<name>/SKILL.md`,\nor run `/import skills` to import from Claude Code, Codex, Pi, OpenCode, Cursor, Gemini, a local path, or Git.",
                    )
                    .style(Style::default().fg(c_muted()))
                    .wrap(Wrap { trim: false })
                    .block(block),
                    popup,
                );
                return;
            }
            let inner_w = popup.width.saturating_sub(4) as usize;
            let list_items: Vec<ListItem> = items
                .iter()
                .map(|s| {
                    let clean_name = sanitize_terminal_text(&s.name);
                    let name_col = format!("/{:<18} ", clean_name);
                    let scope_col = format!("[{}]  ", s.scope.label());
                    let desc_w = inner_w.saturating_sub(name_col.width() + scope_col.width()).max(8);
                    let desc = truncate_display(&s.description, desc_w);
                    ListItem::new(Line::from(vec![
                        Span::styled(
                            name_col,
                            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(scope_col, Style::default().fg(c_accent_alt())),
                        Span::styled(desc, Style::default().fg(c_surface_fg())),
                    ]))
                })
                .collect();
            let list = List::new(list_items)
                .block(block)
                .highlight_style(list_highlight_style())
                .highlight_symbol("▸ ")
                .scroll_padding(popup.height.saturating_sub(2) as usize / 2);
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(items.len().saturating_sub(1))));
            frame.render_stateful_widget(list, popup, &mut list_state);
        }
        Overlay::Themes {
            selected,
            original_theme,
            ..
        } => {
            let entries = super::all_theme_entries();
            let sel = (*selected).min(entries.len().saturating_sub(1));
            let title_pos = if entries.is_empty() {
                " Themes · Live Preview ".to_string()
            } else {
                format!(" Themes · Live Preview ({}/{}) ", sel + 1, entries.len())
            };
            let selected_is_custom = entries.get(sel).is_some_and(|e| e.is_custom);
            let bottom_hint = if selected_is_custom {
                " ↑↓/j/k preview · Enter save · n new · e edit · d delete · Esc revert "
            } else {
                " ↑↓/j/k preview · Enter save · n new · e fork & edit · Esc revert "
            };
            let block = Block::default()
                .title(Span::styled(
                    title_pos,
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(
                    bottom_hint,
                    Style::default().fg(c_muted()),
                ))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let show_preview = inner.height >= 12 && inner.width >= 36;
            let (list_area, preview_area) = if show_preview {
                let parts = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Min(4), Constraint::Length(5)])
                    .split(inner);
                (parts[0], Some(parts[1]))
            } else {
                (inner, None)
            };
            let inner_w = list_area.width.saturating_sub(4) as usize;
            let list_items: Vec<ListItem> = entries
                .iter()
                .map(|entry| {
                    let pal = entry.palette;
                    let is_orig = entry.name.eq_ignore_ascii_case(original_theme);
                    let mark = if is_orig { "● " } else { "  " };
                    let label_text = truncate_display(&entry.label, 17);
                    let pad = 17usize.saturating_sub(label_text.width());
                    let label_col = format!("{label_text}{} ", " ".repeat(pad));
                    let custom_tag = if entry.is_custom { "[custom] " } else { "" };
                    // Swatch dots rendered in each theme's own colors (accent, alt, branch, ok, warn, err).
                    let swatch_w = 12usize;
                    let desc_budget = inner_w
                        .saturating_sub(2 + label_col.width() + custom_tag.len() + swatch_w + 2);
                    let mut spans = vec![
                        Span::styled(
                            mark,
                            Style::default().fg(if is_orig { c_ok() } else { c_muted() }),
                        ),
                        Span::styled(
                            label_col,
                            Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled("● ", Style::default().fg(pal.accent)),
                        Span::styled("● ", Style::default().fg(pal.accent_alt)),
                        Span::styled("● ", Style::default().fg(pal.branch)),
                        Span::styled("● ", Style::default().fg(pal.ok)),
                        Span::styled("● ", Style::default().fg(pal.warn)),
                        Span::styled("●  ", Style::default().fg(pal.err)),
                    ];
                    if !custom_tag.is_empty() {
                        spans.push(Span::styled(
                            custom_tag,
                            Style::default().fg(c_accent_alt()),
                        ));
                    }
                    if desc_budget >= 8 {
                        spans.push(Span::styled(
                            truncate_display(&entry.tagline, desc_budget),
                            Style::default().fg(c_muted()),
                        ));
                    }
                    ListItem::new(Line::from(spans))
                })
                .collect();
            let list = List::new(list_items)
                .highlight_style(list_highlight_style())
                .highlight_symbol("▸ ")
                .scroll_padding(list_area.height as usize / 2);
            let mut list_state = ListState::default();
            list_state.select(Some(sel));
            frame.render_stateful_widget(list, list_area, &mut list_state);

            if let Some(p_area) = preview_area {
                let pw = p_area.width as usize;
                let div_label = " Live Sample ";
                let div_right = pw.saturating_sub(div_label.width() + 2);
                let mut in_blk = false;
                let code_spans = crate::highlight::highlight_line_stateful(
                    crate::highlight::Lang::Rust,
                    "fn solve(n: usize) -> Result<&str> { Ok(\"fast\") } // 0ms",
                    &mut in_blk,
                );
                let mut code_line = vec![Span::styled("  │ ", Style::default().fg(c_muted()).bg(super::c_code_bg()))];
                code_line.extend(code_spans);
                let preview_lines = vec![
                    Line::from(vec![
                        Span::styled("──", Style::default().fg(c_border_subtle())),
                        Span::styled(div_label, Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                        Span::styled("─".repeat(div_right), Style::default().fg(c_border_subtle())),
                    ]),
                    Line::from(vec![
                        Span::styled("  ◆ ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                        Span::styled("ENTROPY", Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD)),
                        Span::styled(" · ", Style::default().fg(c_border_subtle())),
                        Span::styled("⎇ main", Style::default().fg(c_branch())),
                        Span::styled(" · ", Style::default().fg(c_border_subtle())),
                        Span::styled(format!("{} 72%", context_meter_bar(72, 5)), Style::default().fg(c_warn())),
                        Span::styled(" · ", Style::default().fg(c_border_subtle())),
                        Span::styled("⚡84 tok/s", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    ]),
                    Line::from(code_line),
                    Line::from(vec![
                        Span::raw("  "),
                        Span::styled("┊ ", Style::default().fg(c_think_border())),
                        Span::styled(
                            "✦ Thought",
                            Style::default().fg(c_think_border()).add_modifier(Modifier::ITALIC),
                        ),
                        Span::styled(
                            " · comparing layouts   ",
                            Style::default().fg(c_think_fg()).add_modifier(Modifier::ITALIC),
                        ),
                        Span::styled("┃ ", Style::default().fg(c_tool_border()).bg(c_tool_bg())),
                        Span::styled("✓ ", Style::default().fg(c_ok()).bg(c_tool_bg()).add_modifier(Modifier::BOLD)),
                        Span::styled("edit", Style::default().fg(c_tool_accent()).bg(c_tool_bg()).add_modifier(Modifier::BOLD)),
                        Span::styled(" ui.rs ", Style::default().fg(c_surface_fg()).bg(c_tool_bg())),
                        Span::styled("+12", Style::default().fg(c_ok()).bg(c_tool_bg()).add_modifier(Modifier::BOLD)),
                        Span::styled(" -4 ", Style::default().fg(c_err()).bg(c_tool_bg()).add_modifier(Modifier::BOLD)),
                    ]),
                    Line::from(vec![
                        Span::raw("  "),
                        Span::styled("- let latency_ms = 420; ", Style::default().fg(c_err()).bg(c_diff_del_bg())),
                        Span::raw(" "),
                        Span::styled("+ let latency_ms = 0;   ", Style::default().fg(c_ok()).bg(c_diff_add_bg())),
                    ]),
                ];
                frame.render_widget(Paragraph::new(preview_lines).style(surface_style()), p_area);
            }
        }
        Overlay::ThemeEditor(_) => {}
        Overlay::Copy {
            items,
            tab,
            filter,
            selected,
        } => {
            draw_copy_overlay(frame, popup, state, items, *tab, filter, *selected);
        }
        Overlay::Settings(st) => {
            draw_settings_overlay(frame, popup, state, st);
        }
        Overlay::Mcp(mcp) => {
            draw_mcp_overlay(frame, popup, state, mcp);
        }
        Overlay::TrustWorkspace => {
            let mut lines: Vec<Line<'static>> = Vec::new();
            if let Some(pending) = &state.pending_trust {
                let short_sha = &pending.config_sha256[..pending.config_sha256.len().min(12)];
                if pending.changed_since_trusted {
                    lines.push(Line::from(Span::styled(
                        "⚠ This workspace's .entropy/config.toml changed since it was last trusted.",
                        Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                    )));
                } else {
                    lines.push(Line::from(Span::styled(
                        "This workspace defines security-sensitive settings in .entropy/config.toml.",
                        Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                    )));
                }
                lines.push(Line::from(vec![
                    Span::styled("File: ", Style::default().fg(c_muted())),
                    Span::styled(
                        sanitize_terminal_text(&pending.config_path.display().to_string()),
                        Style::default().fg(c_accent_alt()),
                    ),
                    Span::styled(format!("  (sha256:{short_sha}…)"), Style::default().fg(c_muted())),
                ]));
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "Withheld settings (not active until trusted):",
                    Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                )));
                for item in pending.sensitive_items.iter().take(12) {
                    lines.push(Line::from(vec![
                        Span::styled("  • ", Style::default().fg(c_warn())),
                        Span::styled(sanitize_terminal_text(item), Style::default().fg(c_surface_fg())),
                    ]));
                }
                if pending.sensitive_items.len() > 12 {
                    lines.push(Line::from(Span::styled(
                        format!("  … and {} more setting(s)", pending.sensitive_items.len() - 12),
                        Style::default().fg(c_muted()),
                    )));
                }
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "Only trust repositories whose configuration you have reviewed.",
                    Style::default().fg(c_muted()),
                )));
                lines.push(Line::default());
                lines.push(Line::from(vec![
                    Span::styled("[y]", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled(" Trust & remember   ", Style::default().fg(c_surface_fg())),
                    Span::styled("[o]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                    Span::styled(" Trust this session   ", Style::default().fg(c_surface_fg())),
                    Span::styled("[n]", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
                    Span::styled(" Keep untrusted", Style::default().fg(c_surface_fg())),
                ]));
            } else {
                lines.push(Line::from(Span::styled(
                    "No untrusted project settings pending.",
                    Style::default().fg(c_muted()),
                )));
            }
            let block = Block::default()
                .title(Span::styled(
                    " Workspace Trust Required ",
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(
                    " y trust & save · o session only · n/Esc keep untrusted · ↑↓ scroll ",
                    Style::default().fg(c_muted()),
                ))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_warn()))
                .style(surface_style());
            render_scrollable_modal_lines(frame, popup, state, block, lines);
        }
        Overlay::Tools {
            draft,
            selected,
            inspect,
            read_only,
        } => {
            if *read_only {
                if let Some(view) = inspect {
                    draw_external_tool_inspector(frame, popup, state, *selected, *view);
                } else {
                    draw_external_tools_overlay(frame, popup, state, *selected);
                }
            } else if let Some(view) = inspect {
                draw_tool_payload_inspector(frame, popup, state, *draft, *selected, *view);
            } else {
                draw_tools_overlay(frame, popup, state, *draft, *selected);
            }
        }
        Overlay::WebToolsConfirm {
            pending_toolset,
            offline_sandbox,
            ..
        } => {
            draw_web_tools_confirm_overlay(frame, popup, state, *pending_toolset, *offline_sandbox);
        }
        Overlay::MinimalConfirm => {
            let bullet = |label: &'static str, body: &'static str, color: Color| -> Line<'static> {
                Line::from(vec![
                    Span::styled("  • ", Style::default().fg(color)),
                    Span::styled(
                        label,
                        Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(body, Style::default().fg(c_surface_fg())),
                ])
            };
            let sb_line = if state.sandbox.is_enabled() {
                format!("OS sandbox is currently ON ({}).", state.sandbox.config_value())
            } else {
                "OS sandbox is currently OFF — press [s] to enable workspace sandboxing with minimal mode."
                    .to_string()
            };
            let lines = vec![
                Line::from(Span::styled(
                    "⚠ Enable Minimal Context (bash-only) Mode?",
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                )),
                Line::default(),
                Line::from(Span::styled(
                    "What changes:",
                    Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                )),
                bullet(
                    "Single tool (`bash` only): ",
                    "Drops read, edit, write, grep, glob, lsp, subagent, tasks, web & MCP schemas for minimum Step-0 tokens.",
                    c_accent(),
                ),
                bullet(
                    "Automatic approvals: ",
                    "Turns off tool approval prompts (`approvals = never`) so the agent can run shell commands freely.",
                    c_warn(),
                ),
                Line::default(),
                Line::from(Span::styled(
                    "Security trade-offs:",
                    Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
                )),
                bullet(
                    "Bypasses structured file guards: ",
                    "Shell commands can read/modify files directly without workspace path checks or per-edit checkpoints.",
                    c_err(),
                ),
                bullet(
                    "Active safeguards remain ON: ",
                    "Catastrophic commands (`rm -rf /`, `~`, `.`, `*`, `.git`, system dirs, `sudo`, `mkfs`, `dd`, `git push --force`, `curl | sh`) are hard-blocked, and non-/tmp `rm -rf` still asks.",
                    c_ok(),
                ),
                Line::default(),
                Line::from(Span::styled(sb_line, Style::default().fg(c_muted()))),
                Line::default(),
                Line::from(vec![
                    Span::styled("[y]", Style::default().fg(c_warn()).add_modifier(Modifier::BOLD)),
                    Span::styled(" Enable minimal mode   ", Style::default().fg(c_surface_fg())),
                    Span::styled("[s]", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled(" Enable + OS sandbox   ", Style::default().fg(c_surface_fg())),
                    Span::styled("[n]", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
                    Span::styled(" Cancel", Style::default().fg(c_surface_fg())),
                ]),
            ];
            let block = Block::default()
                .title(Span::styled(
                    " Minimal Context Mode · Security Warning ",
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(
                    " y enable · s enable with workspace sandbox · n/Esc cancel · ↑↓ scroll ",
                    Style::default().fg(c_muted()),
                ))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_warn()))
                .style(surface_style());
            render_scrollable_modal_lines(frame, popup, state, block, lines);
        }
        Overlay::Shortcuts { scroll } => {
            draw_shortcuts_overlay(frame, popup, state, *scroll);
        }
        Overlay::Entropy {
            anim_tick,
            remaining,
            fullscreen,
            paused,
        } => {
            draw_entropy_overlay(frame, popup, *anim_tick, *remaining, *fullscreen, *paused);
        }
        Overlay::Help => {
            let help_row = |cmd: &'static str, desc: &'static str| -> Line<'static> {
                Line::from(vec![
                    Span::styled(
                        format!("  {cmd:<26} "),
                        Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(desc, Style::default().fg(c_surface_fg())),
                ])
            };
            let lines = vec![
                Line::from(Span::styled("Backend & Modes", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD))),
                help_row("/provider [name|add|edit]", "Switch provider/profile, or add/edit custom endpoints"),
                help_row("/model [id]", "Pick or filter active model"),
                help_row("/connect [tgt] [key]", "Auto-detect local servers or connect to preset/URL"),
                help_row("/plan · /build", "Toggle read-only Plan mode vs Build mode"),
                help_row("/minimal [on|off]", "Minimal context (bash-only) mode with auto-approvals (security warning)"),
                help_row("/goal <objective|clear>", "Autonomous Goal mode: work & verify until complete"),
                help_row("/persistent [on|off]", "Verify edited turns with build/test checks before stopping"),
                help_row("/automations [run <name>]", "List or trigger configured [[automations]] routines"),
                help_row("/status · /doctor", "Tabbed status/settings panel · project setup audit"),
                help_row("/stats [csv|json|cost]", "Per-model token usage, API/local costs, and CSV/JSON export"),
                help_row("/sandbox [mode]", "OS shell sandbox: workspace | workspace-net | off"),
                help_row("/approvals <mode>", "Approval policy: commands | everything | never"),
                help_row("/trust [status|revoke]", "Review or manage trusted .entropy/config.toml settings"),
                help_row("/settings [search]", "Search & edit common settings inline (saved, applied live)"),
                help_row("/config [save|edit|project]", "Save defaults, edit TOML (auto-reloads), or pin workspace"),
                help_row("/theme [preset]", "Open live-preview theme picker (dark, tokyo, catppuccin, gruvbox, synthwave, nord, rose-pine, light, ansi, mono)"),
                Line::default(),
                Line::from(Span::styled("Sessions, History & Context", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD))),
                help_row("/sessions", "Browse & filter hierarchical session tree"),
                help_row("/threads", "Overview of open & archived threads (Opt+T / Alt+T)"),
                help_row("/search [query]", "Full-text search across saved project sessions"),
                help_row("/continue · /handoff", "Resume interrupted turn · distill into fresh linked chat"),
                help_row("/tasks [clear]", "Show or clear the active session task checklist"),
                help_row("/memory [add|review|edit]", "Manage or review .entropy/MEMORY.md · /learn [focus]"),
                help_row("/init [focus]", "Generate or improve AGENTS.md for this workspace"),
                help_row("/new · /clear · /fork", "Fresh session · reset context in-thread · branch chat"),
                help_row("/rename [title]", "Rename current session (AI-suggested title when omitted)"),
                help_row("/undo · /redo · /rewind", "Revert/re-apply turn edits · rewind/fork any turn"),
                help_row("/context · /compact", "Inspect token budget · compact earlier turns (queues if busy)"),
                help_row("/export [md|json] [path]", "Export full session transcript to Markdown or JSON"),
                help_row("/agents · /commands", "Inspect sub-agents · inspect ongoing/recent bash (Ctrl+B / F6)"),
                Line::default(),
                Line::from(Span::styled("Git, Tools & Utilities", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD))),
                help_row("/diff [args] · /git", "Colored working-tree diff · status & open PR"),
                help_row("/review [ref] [note]", "Isolated read-only code review (uncommitted/staged/ref)"),
                help_row("/commit [--all|--staged]", "Commit staged/all changes (previews AI draft)"),
                help_row("/commit split", "Agent splits uncommitted changes into logical commits (verified)"),
                help_row("/push · /pr [--draft]", "Push branch · open/view GitHub PR"),
                help_row("/check [cmd|off]", "Run post-edit checker (e.g. cargo check or lsp)"),
                help_row("/web-search [on|off]", "Enable, disable, or inspect opt-in web search"),
                help_row("/copy · /select · /vim", "Copy picker · Vim transcript copy (Q quote) · Vim composer"),
                help_row("/sidebar [show|hide|files]", "Toggle sub-agents, commands, or changed-files sidebar (F7)"),
                help_row("/fold · /stash · /width", "Fold turns · stash composer draft · max column width"),
                help_row("/attach · /detach", "Attach image to next message (or Ctrl+V) · clear"),
                help_row("/think [level]", "Set reasoning budget: auto | off | low | medium | high"),
                help_row("/tools · /thinking", "Manage or inspect tools (read-only on external harnesses) · reasoning"),
                help_row("/mcp [auth] · /skills", "Manage/toggle/add/OAuth MCP servers · browse SKILL.md"),
                help_row("/import [skills] [src]", "Migrate MCP servers or skills (--apply / --adapt)"),
                help_row("/cd [path] · /update", "Switch workspace directory · check/install Entropy updates"),
                help_row("/entropy [full|loop|stop]", "Replay 3D animation, `full` hi-res loop, or toggle `loop`"),
                help_row("/palette (Ctrl+P)", "Fuzzy command palette: every command, skill, agent & keybinding action"),
                help_row("/keys · /quit", "Open keyboard shortcuts viewer · exit Entropy"),
            ];
            let block = Block::default()
                .title(Span::styled(" Slash Commands ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" ↑↓ scroll · ? keyboard shortcuts · Esc close ", Style::default().fg(c_muted())))
                .borders(Borders::ALL)
                .border_type(super::border_type(state))
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            render_scrollable_modal_lines(frame, popup, state, block, lines);
        }
    }
}

fn draw_filter_bar(frame: &mut Frame, area: Rect, filter: &str, total: usize, shown: usize) {
    let spans = if filter.is_empty() {
        vec![
            Span::styled(" ⌕ ", Style::default().fg(c_accent())),
            Span::styled("▏", Style::default().fg(c_accent())),
            Span::styled(
                format!("Type to filter ({total})…"),
                Style::default().fg(c_muted()),
            ),
        ]
    } else {
        vec![
            Span::styled(" ⌕ ", Style::default().fg(c_accent())),
            Span::styled(
                filter.to_string(),
                Style::default().fg(c_user_fg()).add_modifier(Modifier::BOLD),
            ),
            Span::styled("▏", Style::default().fg(c_accent())),
            Span::styled(
                format!("  ({shown}/{total})"),
                Style::default().fg(c_muted()),
            ),
        ]
    };
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn render_scrollable_modal_lines(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    block: Block<'static>,
    lines: Vec<Line<'static>>,
) {
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    render_wrapped_scrollable_lines(frame, inner, state, state.overlay_scroll, lines);
}

fn render_wrapped_scrollable_lines(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    scroll: usize,
    lines: Vec<Line<'static>>,
) {
    if area.width == 0 || area.height == 0 {
        state.overlay_max_scroll.set(0);
        return;
    }

    /// Word-wraps styled `Line`s to exact visual rows of display width `<= wrap_w` so `max_scroll`
    /// always matches the rendered line count without undercounting word wraps.
    fn wrap_styled_lines(lines: &[Line<'static>], wrap_w: usize) -> Vec<Line<'static>> {
        use unicode_segmentation::UnicodeSegmentation as _;
        let wrap_w = wrap_w.max(1);
        let mut out: Vec<Line<'static>> = Vec::with_capacity(lines.len());
        for line in lines {
            if line.spans.is_empty() || line.width() <= wrap_w {
                out.push(line.clone());
                continue;
            }
            // Tokenize spans into alternating whitespace and non-whitespace runs so we break at
            // word boundaries whenever possible, hard-wrapping only words wider than `wrap_w`.
            let mut tokens: Vec<(String, Style, usize, bool)> = Vec::new();
            for span in &line.spans {
                let s = span.content.as_ref();
                if s.is_empty() {
                    continue;
                }
                let mut cur = String::new();
                let mut cur_ws: Option<bool> = None;
                for g in s.graphemes(true) {
                    let is_ws = g.chars().all(char::is_whitespace);
                    if cur_ws.is_some_and(|prev| prev != is_ws) && !cur.is_empty() {
                        let w = cur.width();
                        tokens.push((std::mem::take(&mut cur), span.style, w, cur_ws.unwrap_or(false)));
                    }
                    cur.push_str(g);
                    cur_ws = Some(is_ws);
                }
                if !cur.is_empty() {
                    let w = cur.width();
                    tokens.push((cur, span.style, w, cur_ws.unwrap_or(false)));
                }
            }

            let mut cur_spans: Vec<Span<'static>> = Vec::new();
            let mut cur_w = 0usize;
            for (tok, style, tok_w, is_ws) in tokens {
                if cur_w > 0 && cur_w + tok_w > wrap_w {
                    out.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_w = 0;
                    if is_ws {
                        // Drop line-breaking whitespace at wrap boundary (matching Wrap behavior).
                        continue;
                    }
                }
                if tok_w <= wrap_w {
                    cur_spans.push(Span::styled(tok, style));
                    cur_w += tok_w;
                } else {
                    // Single token wider than `wrap_w`: hard-wrap on grapheme boundaries.
                    let mut chunk = String::new();
                    let mut chunk_w = 0usize;
                    for g in tok.graphemes(true) {
                        let gw = g.width();
                        if cur_w + chunk_w > 0 && cur_w + chunk_w + gw > wrap_w {
                            if !chunk.is_empty() {
                                cur_spans.push(Span::styled(std::mem::take(&mut chunk), style));
                            }
                            out.push(Line::from(std::mem::take(&mut cur_spans)));
                            cur_w = 0;
                            chunk_w = 0;
                        }
                        chunk.push_str(g);
                        chunk_w += gw;
                    }
                    if !chunk.is_empty() {
                        cur_spans.push(Span::styled(chunk, style));
                        cur_w += chunk_w;
                    }
                }
            }
            if !cur_spans.is_empty() {
                out.push(Line::from(cur_spans));
            }
        }
        out
    }

    let first_pass = wrap_styled_lines(&lines, area.width as usize);
    let (wrapped, text_area) = if first_pass.len() > area.height as usize && area.width > 2 {
        let narrow_w = area.width.saturating_sub(1);
        (
            wrap_styled_lines(&lines, narrow_w as usize),
            Rect {
                width: narrow_w,
                ..area
            },
        )
    } else {
        (first_pass, area)
    };
    let max_scroll = wrapped.len().saturating_sub(area.height as usize);
    state.overlay_max_scroll.set(max_scroll);
    let scroll_top = scroll.min(max_scroll);
    let visible_end = (scroll_top + area.height as usize).min(wrapped.len());
    let visible: Vec<Line<'static>> = wrapped
        .into_iter()
        .skip(scroll_top)
        .take(visible_end.saturating_sub(scroll_top))
        .collect();
    frame.render_widget(Paragraph::new(visible), text_area);
    if max_scroll > 0 && area.width > 2 {
        super::render_scrollbar(frame, area, max_scroll, scroll_top, area.height as usize);
    }
}

fn render_scrolled_lines_with_follow(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    lines: &[Line<'static>],
    scroll: usize,
    follow: bool,
) {
    let view_h = area.height as usize;
    let max_scroll = lines.len().saturating_sub(view_h);
    state.overlay_max_scroll.set(max_scroll);
    let scroll_top = if follow {
        max_scroll
    } else {
        scroll.min(max_scroll)
    };
    let has_sb = max_scroll > 0 && area.width > 2;
    let text_area = if has_sb {
        Rect {
            width: area.width.saturating_sub(1),
            ..area
        }
    } else {
        area
    };
    let end = (scroll_top + view_h).min(lines.len());
    let visible: Vec<Line<'static>> = lines[scroll_top..end].to_vec();
    frame.render_widget(Paragraph::new(visible), text_area);
    if has_sb {
        super::render_scrollbar(frame, area, max_scroll, scroll_top, view_h);
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, area: Rect) -> Rect {
    let max_w = area.width.saturating_sub(2).max(1);
    let max_h = area.height.saturating_sub(2).max(1);
    let target_w = ((u32::from(area.width) * u32::from(percent_x)) / 100) as u16;
    let target_h = ((u32::from(area.height) * u32::from(percent_y)) / 100) as u16;
    let width = target_w.max(64.min(max_w)).min(area.width);
    let height = target_h.max(16.min(max_h)).min(area.height);
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    Rect {
        x,
        y,
        width,
        height,
    }
}
