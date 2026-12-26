//! Modal overlays: help, shortcuts, model/provider/session/skill pickers, rewind, agents, and diff viewer.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Paragraph, Scrollbar,
    ScrollbarOrientation, ScrollbarState, Wrap,
};
use unicode_width::UnicodeWidthStr;

use crate::state::{
    AgentDetailView, AppState, BashCommandStatus, CommandDetailView, CommandViewItem,
    ContextBreakdown, CopyFilterTab, CopyItem, CopyItemKind, Overlay, filtered_models,
    filtered_providers, truncate_inline,
};
use super::{
    ALT_ARROWS_COMPACT, ALT_ARROWS_LABEL, ALT_C_LABEL, ALT_ENTER_LABEL, ALT_M_LABEL, ALT_P_LABEL,
    ALT_R_LABEL, SPINNER, blend_color, c_accent, c_accent_alt, c_badge_fg, c_border_focus,
    c_border_subtle, c_branch, c_code_bg, c_code_fg, c_diff_add_bg, c_diff_del_bg, c_err, c_key_bg,
    c_muted,
    c_ok, c_sel_bg, c_surface_bg, c_surface_fg, c_think_border, c_think_fg, c_tool_accent,
    c_tool_bg, c_tool_border, c_user_bg, c_user_fg, c_warn, context_meter_bar, theme_generation,
};
use super::format::{
    fmt_pct_compact, fmt_relative_age, fmt_tokens, fmt_tokens_detailed,
    sanitize_terminal_multiline, sanitize_terminal_text, sanitize_terminal_text_cow,
    truncate_display, wrap_plain,
};
use super::transcript::{render_markdown_rows, wrap_with_continuation_prefix};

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
        | Overlay::Copy { .. } => {
            centered_rect(84, 78, area)
        }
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
        } => {
            draw_stats_overlay(frame, popup, summary, *selected, cost_prompt.as_ref());
        }
        Overlay::Rewind { turns, selected } => {
            let title_pos = if turns.is_empty() {
                " Rewind / Fork ".to_string()
            } else {
                format!(" Rewind / Fork ({}/{}) ", (*selected).min(turns.len() - 1) + 1, turns.len())
            };
            let block = Block::default()
                .title(Span::styled(title_pos, Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Enter fork+edit · r rewind+restore · f fork · Esc close ", Style::default().fg(c_muted())))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            let inner_w = popup.width.saturating_sub(4) as usize;
            let list_items: Vec<ListItem> = turns
                .iter()
                .map(|t| {
                    let turn_tag = format!("Turn #{:<2}", t.turn_number);
                    let ckpt_w = if t.has_checkpoint { 7 } else { 0 };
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
                            entropy::ModelLoadStatus::Loading => c_warn(),
                            entropy::ModelLoadStatus::Unloaded => c_muted(),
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
        Overlay::Tools { draft, selected } => {
            draw_tools_overlay(frame, popup, state, *draft, *selected);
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
                help_row("/status", "Open tabbed status & settings panel (with quick-edit hotkeys)"),
                help_row("/stats [csv|json|cost]", "Per-model token usage, API/local costs, and CSV/JSON export"),
                help_row("/sandbox [mode]", "OS shell sandbox: workspace | workspace-net | off"),
                help_row("/approvals <mode>", "Approval policy: commands | everything | never"),
                help_row("/trust [status|revoke]", "Review or manage trusted .entropy/config.toml settings"),
                help_row("/config [save|edit|project]", "Save defaults, edit TOML (auto-reloads), or pin workspace"),
                help_row("/theme [preset]", "Open live-preview theme picker (dark, tokyo, catppuccin, gruvbox, synthwave, nord, rose-pine, light, ansi, mono)"),
                Line::default(),
                Line::from(Span::styled("Sessions, History & Context", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD))),
                help_row("/sessions", "Browse & filter hierarchical session tree"),
                help_row("/search [query]", "Full-text search across saved project sessions"),
                help_row("/continue", "Resume an interrupted turn (replays safe read-only calls)"),
                help_row("/tasks [clear]", "Show or clear the active session task checklist"),
                help_row("/memory · /learn [focus]", "Manage or distill .entropy/MEMORY.md"),
                help_row("/new · /fork", "Start a fresh session or branch current chat"),
                help_row("/undo · /redo · /rewind", "Revert/re-apply turn edits · rewind/fork any turn"),
                help_row("/context · /compact", "Inspect token budget · compact earlier turns (queues if busy)"),
                help_row("/export [md|json] [path]", "Export full session transcript to Markdown or JSON"),
                help_row("/agents", "Inspect, navigate, or cancel sub-agents (x one · X all)"),
                help_row("/commands · /bash", "Inspect ongoing & recent bash commands and live output (Ctrl+B / F6)"),
                Line::default(),
                Line::from(Span::styled("Git, Tools & Utilities", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD))),
                help_row("/diff [args] · /git", "Colored working-tree diff · status & open PR"),
                help_row("/review [ref] [note]", "Isolated read-only code review (uncommitted/staged/ref)"),
                help_row("/commit [--all|--staged]", "Commit staged/all changes (previews AI draft)"),
                help_row("/push · /pr [--draft]", "Push branch · open/view GitHub PR"),
                help_row("/check [cmd|off]", "Run post-edit checker (e.g. cargo check or lsp)"),
                help_row("/web-search [on|off]", "Enable, disable, or inspect opt-in web search"),
                help_row("/copy [bash|out|last|#]", "Pick & copy bash commands, outputs, code, or last reply"),
                help_row("/attach · /detach", "Attach image to next message (or Ctrl+V) · clear"),
                help_row("/think [level]", "Set reasoning budget: auto | off | low | medium | high"),
                help_row("/tools · /thinking", "Toggle expanded tool output · reasoning blocks"),
                help_row("/mcp [auth] · /skills", "Manage/toggle/add/OAuth MCP servers · browse SKILL.md"),
                help_row("/import [skills] [src]", "Migrate MCP servers or skills (--apply / --adapt)"),
                help_row("/entropy [full|loop|stop]", "Replay 3D animation, `full` hi-res loop, or toggle `loop`"),
                help_row("/keys · /quit", "Open keyboard shortcuts viewer · exit Entropy"),
            ];
            let block = Block::default()
                .title(Span::styled(" Slash Commands ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" ↑↓ scroll · ? keyboard shortcuts · Esc close ", Style::default().fg(c_muted())))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(c_border_focus()))
                .style(surface_style());
            render_scrollable_modal_lines(frame, popup, state, block, lines);
        }
    }
}

fn format_rate_per_mtok(rate: f64) -> String {
    if rate == 0.0 {
        "$0".into()
    } else if rate < 0.01 {
        format!("${rate:.4}")
    } else if rate < 1.0 {
        format!("${rate:.3}")
    } else {
        format!("${rate:.2}")
    }
}

fn draw_stats_overlay(
    frame: &mut Frame,
    popup: Rect,
    summary: &entropy::UsageStatsSummary,
    selected: usize,
    cost_prompt: Option<&crate::state::StatsCostPrompt>,
) {
    let bottom_hint = if cost_prompt.is_some() {
        " Enter save · empty/clear to remove · Esc cancel "
    } else {
        " ↑↓ select model · c set cost · e export JSON · v export CSV · r refresh · Esc close "
    };
    let outer = Block::default()
        .title(Span::styled(
            " Token Stats ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);
    if inner.width < 10 || inner.height < 4 {
        return;
    }

    // Top overview panel + split bottom master/detail view.
    let overview_h = 4u16.min(inner.height);
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(overview_h), Constraint::Min(1)])
        .split(inner);

    // 1. Top Total Usage overview.
    let cache_part = summary
        .overall_cache_hit_ratio()
        .map(|r| format!(" · {:.0}% cached", r * 100.0))
        .unwrap_or_default();
    let avg_tps_part = if summary.total_llm_ms > 0 && summary.total_completion_tokens > 0 {
        let tps = summary.total_completion_tokens as f64 / (summary.total_llm_ms as f64 / 1_000.0);
        format!(" · {tps:.1} tok/s")
    } else {
        String::new()
    };
    let mut cost_spans = vec![Span::styled("  Cost   ", Style::default().fg(c_muted()))];
    if summary.has_any_priced_model {
        cost_spans.push(Span::styled(
            entropy::format_usd(summary.total_cost_usd),
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
        ));
        let mut breakdown = Vec::new();
        if summary.api_cost_usd > 0.0 {
            breakdown.push(format!("API {}", entropy::format_usd(summary.api_cost_usd)));
        }
        if summary.local_cost_usd > 0.0 {
            breakdown.push(format!(
                "Local {}",
                entropy::format_usd(summary.local_cost_usd)
            ));
        }
        if !breakdown.is_empty() {
            cost_spans.push(Span::styled(
                format!(" ({})", breakdown.join(" · ")),
                Style::default().fg(c_muted()),
            ));
        }
        if summary.unpriced_local_models > 0 {
            cost_spans.push(Span::styled(
                format!(
                    " · {} local unpriced",
                    summary.unpriced_local_models
                ),
                Style::default().fg(c_muted()),
            ));
        }
    } else if summary.total_models == 0 {
        cost_spans.push(Span::styled("$0.00", Style::default().fg(c_muted())));
    } else {
        cost_spans.push(Span::styled(
            "unpriced (press c to set optional $/1M cost)",
            Style::default().fg(c_muted()),
        ));
    }

    let rule_w = sections[0].width as usize;
    let overview_lines = vec![
        Line::from(vec![
            Span::styled(
                "  TOTAL USAGE  ",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "{} model{} · {} turn{} · {} step{} · {} tool{}{avg_tps_part}",
                    summary.total_models,
                    if summary.total_models == 1 { "" } else { "s" },
                    summary.total_turns,
                    if summary.total_turns == 1 { "" } else { "s" },
                    summary.total_steps,
                    if summary.total_steps == 1 { "" } else { "s" },
                    summary.total_tool_calls,
                    if summary.total_tool_calls == 1 { "" } else { "s" },
                ),
                Style::default().fg(c_muted()),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Tokens ", Style::default().fg(c_muted())),
            Span::styled(
                fmt_tokens_detailed(summary.total_tokens),
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  ({} in · {} out{cache_part})",
                    fmt_tokens(summary.total_prompt_tokens),
                    fmt_tokens(summary.total_completion_tokens),
                ),
                Style::default().fg(c_muted()),
            ),
        ]),
        Line::from(cost_spans),
        Line::from(Span::styled(
            "─".repeat(rule_w),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(overview_lines), sections[0]);

    let body = sections[1];
    if summary.models.is_empty() {
        let empty = vec![
            Line::default(),
            Line::from(Span::styled(
                "  No token usage recorded yet.",
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            )),
            Line::default(),
            Line::from(Span::styled(
                "  Send a prompt to start tracking per-model token usage and API/local costs.",
                Style::default().fg(c_muted()),
            )),
            Line::from(Span::styled(
                "  You can also pre-configure local model costs with `/stats cost <model> <$/1M>`.",
                Style::default().fg(c_muted()),
            )),
        ];
        frame.render_widget(Paragraph::new(empty).wrap(Wrap { trim: false }), body);
        return;
    }

    let clamped_sel = selected.min(summary.models.len() - 1);
    let (left_area, right_area, side_by_side) = if body.width >= 58 {
        let left_w = ((body.width as usize) * 36 / 100)
            .clamp(22, 36)
            .min(body.width.saturating_sub(30) as usize) as u16;
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(left_w), Constraint::Min(24)])
            .split(body);
        (panes[0], panes[1], true)
    } else {
        let list_h = (summary.models.len() as u16 + 1).clamp(3, 6).min(body.height / 2);
        let panes = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(list_h), Constraint::Min(3)])
            .split(body);
        (panes[0], panes[1], false)
    };

    // 2. Left pane: selectable list of models.
    let left_header = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1)])
        .split(left_area);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                format!(" Models ({}) ", summary.models.len()),
                Style::default()
                    .fg(c_accent_alt())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("tok", Style::default().fg(c_muted())),
        ])),
        left_header[0],
    );

    let list_inner_w = left_header[1].width as usize;
    let items: Vec<ListItem> = summary
        .models
        .iter()
        .map(|m| {
            let tok_str = fmt_tokens(m.record.total_tokens());
            let tag = if m.record.is_local { "L" } else { "A" };
            let tag_col = if m.record.is_local {
                c_accent_alt()
            } else {
                c_accent()
            };
            // Reserve 2 (highlight symbol) + 3 (`L `) + 1 + tok_str + 1 margin.
            let name_budget = list_inner_w
                .saturating_sub(tok_str.len() + 7)
                .max(6);
            let name = truncate_display(
                &sanitize_terminal_text(&m.record.model),
                name_budget,
            );
            let pad = name_budget.saturating_sub(name.width());
            ListItem::new(Line::from(vec![
                Span::styled(format!("{tag} "), Style::default().fg(tag_col)),
                Span::styled(name, Style::default().fg(c_surface_fg())),
                Span::raw(" ".repeat(pad + 1)),
                Span::styled(tok_str, Style::default().fg(c_muted())),
            ]))
        })
        .collect();
    let list = List::new(items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ");
    let mut list_state = ListState::default();
    list_state.select(Some(clamped_sel));
    frame.render_stateful_widget(list, left_header[1], &mut list_state);

    // 3. Right pane: detailed stats for the selected model (+ optional inline cost editor).
    let detail_block = if side_by_side {
        Block::default()
            .borders(Borders::LEFT)
            .border_style(Style::default().fg(c_border_subtle()))
            .style(surface_style())
    } else {
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(c_border_subtle()))
            .style(surface_style())
    };
    let detail_inner = detail_block.inner(right_area);
    frame.render_widget(detail_block, right_area);
    if detail_inner.width < 8 || detail_inner.height < 2 {
        return;
    }

    let m = &summary.models[clamped_sel];
    let r = &m.record;
    let prompt_h = if cost_prompt.is_some() { 4u16 } else { 0u16 };
    let detail_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(prompt_h.min(detail_inner.height)),
        ])
        .split(detail_inner);

    let w = detail_chunks[0].width.saturating_sub(2) as usize;
    let (ep_badge, ep_col) = if r.is_local {
        (" Local ", c_accent_alt())
    } else {
        (" API ", c_accent())
    };
    let model_title = truncate_display(
        &sanitize_terminal_text(&r.model),
        w.saturating_sub(ep_badge.len() + 3).max(8),
    );
    let bar_w = w.saturating_sub(24).clamp(8, 28);
    let filled = ((m.token_share * bar_w as f64).round() as usize).min(bar_w);
    let share_bar = format!("{}{}", "█".repeat(filled), "░".repeat(bar_w - filled));

    let row_kv = |label: &'static str, val: String, val_col: Color| -> Line<'static> {
        Line::from(vec![
            Span::styled(format!("  {label:<12} "), Style::default().fg(c_muted())),
            Span::styled(val, Style::default().fg(val_col)),
        ])
    };

    let mut lines: Vec<Line<'static>> = vec![
        Line::from(vec![
            Span::raw(" "),
            Span::styled(
                model_title,
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(
                ep_badge,
                Style::default()
                    .fg(c_badge_fg())
                    .bg(ep_col)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(Span::styled(
            format!(" {}", "─".repeat(w.max(1))),
            Style::default().fg(c_border_subtle()),
        )),
    ];

    if !r.provider.is_empty() {
        lines.push(row_kv(
            "Endpoint",
            sanitize_terminal_text(&r.provider),
            c_surface_fg(),
        ));
    }
    lines.push(Line::from(vec![
        Span::styled(format!("  {:<12} ", "Share"), Style::default().fg(c_muted())),
        Span::styled(share_bar, Style::default().fg(ep_col)),
        Span::styled(
            format!("  {:.1}%", m.token_share * 100.0),
            Style::default().fg(c_surface_fg()),
        ),
    ]));
    lines.push(row_kv(
        "Total",
        fmt_tokens_detailed(r.total_tokens()),
        c_surface_fg(),
    ));
    lines.push(row_kv(
        "  Prompt",
        format!(
            "{}  (uncached {})",
            fmt_tokens_detailed(r.prompt_tokens),
            fmt_tokens(r.uncached_prompt_tokens())
        ),
        c_surface_fg(),
    ));
    if r.cached_tokens > 0 || r.cache_write_tokens > 0 {
        let hit_note = r
            .cache_hit_ratio()
            .map(|ratio| format!(" · {:.0}% hit", ratio * 100.0))
            .unwrap_or_default();
        lines.push(row_kv(
            "  Cached",
            format!(
                "{} read · {} write{hit_note}",
                fmt_tokens(r.cached_tokens),
                fmt_tokens(r.cache_write_tokens)
            ),
            c_ok(),
        ));
    }
    lines.push(row_kv(
        "  Output",
        fmt_tokens_detailed(r.completion_tokens),
        c_surface_fg(),
    ));
    lines.push(row_kv(
        "Activity",
        format!(
            "{} session{} · {} turn{} · {} step{} · {} tool{}",
            r.sessions,
            if r.sessions == 1 { "" } else { "s" },
            r.turns,
            if r.turns == 1 { "" } else { "s" },
            r.steps,
            if r.steps == 1 { "" } else { "s" },
            r.tool_calls,
            if r.tool_calls == 1 { "" } else { "s" },
        ),
        c_surface_fg(),
    ));
    if let Some(tps) = r.avg_tokens_per_sec() {
        let secs = r.llm_ms as f64 / 1_000.0;
        lines.push(row_kv(
            "Throughput",
            format!("{tps:.1} tok/s  ({secs:.1}s LLM time)"),
            c_accent_alt(),
        ));
    }
    if r.last_used_at > 0 {
        let last = entropy::format_unix_utc(r.last_used_at)
            .replace('T', " ")
            .replace('Z', " UTC");
        lines.push(row_kv("Last used", last, c_muted()));
    }

    lines.push(Line::default());
    let src_badge = match m.pricing_source {
        entropy::PricingSource::Custom => ("custom", c_accent_alt()),
        entropy::PricingSource::BuiltInApi => ("built-in API", c_accent()),
        entropy::PricingSource::Unpriced => {
            if r.is_local {
                ("local · optional", c_muted())
            } else {
                ("unpriced", c_muted())
            }
        }
    };
    lines.push(Line::from(vec![
        Span::styled(
            "  Cost & Pricing  ",
            Style::default()
                .fg(c_accent())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!("[{}]", src_badge.0), Style::default().fg(src_badge.1)),
    ]));
    if let Some(pricing) = m.pricing {
        lines.push(row_kv(
            "  Rate / 1M",
            format!(
                "{} in / {} out",
                format_rate_per_mtok(pricing.input_per_mtok),
                format_rate_per_mtok(pricing.output_per_mtok),
            ),
            c_surface_fg(),
        ));
        if (pricing.cache_read_per_mtok - pricing.input_per_mtok).abs() > 1e-6
            || (pricing.cache_write_per_mtok - pricing.input_per_mtok).abs() > 1e-6
        {
            lines.push(row_kv(
                "  Cache / 1M",
                format!(
                    "{} read / {} write",
                    format_rate_per_mtok(pricing.cache_read_per_mtok),
                    format_rate_per_mtok(pricing.cache_write_per_mtok),
                ),
                c_muted(),
            ));
        }
        if let Some(usd) = m.estimated_cost_usd {
            lines.push(row_kv(
                "  Est. cost",
                entropy::format_usd(usd),
                c_ok(),
            ));
        }
        lines.push(Line::from(Span::styled(
            "  Press [c] to edit or clear custom $/1M rate.",
            Style::default().fg(c_muted()),
        )));
    } else if r.is_local {
        lines.push(row_kv("  Est. cost", "$0.00 (local)".into(), c_muted()));
        lines.push(Line::from(Span::styled(
            "  Press [c] to add optional $/1M cost (e.g. power / hardware).",
            Style::default().fg(c_muted()),
        )));
    } else {
        lines.push(row_kv(
            "  Est. cost",
            "— (unknown model rate)".into(),
            c_muted(),
        ));
        lines.push(Line::from(Span::styled(
            "  Press [c] to set a custom $/1M token rate.",
            Style::default().fg(c_muted()),
        )));
    }

    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: false }),
        detail_chunks[0],
    );

    if let Some(prompt) = cost_prompt
        && detail_chunks[1].height >= 3
    {
        let label = if prompt.is_local {
            " Custom local rate ($/1M tok) "
        } else {
            " Custom rate override ($/1M tok) "
        };
        let prompt_block = Block::default()
            .title(Span::styled(
                label,
                Style::default()
                    .fg(c_accent_alt())
                    .add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(c_accent_alt()))
            .style(surface_style());
        let prompt_inner = prompt_block.inner(detail_chunks[1]);
        frame.render_widget(prompt_block, detail_chunks[1]);

        let mut p_lines = vec![Line::from(vec![
            Span::styled(" $ ", Style::default().fg(c_accent())),
            Span::styled(
                prompt.input.as_str(),
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("▏", Style::default().fg(c_accent())),
        ])];
        if let Some(err) = &prompt.error {
            p_lines.push(Line::from(Span::styled(
                format!(" {err}"),
                Style::default().fg(c_err()),
            )));
        } else {
            p_lines.push(Line::from(Span::styled(
                " e.g. `0.05` (flat) or `0.05 / 0.20` (in / out); empty clears",
                Style::default().fg(c_muted()),
            )));
        }
        frame.render_widget(Paragraph::new(p_lines), prompt_inner);
    }
}

fn draw_entropy_overlay(
    frame: &mut Frame,
    popup: Rect,
    anim_tick: usize,
    remaining: Option<usize>,
    fullscreen: bool,
    paused: bool,
) {
    let has_color = c_accent() != Color::Reset;
    let is_paused = paused || remaining == Some(0);
    let cycle_t = (anim_tick % super::entropy_3d::LOOP_TICKS) as f32
        / (super::entropy_3d::LOOP_TICKS as f32);
    let phase = super::entropy_3d::EntropyPhase::from_unit(cycle_t);
    let (phase_glyph, phase_col) = match phase {
        super::entropy_3d::EntropyPhase::OrderPulse => ("◆", c_accent()),
        super::entropy_3d::EntropyPhase::Dispersion => ("✧", c_accent_alt()),
        super::entropy_3d::EntropyPhase::GravityWave => ("◎", c_branch()),
        super::entropy_3d::EntropyPhase::Reformation => ("✦", c_ok()),
    };

    if fullscreen {
        let stage_cols = (popup.width as usize).max(1);
        let stage_rows = (popup.height.saturating_sub(1) as usize).max(1);
        let braille_rows = super::entropy_3d::render_entropy_3d_rows_hires(
            anim_tick,
            stage_cols,
            stage_rows,
            has_color,
        );
        let mut lines: Vec<Line<'static>> = Vec::with_capacity(popup.height as usize);
        for row in braille_rows {
            lines.push(Line::from(row));
        }
        if popup.height >= 2 {
            let mut hud = vec![
                Span::styled(
                    " ❖ ENTROPY ",
                    Style::default()
                        .fg(c_accent())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("· ", Style::default().fg(c_border_subtle())),
                Span::styled(format!("{phase_glyph} "), Style::default().fg(phase_col)),
                Span::styled(
                    phase.label(),
                    Style::default().fg(blend_color(c_muted(), phase_col, 0.55)),
                ),
            ];
            if is_paused {
                hud.push(Span::styled(" · paused", Style::default().fg(c_warn())));
            }
            hud.push(Span::styled(
                if is_paused {
                    "   Space resume · r restart · f compact · Esc exit"
                } else {
                    "   Space pause · r restart · f compact · Esc exit"
                },
                Style::default().fg(c_muted()),
            ));
            lines.push(Line::from(hud).centered());
        }
        frame.render_widget(Paragraph::new(lines), popup);
        return;
    }

    let inner_w = popup.width.saturating_sub(2) as usize;
    let inner_h = popup.height.saturating_sub(2) as usize;
    let stage_cols = inner_w.saturating_sub(4).clamp(10, 26);
    let stage_rows = inner_h.saturating_sub(3).clamp(4, 7);

    let braille_rows =
        super::entropy_3d::render_entropy_3d_rows(anim_tick, stage_cols, stage_rows, has_color);

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(stage_rows + 3);
    lines.push(Line::default());
    let left_pad = inner_w.saturating_sub(stage_cols) / 2;
    for row in braille_rows {
        let mut spans = Vec::with_capacity(row.len() + 1);
        if left_pad > 0 {
            spans.push(Span::raw(" ".repeat(left_pad)));
        }
        spans.extend(row);
        lines.push(Line::from(spans));
    }
    lines.push(Line::default());
    let mut caption = vec![
        Span::styled(format!("{phase_glyph} "), Style::default().fg(phase_col)),
        Span::styled(
            phase.label(),
            Style::default().fg(blend_color(c_muted(), phase_col, 0.55)),
        ),
    ];
    if is_paused {
        caption.push(Span::styled("  · paused", Style::default().fg(c_muted())));
    }
    lines.push(Line::from(caption).centered());

    let block = Block::default()
        .title(Span::styled(
            " ❖ Entropy ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " f fullscreen · r replay · Esc close ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    frame.render_widget(Paragraph::new(lines).block(block), popup);
}

fn draw_copy_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    items: &[CopyItem],
    tab: CopyFilterTab,
    filter: &str,
    selected: usize,
) {
    let mut cache = state.copy_filter_cache.borrow_mut();
    let match_indices = cache.ensure(items, tab, filter);
    let matches: Vec<&CopyItem> = match_indices.iter().map(|&idx| &items[idx]).collect();
    drop(cache);
    let title_pos = if matches.is_empty() {
        format!(" Copy · {} ", tab.label())
    } else {
        format!(
            " Copy · {} ({}/{}) ",
            tab.label(),
            selected.min(matches.len() - 1) + 1,
            matches.len()
        )
    };
    let block = Block::default()
        .title(Span::styled(
            title_pos,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " Enter copy · Tab switch view · ↑↓ pick · type to filter · Esc close ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    if inner.height < 4 || inner.width < 12 {
        return;
    }

    let show_preview = inner.height >= 10 && !matches.is_empty();
    let preview_h = if show_preview {
        ((inner.height as usize) / 3).clamp(4, 9) as u16
    } else {
        0
    };
    let divider_h = if show_preview { 1 } else { 0 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),         // Category tabs
            Constraint::Length(1),         // Filter bar
            Constraint::Min(2),            // Matching item list
            Constraint::Length(divider_h), // Preview header
            Constraint::Length(preview_h), // Live preview
        ])
        .split(inner);

    // 1. Category tab bar with single-pass live counts.
    let mut tab_counts = [0usize; CopyFilterTab::ALL_TABS.len()];
    for item in items {
        for (idx, t) in CopyFilterTab::ALL_TABS.iter().enumerate() {
            if t.matches(item.kind) {
                tab_counts[idx] += 1;
            }
        }
    }
    let mut tab_spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    let mut tab_total = 0usize;
    for (idx, t) in CopyFilterTab::ALL_TABS.iter().enumerate() {
        if idx > 0 {
            tab_spans.push(Span::raw("  "));
        }
        let count = tab_counts[idx];
        let label = format!(" {} ({count}) ", t.label());
        if *t == tab {
            tab_total = count;
            let st = if c_accent() == Color::Reset {
                Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
            } else {
                Style::default()
                    .fg(c_badge_fg())
                    .bg(c_accent())
                    .add_modifier(Modifier::BOLD)
            };
            tab_spans.push(Span::styled(label, st));
        } else {
            tab_spans.push(Span::styled(label, Style::default().fg(c_muted())));
        }
    }
    frame.render_widget(Paragraph::new(Line::from(tab_spans)), chunks[0]);

    // 2. Filter bar.
    draw_filter_bar(frame, chunks[1], filter, tab_total, matches.len());

    // 3. List of matching items.
    if matches.is_empty() {
        let msg = if tab_total == 0 {
            format!(
                "No {} items in this session yet. Press Tab to switch view.",
                tab.label().to_ascii_lowercase()
            )
        } else {
            "No items match the current filter.".to_string()
        };
        frame.render_widget(
            Paragraph::new(format!("  {msg}")).style(Style::default().fg(c_muted())),
            chunks[2],
        );
        return;
    }

    let sel_idx = selected.min(matches.len() - 1);
    let inner_w = chunks[2].width.saturating_sub(2) as usize;
    let (win_start, win_end) =
        super::centered_scroll_window(matches.len(), sel_idx, chunks[2].height as usize);
    let list_items: Vec<ListItem> = matches[win_start..win_end]
        .iter()
        .enumerate()
        .map(|(off, item)| {
            let num_tag = format!("#{:<2} ", win_start + off + 1);
            let badge_color = match item.kind {
                CopyItemKind::BashSnippet => c_ok(),
                CopyItemKind::BashCommand => c_accent(),
                CopyItemKind::BashOutput => c_warn(),
                CopyItemKind::CodeBlock => c_accent_alt(),
                CopyItemKind::Response => c_branch(),
            };
            let badge_text = format!("[{}]", sanitize_terminal_text(&item.badge));
            let meta = if item.line_count > 1 {
                format!("  {}L", item.line_count)
            } else {
                let cc = if item.content.is_ascii() {
                    item.content.len()
                } else {
                    item.content.chars().count()
                };
                format!("  {cc}c")
            };
            let overhead = num_tag.width() + badge_text.width() + 2 + meta.width();
            let sum_budget = inner_w.saturating_sub(overhead).max(10);
            let shown = truncate_display(&item.summary, sum_budget);
            let pad = inner_w
                .saturating_sub(num_tag.width() + badge_text.width() + 1 + shown.width() + meta.width());
            ListItem::new(Line::from(vec![
                Span::styled(num_tag, Style::default().fg(c_muted())),
                Span::styled(
                    badge_text,
                    Style::default()
                        .fg(badge_color)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(" "),
                Span::styled(shown, Style::default().fg(c_surface_fg())),
                Span::raw(" ".repeat(pad)),
                Span::styled(meta, Style::default().fg(c_muted())),
            ]))
        })
        .collect();
    let list = List::new(list_items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ");
    let mut list_state = ListState::default();
    list_state.select(Some(sel_idx.saturating_sub(win_start)));
    frame.render_stateful_widget(list, chunks[2], &mut list_state);

    // 4 & 5. Live preview pane for the selected item.
    if show_preview {
        let item = matches[sel_idx];
        let char_count = if item.content.is_ascii() {
            item.content.len()
        } else {
            item.content.chars().count()
        };
        let header_detail = match &item.context {
            Some(ctx) => format!(
                " Preview: $ {} ({}L · {}c) ",
                truncate_inline(ctx, (chunks[3].width as usize).saturating_sub(32).max(12)),
                item.line_count,
                char_count
            ),
            None => format!(
                " Preview ({} · {}L · {}c) ",
                sanitize_terminal_text(&item.badge),
                item.line_count,
                char_count
            ),
        };
        let rule_len = (chunks[3].width as usize).saturating_sub(header_detail.width() + 3);
        let divider = Line::from(vec![
            Span::styled(" ──", Style::default().fg(c_border_subtle())),
            Span::styled(header_detail, Style::default().fg(c_muted())),
            Span::styled("─".repeat(rule_len), Style::default().fg(c_border_subtle())),
        ]);
        frame.render_widget(Paragraph::new(divider), chunks[3]);

        let max_lines = chunks[4].height as usize;
        let max_cols = chunks[4].width.saturating_sub(2) as usize;
        let lang = match item.kind {
            CopyItemKind::BashSnippet | CopyItemKind::BashCommand => crate::highlight::Lang::Shell,
            CopyItemKind::CodeBlock => crate::highlight::detect_lang(&item.badge),
            CopyItemKind::BashOutput | CopyItemKind::Response => crate::highlight::Lang::Generic,
        };
        let is_code = matches!(
            item.kind,
            CopyItemKind::BashSnippet | CopyItemKind::BashCommand | CopyItemKind::CodeBlock
        );
        let bg = if is_code && c_code_bg() != Color::Reset {
            c_code_bg()
        } else {
            c_surface_bg()
        };
        let mut in_block_comment = false;
        let mut preview_raw: Vec<&str> = Vec::with_capacity(max_lines + 1);
        for raw in item.content.lines().take(max_lines + 1) {
            preview_raw.push(raw);
        }
        let overflow = preview_raw.len() > max_lines;
        let take_n = if overflow {
            max_lines.saturating_sub(1)
        } else {
            preview_raw.len()
        };
        let mut preview_lines: Vec<Line<'static>> = Vec::with_capacity(max_lines);
        for raw in preview_raw.iter().take(take_n) {
            let clean = truncate_display(raw, max_cols.max(8));
            let mut spans = vec![Span::styled(" ", Style::default().bg(bg))];
            if is_code {
                for mut sp in crate::highlight::highlight_line_stateful(lang, &clean, &mut in_block_comment) {
                    sp.style = sp.style.bg(bg);
                    spans.push(sp);
                }
            } else {
                spans.push(Span::styled(clean, Style::default().fg(c_surface_fg()).bg(bg)));
            }
            preview_lines.push(Line::from(spans));
        }
        if overflow {
            let rem = item.line_count.saturating_sub(take_n).max(1);
            preview_lines.push(Line::from(Span::styled(
                format!(" … +{rem} more line{}", if rem == 1 { "" } else { "s" }),
                Style::default().fg(c_muted()).bg(bg),
            )));
        }
        frame.render_widget(
            Paragraph::new(preview_lines).style(Style::default().bg(bg)),
            chunks[4],
        );
    }
}

fn draw_shortcuts_overlay(frame: &mut Frame, popup: Rect, state: &AppState, scroll: usize) {
    let block = Block::default()
        .title(Span::styled(
            " Keyboard Shortcuts ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " ↑↓ scroll · /help commands · Esc or ? close ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let subagents_desc = format!("Inspect, cycle ({ALT_ARROWS_COMPACT}), cancel, or review/apply worktree patches");
    let provider_keys = format!("{ALT_P_LABEL} / F2");
    let model_keys = format!("{ALT_M_LABEL} / F3");
    let raw_keys = format!("{ALT_R_LABEL} / F4");
    let copy_keys = format!("{ALT_C_LABEL} / F5");
    let sections: &[(&str, &[(&str, &str)])] = &[
        (
            "Frequent & Modes",
            &[
                ("Shift+Tab", "Toggle Plan (read-only) ↔ Build mode"),
                (provider_keys.as_str(), "Switch local server, cloud API provider, or profile"),
                (model_keys.as_str(), "Filter & switch active model"),
                ("Ctrl+S", "Open hierarchical sessions tree"),
                ("? / F1", "Open this keyboard shortcuts viewer (when input empty / anytime)"),
                ("Remote Mac Opt", "Set `macos_option_shortcuts = true` in config.toml (or use F2–F5)"),
                ("Ctrl+Q", "Quit Entropy (or double-tap Ctrl+C)"),
            ],
        ),
        (
            "During a Turn",
            &[
                ("Enter", "Send prompt · mid-turn steer while busy · queue while connecting"),
                (ALT_ENTER_LABEL, "Queue follow-up message (runs after current turn completes)"),
                ("Esc / Ctrl+C", "Stop turn (restores prompt to edit if no edits yet) · cancel queued"),
                ("y / p / P / v", "Allow · session prefix · save prefix · view full command/diff"),
                ("a / n / f / ?", "Auto-allow session · deny · deny with feedback · explain bash cmd"),
                ("Ctrl+A", subagents_desc.as_str()),
                ("Ctrl+B / F6", "Expand ongoing & recent bash commands (full command + live output)"),
                ("F7", "Collapse / restore docked right-hand Sub-agents & Commands sidebars"),
            ],
        ),
        (
            "Transcript & History",
            &[
                ("Ctrl+F", "Search inside current transcript (Enter / Shift+Enter to jump)"),
                ("Ctrl+R", "Reverse search prompt history"),
                ("Esc × 2", "Rewind or fork from any prior user turn (restores checkpoints)"),
                ("Ctrl+T", "Collapse / expand model reasoning blocks"),
                ("Ctrl+E", "Toggle compact vs. full tool output (when composer empty; else line end)"),
                ("Ctrl+O", "Copy last assistant response to clipboard (OSC 52 + OS)"),
                ("Alt+V / F8", "Vim transcript copy mode (hjkl · {/} user msgs · v/V · y yank)"),
                ("Ctrl/Cmd+Click", "Open URL or workspace file:line directly from transcript"),
                (copy_keys.as_str(), "Open /copy picker for latest bash commands, outputs & code blocks"),
                ("Mouse drag", "Select & copy transcript text directly (2× word · 3× full line)"),
                (raw_keys.as_str(), "Toggle borderless raw native scrollback for text selection"),
                ("Ctrl+↑ / Alt+↑", "Jump to previous / next user message (also Shift/Alt+PgUp/PgDn)"),
                ("PgUp / PgDn", "Scroll transcript (also Shift+↑/↓, Ctrl+U/D, mouse wheel, Home/End)"),
            ],
        ),
        (
            "Composer & Quick Prefixes",
            &[
                ("Shift+Enter / ^J", "Insert newline (or trailing `\\` + Enter; Up/Down moves rows then history)"),
                ("Alt+Up / Alt+S", "Pop queued · stash/pop draft (/stash)"),
                (ALT_ARROWS_LABEL, "Jump backward / forward by word (also Ctrl+← / Ctrl+→)"),
                ("Ctrl+W / Alt+D", "Delete previous / next word (also Ctrl+Backspace, Ctrl+K, Ctrl+U)"),
                ("Ctrl+Z / Ctrl+Y", "Undo / redo composer edits (recovers accidental Esc clear + pastes)"),
                ("Ctrl+V", "Paste image directly from OS clipboard (also drag-and-drop path)"),
                ("Ctrl+G", "Edit current draft in external $VISUAL / $EDITOR"),
                ("/ · @ · !", "Slash autocomplete · @file / @file#start-end · !local shell"),
            ],
        ),
    ];

    let desc_w = inner.width.saturating_sub(23).max(16) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    for (idx, (heading, entries)) in sections.iter().enumerate() {
        if idx > 0 {
            lines.push(Line::default());
        }
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                (*heading).to_string(),
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
        ]));
        for &(keys, desc) in *entries {
            let key_chip = format!(" {keys:<15} ");
            let wrapped = wrap_plain(desc, desc_w);
            for (w_idx, part) in wrapped.into_iter().enumerate() {
                if w_idx == 0 {
                    lines.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(
                            key_chip.clone(),
                            Style::default()
                                .fg(c_accent_alt())
                                .bg(c_key_bg())
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::raw("  "),
                        Span::styled(part, Style::default().fg(c_surface_fg())),
                    ]));
                } else {
                    lines.push(Line::from(vec![
                        Span::raw(" ".repeat(21)),
                        Span::styled(part, Style::default().fg(c_surface_fg())),
                    ]));
                }
            }
        }
    }

    let max_scroll = lines.len().saturating_sub(inner.height as usize);
    state.overlay_max_scroll.set(max_scroll);
    let scroll_top = scroll.min(max_scroll);
    let visible_end = (scroll_top + inner.height as usize).min(lines.len());
    let visible: Vec<Line<'static>> = lines.into_iter().skip(scroll_top).take(visible_end - scroll_top).collect();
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
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(c_border_subtle()));
        frame.render_stateful_widget(scrollbar, area, &mut sb_state);
    }
}

fn draw_commands_list_overlay(frame: &mut Frame, popup: Rect, state: &AppState, selected: usize) {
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

fn draw_command_detail_overlay(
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
    let theme_gen = super::theme_generation();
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
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(c_border_subtle()));
        frame.render_stateful_widget(scrollbar, area, &mut sb_state);
    }
}

fn draw_agents_list_overlay(frame: &mut Frame, popup: Rect, state: &AppState, selected: usize) {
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

fn draw_agent_detail_overlay(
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

#[allow(clippy::too_many_arguments)]
fn draw_diff_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    overlay_id: u64,
    title: &str,
    diff_lines: &[String],
    scroll: usize,
    is_split: bool,
    split_available: bool,
) {
    let layout_part = if !split_available {
        ""
    } else if is_split {
        " · s modal"
    } else {
        " · s split"
    };
    let block = Block::default()
        .title(Span::styled(
            format!(" {} ", sanitize_terminal_text(title)),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            format!(" ↑↓/j/k/PgUp/PgDn scroll · g/G top/end{layout_part} · c copy · Esc/q close "),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_accent()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let width = inner.width.saturating_sub(2).max(16) as usize;
    let theme_gen = super::theme_generation();

    let mut diff_cache = state.diff_cache.borrow_mut();
    if diff_cache.overlay_id != overlay_id
        || diff_cache.width != width
        || diff_cache.theme_gen != theme_gen
    {
        let mut wrapped_rendered: Vec<Line<'static>> = Vec::with_capacity(diff_lines.len());
        let style_hdr = Style::default().fg(c_accent()).add_modifier(Modifier::BOLD);
        let style_meta = Style::default().fg(c_accent_alt());
        let style_hunk = Style::default().fg(c_accent());
        let style_add = Style::default().fg(c_ok()).bg(c_diff_add_bg());
        let style_del = Style::default().fg(c_err()).bg(c_diff_del_bg());
        let style_plain = Style::default().fg(c_surface_fg());
        for raw in diff_lines {
            let style = if raw.starts_with("diff --git") {
                style_hdr
            } else if raw.starts_with("+++") || raw.starts_with("---") {
                style_meta
            } else if raw.starts_with("@@") {
                style_hunk
            } else if raw.starts_with('+') {
                style_add
            } else if raw.starts_with('-') {
                style_del
            } else {
                style_plain
            };
            let sanitized = sanitize_terminal_text_cow(raw);
            for text in wrap_with_continuation_prefix(&sanitized, width, "↳ ") {
                let clipped = truncate_display(&text, width);
                let mut spans = vec![Span::styled(clipped.clone(), style)];
                if style.bg.is_some() {
                    let w = clipped.width();
                    if w < width {
                        spans.push(Span::styled(" ".repeat(width - w), style));
                    }
                }
                wrapped_rendered.push(Line::from(spans));
            }
        }
        diff_cache.overlay_id = overlay_id;
        diff_cache.width = width;
        diff_cache.theme_gen = theme_gen;
        diff_cache.rendered = wrapped_rendered;
    }

    let total_wrapped = diff_cache.rendered.len();
    let max_scroll = total_wrapped.saturating_sub(inner.height as usize);
    state.overlay_max_scroll.set(max_scroll);
    let scroll_top = scroll.min(max_scroll);
    let visible_end = (scroll_top + inner.height as usize).min(total_wrapped);
    let rendered: Vec<Line<'static>> = diff_cache.rendered[scroll_top..visible_end].to_vec();
    drop(diff_cache);
    let text_area = if max_scroll > 0 && inner.width > 2 {
        Rect {
            width: inner.width - 1,
            ..inner
        }
    } else {
        inner
    };

    frame.render_widget(Paragraph::new(rendered), text_area);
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

fn draw_mcp_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    mcp: &crate::state::McpOverlayState,
) {
    if let Some(detail) = &mcp.detail {
        draw_mcp_server_detail(frame, popup, state, mcp, detail);
        return;
    }

    let live_statuses = state
        .mcp_manager
        .as_ref()
        .map(|m| m.live_statuses())
        .unwrap_or_else(|| state.mcp_statuses.clone());
    let status_map: std::collections::HashMap<&str, &entropy::McpServerStatus> = live_statuses
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let server_names = state.mcp_overlay_server_names();

    let total_servers = server_names.len();
    let connected_count = live_statuses.iter().filter(|s| s.connected).count();
    let total_tools: usize = live_statuses
        .iter()
        .filter(|s| s.connected)
        .map(|s| s.tools.len())
        .sum();
    let total_res: usize = live_statuses
        .iter()
        .filter(|s| s.connected)
        .map(|s| s.resources)
        .sum();
    let total_prompts: usize = live_statuses
        .iter()
        .filter(|s| s.connected)
        .map(|s| s.prompts)
        .sum();
    let enabled_draft_count = server_names
        .iter()
        .filter(|name| {
            mcp.draft_enabled
                .get(name.as_str())
                .copied()
                .or_else(|| state.config.mcp.get(name.as_str()).map(|c| c.enabled))
                .unwrap_or(false)
        })
        .count();

    let connecting = state.mcp_pending.is_some();
    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let title = if connecting {
        format!(" MCP Manager — {spin} connecting… ({total_servers} configured) ")
    } else if total_servers == 0 {
        " MCP Manager — 0 servers configured ".to_string()
    } else {
        format!(
            " MCP Manager — {connected_count}/{total_servers} connected · {total_tools} tools "
        )
    };

    let bottom_hint = if mcp.add_form.is_some() {
        if popup.width >= 92 {
            " Tab/↑↓ field · Space transport · Enter save global · Ctrl+S session only · Esc cancel "
        } else {
            " Tab field · Space type · Enter save · ^S session · Esc "
        }
    } else if mcp.tab == 1 {
        " 1/2/Tab switch · ↑↓ scroll · e edit config.toml · Esc/Enter close "
    } else if popup.width >= 106 {
        " Enter/→ tools · Space toggle · s save · a add · r reconnect · o oauth · x remove · e edit · Esc "
    } else if popup.width >= 76 {
        " Enter tools · Space toggle · s save · a add · r reconn · x del · Esc "
    } else {
        " Enter · Space · s · a · r · Esc "
    };

    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width < 10 || inner.height < 5 {
        return;
    }

    // Inline "Add MCP Server" form view.
    if let Some(form) = &mcp.add_form {
        let mut lines: Vec<Line<'static>> = vec![
            Line::from(Span::styled(
                "  Add MCP Server",
                Style::default()
                    .fg(c_accent())
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                "  Configure a local stdio command or remote Streamable HTTP endpoint.",
                Style::default().fg(c_muted()),
            )),
            Line::default(),
        ];

        let field_row = |label: &str, value: &str, placeholder: &str, focused: bool| -> Line<'static> {
            let ptr = if focused { "▸ " } else { "  " };
            let lbl_style = if focused {
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(c_muted())
            };
            let clean_val = sanitize_terminal_text(value);
            let mut spans = vec![
                Span::styled(ptr, lbl_style),
                Span::styled(format!("{label:<14}"), lbl_style),
            ];
            if clean_val.is_empty() {
                if focused {
                    spans.push(Span::styled("▏", Style::default().fg(c_accent())));
                    spans.push(Span::styled(
                        placeholder.to_string(),
                        Style::default().fg(c_muted()),
                    ));
                } else {
                    spans.push(Span::styled(
                        placeholder.to_string(),
                        Style::default().fg(c_muted()),
                    ));
                }
            } else {
                spans.push(Span::styled(
                    clean_val,
                    Style::default()
                        .fg(c_surface_fg())
                        .add_modifier(if focused {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ));
                if focused {
                    spans.push(Span::styled("▏", Style::default().fg(c_accent())));
                }
            }
            Line::from(spans)
        };

        lines.push(field_row("Name", &form.name, "e.g. github, context7, filesystem", form.field == 0));

        // Transport selector row.
        let t_focus = form.field == 1;
        let t_ptr = if t_focus { "▸ " } else { "  " };
        let t_lbl_style = if t_focus {
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        let http_chip_style = if form.is_http {
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        let stdio_chip_style = if !form.is_http {
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        lines.push(Line::from(vec![
            Span::styled(t_ptr, t_lbl_style),
            Span::styled(format!("{:<14}", "Transport"), t_lbl_style),
            Span::styled(
                if form.is_http { "(●) Streamable HTTP" } else { "( ) Streamable HTTP" },
                http_chip_style,
            ),
            Span::raw("   "),
            Span::styled(
                if !form.is_http { "(●) Stdio command" } else { "( ) Stdio command" },
                stdio_chip_style,
            ),
            Span::styled("   (Space toggles)", Style::default().fg(c_muted())),
        ]));

        if form.is_http {
            lines.push(field_row(
                "Endpoint URL",
                &form.target,
                "https://mcp.example.com/mcp",
                form.field == 2,
            ));
            lines.push(field_row(
                "Bearer Env",
                &form.bearer_token_env,
                "(optional, e.g. GITHUB_TOKEN — or press [o] after adding for OAuth)",
                form.field == 3,
            ));
        } else {
            lines.push(field_row(
                "Command",
                &form.target,
                "npx -y @modelcontextprotocol/server-filesystem .",
                form.field == 2,
            ));
        }

        lines.push(Line::default());
        if let Some(err) = &form.error {
            lines.push(Line::from(vec![
                Span::raw("  "),
                Span::styled(
                    format!("✖ {}", sanitize_terminal_text(err)),
                    Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
                ),
            ]));
            lines.push(Line::default());
        }
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled("[Enter]", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
            Span::styled(" Add & save globally   ", Style::default().fg(c_surface_fg())),
            Span::styled("[Ctrl+S]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::styled(" Add for session only   ", Style::default().fg(c_surface_fg())),
            Span::styled("[Esc]", Style::default().fg(c_muted()).add_modifier(Modifier::BOLD)),
            Span::styled(" Cancel", Style::default().fg(c_muted())),
        ]));

        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(1)])
        .split(inner);

    // Header Row 0: Tab pills + live summary counts
    let active_tab_style = if c_sel_bg() == Color::Reset {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .fg(c_user_fg())
            .bg(c_sel_bg())
            .add_modifier(Modifier::BOLD)
    };
    let mut tab_spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(" [1] MCP Servers ({total_servers}) "),
            if mcp.tab == 0 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
        Span::raw(" "),
        Span::styled(
            format!(" [2] Custom Tools ({}) ", state.config.tools.len()),
            if mcp.tab == 1 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
    ];
    if mcp.tab == 0 && total_servers > 0 {
        let mut meta = vec![format!("{enabled_draft_count}/{total_servers} enabled")];
        if total_res > 0 {
            meta.push(format!("{total_res} res"));
        }
        if total_prompts > 0 {
            meta.push(format!("{total_prompts} prompts"));
        }
        tab_spans.push(Span::styled(
            format!("   ·  {}", meta.join(" · ")),
            Style::default().fg(c_muted()),
        ));
    }

    // Header Row 1: Global toolset / pending changes / connecting banner
    let has_pending = state.mcp_draft_has_changes(mcp);
    let status_line = if state.minimal_context {
        Line::from(Span::styled(
            "  ⚠ MCP is suppressed in Minimal (bash-only) mode — run `/minimal off` to enable.",
            Style::default().fg(c_warn()),
        ))
    } else if !state.toolset.mcp {
        Line::from(vec![
            Span::styled(
                "  ⚠ MCP tools are OFF in /tools — press ",
                Style::default().fg(c_warn()),
            ),
            Span::styled(
                "[m]",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" to enable MCP tools.", Style::default().fg(c_warn())),
        ])
    } else if let Some(target) = &mcp.confirm_delete {
        Line::from(Span::styled(
            format!(
                "  ⚠ Press [x] or [Ctrl+D] again to remove `{}` from config.toml (Esc cancels).",
                sanitize_terminal_text(target)
            ),
            Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
        ))
    } else if has_pending {
        Line::from(Span::styled(
            "  Pending changes — press Enter to apply for this session, or [s] to save globally.",
            Style::default().fg(c_warn()),
        ))
    } else if connecting {
        Line::from(Span::styled(
            format!("  {spin} Connecting to enabled MCP servers…"),
            Style::default().fg(c_accent()),
        ))
    } else {
        Line::from(Span::styled(
            "  Enter/→ inspects server tools · Space toggles server · [a] add · [r] reconnect · [x] remove.",
            Style::default().fg(c_muted()),
        ))
    };

    // Header Row 2: Sandbox / import context note
    let sandbox_note = if state.sandbox == entropy::SandboxMode::Workspace {
        Line::from(Span::styled(
            "  Sandbox `workspace` active: stdio & HTTP MCP blocked (use `/sandbox workspace-net` for HTTP).",
            Style::default().fg(c_muted()),
        ))
    } else if state.sandbox == entropy::SandboxMode::WorkspaceNet {
        Line::from(Span::styled(
            "  Sandbox `workspace-net` active: HTTP MCP allowed · local stdio MCP blocked.",
            Style::default().fg(c_muted()),
        ))
    } else {
        Line::from(Span::styled(
            "  Tip: run `/import` to import existing MCP servers from Claude, Cursor, Codex, or Pi.",
            Style::default().fg(c_muted()),
        ))
    };

    let header_lines = vec![
        Line::from(tab_spans),
        status_line,
        sandbox_note,
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    // Tab 1: Custom Tools (`[[tools]]`)
    if mcp.tab == 1 {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if state.config.tools.is_empty() {
            lines.push(Line::from(Span::styled(
                "  None configured. Add `[[tools]]` entries to ~/.config/entropy/config.toml ([e]).",
                Style::default().fg(c_muted()),
            )));
        } else {
            for t in &state.config.tools {
                let ro_tag = if t.read_only { " [read-only]" } else { "" };
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("  ⚙ {}", sanitize_terminal_text(&t.name)),
                        Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(ro_tag, Style::default().fg(c_ok())),
                    Span::styled(
                        format!(" — {}", sanitize_terminal_text(&t.description)),
                        Style::default().fg(c_surface_fg()),
                    ),
                ]));
                lines.push(Line::from(Span::styled(
                    format!("      $ {}", sanitize_terminal_text(&t.command)),
                    Style::default().fg(c_muted()),
                )));
            }
        }
        render_wrapped_scrollable_lines(frame, chunks[1], state, state.overlay_scroll, lines);
        return;
    }

    // Tab 0: MCP Servers list + Selected Server Detail Pane
    if server_names.is_empty() {
        let empty_lines = vec![
            Line::default(),
            Line::from(Span::styled(
                "  No MCP servers configured yet.",
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            )),
            Line::default(),
            Line::from(vec![
                Span::raw("  Press "),
                Span::styled("[a]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                Span::styled(
                    " to add a stdio or Streamable HTTP MCP server right here,",
                    Style::default().fg(c_muted()),
                ),
            ]),
            Line::from(vec![
                Span::raw("  press "),
                Span::styled("[e]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                Span::styled(
                    " to edit config.toml directly, or run ",
                    Style::default().fg(c_muted()),
                ),
                Span::styled("/import", Style::default().fg(c_accent_alt())),
                Span::styled(" to migrate existing servers.", Style::default().fg(c_muted())),
            ]),
        ];
        frame.render_widget(Paragraph::new(empty_lines), chunks[1]);
        return;
    }

    let show_detail = chunks[1].height >= 9;
    let (list_area, detail_area) = if show_detail {
        let detail_h = 5u16.min(chunks[1].height.saturating_sub(3));
        let split = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(3), Constraint::Length(detail_h)])
            .split(chunks[1]);
        (split[0], Some(split[1]))
    } else {
        (chunks[1], None)
    };

    let sel = mcp.selected.min(server_names.len().saturating_sub(1));
    let inner_w = list_area.width.saturating_sub(4) as usize;
    let mut items: Vec<ListItem<'static>> = Vec::with_capacity(server_names.len());

    for name in &server_names {
        let cfg = state.config.mcp.get(name.as_str());
        let st = status_map.get(name.as_str()).copied();
        let cfg_enabled = cfg.is_none_or(|c| c.enabled);
        let draft_en = mcp
            .draft_enabled
            .get(name.as_str())
            .copied()
            .unwrap_or(cfg_enabled);
        let cfg_ro = cfg.is_some_and(|c| c.trust_readonly_hints);
        let draft_ro = mcp
            .draft_trust_ro
            .get(name.as_str())
            .copied()
            .unwrap_or(cfg_ro);
        let all_srv_tools = state.mcp_server_all_tools(name);
        let draft_disabled_set = mcp.draft_disabled_tools.get(name.as_str());
        let cfg_disabled_set: std::collections::BTreeSet<&str> = cfg
            .map(|c| c.disabled_tools.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let disabled_differs = draft_disabled_set.is_some_and(|set| {
            set.len() != cfg_disabled_set.len()
                || set
                    .iter()
                    .any(|item| !cfg_disabled_set.contains(item.as_str()))
        });
        let enabled_tools_in_draft = all_srv_tools
            .iter()
            .filter(|t| {
                !draft_disabled_set.is_some_and(|set| {
                    set.contains(&t.remote_name) || set.contains(&t.qualified_name)
                })
            })
            .count();
        let modified = draft_en != cfg_enabled || draft_ro != cfg_ro || disabled_differs;
        let is_http = cfg.is_some_and(entropy::McpServerConfig::is_http);

        let blocked_reason: Option<&'static str> = cfg.and_then(|c| {
            if !state.capabilities.edits && !state.capabilities.bash {
                Some("locked: read-only")
            } else if c.is_http() && !state.sandbox.allows_network() {
                Some("blocked: offline sandbox")
            } else if !c.is_http() && (!state.capabilities.bash || state.sandbox.is_enabled()) {
                Some("blocked: sandbox/no-bash")
            } else {
                None
            }
        });

        let (dot, dot_col, status_summary, status_col) = if !draft_en {
            ("○", c_muted(), "disabled".to_string(), c_muted())
        } else if let Some(reason) = blocked_reason {
            ("⊘", c_warn(), reason.to_string(), c_warn())
        } else if connecting && st.is_none() {
            (spin, c_accent(), "connecting…".to_string(), c_accent())
        } else if let Some(s) = st {
            if s.connected {
                let total_t = all_srv_tools.len().max(s.tools.len());
                let tool_part = if !all_srv_tools.is_empty() && enabled_tools_in_draft < total_t {
                    format!("{enabled_tools_in_draft}/{total_t} tools")
                } else {
                    format!("{total_t} tool{}", if total_t == 1 { "" } else { "s" })
                };
                let mut parts = vec![tool_part];
                if s.resources > 0 {
                    parts.push(format!("{} res", s.resources));
                }
                if s.prompts > 0 {
                    parts.push(format!("{} prm", s.prompts));
                }
                let col = if !all_srv_tools.is_empty() && enabled_tools_in_draft < total_t {
                    c_warn()
                } else {
                    c_ok()
                };
                ("●", c_ok(), parts.join(" · "), col)
            } else if s.error.as_deref() == Some("disabled") {
                ("○", c_muted(), "pending enable".to_string(), c_warn())
            } else {
                let err = s
                    .error
                    .as_deref()
                    .map(sanitize_terminal_text)
                    .unwrap_or_else(|| "disconnected".into());
                ("✖", c_err(), truncate_inline(&err, 28), c_err())
            }
        } else {
            ("○", c_muted(), "not connected".to_string(), c_muted())
        };

        let check = if draft_en { "[x]" } else { "[ ]" };
        let check_col = if draft_en { c_ok() } else { c_muted() };
        let transport_lbl = if is_http { "HTTP " } else { "stdio" };
        let clean_name = sanitize_terminal_text(name);
        let display_name = if modified {
            format!("{clean_name}*")
        } else {
            clean_name
        };
        let target_raw = cfg
            .map(|c| {
                if c.is_http() {
                    c.target_display()
                } else if c.args.is_empty() {
                    c.command.clone()
                } else {
                    format!("{} {}", c.command, c.args.join(" "))
                }
            })
            .or_else(|| st.map(|s| s.command.clone()))
            .unwrap_or_default();
        let target_clean = sanitize_terminal_text(&target_raw);

        let name_col_w = 18usize.min(inner_w / 3).max(10);
        let name_padded = format!(
            "{:<width$}",
            truncate_inline(&display_name, name_col_w),
            width = name_col_w
        );
        let status_w = 22usize.min(inner_w / 3).max(12);
        let status_padded = format!(
            "{:<width$}",
            truncate_inline(&status_summary, status_w),
            width = status_w
        );
        let fixed_w = 2 + 4 + 2 + name_col_w + 1 + 6 + 2 + status_w + 2;
        let target_budget = inner_w.saturating_sub(fixed_w);

        let mut spans = vec![
            Span::raw("  "),
            Span::styled(check, Style::default().fg(check_col)),
            Span::raw(" "),
            Span::styled(format!("{dot} "), Style::default().fg(dot_col)),
            Span::styled(
                name_padded,
                if draft_en {
                    Style::default()
                        .fg(c_surface_fg())
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(c_muted())
                },
            ),
            Span::raw(" "),
            Span::styled(
                transport_lbl,
                Style::default().fg(if is_http { c_accent_alt() } else { c_muted() }),
            ),
            Span::raw("  "),
            Span::styled(status_padded, Style::default().fg(status_col)),
        ];
        if draft_ro {
            spans.push(Span::styled(" RO", Style::default().fg(c_ok())));
        }
        if target_budget >= 6 && !target_clean.is_empty() {
            spans.push(Span::raw("  "));
            spans.push(Span::styled(
                truncate_inline(&target_clean, target_budget),
                Style::default().fg(c_muted()),
            ));
        }
        items.push(ListItem::new(Line::from(spans)));
    }

    let visible_rows = list_area.height as usize;
    let (win_start, win_end) = super::centered_scroll_window(items.len(), sel, visible_rows);
    let windowed: Vec<ListItem<'static>> = items
        .into_iter()
        .skip(win_start)
        .take(win_end.saturating_sub(win_start))
        .collect();
    let mut list_state = ratatui::widgets::ListState::default();
    list_state.select(Some(sel.saturating_sub(win_start)));

    let list_widget = List::new(windowed)
        .highlight_style(if c_sel_bg() == Color::Reset {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default().bg(c_sel_bg())
        })
        .highlight_symbol("▸");
    frame.render_stateful_widget(list_widget, list_area, &mut list_state);

    // Selected server detail pane.
    if let Some(d_area) = detail_area
        && let Some(sel_name) = server_names.get(sel)
    {
        let cfg = state.config.mcp.get(sel_name.as_str());
        let st = status_map.get(sel_name.as_str()).copied();
        let d_w = d_area.width.saturating_sub(4) as usize;
        let mut d_lines: Vec<Line<'static>> = vec![Line::from(Span::styled(
            "─".repeat(d_area.width as usize),
            Style::default().fg(c_border_subtle()),
        ))];

        let target_full = cfg
            .map(|c| {
                if c.is_http() {
                    c.target_display()
                } else if c.args.is_empty() {
                    c.command.clone()
                } else {
                    format!("{} {}", c.command, c.args.join(" "))
                }
            })
            .or_else(|| st.map(|s| s.command.clone()))
            .unwrap_or_default();
        let draft_ro = mcp
            .draft_trust_ro
            .get(sel_name.as_str())
            .copied()
            .or_else(|| cfg.map(|c| c.trust_readonly_hints))
            .unwrap_or(false);
        let auth_badge = if let Some(c) = cfg {
            if c.oauth.is_some() {
                "OAuth"
            } else if let Some(env_k) = c.bearer_token_env.as_deref() {
                if !env_k.is_empty() { "Bearer env" } else { "none" }
            } else if c.bearer_token.is_some() {
                "Bearer token"
            } else if !c.headers.is_empty() {
                "custom headers"
            } else {
                "none"
            }
        } else {
            "none"
        };
        let proto_note = st
            .and_then(|s| s.protocol.as_deref())
            .map(|p| format!(" · proto {}", sanitize_terminal_text(p)))
            .unwrap_or_default();

        d_lines.push(Line::from(vec![
            Span::styled(
                format!("  {} ", sanitize_terminal_text(sel_name)),
                Style::default()
                    .fg(c_accent())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                truncate_inline(&sanitize_terminal_text(&target_full), d_w.saturating_sub(sel_name.len() + 4)),
                Style::default().fg(c_surface_fg()),
            ),
        ]));
        d_lines.push(Line::from(Span::styled(
            format!(
                "  Auth: {auth_badge} · trust_readonly_hints: {} ([t]){proto_note}",
                if draft_ro { "on" } else { "off" }
            ),
            Style::default().fg(c_muted()),
        )));

        if let Some(s) = st {
            if s.connected {
                let tools_summary = if s.tools.is_empty() {
                    "(no tools advertised)".to_string()
                } else {
                    let clean: Vec<String> = s
                        .tools
                        .iter()
                        .take(12)
                        .map(|t| sanitize_terminal_text(t))
                        .collect();
                    let extra = if s.tools.len() > 12 {
                        format!(" (+{} more)", s.tools.len() - 12)
                    } else {
                        String::new()
                    };
                    format!("{}{extra}", clean.join(", "))
                };
                d_lines.push(Line::from(vec![
                    Span::styled("  Tools: ", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled(
                        truncate_inline(&tools_summary, d_w.saturating_sub(28)),
                        Style::default().fg(c_surface_fg()),
                    ),
                    Span::styled("  (Enter/→ to manage)", Style::default().fg(c_accent())),
                ]));
            } else if let Some(err) = s.error.as_deref() {
                let err_clean = sanitize_terminal_text(err);
                let hint = if cfg.is_some_and(entropy::McpServerConfig::is_http) {
                    " ([o] OAuth · [r] retry)"
                } else {
                    " ([r] retry)"
                };
                d_lines.push(Line::from(vec![
                    Span::styled("  Error: ", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
                    Span::styled(
                        truncate_inline(&err_clean, d_w.saturating_sub(7 + hint.len())),
                        Style::default().fg(c_err()),
                    ),
                    Span::styled(hint, Style::default().fg(c_muted())),
                ]));
            }
        }
        frame.render_widget(Paragraph::new(d_lines), d_area);
    }
}

fn estimate_mcp_tool_tokens(tool: &entropy::McpToolInfo) -> usize {
    let schema_bytes = tool.input_schema.to_string().len();
    let total_bytes = tool.qualified_name.len() + tool.description.len() + schema_bytes + 48;
    total_bytes.div_ceil(4).max(20)
}

fn summarize_mcp_tool_params(schema: &serde_json::Value) -> String {
    let Some(props) = schema.get("properties").and_then(serde_json::Value::as_object) else {
        return "(no parameters)".to_string();
    };
    if props.is_empty() {
        return "(no parameters)".to_string();
    }
    let required: std::collections::HashSet<&str> = schema
        .get("required")
        .and_then(serde_json::Value::as_array)
        .map(|arr| arr.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default();
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort_by(|a, b| {
        let ra = required.contains(a.as_str());
        let rb = required.contains(b.as_str());
        rb.cmp(&ra).then_with(|| a.cmp(b))
    });
    let mut parts = Vec::with_capacity(keys.len().min(12));
    for key in keys.iter().take(12) {
        let ptype = props
            .get(*key)
            .and_then(|v| v.get("type"))
            .and_then(|t| {
                t.as_str().map(str::to_string).or_else(|| {
                    t.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(serde_json::Value::as_str)
                            .collect::<Vec<_>>()
                            .join("|")
                    })
                })
            })
            .unwrap_or_else(|| "any".into());
        let req_mark = if required.contains(key.as_str()) {
            "*"
        } else {
            ""
        };
        parts.push(format!("{}{req_mark} ({ptype})", sanitize_terminal_text(key)));
    }
    if keys.len() > 12 {
        parts.push(format!("+{} more", keys.len() - 12));
    }
    parts.join(", ")
}

fn draw_mcp_server_detail(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    mcp: &crate::state::McpOverlayState,
    detail: &crate::state::McpServerDetailView,
) {
    let srv_name = detail.server_name.as_str();
    let cfg = state.config.mcp.get(srv_name);
    let live_statuses = state
        .mcp_manager
        .as_ref()
        .map(|m| m.live_statuses())
        .unwrap_or_else(|| state.mcp_statuses.clone());
    let st = live_statuses.iter().find(|s| s.name == srv_name);
    let all_tools = state.mcp_server_all_tools(srv_name);
    let filtered_tools = state.mcp_filtered_server_tools(srv_name, &detail.filter);
    let resources = state.mcp_server_resources(srv_name);
    let prompts = state.mcp_server_prompts(srv_name);

    let draft_disabled = mcp.draft_disabled_tools.get(srv_name);
    let is_tool_enabled_in_draft = |tool: &entropy::McpToolInfo| -> bool {
        !draft_disabled.is_some_and(|set| {
            set.contains(&tool.remote_name) || set.contains(&tool.qualified_name)
        })
    };
    let enabled_tool_count = all_tools.iter().filter(|t| is_tool_enabled_in_draft(t)).count();
    let total_tool_count = all_tools.len();
    let est_enabled_tokens: usize = all_tools
        .iter()
        .filter(|t| is_tool_enabled_in_draft(t))
        .map(estimate_mcp_tool_tokens)
        .sum();

    let draft_en = mcp
        .draft_enabled
        .get(srv_name)
        .copied()
        .or_else(|| cfg.map(|c| c.enabled))
        .unwrap_or(true);
    let draft_ro = mcp
        .draft_trust_ro
        .get(srv_name)
        .copied()
        .or_else(|| cfg.map(|c| c.trust_readonly_hints))
        .unwrap_or(false);

    let status_tag = if !draft_en {
        "○ disabled"
    } else if st.is_some_and(|s| s.connected) {
        "● connected"
    } else if state.mcp_pending.is_some() {
        "◌ connecting…"
    } else {
        "✖ disconnected"
    };
    let title = format!(
        " MCP Server: {} — {status_tag} ({enabled_tool_count}/{total_tool_count} tools) ",
        sanitize_terminal_text(srv_name)
    );

    let bottom_hint = if detail.filtering {
        " Type to filter tools · Enter/↓ done filtering · Esc exit filter "
    } else if detail.sub_tab == 0 {
        if popup.width >= 104 {
            " Space toggle tool · a all · n none · / filter · Enter apply · s save · 1-3 tab · Esc back "
        } else if popup.width >= 76 {
            " Space toggle · a/n all/none · / filter · Enter apply · s save · Esc back "
        } else {
            " Space · a/n · / · Enter · s · Esc "
        }
    } else {
        " 1-3/Tab switch · ↑↓ scroll · Esc/Backspace back to servers "
    };

    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width < 12 || inner.height < 6 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(5), Constraint::Min(1)])
        .split(inner);

    let active_tab_style = if c_sel_bg() == Color::Reset {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .fg(c_user_fg())
            .bg(c_sel_bg())
            .add_modifier(Modifier::BOLD)
    };
    let res_count = resources.len().max(st.map_or(0, |s| s.resources));
    let prm_count = prompts.len().max(st.map_or(0, |s| s.prompts));
    let mut tab_spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(" [1] Tools ({enabled_tool_count}/{total_tool_count}) "),
            if detail.sub_tab == 0 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
        Span::raw(" "),
        Span::styled(
            format!(" [2] Resources ({res_count}) "),
            if detail.sub_tab == 1 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
        Span::raw(" "),
        Span::styled(
            format!(" [3] Prompts ({prm_count}) "),
            if detail.sub_tab == 2 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
    ];
    if total_tool_count > 0 {
        let lazy_note = if enabled_tool_count > entropy::LAZY_MCP_THRESHOLD {
            " (lazy)"
        } else {
            ""
        };
        tab_spans.push(Span::styled(
            format!("  · ~{} tok{lazy_note}", fmt_tokens(est_enabled_tokens as u64)),
            Style::default().fg(c_accent_alt()),
        ));
    }

    let hdr_w = chunks[0].width.saturating_sub(4) as usize;
    let transport_str = if cfg.is_some_and(entropy::McpServerConfig::is_http) {
        "HTTP"
    } else {
        "stdio"
    };
    let target_full = cfg
        .map(|c| {
            if c.is_http() {
                c.target_display()
            } else if c.args.is_empty() {
                c.command.clone()
            } else {
                format!("{} {}", c.command, c.args.join(" "))
            }
        })
        .or_else(|| st.map(|s| s.command.clone()))
        .unwrap_or_default();
    let proto_str = st
        .and_then(|s| s.protocol.as_deref())
        .or_else(|| cfg.and_then(|c| c.protocol.as_deref()))
        .map(|p| format!(" · proto {}", sanitize_terminal_text(p)))
        .unwrap_or_default();
    let target_line = Line::from(vec![
        Span::styled("  Target: ", Style::default().fg(c_muted())),
        Span::styled(
            format!("[{transport_str}] "),
            Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            truncate_inline(&sanitize_terminal_text(&target_full), hdr_w.saturating_sub(18 + proto_str.len())),
            Style::default().fg(c_surface_fg()),
        ),
        Span::styled(proto_str, Style::default().fg(c_muted())),
    ]);

    let auth_desc = if let Some(c) = cfg {
        if c.oauth.is_some() {
            "OAuth 2.0".to_string()
        } else if let Some(env_k) = c.bearer_token_env.as_deref().filter(|s| !s.is_empty()) {
            format!("Bearer ${}", sanitize_terminal_text(env_k))
        } else if c.bearer_token.is_some() {
            "Bearer token".to_string()
        } else if !c.headers.is_empty() {
            format!("{} custom header(s)", c.headers.len())
        } else if !c.env.is_empty() {
            format!("{} env var(s)", c.env.len())
        } else {
            "none".to_string()
        }
    } else {
        "none".to_string()
    };
    let meta_line = Line::from(vec![
        Span::styled("  Auth: ", Style::default().fg(c_muted())),
        Span::styled(auth_desc, Style::default().fg(c_surface_fg())),
        Span::styled("  ·  readOnlyHint trust: ", Style::default().fg(c_muted())),
        Span::styled(
            if draft_ro { "on" } else { "off" },
            Style::default().fg(if draft_ro { c_ok() } else { c_muted() }),
        ),
        Span::styled(" ([t])", Style::default().fg(c_muted())),
    ]);

    let has_pending = state.mcp_draft_has_changes(mcp);
    let third_line = if detail.filtering || !detail.filter.is_empty() {
        let mut spans = vec![
            Span::styled("  Filter: ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::styled(
                sanitize_terminal_text(&detail.filter),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ),
        ];
        if detail.filtering {
            spans.push(Span::styled("▏", Style::default().fg(c_accent())));
        }
        spans.push(Span::styled(
            format!("  ({}/{total_tool_count} shown · Esc clears)", filtered_tools.len()),
            Style::default().fg(c_muted()),
        ));
        Line::from(spans)
    } else if let Some(err) = st.and_then(|s| (!s.connected).then_some(s.error.as_deref())).flatten() {
        Line::from(vec![
            Span::styled("  Error: ", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
            Span::styled(
                truncate_inline(&sanitize_terminal_text(err), hdr_w.saturating_sub(10)),
                Style::default().fg(c_err()),
            ),
        ])
    } else if has_pending {
        Line::from(Span::styled(
            "  Pending tool changes — press Enter to apply live (no reconnect), or [s] to save globally.",
            Style::default().fg(c_warn()),
        ))
    } else {
        Line::from(Span::styled(
            "  Space disables/enables individual tools · [a] enable all · [n] disable all · [/] filter.",
            Style::default().fg(c_muted()),
        ))
    };

    let header_lines = vec![
        Line::from(tab_spans),
        target_line,
        meta_line,
        third_line,
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    // Sub-tab 1: Resources
    if detail.sub_tab == 1 {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if resources.is_empty() {
            lines.push(Line::from(Span::styled(
                "  No resources advertised by this server.",
                Style::default().fg(c_muted()),
            )));
        } else {
            for r in &resources {
                let mime = r
                    .mime_type
                    .as_deref()
                    .map(|m| format!(" [{}]", sanitize_terminal_text(m)))
                    .unwrap_or_default();
                lines.push(Line::from(vec![
                    Span::styled("  ◆ ", Style::default().fg(c_accent())),
                    Span::styled(
                        sanitize_terminal_text(&r.name),
                        Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(mime, Style::default().fg(c_accent_alt())),
                ]));
                lines.push(Line::from(Span::styled(
                    format!("      {}", sanitize_terminal_text(&r.uri)),
                    Style::default().fg(c_muted()),
                )));
                if !r.description.trim().is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("      {}", sanitize_terminal_text(r.description.trim())),
                        Style::default().fg(c_surface_fg()),
                    )));
                }
            }
        }
        render_wrapped_scrollable_lines(frame, chunks[1], state, detail.scroll, lines);
        return;
    }

    // Sub-tab 2: Prompts
    if detail.sub_tab == 2 {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if prompts.is_empty() {
            lines.push(Line::from(Span::styled(
                "  No prompt templates advertised by this server.",
                Style::default().fg(c_muted()),
            )));
        } else {
            for p in &prompts {
                let arg_sig = if p.arguments.is_empty() {
                    String::new()
                } else {
                    let args: Vec<String> = p
                        .arguments
                        .iter()
                        .map(|a| {
                            if a.required {
                                format!("{}*", sanitize_terminal_text(&a.name))
                            } else {
                                sanitize_terminal_text(&a.name)
                            }
                        })
                        .collect();
                    format!(" ({})", args.join(", "))
                };
                lines.push(Line::from(vec![
                    Span::styled("  ▸ ", Style::default().fg(c_accent_alt())),
                    Span::styled(
                        format!("/mcp:{}:{}", sanitize_terminal_text(srv_name), sanitize_terminal_text(&p.name)),
                        Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(arg_sig, Style::default().fg(c_accent())),
                ]));
                if !p.description.trim().is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("      {}", sanitize_terminal_text(p.description.trim())),
                        Style::default().fg(c_muted()),
                    )));
                }
            }
        }
        render_wrapped_scrollable_lines(frame, chunks[1], state, detail.scroll, lines);
        return;
    }

    // Sub-tab 0: Discovered Tools with per-tool enable/disable checkboxes + selected tool inspector.
    if filtered_tools.is_empty() {
        let msg = if all_tools.is_empty() {
            if !draft_en {
                "  Server is currently disabled. Enable it from the server list to discover its tools."
            } else if st.is_some_and(|s| s.connected) {
                "  Connected, but this server did not advertise any tools."
            } else {
                "  No discovered tools yet. Press [r] to reconnect or [o] to authenticate."
            }
        } else {
            "  No tools match the current filter. Press Esc to clear filter."
        };
        frame.render_widget(
            Paragraph::new(vec![
                Line::default(),
                Line::from(Span::styled(msg, Style::default().fg(c_muted()))),
            ]),
            chunks[1],
        );
        return;
    }

    let show_tool_inspector = chunks[1].height >= 10;
    let (list_area, inspector_area) = if show_tool_inspector {
        let insp_h = 5u16.min(chunks[1].height.saturating_sub(3));
        let split = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(3), Constraint::Length(insp_h)])
            .split(chunks[1]);
        (split[0], Some(split[1]))
    } else {
        (chunks[1], None)
    };

    let sel = detail.selected_tool.min(filtered_tools.len().saturating_sub(1));
    let inner_w = list_area.width.saturating_sub(4) as usize;
    let name_w = 24usize.min(inner_w / 3).max(12);
    let mut items: Vec<ListItem<'static>> = Vec::with_capacity(filtered_tools.len());

    for tool in &filtered_tools {
        let enabled = is_tool_enabled_in_draft(tool);
        let check = if enabled { "[x]" } else { "[ ]" };
        let check_col = if enabled { c_ok() } else { c_muted() };
        let clean_name = sanitize_terminal_text(&tool.remote_name);
        let name_padded = format!("{:<w$}", truncate_inline(&clean_name, name_w), w = name_w);
        let name_style = if enabled {
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(c_muted())
                .add_modifier(Modifier::CROSSED_OUT)
        };
        let badge = if tool.destructive_hint == Some(true) {
            Some((" [!] ", c_err()))
        } else if tool.read_only_hint == Some(true) {
            Some((" [RO]", c_ok()))
        } else {
            None
        };
        let tok_est = if enabled {
            estimate_mcp_tool_tokens(tool)
        } else {
            0
        };
        let tok_lbl = if tok_est > 0 {
            format!(" ~{:>3}t", tok_est)
        } else {
            "   off".to_string()
        };
        let badge_w = 5usize;
        let used = 2 + 4 + name_w + badge_w + tok_lbl.len() + 2;
        let desc_budget = inner_w.saturating_sub(used);
        let first_desc_line = tool.description.lines().next().unwrap_or("").trim();

        let mut spans = vec![
            Span::raw("  "),
            Span::styled(check, Style::default().fg(check_col)),
            Span::raw(" "),
            Span::styled(name_padded, name_style),
        ];
        if let Some((b_txt, b_col)) = badge {
            spans.push(Span::styled(b_txt, Style::default().fg(b_col)));
        } else {
            spans.push(Span::raw("     "));
        }
        spans.push(Span::styled(
            tok_lbl,
            Style::default().fg(if enabled { c_accent_alt() } else { c_muted() }),
        ));
        if desc_budget >= 6 && !first_desc_line.is_empty() {
            spans.push(Span::raw("  "));
            spans.push(Span::styled(
                truncate_inline(&sanitize_terminal_text(first_desc_line), desc_budget),
                Style::default().fg(if enabled { c_surface_fg() } else { c_muted() }),
            ));
        }
        items.push(ListItem::new(Line::from(spans)));
    }

    let visible_rows = list_area.height as usize;
    let (win_start, win_end) = super::centered_scroll_window(items.len(), sel, visible_rows);
    let windowed: Vec<ListItem<'static>> = items
        .into_iter()
        .skip(win_start)
        .take(win_end.saturating_sub(win_start))
        .collect();
    let mut list_state = ratatui::widgets::ListState::default();
    list_state.select(Some(sel.saturating_sub(win_start)));

    let list_widget = List::new(windowed)
        .highlight_style(if c_sel_bg() == Color::Reset {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default().bg(c_sel_bg())
        })
        .highlight_symbol("▸");
    frame.render_stateful_widget(list_widget, list_area, &mut list_state);

    // Bottom selected-tool inspector box.
    if let Some(i_area) = inspector_area
        && let Some(tool) = filtered_tools.get(sel)
    {
        let i_w = i_area.width.saturating_sub(4) as usize;
        let enabled = is_tool_enabled_in_draft(tool);
        let mut hints = Vec::new();
        if tool.read_only_hint == Some(true) {
            hints.push("read-only");
        }
        if tool.destructive_hint == Some(true) {
            hints.push("destructive");
        }
        let hint_str = if hints.is_empty() {
            String::new()
        } else {
            format!(" · {}", hints.join(", "))
        };
        let mut i_lines = vec![
            Line::from(Span::styled(
                "─".repeat(i_area.width as usize),
                Style::default().fg(c_border_subtle()),
            )),
            Line::from(vec![
                Span::styled(
                    format!("  {} ", sanitize_terminal_text(&tool.remote_name)),
                    Style::default()
                        .fg(if enabled { c_accent() } else { c_muted() })
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        "({}) · {}{hint_str}",
                        sanitize_terminal_text(&tool.qualified_name),
                        if enabled { "enabled" } else { "disabled" }
                    ),
                    Style::default().fg(c_muted()),
                ),
            ]),
        ];
        let desc_clean = sanitize_terminal_text(tool.description.trim());
        if !desc_clean.is_empty() {
            i_lines.push(Line::from(Span::styled(
                format!("  {}", truncate_inline(&desc_clean, i_w)),
                Style::default().fg(c_surface_fg()),
            )));
        }
        let params_summary = summarize_mcp_tool_params(&tool.input_schema);
        i_lines.push(Line::from(vec![
            Span::styled("  Params: ", Style::default().fg(c_muted())),
            Span::styled(
                truncate_inline(&params_summary, i_w.saturating_sub(8)),
                Style::default().fg(c_accent_alt()),
            ),
        ]));
        frame.render_widget(Paragraph::new(i_lines), i_area);
    }
}

fn draw_tools_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    draft: entropy::ToolSet,
    selected: usize,
) {
    use entropy::{ToolCategory, ToolId, ToolPreset};

    let edit_mode = state.config.edit_mode.unwrap_or_default();
    let lsp_available = state.lsp_manager.is_some();
    let est_tokens = draft.estimated_schema_tokens(edit_mode, lsp_available);
    let enabled_count = draft.enabled_count();
    let total_count = ToolId::ALL.len();
    let preset_label = draft.preset_label();
    let active_model = (!state.connection.model.trim().is_empty())
        .then_some(state.connection.model.trim());
    let active_profile = state
        .connection
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let has_profile_save = active_profile
        .is_some_and(|p| state.config.profiles.contains_key(p));

    let title = format!(
        " Tools & Presets — {preset_label} ({enabled_count}/{total_count} · ~{est_tokens} tok) "
    );
    let bottom_hint = if popup.width >= 104 {
        if has_profile_save {
            " Space toggle · 1-6/Tab preset · Enter apply · m save model · p save profile · s save global · Esc close "
        } else {
            " Space toggle · 1-6/Tab preset · Enter apply · m save model · s save global · Esc close "
        }
    } else if popup.width >= 76 {
        " Space toggle · 1-6 preset · Enter apply · m model · s global · Esc close "
    } else {
        " Space · 1-6 · Enter · m/s · Esc "
    };

    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(1)])
        .split(inner);

    // Header Row 0: Preset bar
    let matched = draft.matching_preset();
    let mut preset_spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    for (idx, preset) in ToolPreset::ALL.iter().enumerate() {
        if idx > 0 {
            preset_spans.push(Span::raw(" "));
        }
        let is_active = matched == Some(*preset);
        let style = if is_active {
            if c_sel_bg() == Color::Reset {
                Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
            } else {
                Style::default()
                    .fg(c_user_fg())
                    .bg(c_sel_bg())
                    .add_modifier(Modifier::BOLD)
            }
        } else {
            Style::default().fg(c_muted())
        };
        preset_spans.push(Span::styled(
            format!(" [{}] {} ", idx + 1, preset.label()),
            style,
        ));
    }
    if matched.is_none() {
        preset_spans.push(Span::raw(" "));
        preset_spans.push(Span::styled(
            " Custom ",
            Style::default()
                .fg(c_accent_alt())
                .add_modifier(Modifier::BOLD),
        ));
    }

    // Header Row 1: Preset description + saved scope badge
    let desc_text = matched
        .map(ToolPreset::description)
        .unwrap_or("Custom tool selection (press 1-6 or Tab to jump to a preset)");
    let mut desc_spans: Vec<Span<'static>> = vec![
        Span::raw("  "),
        Span::styled(desc_text, Style::default().fg(c_surface_fg())),
    ];
    if let Some(m) = active_model {
        let has_saved = state
            .config
            .lookup_model_toolset(m)
            .is_some_and(|t| !t.is_empty());
        let suffix = if has_saved {
            format!("  · model `{}` (saved)", sanitize_terminal_text(m))
        } else {
            format!("  · model `{}`", sanitize_terminal_text(m))
        };
        desc_spans.push(Span::styled(
            suffix,
            Style::default().fg(if has_saved { c_ok() } else { c_muted() }),
        ));
    }

    // Header Row 2: Pending delta / KV-cache note
    let current_ts = state.effective_toolset();
    let changed = draft != current_ts;
    let status_line = if changed {
        let note = if state.chat.messages.is_empty() {
            "  Pending changes — press Enter to apply for this session, or m/s to save."
        } else {
            "  Pending changes — press Enter to apply (changing tools resets prompt/KV cache on next turn)."
        };
        Line::from(Span::styled(note, Style::default().fg(c_warn())))
    } else if state.plan_mode {
        Line::from(Span::styled(
            "  Plan mode active (read-only). Applying edits/bash will switch back to Build mode.",
            Style::default().fg(c_muted()),
        ))
    } else {
        Line::from(Span::styled(
            "  Space toggles a tool · 1-6 / Tab switches preset · m saves per model · s saves globally.",
            Style::default().fg(c_muted()),
        ))
    };

    let header_lines = vec![
        Line::from(preset_spans),
        Line::from(desc_spans),
        status_line,
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    // Body: Grouped tool list with non-selectable category headers
    let bash_only = draft.is_bash_only();
    let inner_w = chunks[1].width.saturating_sub(4) as usize;
    let mut items: Vec<ListItem<'static>> = Vec::new();
    let mut tool_row_indices: Vec<usize> = Vec::with_capacity(ToolId::ALL.len());

    for cat in ToolCategory::ALL {
        items.push(ListItem::new(Line::from(Span::styled(
            format!("  {}", cat.label()),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))));
        for id in ToolId::ALL.into_iter().filter(|id| id.category() == cat) {
            tool_row_indices.push(items.len());
            let enabled = draft.is_enabled(id);
            let lock_reason: Option<&'static str> = match id {
                ToolId::Write | ToolId::Edit | ToolId::ApplyPatch
                    if !state.build_capabilities.edits =>
                {
                    Some("locked: --no-edits")
                }
                ToolId::Bash if !state.build_capabilities.bash => Some("locked: --no-bash"),
                ToolId::Subagent | ToolId::Swarm if !state.build_capabilities.subagents => {
                    Some("locked: --no-subagents")
                }
                ToolId::Swarm if !draft.subagent => Some("requires subagent"),
                ToolId::WebFetch | ToolId::WebSearch if !state.sandbox.allows_network() => {
                    Some("offline sandbox")
                }
                ToolId::Lsp if !lsp_available => Some("inactive"),
                ToolId::Mcp if state.config.mcp.is_empty() => Some("none configured"),
                ToolId::Custom if state.config.tools.is_empty() => Some("none configured"),
                _ => None,
            };
            let is_hard_locked = matches!(
                lock_reason,
                Some("locked: --no-edits" | "locked: --no-bash" | "locked: --no-subagents")
            );
            let effective_on = enabled && !is_hard_locked;
            let check = if effective_on { "[x]" } else { "[ ]" };
            let check_col = if is_hard_locked {
                c_muted()
            } else if effective_on {
                c_ok()
            } else {
                c_muted()
            };
            let name_style = if effective_on {
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(c_muted())
            };
            let tok_est = if effective_on && !(id == ToolId::Lsp && !lsp_available) {
                id.estimated_schema_tokens(edit_mode, bash_only)
            } else {
                0
            };
            let tok_label = if tok_est > 0 {
                format!("~{:>3} tok", tok_est)
            } else if matches!(id, ToolId::Mcp | ToolId::Custom) && effective_on {
                "   dyn  ".to_string()
            } else {
                "   0 tok".to_string()
            };
            let tok_col = if tok_est > 0 { c_accent_alt() } else { c_muted() };

            let prefix_len = 2 + 4 + 12 + 9 + 2; // indent + check + name + tok + gaps
            let note_str = lock_reason.map(|r| format!(" ({r})")).unwrap_or_default();
            let avail_desc = inner_w.saturating_sub(prefix_len + note_str.len());
            let desc = truncate_inline(id.summary(), avail_desc);

            let mut spans = vec![
                Span::raw("  "),
                Span::styled(check, Style::default().fg(check_col)),
                Span::raw(" "),
                Span::styled(format!("{:<11}", id.as_str()), name_style),
                Span::raw(" "),
                Span::styled(tok_label, Style::default().fg(tok_col)),
                Span::raw("  "),
                Span::styled(
                    desc,
                    Style::default().fg(if effective_on { c_surface_fg() } else { c_muted() }),
                ),
            ];
            if !note_str.is_empty() {
                spans.push(Span::styled(
                    note_str,
                    Style::default().fg(if is_hard_locked { c_warn() } else { c_muted() }),
                ));
            }
            items.push(ListItem::new(Line::from(spans)));
        }
    }

    let sel_idx = selected.min(ToolId::ALL.len().saturating_sub(1));
    let visual_row = tool_row_indices.get(sel_idx).copied().unwrap_or(1);
    let list = List::new(items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ")
        .scroll_padding(chunks[1].height as usize / 3);
    let mut list_state = ListState::default();
    list_state.select(Some(visual_row));
    frame.render_stateful_widget(list, chunks[1], &mut list_state);
}

fn draw_web_tools_confirm_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    pending: entropy::ToolSet,
    offline_sandbox: bool,
) {
    let bullet = |label: &'static str, body: String, color: Color| -> Line<'static> {
        Line::from(vec![
            Span::styled("  • ", Style::default().fg(color)),
            Span::styled(
                label,
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(body, Style::default().fg(c_surface_fg())),
        ])
    };
    let mut enabled_web = Vec::new();
    if pending.web_search {
        enabled_web.push("web_search");
    }
    if pending.web_fetch {
        enabled_web.push("web_fetch");
    }
    let web_list = enabled_web.join(" & ");

    let (heading, lines, bottom_hint) = if offline_sandbox {
        (
            " Web Tools Blocked by Offline Sandbox ",
            vec![
                Line::from(Span::styled(
                    format!("⚠ Enabling {web_list} while offline OS sandbox (`workspace`) is active"),
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                )),
                Line::default(),
                bullet(
                    "Current sandbox (`workspace`): ",
                    "Blocks all outbound network access — web_search and web_fetch will stay inactive until network access is enabled.".into(),
                    c_warn(),
                ),
                bullet(
                    "Recommended (`workspace-net`): ",
                    "Keeps filesystem writes confined to workspace + temp and blocks credentials, while permitting outbound web requests.".into(),
                    c_ok(),
                ),
                bullet(
                    "Prompt-injection caution: ",
                    "Web content is untrusted external data wrapped in <untrusted_web_results> / <untrusted_web_content>; keep approvals enabled when combining web access with shell commands.".into(),
                    c_accent(),
                ),
                Line::default(),
                Line::from(vec![
                    Span::styled("  [n] ", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled("Switch OS sandbox to `workspace-net` and enable web tools (Recommended)", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [k] ", Style::default().fg(c_warn()).add_modifier(Modifier::BOLD)),
                    Span::styled("Keep offline sandbox (apply toolset, keep web tools blocked)", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [Esc] ", Style::default().fg(c_muted()).add_modifier(Modifier::BOLD)),
                    Span::styled("Cancel and return to session", Style::default().fg(c_muted())),
                ]),
            ],
            " n workspace-net + enable · k keep offline · Esc cancel ",
        )
    } else {
        (
            " Web Tools Security & Sandbox Notice ",
            vec![
                Line::from(Span::styled(
                    format!("⚠ Enabling {web_list} without an active OS sandbox"),
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                )),
                Line::default(),
                bullet(
                    "Untrusted external input: ",
                    "Search snippets and fetched pages may contain prompt-injection attempts. Entropy enforces SSRF IP blocking and untrusted-content tags, but OS sandboxing adds defense-in-depth.".into(),
                    c_warn(),
                ),
                bullet(
                    "Current sandbox (`off`): ",
                    format!(
                        "Shell commands run directly on the host (approvals: {}).",
                        match state.effective_approvals() {
                            entropy::ApprovalPolicy::Commands => "commands",
                            entropy::ApprovalPolicy::Everything => "everything",
                            entropy::ApprovalPolicy::Never => "never",
                        }
                    ),
                    c_err(),
                ),
                bullet(
                    "Recommended (`workspace-net`): ",
                    "Confines filesystem writes to workspace + temp and isolates credentials while allowing outbound web search/fetch.".into(),
                    c_ok(),
                ),
                Line::default(),
                Line::from(vec![
                    Span::styled("  [s] ", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled("Enable `workspace-net` OS sandbox + web tools (Recommended)", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [y] ", Style::default().fg(c_warn()).add_modifier(Modifier::BOLD)),
                    Span::styled("Enable web tools without OS sandbox", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [Esc] ", Style::default().fg(c_muted()).add_modifier(Modifier::BOLD)),
                    Span::styled("Cancel", Style::default().fg(c_muted())),
                ]),
            ],
            " s enable + workspace-net · y enable without sandbox · Esc cancel ",
        )
    };

    let block = Block::default()
        .title(Span::styled(
            heading,
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_warn()))
        .style(surface_style());
    render_scrollable_modal_lines(frame, popup, state, block, lines);
}

fn draw_status_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    active_tab: usize,
    scroll: usize,
) {
    const TABS: [&str; 4] = [
        "1 Overview",
        "2 Context & Cost",
        "3 Security & Sandbox",
        "4 Tools & MCP/LSP",
    ];
    let tab = active_tab % TABS.len();
    let bottom_hint = if popup.width >= 94 {
        " Tab/←→/1-4 tabs · p provider · m model · t theme · e edit config · ↑↓ scroll · Esc close "
    } else {
        " 1-4 tabs · p/m/t/e quick edit · ↑↓ scroll · Esc close "
    };
    let block = Block::default()
        .title(Span::styled(
            " Status & Settings ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(1)])
        .split(inner);

    let mut tab_spans: Vec<Span<'static>> = Vec::new();
    for (i, label) in TABS.iter().enumerate() {
        if i > 0 {
            tab_spans.push(Span::styled("  ", Style::default().fg(c_border_subtle())));
        }
        let style = if i == tab {
            if c_sel_bg() == Color::Reset {
                Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
            } else {
                Style::default()
                    .fg(c_user_fg())
                    .bg(c_sel_bg())
                    .add_modifier(Modifier::BOLD)
            }
        } else {
            Style::default().fg(c_muted())
        };
        tab_spans.push(Span::styled(format!(" {label} "), style));
    }
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(tab_spans),
            Line::from(Span::styled(
                "─".repeat(chunks[0].width as usize),
                Style::default().fg(c_border_subtle()),
            )),
        ]),
        chunks[0],
    );

    let kv = |k: &str, v: String, col: Color| -> Line<'static> {
        Line::from(vec![
            Span::styled(format!("  {k:<20}"), Style::default().fg(c_muted())),
            Span::styled(sanitize_terminal_text(&v), Style::default().fg(col)),
        ])
    };
    let kv_hint = |k: &str, v: String, col: Color, how: &str| -> Line<'static> {
        let mut spans = vec![
            Span::styled(format!("  {k:<20}"), Style::default().fg(c_muted())),
            Span::styled(sanitize_terminal_text(&v), Style::default().fg(col)),
        ];
        if !how.is_empty() {
            spans.push(Span::styled("  → ", Style::default().fg(c_border_subtle())));
            spans.push(Span::styled(how.to_string(), Style::default().fg(c_muted())));
        }
        Line::from(spans)
    };
    let section_hdr = |title: &'static str| -> Line<'static> {
        Line::from(Span::styled(
            title,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
    };

    let mut lines: Vec<Line<'static>> = Vec::new();
    let ep = state.connection.endpoint();
    match tab {
        0 => {
            let mode = if state.plan_mode {
                "Plan (read-only)"
            } else if state.minimal_context {
                "Minimal (bash-only · auto-run)"
            } else {
                "Build"
            };
            let provider_hint = format!("[p] or /provider ({ALT_P_LABEL})");
            let model_hint = format!("[m] or /model ({ALT_M_LABEL})");
            let reasoning_val = match state.connection.first_step_effort {
                Some(first) => format!(
                    "effort={} · first={} · summary={}",
                    state.connection.reasoning_effort.config_value(),
                    first.config_value(),
                    state.connection.reasoning_summary.config_value(),
                ),
                None => format!(
                    "effort={} · summary={}",
                    state.connection.reasoning_effort.config_value(),
                    state.connection.reasoning_summary.config_value(),
                ),
            };
            lines.push(section_hdr("Endpoint & Model"));
            lines.push(kv_hint(
                "Provider / Source",
                if state.connection.auto_detected {
                    format!(
                        "{} (auto-detected)",
                        sanitize_terminal_text(&state.connection.source_label)
                    )
                } else {
                    sanitize_terminal_text(&state.connection.source_label)
                },
                c_surface_fg(),
                &provider_hint,
            ));
            lines.push(kv_hint(
                "Model",
                if state.connection.model.is_empty() {
                    "(none)".into()
                } else {
                    sanitize_terminal_text(&state.connection.model)
                },
                c_accent_alt(),
                &model_hint,
            ));
            lines.push(kv_hint(
                "Wire protocol",
                state.connection.wire.label().into(),
                c_surface_fg(),
                "config.toml: wire ([e]) or provider preset",
            ));
            lines.push(kv_hint(
                "Base URL",
                if state.connection.base_url.is_empty() {
                    "(none — auto-detect)".into()
                } else {
                    sanitize_terminal_text(&state.connection.base_url)
                },
                c_muted(),
                "/connect <url> · --url · config.toml: base_url",
            ));
            lines.push(kv_hint(
                "Reasoning",
                reasoning_val,
                c_surface_fg(),
                "/think <effort|first|summary> · --think",
            ));
            lines.push(kv_hint(
                "Idle timeout",
                {
                    let d = ep.effective_idle_timeout();
                    if d.is_zero() {
                        "disabled".into()
                    } else {
                        format!("{}s", d.as_secs())
                    }
                },
                c_surface_fg(),
                "--stream-idle-timeout · config.toml: stream_idle_timeout_secs ([e])",
            ));
            lines.push(kv_hint(
                "Cache warming",
                state.connection.cache_warming.config_value().into(),
                if state.connection.cache_warming == entropy::CacheWarmingMode::Idle {
                    c_ok()
                } else {
                    c_muted()
                },
                "config.toml: cache_warming = \"idle\"|\"off\" ([e])",
            ));
            if let Some(rl) = entropy::latest_endpoint_rate_limit(&ep.completions_url) {
                let summary = rl.summary_line();
                if !summary.is_empty() {
                    let rl_color = if rl.is_low() {
                        c_err()
                    } else if rl.requests_remaining_pct().is_some_and(|p| p <= 25)
                        || rl.tokens_remaining_pct().is_some_and(|p| p <= 25)
                    {
                        c_warn()
                    } else {
                        c_ok()
                    };
                    lines.push(kv_hint(
                        "Rate limit",
                        sanitize_terminal_text(&summary),
                        rl_color,
                        "live x-ratelimit-* / anthropic-ratelimit-* headers (see [2] Telemetry)",
                    ));
                }
            }
            lines.push(Line::default());
            lines.push(section_hdr("Session, Appearance & Workspace"));
            lines.push(kv_hint(
                "Mode",
                mode.into(),
                if state.plan_mode || state.minimal_context {
                    c_warn()
                } else {
                    c_ok()
                },
                "Shift+Tab · /plan · /build · /minimal",
            ));
            if let Some(goal) = state.chat.goal.as_deref() {
                lines.push(kv_hint(
                    "Active goal",
                    truncate_display(&sanitize_terminal_text(goal), 44),
                    c_warn(),
                    "/goal status · /goal clear",
                ));
            }
            lines.push(kv_hint(
                "Theme",
                super::active_theme_name().to_string(),
                c_branch(),
                "[t] or /theme · ENTROPY_THEME",
            ));
            lines.push(kv_hint(
                "Transcript UI",
                format!(
                    "thinking={} · tools={}",
                    if state.show_thinking { "shown" } else { "collapsed" },
                    if state.expand_tools { "full" } else { "compact" },
                ),
                c_surface_fg(),
                "Ctrl+T (/thinking) · Ctrl+E (/tools)",
            ));
            lines.push(kv_hint(
                "Persistent shell",
                if state.persistent_shell {
                    "enabled (cwd/env)".into()
                } else {
                    "off (ephemeral)".into()
                },
                if state.persistent_shell { c_ok() } else { c_muted() },
                "--persistent-shell · config.toml: persistent_shell",
            ));
            lines.push(kv_hint(
                "Session ID",
                state.chat.id.clone(),
                c_surface_fg(),
                "/sessions · /new · /fork",
            ));
            lines.push(kv("Workspace", state.workspace_root.display().to_string(), c_surface_fg()));
            if let Some(wt) = &state.worktree_info {
                lines.push(kv_hint(
                    "Session worktree",
                    format!("{} ({})", wt.branch, wt.path.display()),
                    c_branch(),
                    "launched via -w / --worktree",
                ));
            }
            if let Some(g) = &state.git {
                lines.push(kv_hint("Git", g.badge(), c_branch(), "/git · /diff · /commit"));
            }
            let global_cfg_display = entropy::EntropyConfig::global_path()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "~/.config/entropy/config.toml".into());
            lines.push(kv_hint(
                "Global config",
                global_cfg_display,
                c_muted(),
                "[e] /config edit · /config save · /config project",
            ));
        }
        1 => {
            let bd = state.cached_context_breakdown();
            let bar_w = (chunks[1].width as usize).saturating_sub(4).max(20);
            lines.push(section_hdr("Context Window & Compaction"));
            lines.extend(build_context_visual_lines(&bd, state, bar_w, false));
            lines.push(Line::default());
            lines.push(kv_hint(
                "Context window",
                format!(
                    "{} / {} tokens",
                    fmt_tokens_detailed(bd.used_tokens),
                    fmt_tokens_detailed(bd.context_window),
                ),
                c_surface_fg(),
                "--context <n> · /compact [focus] · /context",
            ));
            lines.push(kv_hint(
                "Stage 1 prune",
                format!(
                    "{} ({:.0}% → {:.0}%) · pruned {} (epoch {})",
                    fmt_tokens(bd.prune_threshold),
                    bd.prune_ratio * 100.0,
                    bd.prune_target_ratio * 100.0,
                    state.chat.prune_state.pruned_count(),
                    state.chat.prune_state.epoch,
                ),
                c_surface_fg(),
                "automatic (scales with window & wire)",
            ));
            lines.push(kv_hint(
                "Stage 2 compact",
                format!(
                    "{} ({:.0}%) · bg={} ({}) · buffer={}",
                    fmt_tokens(bd.compact_threshold),
                    bd.compact_ratio * 100.0,
                    if bd.bg_compact_threshold.is_some() { "on" } else { "off" },
                    bd.bg_compact_threshold
                        .map(fmt_tokens)
                        .unwrap_or_else(|| "off".into()),
                    state.config.compaction.buffer.as_deref().unwrap_or("default"),
                ),
                c_surface_fg(),
                "config.toml: [compaction] buffer / background ([e])",
            ));
            lines.push(Line::default());
            lines.push(section_hdr("Session Token & Cost Telemetry"));
            lines.push(kv("Completed turns", state.session_turns.to_string(), c_surface_fg()));
            lines.push(kv(
                "Main tokens",
                format!(
                    "in {} · out {} · cached {}",
                    fmt_tokens(state.session_metrics.prompt_tokens),
                    fmt_tokens(state.session_metrics.completion_tokens),
                    fmt_tokens(state.session_metrics.cached_tokens),
                ),
                c_surface_fg(),
            ));
            if let Some(hit) = state.session_metrics.cache_hit_percent() {
                lines.push(kv("Prompt cache hit", format!("{hit}%"), c_ok()));
            }
            if state.subagent_usage.total_tokens > 0 {
                lines.push(kv(
                    "Subagent tokens",
                    format!(
                        "in {} · out {} · total {}",
                        fmt_tokens(state.subagent_usage.prompt_tokens),
                        fmt_tokens(state.subagent_usage.completion_tokens),
                        fmt_tokens(state.subagent_usage.total_tokens),
                    ),
                    c_accent_alt(),
                ));
            }
            if let Some(total_usd) = state.total_session_cost_usd() {
                let main_usd = state
                    .session_metrics
                    .estimated_cost_usd
                    .map(entropy::format_usd)
                    .unwrap_or_else(|| "$0".into());
                let sub_note = state
                    .subagent_cost_usd
                    .map(|u| format!(" (main {main_usd} + subagents {})", entropy::format_usd(u)))
                    .unwrap_or_default();
                lines.push(kv(
                    "Est. session cost",
                    format!("{}{sub_note}", entropy::format_usd(total_usd)),
                    c_ok(),
                ));
            } else {
                lines.push(kv("Est. session cost", "local / unpriced".into(), c_muted()));
            }
            if let Some(rl) = entropy::latest_endpoint_rate_limit(&ep.completions_url) {
                lines.push(Line::default());
                lines.push(section_hdr("Provider Rate Limits & Quota"));
                if let Some(rem) = rl.requests_remaining {
                    let color = match rl.requests_remaining_pct() {
                        Some(p) if p <= 10 => c_err(),
                        Some(p) if p <= 25 => c_warn(),
                        _ => c_ok(),
                    };
                    let mut val = match rl.requests_limit.filter(|&l| l > 0) {
                        Some(limit) => format!(
                            "{rem} / {limit} remaining ({}%)",
                            rl.requests_remaining_pct().unwrap_or(0)
                        ),
                        None => format!("{rem} remaining"),
                    };
                    if let Some(ref reset) = rl.requests_reset {
                        val.push_str(&format!(" · resets {}", sanitize_terminal_text(reset)));
                    }
                    lines.push(kv("Requests (RPM)", val, color));
                }
                if let Some(rem) = rl.tokens_remaining {
                    let color = match rl.tokens_remaining_pct() {
                        Some(p) if p <= 10 => c_err(),
                        Some(p) if p <= 25 => c_warn(),
                        _ => c_ok(),
                    };
                    let mut val = match rl.tokens_limit.filter(|&l| l > 0) {
                        Some(limit) => format!(
                            "{} / {} remaining ({}%)",
                            fmt_tokens_detailed(rem),
                            fmt_tokens_detailed(limit),
                            rl.tokens_remaining_pct().unwrap_or(0)
                        ),
                        None => format!("{} remaining", fmt_tokens_detailed(rem)),
                    };
                    if let Some(ref reset) = rl.tokens_reset {
                        val.push_str(&format!(" · resets {}", sanitize_terminal_text(reset)));
                    }
                    lines.push(kv("Tokens (TPM)", val, color));
                }
                if rl.unified_status.is_some() || rl.unified_reset.is_some() {
                    let status = rl.unified_status.as_deref().unwrap_or("active");
                    let color = if status.eq_ignore_ascii_case("rejected") {
                        c_err()
                    } else if status.eq_ignore_ascii_case("allowed_warning") {
                        c_warn()
                    } else {
                        c_ok()
                    };
                    let mut val = sanitize_terminal_text(status);
                    if let Some(ref reset) = rl.unified_reset {
                        val.push_str(&format!(" · resets {}", sanitize_terminal_text(reset)));
                    }
                    lines.push(kv("Plan quota", val, color));
                }
            }
        }
        2 => {
            let approval_str = match state.effective_approvals() {
                entropy::ApprovalPolicy::Commands => "commands (ask shell; auto-allow safe reads)",
                entropy::ApprovalPolicy::Everything => "everything (ask edits + shell)",
                entropy::ApprovalPolicy::Never
                    if state.sessions.is_auto_allow_session_for_chat(&state.chat.id) =>
                {
                    "auto-allow for session"
                }
                entropy::ApprovalPolicy::Never => "never (auto-run; denylist active)",
            };
            let trust_str = match &state.workspace_trust {
                entropy::WorkspaceTrustStatus::NoProjectConfig => "no project .entropy/config.toml",
                entropy::WorkspaceTrustStatus::SafeOnly => "safe-only settings",
                entropy::WorkspaceTrustStatus::Trusted { .. } => "trusted (SHA-256 pinned)",
                entropy::WorkspaceTrustStatus::Untrusted { .. } => "untrusted (sensitive settings withheld)",
            };
            lines.push(section_hdr("Approvals, Sandbox & Workspace Trust"));
            lines.push(kv_hint(
                "Approval policy",
                approval_str.into(),
                c_surface_fg(),
                "/approvals commands|everything|never|reset · --approvals",
            ));
            lines.push(kv_hint(
                "OS sandbox",
                state.sandbox.config_value().into(),
                if state.sandbox.is_enabled() { c_ok() } else { c_warn() },
                "/sandbox workspace|workspace-net|off · --sandbox",
            ));
            let writable_val = if state.config.sandbox_writable_paths.is_empty() {
                "(workspace + temp only)".into()
            } else {
                state.config.sandbox_writable_paths.join(", ")
            };
            lines.push(kv_hint(
                "Writable paths",
                writable_val,
                if state.config.sandbox_writable_paths.is_empty() {
                    c_muted()
                } else {
                    c_surface_fg()
                },
                "config.toml: sandbox_writable_paths = [...] ([e])",
            ));
            lines.push(kv_hint(
                "Workspace trust",
                trust_str.into(),
                if state.workspace_trust.is_untrusted() { c_warn() } else { c_ok() },
                "/trust · /trust revoke · --trust-workspace",
            ));
            lines.push(kv_hint(
                "Safe-read auto",
                if state.config.permissions.default_allow_safe { "on" } else { "off" }.into(),
                c_surface_fg(),
                "config.toml: [permissions].default_allow_safe ([e])",
            ));
            lines.push(kv_hint(
                "Danger denylist",
                if state.config.permissions.default_deny_dangerous { "on" } else { "off" }.into(),
                if state.config.permissions.default_deny_dangerous { c_ok() } else { c_err() },
                "config.toml: [permissions].default_deny_dangerous ([e])",
            ));
            let allow_val = if state.config.permissions.allow_commands.is_empty() {
                "(none)".into()
            } else {
                state.config.permissions.allow_commands.join(", ")
            };
            lines.push(kv_hint(
                "Allow rules",
                allow_val,
                if state.config.permissions.allow_commands.is_empty() {
                    c_muted()
                } else {
                    c_ok()
                },
                "config.toml: [permissions].allow_commands · [P] on prompt",
            ));
            let deny_val = if state.config.permissions.deny_commands.is_empty() {
                "(none)".into()
            } else {
                state.config.permissions.deny_commands.join(", ")
            };
            lines.push(kv_hint(
                "Deny rules",
                deny_val,
                if state.config.permissions.deny_commands.is_empty() {
                    c_muted()
                } else {
                    c_err()
                },
                "config.toml: [permissions].deny_commands ([e])",
            ));
            let sess_prefixes = state
                .sessions
                .session_allowed_prefixes_for_chat(&state.chat.id);
            if !sess_prefixes.is_empty() {
                lines.push(kv_hint(
                    "Session prefixes",
                    sess_prefixes.join(", "),
                    c_accent_alt(),
                    "/approvals reset to clear",
                ));
            }
        }
        _ => {
            let active_ts = state.effective_toolset();
            let minimal_active =
                active_ts.is_bash_only() && state.capabilities.bash && state.capabilities.edits;
            lines.push(section_hdr("Built-in Capabilities & Extensions"));
            let active_tools_str = if minimal_active {
                "bash (minimal context mode)".to_string()
            } else if active_ts.is_empty() {
                "none (Chat Only — 0 schema tok)".to_string()
            } else {
                let mut caps: Vec<&str> = Vec::new();
                if active_ts.read { caps.push("read"); }
                if active_ts.glob { caps.push("glob"); }
                if active_ts.grep { caps.push("grep"); }
                if state.capabilities.edits && active_ts.write { caps.push("write"); }
                if state.capabilities.edits && active_ts.edit { caps.push("edit"); }
                if state.capabilities.edits && active_ts.apply_patch { caps.push("apply_patch"); }
                if state.capabilities.bash && active_ts.bash { caps.push("bash"); }
                if state.capabilities.subagents && active_ts.subagent { caps.push("subagent"); }
                if state.capabilities.subagents && active_ts.subagent && active_ts.swarm { caps.push("swarm"); }
                if active_ts.board { caps.push("board"); }
                if active_ts.tasks { caps.push("tasks"); }
                if active_ts.ask_user { caps.push("ask_user"); }
                if active_ts.memory { caps.push("memory"); }
                if active_ts.git_read { caps.push("git_read"); }
                if active_ts.web_fetch && state.sandbox.allows_network() { caps.push("web_fetch"); }
                if active_ts.web_search && state.sandbox.allows_network() { caps.push("web_search"); }
                if caps.is_empty() {
                    "(none)".to_string()
                } else {
                    format!("{} ({})", caps.join(", "), active_ts.preset_label())
                }
            };
            lines.push(kv_hint(
                "Active tools",
                active_tools_str,
                c_surface_fg(),
                "/tools · Shift+Tab (Plan/Build) · /minimal · --tools",
            ));
            let web_search_val = if minimal_active {
                "disabled (Minimal preset)".into()
            } else if !active_ts.web_search {
                "off".into()
            } else if !state.sandbox.allows_network() {
                format!("blocked by sandbox ({})", state.config.web_search.effective_provider().as_str())
            } else {
                format!("on ({})", state.config.web_search.effective_provider().as_str())
            };
            lines.push(kv_hint(
                "Web search",
                web_search_val,
                if !minimal_active
                    && active_ts.web_search
                    && state.sandbox.allows_network()
                {
                    c_ok()
                } else {
                    c_muted()
                },
                "/tools · /web-search on|off · config.toml: [web_search] ([e])",
            ));
            let web_fetch_val = if minimal_active {
                "disabled (Minimal preset)".into()
            } else if !active_ts.web_fetch {
                "off".into()
            } else if !state.sandbox.allows_network() {
                "blocked by offline sandbox".into()
            } else {
                "on".into()
            };
            lines.push(kv_hint(
                "Web fetch",
                web_fetch_val,
                if !minimal_active
                    && active_ts.web_fetch
                    && state.sandbox.allows_network()
                {
                    c_ok()
                } else {
                    c_muted()
                },
                "/tools · --web-fetch · config.toml: web_fetch = true ([e])",
            ));
            lines.push(kv_hint(
                "Post-edit check",
                state
                    .post_edit_check
                    .clone()
                    .unwrap_or_else(|| "off".into()),
                c_surface_fg(),
                "/check <cmd|lsp|auto|off> · config.toml: post_edit_check",
            ));
            let lsp_active = !minimal_active
                && state.lsp_manager.is_some()
                && state.capabilities.bash
                && !state.sandbox.is_enabled();
            let lsp_auto = entropy::is_lsp_post_edit_mode(state.post_edit_check.as_deref());
            let lsp_custom = state.config.lsp.len();
            let lsp_label = if lsp_active {
                match (lsp_auto, lsp_custom) {
                    (true, 0) => "active (auto-detect)".into(),
                    (true, n) => format!("active (auto + {n} custom)"),
                    (false, n) => format!("active ({n} configured)"),
                }
            } else if minimal_active {
                "disabled (minimal context mode)".into()
            } else if state.lsp_manager.is_some() {
                "disabled (sandbox / plan / no-bash)".into()
            } else {
                "inactive".into()
            };
            lines.push(kv_hint(
                "LSP servers",
                lsp_label,
                if lsp_active { c_ok() } else { c_muted() },
                "/check lsp · config.toml: [lsp.<name>] ([e])",
            ));
            lines.push(kv_hint(
                "Custom tools",
                if minimal_active && !state.config.tools.is_empty() {
                    format!("{} (disabled in minimal mode)", state.config.tools.len())
                } else {
                    state.config.tools.len().to_string()
                },
                if minimal_active { c_muted() } else { c_surface_fg() },
                "config.toml: [[tools]] ([e])",
            ));
            lines.push(kv_hint(
                "Lifecycle hooks",
                state.config.hooks.len().to_string(),
                c_surface_fg(),
                "config.toml: [[hooks]] ([e])",
            ));
            lines.push(kv_hint(
                "Discovered skills",
                if minimal_active && !state.skills.is_empty() {
                    format!("{} (suppressed in minimal mode)", state.skills.len())
                } else {
                    state.skills.len().to_string()
                },
                if minimal_active { c_muted() } else { c_surface_fg() },
                "/skills · /import skills · .entropy/skills/",
            ));
            lines.push(Line::default());
            lines.push(section_hdr(if minimal_active {
                "MCP Servers (suppressed in minimal context mode)"
            } else {
                "MCP Servers"
            }));
            let mcp_statuses = state
                .mcp_manager
                .as_ref()
                .map(|m| m.live_statuses())
                .unwrap_or_else(|| state.mcp_statuses.clone());
            if mcp_statuses.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  None configured — run `/import` or add `[mcp.<name>]` in config.toml ([e]).",
                    Style::default().fg(c_muted()),
                )));
            } else {
                for st in &mcp_statuses {
                    let (mark, col) = if st.connected { ("●", c_ok()) } else { ("✖", c_err()) };
                    let proto = st
                        .protocol
                        .as_deref()
                        .map(|p| format!(" [{}]", sanitize_terminal_text(p)))
                        .unwrap_or_default();
                    let detail = if st.connected {
                        format!(
                            "{} tools · {} res · {} prompts",
                            st.tools.len(),
                            st.resources,
                            st.prompts
                        )
                    } else {
                        st.error
                            .as_deref()
                            .map(sanitize_terminal_text)
                            .unwrap_or_else(|| "disconnected".into())
                    };
                    lines.push(Line::from(vec![
                        Span::styled(format!("  {mark} "), Style::default().fg(col)),
                        Span::styled(
                            sanitize_terminal_text(&st.name),
                            Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(format!("{proto} — {detail}"), Style::default().fg(c_muted())),
                    ]));
                }
                lines.push(Line::from(Span::styled(
                    "  Manage via `/mcp`, `/mcp auth <server>`, `/mcp reconnect`, or `[mcp.<name>]` in config.toml ([e]).",
                    Style::default().fg(c_muted()),
                )));
            }
        }
    }

    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled("  Tip: ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
        Span::styled(
            "Press [p] provider, [m] model, [t] theme, or [e] to edit config.toml directly (auto-reloads on save); use `/config save` to persist session defaults.",
            Style::default().fg(c_muted()),
        ),
    ]));

    render_wrapped_scrollable_lines(frame, chunks[1], state, scroll, lines);
}

/// Builds the Mistral Vibe-style stacked proportional context bar + color-swatched legend rows
/// shared by both `/context` (`Overlay::Context`) and `/status` Tab 1.
fn build_context_visual_lines(
    bd: &ContextBreakdown,
    state: &AppState,
    bar_w: usize,
    include_header: bool,
) -> Vec<Line<'static>> {
    struct Segment {
        label: &'static str,
        tokens: u64,
        detail: Option<String>,
        color: Color,
        mono_glyph: &'static str,
    }

    let mono_mode = c_border_subtle() == Color::Reset;
    let c_sys = c_accent_alt();
    let c_mem = c_accent();
    let c_tools = c_warn();
    let c_skills = c_branch();
    let c_conv = c_ok();
    let c_tool_out = blend_color(c_ok(), c_accent_alt(), 0.50);
    let c_free = if mono_mode {
        c_muted()
    } else {
        blend_color(c_surface_bg(), c_muted(), 0.35)
    };
    let c_buf = if mono_mode {
        c_surface_fg()
    } else {
        blend_color(c_surface_bg(), c_muted(), 0.62)
    };

    let tool_detail = if bd.mcp_tool_count > 0 {
        format!(
            "{} tools · {} MCP",
            bd.tool_count, bd.mcp_tool_count
        )
    } else if bd.tool_count > 0 {
        format!(
            "{} tool{}",
            bd.tool_count,
            if bd.tool_count == 1 { "" } else { "s" }
        )
    } else {
        String::new()
    };
    let skills_detail = if bd.skills_count > 0 {
        format!(
            "{} skill{}",
            bd.skills_count,
            if bd.skills_count == 1 { "" } else { "s" }
        )
    } else {
        String::new()
    };
    let conv_detail = if bd.conversation_messages > 0 {
        format!(
            "{} msg{}",
            bd.conversation_messages,
            if bd.conversation_messages == 1 { "" } else { "s" }
        )
    } else {
        String::new()
    };
    let pruned_n = state.chat.prune_state.pruned_count();
    let tool_out_detail = match (bd.tool_output_messages, pruned_n) {
        (0, 0) => String::new(),
        (n, 0) => format!("{} result{}", n, if n == 1 { "" } else { "s" }),
        (n, p) => format!("{} result{} · {} pruned", n, if n == 1 { "" } else { "s" }, p),
    };

    let mut segments: Vec<Segment> = Vec::with_capacity(8);
    segments.push(Segment {
        label: "System prompt",
        tokens: bd.system_prompt_tokens,
        detail: None,
        color: c_sys,
        mono_glyph: "█",
    });
    if bd.memory_and_rules_tokens > 0 {
        segments.push(Segment {
            label: "Memory & rules",
            tokens: bd.memory_and_rules_tokens,
            detail: None,
            color: c_mem,
            mono_glyph: "▓",
        });
    }
    segments.push(Segment {
        label: "Tool definitions",
        tokens: bd.tool_definitions_tokens,
        detail: (!tool_detail.is_empty()).then_some(tool_detail),
        color: c_tools,
        mono_glyph: "▓",
    });
    segments.push(Segment {
        label: "Skills",
        tokens: bd.skills_tokens,
        detail: (!skills_detail.is_empty()).then_some(skills_detail),
        color: c_skills,
        mono_glyph: "▒",
    });
    segments.push(Segment {
        label: "Conversation",
        tokens: bd.conversation_tokens,
        detail: (!conv_detail.is_empty()).then_some(conv_detail),
        color: c_conv,
        mono_glyph: "█",
    });
    if bd.tool_outputs_tokens > 0 || bd.tool_output_messages > 0 || pruned_n > 0 {
        segments.push(Segment {
            label: "Tool outputs",
            tokens: bd.tool_outputs_tokens,
            detail: (!tool_out_detail.is_empty()).then_some(tool_out_detail),
            color: c_tool_out,
            mono_glyph: "▓",
        });
    }
    segments.push(Segment {
        label: "Free space",
        tokens: bd.free_space_tokens,
        detail: None,
        color: c_free,
        mono_glyph: "░",
    });
    segments.push(Segment {
        label: "Compaction buffer",
        tokens: bd.compaction_buffer_tokens,
        detail: None,
        color: c_buf,
        mono_glyph: "▒",
    });

    let mut lines: Vec<Line<'static>> = Vec::new();
    let window = bd.context_window.max(1);
    if include_header {
        let used_pct = fmt_pct_compact(bd.used_tokens, window);
        let used_str = fmt_tokens_detailed(bd.used_tokens);
        let win_str = fmt_tokens_detailed(bd.context_window);
        let mut hdr_spans = vec![
            Span::styled("  Context   ", Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD)),
            Span::styled(
                format!("{used_pct} "),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "({used_str} of {win_str} tokens{})",
                    if bd.used_is_reported { "" } else { ", est." }
                ),
                Style::default().fg(c_muted()),
            ),
        ];
        if !state.connection.model.is_empty() {
            hdr_spans.push(Span::styled(
                format!("  ·  {}", sanitize_terminal_text(&state.connection.model)),
                Style::default().fg(c_muted()),
            ));
        }
        lines.push(Line::from(hdr_spans));
        lines.push(Line::default());
    }

    // Proportional cell allocation across `bar_w` columns so every non-zero segment is visible.
    let bar_w = bar_w.max(20);
    let compact_col = ((bd.compact_ratio as f64 * bar_w as f64).round() as usize)
        .clamp(1, bar_w.saturating_sub(1));
    let total_bar_toks: u64 = segments.iter().map(|s| s.tokens).sum::<u64>().max(1);
    let mut cells: Vec<usize> = segments
        .iter()
        .map(|s| {
            if s.tokens == 0 {
                0
            } else {
                (((s.tokens as f64 / total_bar_toks as f64) * bar_w as f64).round() as usize).max(1)
            }
        })
        .collect();
    let mut allocated: usize = cells.iter().sum();
    while allocated > bar_w {
        if let Some((idx, _)) = cells
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 1)
            .max_by_key(|(_, c)| **c)
        {
            cells[idx] -= 1;
            allocated -= 1;
        } else {
            break;
        }
    }
    while allocated < bar_w {
        if let Some((idx, _)) = segments
            .iter()
            .enumerate()
            .max_by_key(|(_, s)| s.tokens)
        {
            cells[idx] += 1;
            allocated += 1;
        } else {
            break;
        }
    }

    // Caret marker line above the bar (`▼ auto-compact at 80%`).
    let compact_pct = (bd.compact_ratio * 100.0).round() as u64;
    let label_right = format!("▼ auto-compact at {compact_pct}%");
    let label_left = format!("auto-compact at {compact_pct}% ▼");
    let marker_line = if compact_col + label_right.width() <= bar_w {
        Line::from(vec![
            Span::raw(format!("  {}", " ".repeat(compact_col))),
            Span::styled(label_right, Style::default().fg(c_muted())),
        ])
    } else {
        let start = (compact_col + 1).saturating_sub(label_left.width());
        Line::from(vec![
            Span::raw(format!("  {}", " ".repeat(start))),
            Span::styled(label_left, Style::default().fg(c_muted())),
        ])
    };
    lines.push(marker_line);

    // Full-width color-coded stacked proportional bar.
    let mut bar_spans: Vec<Span<'static>> = Vec::with_capacity(segments.len() + 1);
    bar_spans.push(Span::raw("  "));
    for (seg, width) in segments.iter().zip(cells.iter()) {
        if *width == 0 {
            continue;
        }
        let glyph = if mono_mode { seg.mono_glyph } else { "█" };
        bar_spans.push(Span::styled(
            glyph.repeat(*width),
            Style::default().fg(seg.color),
        ));
    }
    lines.push(Line::from(bar_spans));
    lines.push(Line::default());

    // Aligned color-swatched breakdown legend.
    for seg in &segments {
        let pct_str = fmt_pct_compact(seg.tokens, window);
        let tok_str = fmt_tokens_detailed(seg.tokens);
        let detail_suffix = seg
            .detail
            .as_deref()
            .map(|d| format!(" · {d}"))
            .unwrap_or_default();
        let swatch = if mono_mode { seg.mono_glyph } else { "█" };
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(format!("{swatch}{swatch}"), Style::default().fg(seg.color)),
            Span::raw(" "),
            Span::styled(
                format!("{:<18}", seg.label),
                Style::default().fg(c_surface_fg()),
            ),
            Span::styled(
                format!("{pct_str:>4} "),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({tok_str} tokens{detail_suffix})"),
                Style::default().fg(c_muted()),
            ),
        ]));
    }

    lines
}

/// Renders the dedicated visual `/context` breakdown modal (inspired by Mistral Vibe).
fn draw_context_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    bd: &ContextBreakdown,
    scroll: usize,
) {
    let block = Block::default()
        .title(Span::styled(
            " Context ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " Esc close · [ ] resize · a auto · c compact · r refresh · s status ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let bar_w = (inner.width as usize).saturating_sub(4).max(20);
    let mut lines = build_context_visual_lines(bd, state, bar_w, true);

    lines.push(Line::default());
    let rule_w = (inner.width as usize).saturating_sub(4).max(12);
    lines.push(Line::from(Span::styled(
        format!("  {}", "─".repeat(rule_w)),
        Style::default().fg(c_border_subtle()),
    )));
    lines.push(Line::default());

    let mode = if state.plan_mode {
        "Plan (read-only)"
    } else if state.minimal_context {
        "Minimal (bash-only)"
    } else {
        "Build"
    };
    let mut meta_parts = vec![
        format!("Mode: {mode}"),
        format!("Think: {}", state.connection.reasoning_effort.config_value()),
        format!("Sandbox: {}", state.sandbox.config_value()),
        format!(
            "Prune @ {:.0}% → {:.0}%",
            bd.prune_ratio * 100.0,
            bd.prune_target_ratio * 100.0
        ),
    ];
    if let Some(bg) = bd.bg_compact_threshold {
        meta_parts.push(format!("BG compact @ {}", fmt_tokens_detailed(bg)));
    }
    lines.push(Line::from(Span::styled(
        format!("  {}", meta_parts.join("  ·  ")),
        Style::default().fg(c_muted()),
    )));

    // Context window origin / model capability note + override hint.
    let detected_ctx = state.connection.detected_context_window();
    let max_cap = state.connection.max_context_window_capability();
    let overridden = state.connection.is_context_window_overridden();
    let win_note = match (overridden, detected_ctx, max_cap) {
        (true, Some(det), Some(cap)) if cap > det => format!(
            "  Window: {} (override · backend {} · model max {})",
            fmt_tokens(bd.context_window),
            fmt_tokens(det),
            fmt_tokens(cap),
        ),
        (true, Some(det), _) => format!(
            "  Window: {} (override · backend {})",
            fmt_tokens(bd.context_window),
            fmt_tokens(det),
        ),
        (false, Some(_), Some(cap)) if cap > bd.context_window => format!(
            "  Window: {} (backend · model max {} · `[` `]` or `/context <size>` to override)",
            fmt_tokens(bd.context_window),
            fmt_tokens(cap),
        ),
        _ => format!(
            "  Window: {} (auto · `[` `]` or `/context <size>` to override)",
            fmt_tokens(bd.context_window),
        ),
    };
    lines.push(Line::from(Span::styled(
        win_note,
        Style::default().fg(if overridden { c_accent_alt() } else { c_muted() }),
    )));

    if state.usage_cached > 0 || state.usage_cache_write > 0 || state.chat.compaction.is_some() {
        let mut cache_parts = Vec::new();
        if state.usage_cached > 0 {
            if state.usage_used > 0 {
                let pct_hit = ((state.usage_cached.min(state.usage_used) as f64
                    / state.usage_used as f64)
                    * 100.0)
                    .round() as u64;
                cache_parts.push(format!(
                    "Cache: {pct_hit}% hit ({} cached)",
                    fmt_tokens_detailed(state.usage_cached)
                ));
            } else {
                cache_parts.push(format!(
                    "Cache: {} cached",
                    fmt_tokens_detailed(state.usage_cached)
                ));
            }
        }
        if state.usage_cache_write > 0 {
            cache_parts.push(format!("{} written", fmt_tokens_detailed(state.usage_cache_write)));
        }
        if let Some(c) = &state.chat.compaction {
            cache_parts.push(format!("Compacted first {} msgs", c.before_index));
        }
        lines.push(Line::from(Span::styled(
            format!("  {}", cache_parts.join("  ·  ")),
            Style::default().fg(c_ok()),
        )));
    }

    let runtime_profile = entropy::RuntimeProfile::detect(&state.connection.endpoint());
    lines.push(Line::from(Span::styled(
        format!("  Profile: {}", runtime_profile.summary()),
        Style::default().fg(c_muted()),
    )));

    if let Some(last) = &state.last_turn_metrics {
        let mut parts = vec![
            format!("LLM {}", crate::state::fmt_duration_ms(last.llm_ms)),
            format!("tools {}", crate::state::fmt_duration_ms(last.tool_ms)),
            format!("{} step{}", last.steps, if last.steps == 1 { "" } else { "s" }),
        ];
        if let Some(tps) = last.tokens_per_sec() {
            parts.push(format!("{tps:.0} tok/s"));
        }
        if let Some(usd) = last.estimated_cost_usd {
            parts.push(format!("~{}", entropy::format_usd(usd)));
        }
        lines.push(Line::from(Span::styled(
            format!(
                "  Last turn: {} ({})",
                crate::state::fmt_duration_ms(last.elapsed_ms),
                parts.join(" · ")
            ),
            Style::default().fg(c_muted()),
        )));
    }
    if state.subagent_usage.total_tokens > 0 {
        let sub_cost = state
            .subagent_cost_usd
            .map(|u| format!(" · ~{}", entropy::format_usd(u)))
            .unwrap_or_default();
        lines.push(Line::from(Span::styled(
            format!(
                "  Subagents: {} tokens{sub_cost}",
                fmt_tokens_detailed(state.subagent_usage.total_tokens)
            ),
            Style::default().fg(c_branch()),
        )));
    }

    render_wrapped_scrollable_lines(frame, inner, state, scroll, lines);
}

fn draw_provider_api_key_prompt(
    frame: &mut Frame,
    popup: Rect,
    prompt: &crate::state::ProviderApiKeyPrompt,
) {
    let clean_label = sanitize_terminal_text(&prompt.option.label);
    let title = format!(" API Key · {clean_label} ");
    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(
                " Enter connect · Tab toggle save · Ctrl+R show/hide · Esc back ",
                popup.width.saturating_sub(2) as usize,
            ),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let inner_w = inner.width.saturating_sub(2).max(16) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::default());
    let clean_detail = sanitize_terminal_text(&prompt.option.detail);
    lines.push(Line::from(vec![
        Span::raw(" "),
        Span::styled(
            clean_label,
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "  ·  {}",
                truncate_display(&clean_detail, inner_w.saturating_sub(14).max(12))
            ),
            Style::default().fg(c_muted()),
        ),
    ]));
    let env_hint = match prompt.env_var.as_deref() {
        Some(env) => {
            let clean_env = sanitize_terminal_text(env);
            format!(" Paste your API key below (or export `{clean_env}` in your shell):")
        }
        None => " Paste your API key below:".to_string(),
    };
    lines.push(Line::from(Span::styled(
        env_hint,
        Style::default().fg(c_muted()),
    )));
    lines.push(Line::default());

    let field_budget = inner_w.saturating_sub(6).max(12);
    let display_input = if prompt.input.is_empty() {
        None
    } else if prompt.reveal {
        let clean = sanitize_terminal_text(&prompt.input);
        if clean.width() > field_budget {
            let tail_budget = field_budget.saturating_sub(1);
            let mut rev_graphemes = Vec::new();
            let mut w = 0usize;
            for g in unicode_segmentation::UnicodeSegmentation::graphemes(clean.as_str(), true).rev()
            {
                let gw = unicode_width::UnicodeWidthStr::width(g);
                if w + gw > tail_budget {
                    break;
                }
                w += gw;
                rev_graphemes.push(g);
            }
            rev_graphemes.reverse();
            let tail: String = rev_graphemes.into_iter().collect();
            Some(format!("…{tail}"))
        } else {
            Some(clean)
        }
    } else {
        let count = prompt.input.chars().count().min(field_budget);
        Some("•".repeat(count))
    };
    let field_line = match display_input {
        Some(shown) => {
            let pad = field_budget.saturating_sub(shown.width());
            Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    " › ",
                    Style::default().fg(c_accent()).bg(c_user_bg()),
                ),
                Span::styled(
                    shown,
                    Style::default()
                        .fg(c_user_fg())
                        .bg(c_user_bg())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("▏", Style::default().fg(c_accent()).bg(c_user_bg())),
                Span::styled(" ".repeat(pad), Style::default().bg(c_user_bg())),
            ])
        }
        None => {
            let placeholder = truncate_display("Paste or type API key…", field_budget);
            let pad = field_budget.saturating_sub(placeholder.width());
            Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    " › ",
                    Style::default().fg(c_accent()).bg(c_user_bg()),
                ),
                Span::styled("▏", Style::default().fg(c_accent()).bg(c_user_bg())),
                Span::styled(placeholder, Style::default().fg(c_muted()).bg(c_user_bg())),
                Span::styled(" ".repeat(pad), Style::default().bg(c_user_bg())),
            ])
        }
    };
    lines.push(field_line);
    lines.push(Line::default());

    let (checkbox, save_label, save_color) = if prompt.save_to_global {
        (
            "[x]",
            " Save key to ~/.config/entropy/config.toml (0600)",
            c_ok(),
        )
    } else {
        (
            "[ ]",
            " Use for this session only (press Tab to save in ~/.config/entropy/config.toml)",
            c_muted(),
        )
    };
    lines.push(Line::from(vec![
        Span::raw(" "),
        Span::styled(
            checkbox,
            Style::default()
                .fg(if prompt.save_to_global { c_ok() } else { c_accent() })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(save_label, Style::default().fg(save_color)),
    ]));

    if let Some(err) = prompt.error.as_deref() {
        lines.push(Line::default());
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                sanitize_terminal_text(err),
                Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
            ),
        ]));
    }

    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .style(surface_style()),
        inner,
    );
}

fn draw_skill_detail_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    items: &[entropy::Skill],
    selected: usize,
    scroll: usize,
) {
    let idx = selected.min(items.len().saturating_sub(1));
    let Some(skill) = items.get(idx) else {
        return;
    };
    let clean_name = sanitize_terminal_text(&skill.name);
    let sibling_tag = if items.len() > 1 {
        format!(" ({}/{})", idx + 1, items.len())
    } else {
        String::new()
    };
    let title = format!(" Skill · /{clean_name}{sibling_tag} ");
    let nav_hint = if items.len() > 1 {
        " ↑↓/PgUp/PgDn scroll · [ ] prev/next · Enter insert `/skill` · ←/Esc back "
    } else {
        " ↑↓/PgUp/PgDn scroll · Enter insert `/skill` · ←/Esc back "
    };
    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(nav_hint, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let text_width = inner.width.saturating_sub(1).max(16) as usize;
    let theme_gen = super::theme_generation();
    {
        let mut cache = state.skill_detail_cache.borrow_mut();
        let hit = cache.valid
            && cache.skill_path == skill.path
            && cache.instructions_len == skill.instructions.len()
            && cache.width == text_width
            && cache.theme_gen == theme_gen;
        if !hit {
            let mut lines: Vec<Line<'static>> = Vec::new();
            let display_path = sanitize_terminal_text(&skill.path.display().to_string());
            lines.push(Line::from(vec![
                Span::styled(
                    format!("/{clean_name}"),
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ),
                Span::raw("  "),
                Span::styled(
                    format!("[{}]", skill.scope.label()),
                    Style::default().fg(c_accent_alt()),
                ),
            ]));
            for wrapped_src in wrap_plain(&format!("Source: {display_path}"), text_width) {
                lines.push(Line::from(Span::styled(
                    wrapped_src,
                    Style::default().fg(c_muted()),
                )));
            }
            if !skill.description.trim().is_empty() {
                let clean_desc = sanitize_terminal_text(&skill.description);
                for (idx, wrapped_desc) in
                    wrap_plain(&format!("Summary: {clean_desc}"), text_width)
                        .into_iter()
                        .enumerate()
                {
                    if idx == 0 {
                        if let Some(rest) = wrapped_desc.strip_prefix("Summary: ") {
                            lines.push(Line::from(vec![
                                Span::styled("Summary: ", Style::default().fg(c_muted())),
                                Span::styled(
                                    rest.to_string(),
                                    Style::default().fg(c_surface_fg()),
                                ),
                            ]));
                        } else {
                            lines.push(Line::from(Span::styled(
                                wrapped_desc,
                                Style::default().fg(c_surface_fg()),
                            )));
                        }
                    } else {
                        lines.push(Line::from(Span::styled(
                            wrapped_desc,
                            Style::default().fg(c_surface_fg()),
                        )));
                    }
                }
            }
            lines.push(Line::from(Span::styled(
                "─".repeat(text_width),
                Style::default().fg(c_border_subtle()),
            )));
            lines.push(Line::default());

            let body_text = sanitize_terminal_multiline(&skill.instructions);
            if body_text.trim().is_empty() {
                lines.push(Line::from(Span::styled(
                    "(This skill has no instruction body.)",
                    Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
                )));
            } else {
                for row in render_markdown_rows(&body_text, text_width) {
                    let adapted: Vec<Span<'static>> = row
                        .into_iter()
                        .map(|mut sp| {
                            if sp.style.fg.is_none() || sp.style.fg == Some(Color::Reset) {
                                sp.style = sp.style.fg(c_surface_fg());
                            }
                            sp
                        })
                        .collect();
                    lines.push(Line::from(adapted));
                }
            }
            cache.valid = true;
            cache.skill_path = skill.path.clone();
            cache.instructions_len = skill.instructions.len();
            cache.width = text_width;
            cache.theme_gen = theme_gen;
            cache.lines = lines;
        }
    }

    let cache = state.skill_detail_cache.borrow();
    let total = cache.lines.len();
    let view_h = inner.height as usize;
    let max_scroll = total.saturating_sub(view_h);
    state.overlay_max_scroll.set(max_scroll);
    let clamped_scroll = scroll.min(max_scroll);
    let text_area = if total > view_h && inner.width > 2 {
        Rect {
            width: inner.width.saturating_sub(1),
            ..inner
        }
    } else {
        inner
    };
    let visible: Vec<Line<'static>> = cache
        .lines
        .iter()
        .skip(clamped_scroll)
        .take(view_h)
        .cloned()
        .collect();
    frame.render_widget(Paragraph::new(visible), text_area);
    if total > view_h && inner.width > 2 {
        let mut sb = ScrollbarState::new(max_scroll.saturating_add(1)).position(clamped_scroll);
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .track_symbol(Some("│"))
                .thumb_symbol("┃")
                .track_style(Style::default().fg(c_border_subtle()))
                .thumb_style(Style::default().fg(c_muted())),
            inner,
            &mut sb,
        );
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

