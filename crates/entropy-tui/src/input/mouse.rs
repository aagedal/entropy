//! Terminal mouse event handling: overlay scrolling, drag selection, and link clicks.

use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

use crate::state::{
    AppState, Overlay, ScreenSelection, SelectionMode, SelectionPoint, TranscriptSelection,
    filtered_models, filtered_providers,
};

use super::MouseEffect;

/// Routes mouse-wheel scrolling to the active modal overlay instead of the background transcript.
pub(crate) fn handle_overlay_mouse_scroll(state: &mut AppState, up: bool) {
    let max_scroll = state.overlay_max_scroll.get();
    let command_total = if matches!(state.overlay, Some(Overlay::Commands { detail: None, .. })) {
        state.command_summaries().len()
    } else {
        0
    };
    let mcp_total = if matches!(state.overlay, Some(Overlay::Mcp(_))) {
        state.mcp_overlay_server_names().len()
    } else {
        0
    };
    let mcp_detail_tool_total = if let Some(Overlay::Mcp(mcp)) = &state.overlay
        && let Some(detail) = &mcp.detail
        && detail.sub_tab == 0
    {
        state
            .mcp_filtered_server_tools(&detail.server_name, &detail.filter)
            .len()
    } else {
        0
    };
    let ext_tools_total = if matches!(
        state.overlay,
        Some(Overlay::Tools {
            read_only: true,
            inspect: None,
            ..
        })
    ) {
        state.external_tools_snapshot().len()
    } else {
        0
    };
    let open_threads_total = if matches!(state.overlay, Some(Overlay::Threads { tab: 0, .. })) {
        state.open_thread_count()
    } else {
        0
    };
    let Some(overlay) = state.overlay.as_mut() else {
        return;
    };
    state.screen_selection = None;
    let step = 3usize;
    match overlay {
        Overlay::Help
        | Overlay::TrustWorkspace
        | Overlay::MinimalConfirm
        | Overlay::WebToolsConfirm { .. } => {
            if up {
                state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(step);
            } else {
                state.overlay_scroll = state.overlay_scroll.saturating_add(step).min(max_scroll);
            }
        }
        Overlay::Mcp(mcp) => {
            if mcp.add_form.is_some() {
                return;
            }
            if let Some(detail) = mcp.detail.as_mut() {
                if detail.sub_tab == 0 {
                    if up {
                        detail.selected_tool = detail.selected_tool.saturating_sub(1);
                    } else if mcp_detail_tool_total > 0 {
                        detail.selected_tool = (detail.selected_tool + 1).min(mcp_detail_tool_total - 1);
                    }
                } else if up {
                    detail.scroll = detail.scroll.min(max_scroll).saturating_sub(step);
                } else {
                    detail.scroll = detail.scroll.saturating_add(step).min(max_scroll);
                }
                return;
            }
            if mcp.tab == 0 {
                // Like Up/Down, moving the selection cancels a pending "press x again" removal.
                mcp.confirm_delete = None;
                if up {
                    mcp.selected = mcp.selected.saturating_sub(1);
                } else if mcp_total > 0 {
                    mcp.selected = (mcp.selected + 1).min(mcp_total - 1);
                }
            } else if up {
                state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(step);
            } else {
                state.overlay_scroll = state.overlay_scroll.saturating_add(step).min(max_scroll);
            }
        }
        Overlay::Tools {
            selected,
            inspect,
            read_only,
            ..
        } => {
            if let Some(view) = inspect.as_mut() {
                if up {
                    view.scroll = view.scroll.min(max_scroll).saturating_sub(step);
                } else {
                    view.scroll = view.scroll.saturating_add(step).min(max_scroll);
                }
            } else {
                let len = if *read_only {
                    ext_tools_total
                } else {
                    entropy::ToolId::ALL.len()
                };
                if up {
                    *selected = selected.saturating_sub(1);
                } else if len > 0 {
                    *selected = (*selected + 1).min(len - 1);
                }
            }
        }
        Overlay::Entropy { .. } => {}
        Overlay::Stats {
            summary,
            selected,
            cost_prompt,
            tab,
            ..
        } => {
            if cost_prompt.is_none() && *tab == crate::state::StatsTab::Models {
                let len = summary.models.len();
                if up {
                    *selected = selected.saturating_sub(1);
                } else if len > 0 {
                    *selected = (*selected + 1).min(len - 1);
                }
            }
        }
        Overlay::Shortcuts { scroll }
        | Overlay::Diff { scroll, .. }
        | Overlay::Status { scroll, .. }
        | Overlay::Context { scroll, .. } => {
            if up {
                *scroll = (*scroll).min(max_scroll).saturating_sub(step);
            } else {
                *scroll = scroll.saturating_add(step).min(max_scroll);
            }
        }
        Overlay::Agents { selected, detail } => {
            if let Some(view) = detail.as_mut() {
                if up {
                    view.scroll = view.scroll.min(max_scroll).saturating_sub(step);
                } else {
                    view.scroll = view.scroll.saturating_add(step).min(max_scroll);
                }
            } else {
                let total = state.subagent_order.len();
                if up {
                    *selected = selected.saturating_sub(1);
                } else if total > 0 {
                    *selected = (*selected + 1).min(total - 1);
                }
            }
        }
        Overlay::Commands { selected, detail } => {
            if let Some(view) = detail.as_mut() {
                let cur = if view.follow {
                    max_scroll
                } else {
                    view.scroll.min(max_scroll)
                };
                if up {
                    view.follow = false;
                    view.scroll = cur.saturating_sub(step);
                } else {
                    let next = cur.saturating_add(step).min(max_scroll);
                    view.scroll = next;
                    if next >= max_scroll {
                        view.follow = true;
                    }
                }
            } else {
                let total = command_total;
                if up {
                    *selected = selected.saturating_sub(1);
                } else if total > 0 {
                    *selected = (*selected + 1).min(total - 1);
                }
            }
        }
        Overlay::Rewind { turns, selected } => {
            if up {
                *selected = selected.saturating_sub(1);
            } else if !turns.is_empty() {
                *selected = (*selected + 1).min(turns.len() - 1);
            }
        }
        Overlay::Skills {
            items,
            selected,
            detail_scroll,
        } => {
            if let Some(scroll) = detail_scroll.as_mut() {
                if up {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(step);
                } else {
                    *scroll = scroll.saturating_add(step).min(max_scroll);
                }
            } else if up {
                *selected = selected.saturating_sub(1);
            } else if !items.is_empty() {
                *selected = (*selected + 1).min(items.len() - 1);
            }
        }
        Overlay::ThemeEditor(editor) => {
            editor.handle_mouse_scroll(!up);
        }
        Overlay::Themes { selected, .. } => {
            let entries = crate::ui::all_theme_entries();
            let total = entries.len();
            if total > 0 {
                if up {
                    *selected = (*selected + total - 1) % total;
                } else {
                    *selected = (*selected + 1) % total;
                }
                if let Some(entry) = entries.get(*selected) {
                    crate::ui::apply_live_theme(entry.name.clone(), entry.palette);
                }
            }
        }
        Overlay::Threads {
            selected,
            tab,
            archived,
            confirm_action,
        } => {
            *confirm_action = None;
            let len = if *tab == 0 {
                open_threads_total
            } else {
                archived.len()
            };
            if len == 0 {
                *selected = 0;
            } else if up {
                *selected = (*selected).min(len - 1).saturating_sub(1);
            } else {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Sessions {
            items,
            filter,
            selected,
            worktrees,
            show_worktrees,
        } => {
            state.confirm_delete_session = None;
            let len = if *show_worktrees {
                let q = filter.trim().to_ascii_lowercase();
                worktrees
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
                    .count()
            } else {
                state.session_tree_cache.borrow_mut().ensure(items, filter);
                state.session_tree_cache.borrow().rows.len()
            };
            if len == 0 {
                *selected = 0;
            } else if up {
                *selected = (*selected).min(len - 1).saturating_sub(1);
            } else {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Settings(st) => {
            st.move_selection(if up { -1 } else { 1 });
        }
        Overlay::Models { items, filter, selected, .. } => {
            let len = filtered_models(items, filter).len();
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Providers {
            items,
            filter,
            selected,
            confirm_delete_profile,
            api_key_prompt,
            endpoint_editor,
            ..
        } => {
            if api_key_prompt.is_none() && endpoint_editor.is_none() {
                *confirm_delete_profile = None;
                let len = filtered_providers(items, filter).len();
                if up {
                    *selected = selected.saturating_sub(1);
                } else if len > 0 {
                    *selected = (*selected + 1).min(len - 1);
                }
            }
        }
        Overlay::Palette(palette) => {
            let len = palette.filtered_indices().len();
            if up {
                palette.selected = palette.selected.min(len.saturating_sub(1)).saturating_sub(1);
            } else if len > 0 {
                palette.selected = (palette.selected + 1).min(len - 1);
            }
        }
        Overlay::Search { hits, selected, .. } => {
            if up {
                *selected = selected.saturating_sub(1);
            } else if !hits.is_empty() {
                *selected = (*selected + 1).min(hits.len() - 1);
            }
        }
        Overlay::HistorySearch { query, selected } => {
            let hist_len = state.composer.history.len();
            let hist_last = state.composer.history.last().map(String::as_str).unwrap_or("");
            let cache = state.history_search_cache.borrow();
            let len = if cache.valid
                && cache.history_len == hist_len
                && cache.history_last == hist_last
                && cache.query == *query
            {
                cache.match_indices.len()
            } else {
                drop(cache);
                state.composer.filtered_history(query).len()
            };
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Copy {
            items,
            tab,
            filter,
            selected,
        } => {
            let len = state
                .copy_filter_cache
                .borrow_mut()
                .ensure(items, *tab, filter)
                .len();
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
    }
}

/// Converts a terminal screen coordinate `(col, row)` to a transcript `SelectionPoint`,
/// clamping to the current rendered transcript viewport bounds.
fn screen_to_transcript_point(state: &AppState, col: u16, row: u16) -> Option<SelectionPoint> {
    let vp = state.transcript_viewport.get();
    let total = state.transcript_total_lines.get();
    if vp.width == 0 || vp.height == 0 || total == 0 {
        return None;
    }
    let text_w = state.transcript_text_width.get().max(1);
    let scroll_top = state.current_transcript_scroll_top();
    let rel_row = row
        .saturating_sub(vp.y)
        .min(vp.height.saturating_sub(1)) as usize;
    let abs_line = scroll_top.saturating_add(rel_row).min(total - 1);
    let rel_col = if row < vp.y {
        0
    } else if row >= vp.y.saturating_add(vp.height) {
        text_w as usize
    } else {
        col.saturating_sub(vp.x).min(text_w) as usize
    };
    Some(SelectionPoint {
        line: abs_line,
        col: rel_col,
    })
}

/// Updates an active transcript drag selection (char, word, or line granularity) so backward
/// drags always preserve the originally double/triple-clicked anchor unit.
fn update_drag_selection(
    state: &AppState,
    sel: TranscriptSelection,
    pt: SelectionPoint,
) -> TranscriptSelection {
    let mut next = sel;
    match sel.mode {
        SelectionMode::Char => {
            next.head = pt;
        }
        SelectionMode::Word(anchor_start, anchor_end) => {
            if let Some((ws, we)) = crate::ui::select_transcript_word(state, pt) {
                if pt < anchor_start {
                    next.anchor = anchor_end;
                    next.head = ws;
                } else {
                    next.anchor = anchor_start;
                    next.head = we.max(anchor_end);
                }
            } else if pt < anchor_start {
                next.anchor = anchor_end;
                next.head = pt;
            } else {
                next.anchor = anchor_start;
                next.head = pt.max(anchor_end);
            }
        }
        SelectionMode::Line(anchor_start, anchor_end) => {
            if let Some((ls, le)) = crate::ui::select_transcript_line(state, pt.line) {
                if pt.line < anchor_start.line {
                    next.anchor = anchor_end;
                    next.head = ls;
                } else {
                    next.anchor = anchor_start;
                    next.head = le.max(anchor_end);
                }
            } else if pt.line < anchor_start.line {
                next.anchor = anchor_end;
                next.head = pt;
            } else {
                next.anchor = anchor_start;
                next.head = pt.max(anchor_end);
            }
        }
    }
    next
}

/// Handles all terminal mouse events: scroll wheel, left-button drag selection in the transcript
/// (with double-click word, triple-click logical line, and edge auto-scroll), and screen-buffer
/// drag selection while a modal overlay is open.
pub(crate) fn handle_mouse_event(state: &mut AppState, mouse: MouseEvent) -> MouseEffect {
    match mouse.kind {
        MouseEventKind::ScrollUp => {
            if state.overlay.is_some() {
                handle_overlay_mouse_scroll(state, true);
            } else {
                state.scroll_up(3);
                if let Some(sel) = state.transcript_selection
                    && sel.dragging
                    && let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row)
                {
                    state.transcript_selection = Some(update_drag_selection(state, sel, pt));
                }
            }
            MouseEffect::Redraw
        }
        MouseEventKind::ScrollDown => {
            if state.overlay.is_some() {
                handle_overlay_mouse_scroll(state, false);
            } else {
                state.scroll_down(3);
                if let Some(sel) = state.transcript_selection
                    && sel.dragging
                    && let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row)
                {
                    state.transcript_selection = Some(update_drag_selection(state, sel, pt));
                }
            }
            MouseEffect::Redraw
        }
        MouseEventKind::Down(MouseButton::Left) => {
            if state.overlay.is_some() {
                state.transcript_selection = None;
                state.screen_selection = Some(ScreenSelection {
                    anchor: (mouse.column, mouse.row),
                    head: (mouse.column, mouse.row),
                    dragging: true,
                });
                return MouseEffect::Redraw;
            }
            state.screen_selection = None;
            // Clicking inside the docked right-hand Sub-agents sidebar opens the clicked
            // sub-agent's detail inspector (or the `/agents` list on empty sidebar space).
            let sb = state.subagent_sidebar_rect.get();
            if sb.width > 0
                && sb.height > 0
                && mouse.column >= sb.x
                && mouse.column < sb.x.saturating_add(sb.width)
                && mouse.row >= sb.y
                && mouse.row < sb.y.saturating_add(sb.height)
            {
                state.exit_transcript_copy_mode();
                let clicked_idx = state
                    .subagent_sidebar_rows
                    .borrow()
                    .iter()
                    .find(|&&(y0, y1, _)| mouse.row >= y0 && mouse.row < y1)
                    .map(|&(_, _, idx)| idx);
                if let Some(idx) = clicked_idx {
                    state.open_agent_detail(idx);
                } else {
                    state.open_agents_overlay();
                }
                return MouseEffect::Redraw;
            }
            // Clicking the narrow-screen compact sub-agent status pill opens `/agents`.
            let pill = state.subagent_pill_rect.get();
            if pill.width > 0
                && pill.height > 0
                && mouse.column >= pill.x
                && mouse.column < pill.x.saturating_add(pill.width)
                && mouse.row >= pill.y
                && mouse.row < pill.y.saturating_add(pill.height)
            {
                state.exit_transcript_copy_mode();
                state.open_agents_overlay();
                return MouseEffect::Redraw;
            }
            // Clicking inside the docked right-hand Commands sidebar opens the clicked command's
            // expanded detail view (or `/commands` on empty sidebar space).
            let cmd_sb = state.command_sidebar_rect.get();
            if cmd_sb.width > 0
                && cmd_sb.height > 0
                && mouse.column >= cmd_sb.x
                && mouse.column < cmd_sb.x.saturating_add(cmd_sb.width)
                && mouse.row >= cmd_sb.y
                && mouse.row < cmd_sb.y.saturating_add(cmd_sb.height)
            {
                state.exit_transcript_copy_mode();
                let clicked_id = state
                    .command_sidebar_rows
                    .borrow()
                    .iter()
                    .find(|(y0, y1, _)| mouse.row >= *y0 && mouse.row < *y1)
                    .map(|(_, _, id)| id.clone());
                if let Some(id) = clicked_id {
                    state.open_command_detail(id, false);
                } else {
                    state.open_commands_overlay();
                }
                return MouseEffect::Redraw;
            }
            // Clicking the narrow-screen compact ongoing-commands pill opens `/commands`.
            let cmd_pill = state.command_pill_rect.get();
            if cmd_pill.width > 0
                && cmd_pill.height > 0
                && mouse.column >= cmd_pill.x
                && mouse.column < cmd_pill.x.saturating_add(cmd_pill.width)
                && mouse.row >= cmd_pill.y
                && mouse.row < cmd_pill.y.saturating_add(cmd_pill.height)
            {
                state.exit_transcript_copy_mode();
                state.open_commands_overlay();
                return MouseEffect::Redraw;
            }
            // Clicking the multi-thread status bar above the prompt opens `/threads`.
            let threads_strip = state.threads_strip_rect.get();
            if threads_strip.width > 0
                && threads_strip.height > 0
                && mouse.column >= threads_strip.x
                && mouse.column < threads_strip.x.saturating_add(threads_strip.width)
                && mouse.row >= threads_strip.y
                && mouse.row < threads_strip.y.saturating_add(threads_strip.height)
            {
                state.exit_transcript_copy_mode();
                state.open_threads_overlay();
                return MouseEffect::Redraw;
            }
            let vp = state.transcript_viewport.get();
            let inside_transcript = mouse.column >= vp.x
                && mouse.column < vp.x.saturating_add(state.transcript_text_width.get())
                && mouse.row >= vp.y
                && mouse.row < vp.y.saturating_add(vp.height);
            if !inside_transcript {
                if state.transcript_copy_mode.is_some() {
                    state.exit_transcript_copy_mode();
                    return MouseEffect::Redraw;
                }
                if state.transcript_selection.take().is_some() {
                    return MouseEffect::Redraw;
                }
                return MouseEffect::None;
            }
            let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row) else {
                state.transcript_selection = None;
                return MouseEffect::None;
            };
            if mouse
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::SUPER | KeyModifiers::ALT)
                && let Some(line_text) = crate::ui::extract_transcript_line(state, pt.line)
                && let Some(target) = crate::platform::extract_link_from_line(
                    &line_text,
                    Some(pt.col),
                    &state.workspace_root,
                    false,
                )
            {
                state.exit_transcript_copy_mode();
                return MouseEffect::OpenLink(target);
            }
            if state.transcript_copy_mode.is_some() {
                state.exit_transcript_copy_mode();
            }
            let clicks = state.register_mouse_click(mouse.column, mouse.row);
            match clicks {
                2 => {
                    if let Some((start, end)) = crate::ui::select_transcript_word(state, pt) {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: start,
                            head: end,
                            dragging: true,
                            mode: SelectionMode::Word(start, end),
                        });
                    } else {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: pt,
                            head: pt,
                            dragging: true,
                            mode: SelectionMode::Char,
                        });
                    }
                }
                3 => {
                    if let Some((start, end)) = crate::ui::select_transcript_line(state, pt.line) {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: start,
                            head: end,
                            dragging: true,
                            mode: SelectionMode::Line(start, end),
                        });
                    } else {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: pt,
                            head: pt,
                            dragging: true,
                            mode: SelectionMode::Char,
                        });
                    }
                }
                _ => {
                    state.transcript_selection = Some(TranscriptSelection {
                        anchor: pt,
                        head: pt,
                        dragging: true,
                        mode: SelectionMode::Char,
                    });
                }
            }
            MouseEffect::Redraw
        }
        MouseEventKind::Drag(MouseButton::Left) => {
            if state.overlay.is_some() {
                if let Some(sel) = state.screen_selection.as_mut()
                    && sel.dragging
                {
                    sel.head = (mouse.column, mouse.row);
                    return MouseEffect::Redraw;
                }
                return MouseEffect::None;
            }
            let Some(sel) = state.transcript_selection else {
                return MouseEffect::None;
            };
            if !sel.dragging {
                return MouseEffect::None;
            }
            let vp = state.transcript_viewport.get();
            if vp.height > 0 {
                if mouse.row < vp.y {
                    state.scroll_up(1);
                } else if mouse.row >= vp.y.saturating_add(vp.height) {
                    state.scroll_down(1);
                }
            }
            if let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row) {
                state.transcript_selection = Some(update_drag_selection(state, sel, pt));
                return MouseEffect::Redraw;
            }
            MouseEffect::None
        }
        MouseEventKind::Up(MouseButton::Left) => {
            if state.overlay.is_some() {
                if let Some(mut sel) = state.screen_selection
                    && sel.dragging
                {
                    sel.dragging = false;
                    if sel.is_empty() {
                        state.screen_selection = None;
                        return MouseEffect::Redraw;
                    }
                    state.screen_selection = Some(sel);
                    return MouseEffect::CopyScreenSelection;
                }
                return MouseEffect::None;
            }
            if let Some(mut sel) = state.transcript_selection
                && sel.dragging
            {
                sel.dragging = false;
                if sel.is_empty() {
                    state.transcript_selection = None;
                    let hit = state
                        .transcript_hit_rows
                        .borrow()
                        .iter()
                        .find(|(row, _)| *row == mouse.row)
                        .map(|(_, action)| action.clone());
                    if let Some(action) = hit {
                        match action {
                            crate::state::TranscriptRowAction::ToggleTurnFold(turn_idx) => {
                                state.toggle_turn_fold(turn_idx);
                            }
                            crate::state::TranscriptRowAction::ToggleToolExpand(call_id) => {
                                state.toggle_tool_call_expanded(&call_id);
                            }
                            crate::state::TranscriptRowAction::ToggleActivityGroup(start) => {
                                state.toggle_activity_group(start);
                            }
                        }
                    }
                    return MouseEffect::Redraw;
                }
                state.transcript_selection = Some(sel);
                if let Some(text) = crate::ui::extract_transcript_selection(state, sel) {
                    return MouseEffect::CopyText {
                        label: "selection".into(),
                        text,
                    };
                }
                return MouseEffect::Redraw;
            }
            MouseEffect::None
        }
        _ => MouseEffect::None,
    }
}
