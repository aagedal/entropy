//! Keyboard and paste handling for modal overlays.

use std::collections::HashSet;
use std::sync::atomic::Ordering;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use entropy::git;
use tokio::sync::mpsc;

use crate::connect::ConnectionSpec;
use crate::state::{
    AgentDetailView, AppState, CommandAction, CommandDetailView, Overlay, PaletteEntry,
    PaletteTarget, TuiEvent, filtered_models, filtered_providers,
};
use crate::{spawn_git_probe, spawn_model_refresh};

use super::actions::{
    cancel_all_active_subagents, dispatch_action, spawn_session_search, spawn_stats_refresh,
};
use super::{
    AltShortcut, LoopEffect, is_ctrl_shortcut, is_text_char_modifiers, match_alt_shortcut_with,
    pop_filter_word, pop_grapheme,
};

pub(super) fn handle_overlay_key(
    state: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    let Some(mut overlay) = state.overlay.take() else {
        return LoopEffect::None;
    };
    state.screen_selection = None;

    // Handle `Esc` carefully: inside Diff opened from Agents return to Agents; inside AgentDetailView
    // return to list; inside filterable modals clear filter first.
    if key.code == KeyCode::Esc {
        match &mut overlay {
            Overlay::Diff { return_to, .. } => {
                state.diff_cache.borrow_mut().clear();
                if let Some(prev) = return_to.take() {
                    state.overlay = Some(*prev);
                } else {
                    state.overlay_scroll = 0;
                }
                return LoopEffect::None;
            }
            Overlay::Agents { selected, detail } if detail.is_some() => {
                if let Some(view) = detail.take() {
                    *selected = view
                        .resolve_index(&state.subagent_order)
                        .unwrap_or(*selected)
                        .min(state.subagent_order.len().saturating_sub(1));
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Commands { selected, detail }
                if detail.as_ref().is_some_and(|v| v.return_to_list) =>
            {
                if let Some(view) = detail.take() {
                    let items = state.command_summaries();
                    *selected = items
                        .iter()
                        .position(|i| i.id == view.id)
                        .unwrap_or(0);
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Skills { detail_scroll, .. } if detail_scroll.is_some() => {
                *detail_scroll = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Tools { inspect, .. } if inspect.is_some() => {
                *inspect = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Providers {
                endpoint_editor, ..
            } if endpoint_editor.is_some() => {
                let return_to_picker = endpoint_editor
                    .as_ref()
                    .is_some_and(|e| e.return_to_picker);
                *endpoint_editor = None;
                if return_to_picker {
                    state.overlay = Some(overlay);
                }
                return LoopEffect::None;
            }
            Overlay::Sessions { .. } if state.confirm_delete_session.is_some() => {
                state.confirm_delete_session = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Threads { confirm_action, .. } if confirm_action.is_some() => {
                *confirm_action = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Mcp(mcp) if mcp.add_form.is_some() => {
                mcp.add_form = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Mcp(mcp) if mcp.detail.is_some() => {
                if let Some(detail) = mcp.detail.as_mut() {
                    if detail.filtering {
                        detail.filtering = false;
                    } else if !detail.filter.is_empty() {
                        detail.filter.clear();
                        detail.selected_tool = 0;
                    } else {
                        mcp.detail = None;
                    }
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Mcp(mcp) if mcp.confirm_delete.is_some() => {
                mcp.confirm_delete = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Providers {
                confirm_delete_profile,
                ..
            } if confirm_delete_profile.is_some() => {
                *confirm_delete_profile = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Providers { api_key_prompt, .. } if api_key_prompt.is_some() => {
                *api_key_prompt = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Stats { cost_prompt, .. } if cost_prompt.is_some() => {
                *cost_prompt = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Models { filter, selected, .. }
            | Overlay::Sessions { filter, selected, .. }
            | Overlay::Providers { filter, selected, .. }
            | Overlay::Copy { filter, selected, .. }
                if !filter.is_empty() =>
            {
                filter.clear();
                *selected = 0;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Search {
                query,
                hits,
                selected,
                searching,
            } if !query.is_empty() => {
                query.clear();
                hits.clear();
                *selected = 0;
                *searching = false;
                state.search_seq = state.search_seq.wrapping_add(1);
                state
                    .search_cancel_gen
                    .store(state.search_seq, Ordering::Release);
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::HistorySearch { query, selected } if !query.is_empty() => {
                query.clear();
                *selected = 0;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Palette(palette) if !palette.filter.is_empty() => {
                palette.filter.clear();
                palette.selected = 0;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Settings(st) if st.input.is_some() || !st.filter.is_empty() => {
                if st.input.is_some() {
                    st.input = None;
                } else {
                    st.filter.clear();
                    st.selected = 0;
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::TrustWorkspace => {
                state.overlay_scroll = 0;
                state.screen_selection = None;
                state.decline_workspace_trust();
                return LoopEffect::None;
            }
            Overlay::Themes {
                original_theme,
                original_palette,
                ..
            } => {
                crate::ui::apply_live_theme(original_theme.clone(), *original_palette);
                state.overlay_scroll = 0;
                state.screen_selection = None;
                return LoopEffect::None;
            }
            Overlay::ThemeEditor(editor) => {
                match editor.handle_key(key) {
                    crate::ui::ThemeEditorOutcome::Continue => {
                        state.overlay = Some(overlay);
                    }
                    crate::ui::ThemeEditorOutcome::Cancel { return_to_picker } => {
                        state.overlay_scroll = 0;
                        state.screen_selection = None;
                        if return_to_picker {
                            state.open_themes_overlay();
                        }
                    }
                    crate::ui::ThemeEditorOutcome::Saved { slug, label } => {
                        let _ = state.commit_theme_selection(&slug);
                        state.set_toast(format!("Saved & applied theme `{label}` (`{slug}`)."));
                        state.overlay_scroll = 0;
                        state.screen_selection = None;
                    }
                }
                return LoopEffect::None;
            }
            Overlay::Search { .. } => {
                state.search_seq = state.search_seq.wrapping_add(1);
                state
                    .search_cancel_gen
                    .store(state.search_seq, Ordering::Release);
                state.overlay_scroll = 0;
                state.screen_selection = None;
                return LoopEffect::None;
            }
            _ => {
                state.confirm_delete_session = None;
                state.pending_minimal_save = None;
                state.overlay_scroll = 0;
                state.screen_selection = None;
                return LoopEffect::None;
            }
        }
    }

    let no_ctrl_alt = !key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);

    match &mut overlay {
        Overlay::Help => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Up => {
                    state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    state.overlay_scroll = state.overlay_scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => state.overlay_scroll = 0,
                KeyCode::Char('G') if no_ctrl_alt => state.overlay_scroll = max_scroll,
                KeyCode::Enter => {
                    state.overlay_scroll = 0;
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    state.overlay_scroll = 0;
                    return LoopEffect::None;
                }
                KeyCode::F(1) => {
                    state.overlay_scroll = 0;
                    state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
                    return LoopEffect::None;
                }
                KeyCode::Char('?') if no_ctrl_alt => {
                    state.overlay_scroll = 0;
                    state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Mcp(mcp) => {
            if let Some(form) = mcp.add_form.as_mut() {
                // Inline "Add MCP Server" form.
                if is_ctrl_shortcut(key.modifiers) && key.code == KeyCode::Char('s') {
                    let form_clone = form.clone();
                    match state.add_mcp_server_from_form(&form_clone, false) {
                        Ok(added_name) => {
                            mcp.draft_enabled.insert(added_name.clone(), true);
                            mcp.draft_trust_ro.insert(added_name.clone(), false);
                            mcp.draft_disabled_tools.entry(added_name.clone()).or_default();
                            let names = state.mcp_overlay_server_names();
                            if let Some(pos) = names.iter().position(|n| n == &added_name) {
                                mcp.selected = pos;
                            }
                            mcp.add_form = None;
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        Err(err) => {
                            form.error = Some(err);
                        }
                    }
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                }
                match key.code {
                    KeyCode::Tab | KeyCode::Down => {
                        form.field = (form.field + 1) % form.field_count();
                        form.error = None;
                    }
                    KeyCode::BackTab | KeyCode::Up => {
                        let n = form.field_count();
                        form.field = if form.field == 0 { n - 1 } else { form.field - 1 };
                        form.error = None;
                    }
                    KeyCode::Char(' ') | KeyCode::Left | KeyCode::Right if form.field == 1 => {
                        form.is_http = !form.is_http;
                        if form.field >= form.field_count() {
                            form.field = 0;
                        }
                        form.error = None;
                    }
                    KeyCode::Char('h' | 'l') if form.field == 1 && no_ctrl_alt => {
                        form.is_http = !form.is_http;
                        form.error = None;
                    }
                    KeyCode::Enter => {
                        let form_clone = form.clone();
                        match state.add_mcp_server_from_form(&form_clone, true) {
                            Ok(added_name) => {
                                mcp.draft_enabled.insert(added_name.clone(), true);
                                mcp.draft_trust_ro.insert(added_name.clone(), false);
                                mcp.draft_disabled_tools.entry(added_name.clone()).or_default();
                                let names = state.mcp_overlay_server_names();
                                if let Some(pos) = names.iter().position(|n| n == &added_name) {
                                    mcp.selected = pos;
                                }
                                mcp.add_form = None;
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            Err(err) => {
                                form.error = Some(err);
                            }
                        }
                    }
                    KeyCode::Backspace => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            pop_grapheme(buf);
                            form.error = None;
                        }
                    }
                    KeyCode::Char('u') if is_ctrl_shortcut(key.modifiers) => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            buf.clear();
                            form.error = None;
                        }
                    }
                    KeyCode::Char('w') if is_ctrl_shortcut(key.modifiers) => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            pop_filter_word(buf);
                            form.error = None;
                        }
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            buf.push(ch);
                            form.error = None;
                        }
                    }
                    _ => {}
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }

            // Server detail & per-tool inspector view inside `/mcp`.
            if mcp.detail.is_some() {
                let server_name = mcp.detail.as_ref().unwrap().server_name.clone();
                let is_filtering = mcp.detail.as_ref().unwrap().filtering;
                if is_filtering {
                    if let Some(detail) = mcp.detail.as_mut() {
                        match key.code {
                            KeyCode::Enter | KeyCode::Down | KeyCode::Up => {
                                detail.filtering = false;
                            }
                            KeyCode::Backspace => {
                                pop_grapheme(&mut detail.filter);
                                detail.selected_tool = 0;
                            }
                            KeyCode::Char('u') if is_ctrl_shortcut(key.modifiers) => {
                                detail.filter.clear();
                                detail.selected_tool = 0;
                            }
                            KeyCode::Char('w') if is_ctrl_shortcut(key.modifiers) => {
                                pop_filter_word(&mut detail.filter);
                                detail.selected_tool = 0;
                            }
                            KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                                detail.filter.push(ch);
                                detail.selected_tool = 0;
                            }
                            _ => {}
                        }
                    }
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                }

                let cur_sub_tab = mcp.detail.as_ref().unwrap().sub_tab;
                let cur_filter = mcp.detail.as_ref().unwrap().filter.clone();
                let filtered_tools = if cur_sub_tab == 0 {
                    state.mcp_filtered_server_tools(&server_name, &cur_filter)
                } else {
                    Vec::new()
                };
                let tool_total = filtered_tools.len();
                if let Some(detail) = mcp.detail.as_mut()
                    && detail.selected_tool >= tool_total
                    && tool_total > 0
                {
                    detail.selected_tool = tool_total - 1;
                }

                if no_ctrl_alt {
                    match key.code {
                        KeyCode::Char('q' | 'Q') | KeyCode::Backspace => {
                            mcp.detail = None;
                        }
                        KeyCode::Char('1') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = 0;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Char('2') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = 1;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Char('3') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = 2;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = (d.sub_tab + 1) % 3;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = if d.sub_tab == 0 { 2 } else { d.sub_tab - 1 };
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Char('/') if cur_sub_tab == 0 => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.filtering = true;
                            }
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                if d.sub_tab == 0 {
                                    if tool_total > 0 {
                                        d.selected_tool = if d.selected_tool == 0 {
                                            tool_total - 1
                                        } else {
                                            d.selected_tool - 1
                                        };
                                    }
                                } else {
                                    let max_scroll = state.overlay_max_scroll.get();
                                    d.scroll = d.scroll.min(max_scroll).saturating_sub(1);
                                }
                            }
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                if d.sub_tab == 0 {
                                    if tool_total > 0 {
                                        d.selected_tool = if d.selected_tool + 1 >= tool_total {
                                            0
                                        } else {
                                            d.selected_tool + 1
                                        };
                                    }
                                } else {
                                    let max_scroll = state.overlay_max_scroll.get();
                                    d.scroll = d.scroll.saturating_add(1).min(max_scroll);
                                }
                            }
                        }
                        KeyCode::PageUp if cur_sub_tab != 0 => {
                            if let Some(d) = mcp.detail.as_mut() {
                                let max_scroll = state.overlay_max_scroll.get();
                                d.scroll = d.scroll.min(max_scroll).saturating_sub(10);
                            }
                        }
                        KeyCode::PageDown if cur_sub_tab != 0 => {
                            if let Some(d) = mcp.detail.as_mut() {
                                let max_scroll = state.overlay_max_scroll.get();
                                d.scroll = d.scroll.saturating_add(10).min(max_scroll);
                            }
                        }
                        KeyCode::Char(' ') if cur_sub_tab == 0 => {
                            if let Some(d) = mcp.detail.as_ref()
                                && let Some(tool) = filtered_tools.get(d.selected_tool)
                            {
                                if !state.config.mcp.contains_key(&server_name) {
                                    state.set_warn_toast("Server is not editable in active config.");
                                } else {
                                    let set = mcp
                                        .draft_disabled_tools
                                        .entry(server_name.clone())
                                        .or_default();
                                    let already_disabled = set.remove(&tool.remote_name)
                                        | set.remove(&tool.qualified_name);
                                    if !already_disabled {
                                        set.insert(tool.remote_name.clone());
                                    }
                                }
                            }
                        }
                        KeyCode::Char('a' | 'A') if cur_sub_tab == 0 => {
                            if !state.config.mcp.contains_key(&server_name) {
                                state.set_warn_toast("Server is not editable in active config.");
                            } else if !filtered_tools.is_empty() {
                                let set = mcp
                                    .draft_disabled_tools
                                    .entry(server_name.clone())
                                    .or_default();
                                for tool in &filtered_tools {
                                    set.remove(&tool.remote_name);
                                    set.remove(&tool.qualified_name);
                                }
                                state.set_info_toast(format!(
                                    "Enabled {} tool(s) on `{server_name}` (Enter to apply · s to save).",
                                    filtered_tools.len()
                                ));
                            }
                        }
                        KeyCode::Char('n' | 'N') if cur_sub_tab == 0 => {
                            if !state.config.mcp.contains_key(&server_name) {
                                state.set_warn_toast("Server is not editable in active config.");
                            } else if !filtered_tools.is_empty() {
                                let set = mcp
                                    .draft_disabled_tools
                                    .entry(server_name.clone())
                                    .or_default();
                                for tool in &filtered_tools {
                                    set.insert(tool.remote_name.clone());
                                }
                                state.set_info_toast(format!(
                                    "Disabled {} tool(s) on `{server_name}` (Enter to apply · s to save).",
                                    filtered_tools.len()
                                ));
                            }
                        }
                        KeyCode::Char('t' | 'T') => {
                            if let Some(cfg) = state.config.mcp.get(&server_name) {
                                let cur = mcp
                                    .draft_trust_ro
                                    .get(&server_name)
                                    .copied()
                                    .unwrap_or(cfg.trust_readonly_hints);
                                mcp.draft_trust_ro.insert(server_name.clone(), !cur);
                            }
                        }
                        KeyCode::Char('r' | 'R') => {
                            if state.mcp_draft_has_changes(mcp) {
                                let _ = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    false,
                                );
                            }
                            crate::spawn_mcp_connect_with_pending(state, tx);
                            state.set_info_toast("Reconnecting MCP servers…");
                        }
                        KeyCode::Char('o' | 'O') => {
                            if state.config.mcp.get(&server_name).is_some_and(|c| c.is_http()) {
                                state.overlay_scroll = 0;
                                state.push_notice(
                                    format!(
                                        "Starting OAuth 2.0 PKCE login for MCP server `{server_name}`…"
                                    ),
                                    false,
                                );
                                return dispatch_action(
                                    state,
                                    CommandAction::McpAuth {
                                        server: server_name,
                                    },
                                    tx,
                                );
                            } else {
                                state.set_warn_toast(format!(
                                    "`{server_name}` is a stdio server (OAuth applies to HTTP servers only)."
                                ));
                            }
                        }
                        KeyCode::Enter => {
                            if state.mcp_draft_has_changes(mcp) {
                                let reconnect = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    false,
                                );
                                if reconnect {
                                    crate::spawn_mcp_connect_with_pending(state, tx);
                                }
                            }
                            mcp.detail = None;
                        }
                        KeyCode::Char('s' | 'S') => {
                            if state.mcp_draft_has_changes(mcp) {
                                let reconnect = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    true,
                                );
                                if reconnect {
                                    crate::spawn_mcp_connect_with_pending(state, tx);
                                }
                                mcp.detail = None;
                            } else {
                                state.set_info_toast("No pending MCP changes to save.");
                            }
                        }
                        _ => {}
                    }
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }

            let server_names = state.mcp_overlay_server_names();
            let total = server_names.len();
            if mcp.selected >= total && total > 0 {
                mcp.selected = total - 1;
            }
            let selected_name = server_names.get(mcp.selected).cloned();

            // `Ctrl+D` deletes the selected server (two-press confirm, matching `/provider`).
            if is_ctrl_shortcut(key.modifiers) && key.code == KeyCode::Char('d') && mcp.tab == 0 {
                if let Some(name) = selected_name.as_deref() {
                    if !state.config.mcp.contains_key(name) {
                        state.set_warn_toast(format!("`{name}` is not editable in config."));
                    } else if mcp.confirm_delete.as_deref() == Some(name) {
                        mcp.confirm_delete = None;
                        match state.remove_mcp_server(name) {
                            Ok(()) => {
                                mcp.draft_enabled.remove(name);
                                mcp.draft_trust_ro.remove(name);
                                mcp.draft_disabled_tools.remove(name);
                                let new_len = state.mcp_overlay_server_names().len();
                                if mcp.selected >= new_len && new_len > 0 {
                                    mcp.selected = new_len - 1;
                                }
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            Err(err) => state.set_warn_toast(err),
                        }
                    } else {
                        mcp.confirm_delete = Some(name.to_string());
                        state.set_warn_toast(format!(
                            "Press x or Ctrl+D again to remove MCP server `{name}` (Esc cancels)."
                        ));
                    }
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }

            if no_ctrl_alt {
                match key.code {
                    KeyCode::Char('1') => {
                        mcp.tab = 0;
                        mcp.confirm_delete = None;
                        state.overlay_scroll = 0;
                    }
                    KeyCode::Char('2') => {
                        mcp.tab = 1;
                        mcp.confirm_delete = None;
                        state.overlay_scroll = 0;
                    }
                    KeyCode::Tab | KeyCode::BackTab => {
                        mcp.tab = if mcp.tab == 0 { 1 } else { 0 };
                        mcp.confirm_delete = None;
                        state.overlay_scroll = 0;
                    }
                    KeyCode::Left | KeyCode::Char('h') => {
                        if mcp.tab != 0 {
                            mcp.tab = 0;
                            mcp.confirm_delete = None;
                            state.overlay_scroll = 0;
                        }
                    }
                    KeyCode::Right | KeyCode::Char('l' | 'd' | 'D' | 'i' | 'I') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name {
                            mcp.detail = Some(crate::state::McpServerDetailView {
                                server_name: name,
                                ..Default::default()
                            });
                        }
                    }
                    KeyCode::Char('e' | 'E') => {
                        state.overlay_scroll = 0;
                        return LoopEffect::EditConfig;
                    }
                    KeyCode::Char('q' | 'Q') => {
                        state.overlay_scroll = 0;
                        return LoopEffect::None;
                    }
                    KeyCode::Char('a' | 'A') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        mcp.add_form = Some(crate::state::McpAddForm::new());
                    }
                    KeyCode::Char('m' | 'M') if mcp.tab == 0 => {
                        if state.enable_global_mcp_tool() {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                    }
                    KeyCode::Char('r' | 'R') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if state.mcp_draft_has_changes(mcp) {
                            let _ = state.apply_mcp_draft(
                                &mcp.draft_enabled,
                                &mcp.draft_trust_ro,
                                &mcp.draft_disabled_tools,
                                false,
                            );
                        }
                        crate::spawn_mcp_connect_with_pending(state, tx);
                        state.set_info_toast("Reconnecting MCP servers…");
                    }
                    KeyCode::Char('o' | 'O') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name {
                            if state.config.mcp.get(&name).is_some_and(|c| c.is_http()) {
                                state.overlay_scroll = 0;
                                state.push_notice(
                                    format!("Starting OAuth 2.0 PKCE login for MCP server `{name}`…"),
                                    false,
                                );
                                return dispatch_action(
                                    state,
                                    CommandAction::McpAuth { server: name },
                                    tx,
                                );
                            } else {
                                state.set_warn_toast(format!(
                                    "`{name}` is a stdio server (OAuth applies to HTTP servers only)."
                                ));
                            }
                        }
                    }
                    KeyCode::Char('x' | 'X') | KeyCode::Delete if mcp.tab == 0 => {
                        if let Some(name) = selected_name.as_deref() {
                            if !state.config.mcp.contains_key(name) {
                                state.set_warn_toast(format!("`{name}` is not editable in config."));
                            } else if mcp.confirm_delete.as_deref() == Some(name) {
                                mcp.confirm_delete = None;
                                match state.remove_mcp_server(name) {
                                    Ok(()) => {
                                        mcp.draft_enabled.remove(name);
                                        mcp.draft_trust_ro.remove(name);
                                        mcp.draft_disabled_tools.remove(name);
                                        let new_len = state.mcp_overlay_server_names().len();
                                        if mcp.selected >= new_len && new_len > 0 {
                                            mcp.selected = new_len - 1;
                                        }
                                        crate::spawn_mcp_connect_with_pending(state, tx);
                                    }
                                    Err(err) => state.set_warn_toast(err),
                                }
                            } else {
                                mcp.confirm_delete = Some(name.to_string());
                                state.set_warn_toast(format!(
                                    "Press x again to remove MCP server `{name}` (Esc cancels)."
                                ));
                            }
                        }
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        mcp.confirm_delete = None;
                        if mcp.tab == 0 {
                            if total > 0 {
                                mcp.selected = if mcp.selected == 0 {
                                    total - 1
                                } else {
                                    mcp.selected - 1
                                };
                            }
                        } else {
                            let max_scroll = state.overlay_max_scroll.get();
                            state.overlay_scroll =
                                state.overlay_scroll.min(max_scroll).saturating_sub(1);
                        }
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        mcp.confirm_delete = None;
                        if mcp.tab == 0 {
                            if total > 0 {
                                mcp.selected = if mcp.selected + 1 >= total {
                                    0
                                } else {
                                    mcp.selected + 1
                                };
                            }
                        } else {
                            let max_scroll = state.overlay_max_scroll.get();
                            state.overlay_scroll =
                                state.overlay_scroll.saturating_add(1).min(max_scroll);
                        }
                    }
                    KeyCode::PageUp if mcp.tab == 1 => {
                        let max_scroll = state.overlay_max_scroll.get();
                        state.overlay_scroll =
                            state.overlay_scroll.min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown if mcp.tab == 1 => {
                        let max_scroll = state.overlay_max_scroll.get();
                        state.overlay_scroll =
                            state.overlay_scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Char(' ') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name {
                            if let Some(cfg) = state.config.mcp.get(&name) {
                                let cur = mcp
                                    .draft_enabled
                                    .get(&name)
                                    .copied()
                                    .unwrap_or(cfg.enabled);
                                mcp.draft_enabled.insert(name, !cur);
                            } else {
                                state.set_warn_toast("Server is not in active config.");
                            }
                        }
                    }
                    KeyCode::Char('t' | 'T') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name
                            && let Some(cfg) = state.config.mcp.get(&name)
                        {
                            let cur = mcp
                                .draft_trust_ro
                                .get(&name)
                                .copied()
                                .unwrap_or(cfg.trust_readonly_hints);
                            mcp.draft_trust_ro.insert(name, !cur);
                        }
                    }
                    KeyCode::Enter => {
                        if mcp.tab == 0 {
                            if state.mcp_draft_has_changes(mcp) {
                                let reconnect = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    false,
                                );
                                if reconnect {
                                    crate::spawn_mcp_connect_with_pending(state, tx);
                                }
                                state.overlay_scroll = 0;
                                return LoopEffect::None;
                            }
                            if let Some(name) = selected_name {
                                mcp.detail = Some(crate::state::McpServerDetailView {
                                    server_name: name,
                                    ..Default::default()
                                });
                                state.overlay = Some(overlay);
                                return LoopEffect::None;
                            }
                        }
                        state.overlay_scroll = 0;
                        return LoopEffect::None;
                    }
                    KeyCode::Char('s' | 'S') if mcp.tab == 0 => {
                        if state.mcp_draft_has_changes(mcp) {
                            let reconnect = state.apply_mcp_draft(
                                &mcp.draft_enabled,
                                &mcp.draft_trust_ro,
                                &mcp.draft_disabled_tools,
                                true,
                            );
                            if reconnect {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            state.overlay_scroll = 0;
                            return LoopEffect::None;
                        } else {
                            state.set_info_toast("No pending MCP changes to save.");
                        }
                    }
                    _ => {}
                }
            }
        }
        Overlay::TrustWorkspace => {
            let max_scroll = state.overlay_max_scroll.get();
            if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::PageUp => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Char('y') | KeyCode::Char('Y') => {
                        state.overlay_scroll = 0;
                        let action = state.approve_workspace_trust(true);
                        return dispatch_action(state, action, tx);
                    }
                    KeyCode::Char('o') | KeyCode::Char('O') => {
                        state.overlay_scroll = 0;
                        let action = state.approve_workspace_trust(false);
                        return dispatch_action(state, action, tx);
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Char('q') => {
                        state.overlay_scroll = 0;
                        state.decline_workspace_trust();
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Tools {
            draft,
            selected,
            inspect,
            read_only,
        } => {
            if *read_only {
                let ext_entries = state.external_tools_snapshot();
                let total = ext_entries.len();
                if *selected >= total && total > 0 {
                    *selected = total - 1;
                }
                if let Some(view) = inspect.as_mut() {
                    let max_scroll = state.overlay_max_scroll.get();
                    if key.modifiers.contains(KeyModifiers::CONTROL) {
                        match key.code {
                            KeyCode::Char('u') | KeyCode::Char('U') => {
                                view.scroll = view.scroll.min(max_scroll).saturating_sub(12);
                            }
                            KeyCode::Char('d') | KeyCode::Char('D') => {
                                view.scroll = view.scroll.saturating_add(12).min(max_scroll);
                            }
                            _ => {}
                        }
                    } else if no_ctrl_alt {
                        match key.code {
                            KeyCode::Up | KeyCode::Char('k') => {
                                view.scroll = view.scroll.min(max_scroll).saturating_sub(1);
                            }
                            KeyCode::Down | KeyCode::Char('j') => {
                                view.scroll = view.scroll.saturating_add(1).min(max_scroll);
                            }
                            KeyCode::PageUp => {
                                view.scroll = view.scroll.min(max_scroll).saturating_sub(12);
                            }
                            KeyCode::PageDown => {
                                view.scroll = view.scroll.saturating_add(12).min(max_scroll);
                            }
                            KeyCode::Home | KeyCode::Char('g') => {
                                view.scroll = 0;
                            }
                            KeyCode::End | KeyCode::Char('G') => {
                                view.scroll = max_scroll;
                            }
                            KeyCode::Char('[') | KeyCode::Left | KeyCode::Char('h') if total > 0 => {
                                *selected = if *selected == 0 {
                                    total - 1
                                } else {
                                    *selected - 1
                                };
                                view.scroll = 0;
                            }
                            KeyCode::Char(']') | KeyCode::Right | KeyCode::Char('l') if total > 0 => {
                                *selected = if *selected + 1 >= total {
                                    0
                                } else {
                                    *selected + 1
                                };
                                view.scroll = 0;
                            }
                            KeyCode::Char('c') | KeyCode::Char('y') => {
                                if let Some(entry) = ext_entries.get(*selected) {
                                    let mut parts = Vec::new();
                                    if let Some(inst) = &entry.info.instructions {
                                        parts.push(inst.clone());
                                    }
                                    if let Some(schema) = &entry.info.input_schema
                                        && let Ok(pretty) = serde_json::to_string_pretty(schema)
                                    {
                                        parts.push(pretty);
                                    }
                                    let text = parts.join("\n\n");
                                    if text.is_empty() {
                                        state.set_warn_toast(format!(
                                            "No instructions or schema to copy for `{}`.",
                                            entry.info.name
                                        ));
                                    } else {
                                        let label = format!("{} instructions", entry.info.name);
                                        state.overlay = Some(overlay);
                                        return LoopEffect::CopyText { label, text };
                                    }
                                }
                            }
                            KeyCode::Backspace | KeyCode::Char('i') | KeyCode::Char('q') => {
                                *inspect = None;
                            }
                            KeyCode::Char(' ') => {
                                state.set_info_toast(format!(
                                    "Read-only mode: tools are managed by {}.",
                                    state.connection.source_label
                                ));
                            }
                            _ => {}
                        }
                    }
                } else if no_ctrl_alt {
                    match key.code {
                        KeyCode::Up | KeyCode::Char('k') if total > 0 => {
                            *selected = if *selected == 0 {
                                total - 1
                            } else {
                                *selected - 1
                            };
                        }
                        KeyCode::Down | KeyCode::Char('j') if total > 0 => {
                            *selected = if *selected + 1 >= total {
                                0
                            } else {
                                *selected + 1
                            };
                        }
                        KeyCode::Enter | KeyCode::Char('i') | KeyCode::Char('v') if total > 0 => {
                            *inspect = Some(crate::state::ToolInspectState {
                                scroll: 0,
                                show_canonical: false,
                            });
                        }
                        KeyCode::Char('r') | KeyCode::Char('R') => {
                            state.set_info_toast(format!(
                                "Probing tools from {}…",
                                state.connection.source_label
                            ));
                            state.overlay = Some(overlay);
                            return dispatch_action(
                                state,
                                CommandAction::RefreshExternalTools,
                                tx,
                            );
                        }
                        KeyCode::Char(' ')
                        | KeyCode::Char('1'..='6')
                        | KeyCode::Char('m' | 'M' | 'p' | 'P' | 's' | 'S') => {
                            state.set_info_toast(format!(
                                "Read-only mode: tools are managed by {}.",
                                state.connection.source_label
                            ));
                        }
                        KeyCode::Char('q') => {
                            return LoopEffect::None;
                        }
                        _ => {}
                    }
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            use entropy::{ToolId, ToolPreset};
            let total = ToolId::ALL.len();
            if let Some(view) = inspect.as_mut() {
                let max_scroll = state.overlay_max_scroll.get();
                if key.modifiers.contains(KeyModifiers::CONTROL) {
                    match key.code {
                        KeyCode::Char('u') | KeyCode::Char('U') => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(12);
                        }
                        KeyCode::Char('d') | KeyCode::Char('D') => {
                            view.scroll = view.scroll.saturating_add(12).min(max_scroll);
                        }
                        _ => {}
                    }
                } else if no_ctrl_alt {
                    match key.code {
                        KeyCode::Up | KeyCode::Char('k') => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            view.scroll = view.scroll.saturating_add(1).min(max_scroll);
                        }
                        KeyCode::PageUp => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(12);
                        }
                        KeyCode::PageDown => {
                            view.scroll = view.scroll.saturating_add(12).min(max_scroll);
                        }
                        KeyCode::Home | KeyCode::Char('g') => {
                            view.scroll = 0;
                        }
                        KeyCode::End | KeyCode::Char('G') => {
                            view.scroll = max_scroll;
                        }
                        KeyCode::Char('[') | KeyCode::Left | KeyCode::Char('h') => {
                            *selected = if *selected == 0 {
                                total.saturating_sub(1)
                            } else {
                                *selected - 1
                            };
                            view.scroll = 0;
                        }
                        KeyCode::Char(']') | KeyCode::Right | KeyCode::Char('l') => {
                            *selected = if *selected + 1 >= total {
                                0
                            } else {
                                *selected + 1
                            };
                            view.scroll = 0;
                        }
                        KeyCode::Char('f') | KeyCode::Char('w') | KeyCode::Tab => {
                            view.show_canonical = !view.show_canonical;
                            view.scroll = 0;
                        }
                        KeyCode::Char(' ') => {
                            if let Some(&id) = ToolId::ALL.get(*selected) {
                                let hard_locked = match id {
                                    ToolId::Write | ToolId::Edit | ToolId::ApplyPatch => {
                                        !state.build_capabilities.edits
                                    }
                                    ToolId::Bash => !state.build_capabilities.bash,
                                    ToolId::Subagent | ToolId::Swarm => {
                                        !state.build_capabilities.subagents
                                    }
                                    _ => false,
                                };
                                if hard_locked {
                                    state.set_warn_toast(format!(
                                        "`{}` is disabled by CLI capability flags.",
                                        id.as_str()
                                    ));
                                } else {
                                    let now_on = draft.toggle(id);
                                    if id == ToolId::Swarm && now_on && !draft.subagent {
                                        draft.subagent = true;
                                    }
                                }
                            }
                        }
                        KeyCode::Char('c') | KeyCode::Char('y') => {
                            if let Some(&id) = ToolId::ALL.get(*selected) {
                                let info = state.inspect_tool_payload(*draft, id);
                                let text = info.pretty_json(view.show_canonical);
                                if text.is_empty() {
                                    state.set_warn_toast(format!(
                                        "No JSON payload to copy for `{}`.",
                                        id.as_str()
                                    ));
                                } else {
                                    let fmt_label = if view.show_canonical {
                                        "canonical"
                                    } else {
                                        info.wire.label()
                                    };
                                    state.overlay = Some(overlay);
                                    return LoopEffect::CopyText {
                                        label: format!("{} ({fmt_label}) schema", id.as_str()),
                                        text,
                                    };
                                }
                            }
                        }
                        KeyCode::Backspace | KeyCode::Char('i') | KeyCode::Char('q') => {
                            *inspect = None;
                        }
                        _ => {}
                    }
                }
            } else if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        *selected = if *selected == 0 {
                            total.saturating_sub(1)
                        } else {
                            *selected - 1
                        };
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        *selected = if *selected + 1 >= total {
                            0
                        } else {
                            *selected + 1
                        };
                    }
                    KeyCode::Char('i') | KeyCode::Char('v') => {
                        *inspect = Some(crate::state::ToolInspectState {
                            scroll: 0,
                            show_canonical: false,
                        });
                    }
                    KeyCode::Char(' ') => {
                        if let Some(&id) = ToolId::ALL.get(*selected) {
                            let hard_locked = match id {
                                ToolId::Write | ToolId::Edit | ToolId::ApplyPatch => {
                                    !state.build_capabilities.edits
                                }
                                ToolId::Bash => !state.build_capabilities.bash,
                                ToolId::Subagent | ToolId::Swarm => {
                                    !state.build_capabilities.subagents
                                }
                                _ => false,
                            };
                            if hard_locked {
                                state.set_warn_toast(format!(
                                    "`{}` is disabled by CLI capability flags.",
                                    id.as_str()
                                ));
                            } else {
                                let now_on = draft.toggle(id);
                                if id == ToolId::Swarm && now_on && !draft.subagent {
                                    draft.subagent = true;
                                }
                            }
                        }
                    }
                    KeyCode::Char('1') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::Default);
                    }
                    KeyCode::Char('2') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::Lean);
                    }
                    KeyCode::Char('3') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::Minimal);
                    }
                    KeyCode::Char('4') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::ReadOnly);
                    }
                    KeyCode::Char('5') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::ChatOnly);
                    }
                    KeyCode::Char('6') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::All);
                    }
                    KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
                        let next_preset = match draft.matching_preset() {
                            Some(ToolPreset::Default) => ToolPreset::Lean,
                            Some(ToolPreset::Lean) => ToolPreset::Minimal,
                            Some(ToolPreset::Minimal) => ToolPreset::ReadOnly,
                            Some(ToolPreset::ReadOnly) => ToolPreset::ChatOnly,
                            Some(ToolPreset::ChatOnly) => ToolPreset::All,
                            Some(ToolPreset::All) | None => ToolPreset::Default,
                        };
                        *draft = entropy::ToolSet::from_preset(next_preset);
                    }
                    KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => {
                        let prev_preset = match draft.matching_preset() {
                            Some(ToolPreset::Default) | None => ToolPreset::All,
                            Some(ToolPreset::Lean) => ToolPreset::Default,
                            Some(ToolPreset::Minimal) => ToolPreset::Lean,
                            Some(ToolPreset::ReadOnly) => ToolPreset::Minimal,
                            Some(ToolPreset::ChatOnly) => ToolPreset::ReadOnly,
                            Some(ToolPreset::All) => ToolPreset::ChatOnly,
                        };
                        *draft = entropy::ToolSet::from_preset(prev_preset);
                    }
                    KeyCode::Enter => {
                        let next = *draft;
                        let reconnect = state.apply_toolset_with_confirm(
                            next,
                            crate::state::ToolSaveTarget::SessionOnly,
                        );
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('m') | KeyCode::Char('M') => {
                        if state.connection.model.trim().is_empty() {
                            state.set_warn_toast("No active model selected.");
                        } else {
                            let next = *draft;
                            let reconnect = state.apply_toolset_with_confirm(
                                next,
                                crate::state::ToolSaveTarget::Model,
                            );
                            if reconnect {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Char('s') | KeyCode::Char('S') => {
                        let next = *draft;
                        let reconnect = state.apply_toolset_with_confirm(
                            next,
                            crate::state::ToolSaveTarget::Global,
                        );
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('p') | KeyCode::Char('P') => {
                        if state
                            .connection
                            .profile
                            .as_deref()
                            .is_none_or(|s| s.trim().is_empty())
                        {
                            state.set_warn_toast("No named profile active.");
                        } else {
                            let next = *draft;
                            let reconnect = state.apply_toolset_with_confirm(
                                next,
                                crate::state::ToolSaveTarget::Profile,
                            );
                            if reconnect {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Char('q') => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            } else if key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('s') | KeyCode::Char('S'))
            {
                let next = *draft;
                let reconnect = state
                    .apply_toolset_with_confirm(next, crate::state::ToolSaveTarget::Global);
                if reconnect {
                    crate::spawn_mcp_connect_with_pending(state, tx);
                }
                return LoopEffect::None;
            }
        }
        Overlay::WebToolsConfirm {
            pending_toolset,
            save_target,
            offline_sandbox,
        } => {
            let max_scroll = state.overlay_max_scroll.get();
            if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') if !*offline_sandbox => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Up => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::Char('s') | KeyCode::Char('S') if !*offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect = state.confirm_web_tools(true, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') if *offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect = state.confirm_web_tools(true, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('y') | KeyCode::Char('Y') if !*offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect =
                            state.confirm_web_tools(false, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('k') | KeyCode::Char('K') if *offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect =
                            state.confirm_web_tools(false, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('q') => {
                        state.overlay_scroll = 0;
                        state.push_notice("Cancelled web tool change.", false);
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::MinimalConfirm => {
            let max_scroll = state.overlay_max_scroll.get();
            if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::PageUp => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Char('y') | KeyCode::Char('Y') => {
                        state.overlay_scroll = 0;
                        let pending_save = state.pending_minimal_save.take();
                        state.enable_minimal_context(false);
                        if state.minimal_context {
                            if let Some(target) = pending_save {
                                state.persist_toolset_save(
                                    entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal),
                                    target,
                                );
                            }
                            if state.mcp_manager.is_some() || state.mcp_pending.is_some() {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('s') | KeyCode::Char('S') => {
                        state.overlay_scroll = 0;
                        let pending_save = state.pending_minimal_save.take();
                        state.enable_minimal_context(true);
                        if state.minimal_context {
                            if let Some(target) = pending_save {
                                state.persist_toolset_save(
                                    entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal),
                                    target,
                                );
                            }
                            if state.mcp_manager.is_some() || state.mcp_pending.is_some() {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Char('q') => {
                        state.overlay_scroll = 0;
                        state.pending_minimal_save = None;
                        state.push_notice("Cancelled — staying in standard mode.", false);
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Shortcuts { scroll } => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                KeyCode::Enter | KeyCode::F(1) => {
                    return LoopEffect::None;
                }
                KeyCode::Char('q' | '?') if no_ctrl_alt => {
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Entropy {
            anim_tick,
            remaining,
            fullscreen,
            paused,
        } => match key.code {
            KeyCode::Char(' ') if no_ctrl_alt => {
                if *remaining == Some(0) {
                    *anim_tick = 0;
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                    *paused = false;
                } else {
                    *paused = !*paused;
                }
            }
            KeyCode::Char('r' | 'R') if no_ctrl_alt => {
                *anim_tick = 0;
                *paused = false;
                if remaining.is_some() {
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                }
            }
            KeyCode::Enter => {
                *anim_tick = 0;
                *paused = false;
                if remaining.is_some() {
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                }
            }
            KeyCode::Char('f' | 'F') if no_ctrl_alt => {
                *fullscreen = !*fullscreen;
                *paused = false;
                if *fullscreen {
                    *remaining = None;
                } else {
                    *anim_tick = 0;
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                }
            }
            KeyCode::Char('q' | 'Q') if no_ctrl_alt => {
                return LoopEffect::None;
            }
            _ => {}
        },
        Overlay::Stats {
            summary,
            selected,
            cost_prompt,
            tab,
            range,
        } => {
            if let Some(prompt) = cost_prompt.as_mut() {
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('u') => {
                            prompt.input.clear();
                            prompt.error = None;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(&mut prompt.input);
                            prompt.error = None;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Backspace => {
                            pop_grapheme(&mut prompt.input);
                            prompt.error = None;
                        }
                        KeyCode::Enter => {
                            let model_name = prompt.model.clone();
                            let raw_input = prompt.input.clone();
                            match entropy::parse_custom_pricing_input(&raw_input) {
                                Ok(parsed_rate) => {
                                    state.set_custom_model_pricing(&model_name, parsed_rate);
                                    let refreshed = state.build_usage_stats_summary();
                                    let new_idx = refreshed
                                        .models
                                        .iter()
                                        .position(|m| m.record.model == model_name)
                                        .unwrap_or(0);
                                    **summary = refreshed;
                                    *selected = new_idx;
                                    *cost_prompt = None;
                                    if let Some(rate) = parsed_rate {
                                        state.set_toast(format!(
                                            "Saved rate for `{model_name}`: ${:.4} in / ${:.4} out per 1M.",
                                            rate.input_per_mtok, rate.output_per_mtok
                                        ));
                                    } else {
                                        state.set_info_toast(format!(
                                            "Cleared custom rate for `{model_name}`."
                                        ));
                                    }
                                }
                                Err(err) => {
                                    prompt.error = Some(err);
                                }
                            }
                        }
                        KeyCode::Char(c) if is_text_char_modifiers(key.modifiers) && !c.is_control() => {
                            prompt.input.push(c);
                            prompt.error = None;
                        }
                        _ => {}
                    }
                }
            } else {
                let len = summary.models.len();
                let models_tab = *tab == crate::state::StatsTab::Models;
                match key.code {
                    KeyCode::Tab | KeyCode::BackTab => {
                        *tab = tab.toggle();
                    }
                    KeyCode::Char('1') if no_ctrl_alt => {
                        *tab = crate::state::StatsTab::Overview;
                    }
                    KeyCode::Char('2') if no_ctrl_alt => {
                        *tab = crate::state::StatsTab::Models;
                    }
                    KeyCode::Char('d' | 'D') if no_ctrl_alt && !models_tab => {
                        *range = entropy::UsageRange::Day;
                    }
                    KeyCode::Char('w' | 'W') if no_ctrl_alt && !models_tab => {
                        *range = entropy::UsageRange::Week;
                    }
                    KeyCode::Char('m' | 'M') if no_ctrl_alt && !models_tab => {
                        *range = entropy::UsageRange::Month;
                    }
                    KeyCode::Right if !models_tab => {
                        *range = range.next();
                    }
                    KeyCode::Left if !models_tab => {
                        *range = range.prev();
                    }
                    // Model selection only applies to the Models tab.
                    KeyCode::Up
                    | KeyCode::Down
                    | KeyCode::PageUp
                    | KeyCode::PageDown
                    | KeyCode::Home
                    | KeyCode::End
                    | KeyCode::Char('k' | 'j' | 'g' | 'G')
                        if !models_tab => {}
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if len > 0 => {
                        *selected = (*selected + 1).min(len - 1);
                    }
                    KeyCode::Char('j') if no_ctrl_alt && len > 0 => {
                        *selected = (*selected + 1).min(len - 1);
                    }
                    KeyCode::PageUp => {
                        *selected = selected.saturating_sub(8);
                    }
                    KeyCode::PageDown if len > 0 => {
                        *selected = (*selected + 8).min(len - 1);
                    }
                    KeyCode::Home => {
                        *selected = 0;
                    }
                    KeyCode::Char('g') if no_ctrl_alt => {
                        *selected = 0;
                    }
                    KeyCode::End if len > 0 => {
                        *selected = len - 1;
                    }
                    KeyCode::Char('G') if no_ctrl_alt && len > 0 => {
                        *selected = len - 1;
                    }
                    KeyCode::Char('c' | 'C') if no_ctrl_alt && len > 0 => {
                        // The rate editor lives in the Models tab next to the selected model.
                        *tab = crate::state::StatsTab::Models;
                        let idx = (*selected).min(len - 1);
                        let item = &summary.models[idx];
                        let prefill = entropy::lookup_custom_pricing(
                            &state.config.model_pricing,
                            &item.record.model,
                        )
                        .map(|p| {
                            if (p.input_per_mtok - p.output_per_mtok).abs() < 1e-9 {
                                format!("{}", p.input_per_mtok)
                            } else {
                                format!("{} / {}", p.input_per_mtok, p.output_per_mtok)
                            }
                        })
                        .unwrap_or_default();
                        *cost_prompt = Some(crate::state::StatsCostPrompt {
                            model: item.record.model.clone(),
                            is_local: item.record.is_local,
                            input: prefill,
                            error: None,
                        });
                    }
                    KeyCode::Char('e' | 'E') if no_ctrl_alt => {
                        match state.export_usage_stats(
                            summary,
                            entropy::StatsExportFormat::Json,
                            None,
                        ) {
                            Ok(dest) => {
                                state.set_toast(format!("Exported JSON stats to {}", dest.display()));
                            }
                            Err(err) => {
                                state.set_error_toast(format!("JSON export failed: {err}"));
                            }
                        }
                    }
                    KeyCode::Char('v' | 'V') if no_ctrl_alt => {
                        match state.export_usage_stats(
                            summary,
                            entropy::StatsExportFormat::Csv,
                            None,
                        ) {
                            Ok(dest) => {
                                state.set_toast(format!("Exported CSV stats to {}", dest.display()));
                            }
                            Err(err) => {
                                state.set_error_toast(format!("CSV export failed: {err}"));
                            }
                        }
                    }
                    KeyCode::Char('r' | 'R') if no_ctrl_alt => {
                        spawn_stats_refresh(state, tx);
                        state.set_toast("Refreshing token stats…");
                    }
                    KeyCode::Char('q' | 'Q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Commands { selected, detail } => {
            // The `open_commands_view` binding (`Ctrl+B` / `F6`) cleanly toggles the overlay closed.
            if state.keymap.is_bound(
                key,
                "open_commands_view",
                state.config.macos_option_shortcuts_enabled(),
            ) {
                return LoopEffect::None;
            }
            let items = state.command_summaries();
            let total = items.len();
            let no_ctrl_alt = !key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
            if let Some(view) = detail.as_mut() {
                if total == 0 {
                    *detail = None;
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                }
                let idx = items
                    .iter()
                    .position(|i| i.id == view.id)
                    .unwrap_or(0);
                let max_scroll = state.overlay_max_scroll.get();
                let cur_scroll = if view.follow {
                    max_scroll
                } else {
                    view.scroll.min(max_scroll)
                };
                let macos_opt_chars = state.config.macos_option_shortcuts_enabled();
                if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordLeft)
                ) || matches!(key.code, KeyCode::Char('[') | KeyCode::Left | KeyCode::BackTab)
                {
                    if total > 1 {
                        let next_idx = if idx == 0 { total - 1 } else { idx - 1 };
                        view.id = items[next_idx].id.clone();
                        view.scroll = 0;
                        view.follow = true;
                        view.unified_scroll = false;
                        *selected = next_idx;
                    }
                } else if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordRight)
                ) || matches!(key.code, KeyCode::Char(']') | KeyCode::Right | KeyCode::Tab)
                {
                    if total > 1 {
                        let next_idx = (idx + 1) % total;
                        view.id = items[next_idx].id.clone();
                        view.scroll = 0;
                        view.follow = true;
                        view.unified_scroll = false;
                        *selected = next_idx;
                    }
                } else {
                    match key.code {
                        KeyCode::Char(c @ '1'..='9') if no_ctrl_alt => {
                            let target = (c as usize) - ('1' as usize);
                            if target < total && target != idx {
                                view.id = items[target].id.clone();
                                view.scroll = 0;
                                view.follow = true;
                                view.unified_scroll = false;
                                *selected = target;
                            }
                        }
                        KeyCode::Up => {
                            view.follow = false;
                            view.scroll = cur_scroll.saturating_sub(1);
                        }
                        KeyCode::Char('k') if no_ctrl_alt => {
                            view.follow = false;
                            view.scroll = cur_scroll.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            let next = cur_scroll.saturating_add(1).min(max_scroll);
                            view.scroll = next;
                            if next >= max_scroll {
                                view.follow = true;
                            }
                        }
                        KeyCode::Char('j') if no_ctrl_alt => {
                            let next = cur_scroll.saturating_add(1).min(max_scroll);
                            view.scroll = next;
                            if next >= max_scroll {
                                view.follow = true;
                            }
                        }
                        KeyCode::PageUp => {
                            view.follow = false;
                            view.scroll = cur_scroll.saturating_sub(12);
                        }
                        KeyCode::PageDown => {
                            let next = cur_scroll.saturating_add(12).min(max_scroll);
                            view.scroll = next;
                            if next >= max_scroll {
                                view.follow = true;
                            }
                        }
                        KeyCode::Home => {
                            view.follow = false;
                            view.scroll = 0;
                        }
                        KeyCode::Char('g') if no_ctrl_alt => {
                            view.follow = false;
                            view.scroll = 0;
                        }
                        KeyCode::End => {
                            view.follow = true;
                            view.scroll = max_scroll;
                        }
                        KeyCode::Char('G') if no_ctrl_alt => {
                            view.follow = true;
                            view.scroll = max_scroll;
                        }
                        KeyCode::Char('f') if no_ctrl_alt => {
                            view.unified_scroll = !view.unified_scroll;
                            view.scroll = 0;
                            view.follow = !view.unified_scroll;
                        }
                        KeyCode::Backspace => {
                            *selected = idx;
                            *detail = None;
                        }
                        KeyCode::Char('l') if no_ctrl_alt => {
                            *selected = idx;
                            *detail = None;
                        }
                        KeyCode::Char('c') if no_ctrl_alt => {
                            let text = items[idx].command.clone();
                            state.overlay = Some(overlay);
                            return LoopEffect::CopyText {
                                label: "command".into(),
                                text,
                            };
                        }
                        KeyCode::Char('C') if no_ctrl_alt => {
                            let text = state.command_output_for_id(&items[idx].id, usize::MAX);
                            state.overlay = Some(overlay);
                            if text.trim().is_empty() {
                                state.set_toast("No command output to copy yet.");
                                return LoopEffect::None;
                            }
                            return LoopEffect::CopyText {
                                label: "command output".into(),
                                text,
                            };
                        }
                        KeyCode::Char('b') if no_ctrl_alt => {
                            if items[idx].bg_id.is_none() && items[idx].is_ongoing() {
                                state.overlay = Some(overlay);
                                return LoopEffect::BackgroundForegroundCommand;
                            }
                        }
                        KeyCode::Char('x') if no_ctrl_alt => {
                            if let Some(bg_id) = items[idx].bg_id.clone()
                                && items[idx].is_ongoing()
                            {
                                state.overlay = Some(overlay);
                                return LoopEffect::StopBackgroundProcess(bg_id);
                            }
                        }
                        KeyCode::Char('q') if no_ctrl_alt => {
                            return LoopEffect::None;
                        }
                        _ => {}
                    }
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if total > 0 => {
                        *selected = (*selected + 1).min(total - 1);
                    }
                    KeyCode::Char('j') if no_ctrl_alt && total > 0 => {
                        *selected = (*selected + 1).min(total - 1);
                    }
                    KeyCode::Enter | KeyCode::Right if total > 0 => {
                        let idx = (*selected).min(total - 1);
                        *detail = Some(CommandDetailView {
                            id: items[idx].id.clone(),
                            scroll: 0,
                            follow: true,
                            unified_scroll: false,
                            return_to_list: true,
                        });
                    }
                    KeyCode::Char(' ') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        *detail = Some(CommandDetailView {
                            id: items[idx].id.clone(),
                            scroll: 0,
                            follow: true,
                            unified_scroll: false,
                            return_to_list: true,
                        });
                    }
                    KeyCode::Char('c') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        let text = items[idx].command.clone();
                        state.overlay = Some(overlay);
                        return LoopEffect::CopyText {
                            label: "command".into(),
                            text,
                        };
                    }
                    KeyCode::Char('C') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        let text = state.command_output_for_id(&items[idx].id, usize::MAX);
                        state.overlay = Some(overlay);
                        if text.trim().is_empty() {
                            state.set_toast("No command output to copy yet.");
                            return LoopEffect::None;
                        }
                        return LoopEffect::CopyText {
                            label: "command output".into(),
                            text,
                        };
                    }
                    KeyCode::Char('b') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        if items[idx].bg_id.is_none() && items[idx].is_ongoing() {
                            state.overlay = Some(overlay);
                            return LoopEffect::BackgroundForegroundCommand;
                        }
                    }
                    KeyCode::Char('x') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        if let Some(bg_id) = items[idx].bg_id.clone()
                            && items[idx].is_ongoing()
                        {
                            state.overlay = Some(overlay);
                            return LoopEffect::StopBackgroundProcess(bg_id);
                        }
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Agents { selected, detail } => {
            let total = state.subagent_order.len();
            if let Some(view) = detail.as_mut() {
                let Some(idx) = view.resolve_index(&state.subagent_order) else {
                    *detail = None;
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                };
                let step_count = state
                    .active_subagents
                    .get(&view.id)
                    .map_or(0, |s| s.steps.len());

                // `Alt+←` / `Alt+→` (macOS `Opt+←` / `Opt+→`, or `[` / `]`) cycles between sibling sub-agents.
                let macos_opt_chars = state.config.macos_option_shortcuts_enabled();
                if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordLeft)
                ) || key.code == KeyCode::Char('[')
                {
                    if total > 1 {
                        let next_idx = if idx == 0 { total - 1 } else { idx - 1 };
                        view.id = state.subagent_order[next_idx].clone();
                        *selected = next_idx;
                        view.scroll = 0;
                        view.focused_step = 0;
                        view.expanded_steps.clear();
                    }
                } else if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordRight)
                ) || key.code == KeyCode::Char(']')
                {
                    if total > 1 {
                        let next_idx = (idx + 1) % total;
                        view.id = state.subagent_order[next_idx].clone();
                        *selected = next_idx;
                        view.scroll = 0;
                        view.focused_step = 0;
                        view.expanded_steps.clear();
                    }
                } else {
                    let max_scroll = state.overlay_max_scroll.get();
                    let no_ctrl_alt = !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
                    match key.code {
                        KeyCode::Up => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(1);
                        }
                        KeyCode::Char('k') if no_ctrl_alt => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(1);
                        }
                        KeyCode::Down => {
                            view.scroll = view.scroll.saturating_add(1).min(max_scroll);
                        }
                        KeyCode::Char('j') if no_ctrl_alt => {
                            view.scroll = view.scroll.saturating_add(1).min(max_scroll);
                        }
                        KeyCode::PageUp => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(12);
                        }
                        KeyCode::PageDown => {
                            view.scroll = view.scroll.saturating_add(12).min(max_scroll);
                        }
                        KeyCode::Tab => {
                            if step_count > 0 {
                                view.focused_step = (view.focused_step + 1) % step_count;
                            }
                        }
                        KeyCode::Char('n') if no_ctrl_alt => {
                            if step_count > 0 {
                                view.focused_step = (view.focused_step + 1) % step_count;
                            }
                        }
                        KeyCode::BackTab => {
                            if step_count > 0 {
                                view.focused_step = if view.focused_step == 0 {
                                    step_count - 1
                                } else {
                                    view.focused_step - 1
                                };
                            }
                        }
                        KeyCode::Char('p') if no_ctrl_alt => {
                            if step_count > 0 {
                                view.focused_step = if view.focused_step == 0 {
                                    step_count - 1
                                } else {
                                    view.focused_step - 1
                                };
                            }
                        }
                        KeyCode::Enter => {
                            if step_count > 0 {
                                let target = view.focused_step.min(step_count - 1);
                                if !view.expanded_steps.remove(&target) {
                                    view.expanded_steps.insert(target);
                                }
                            }
                        }
                        KeyCode::Char('e' | ' ') if no_ctrl_alt => {
                            if step_count > 0 {
                                let target = view.focused_step.min(step_count - 1);
                                if !view.expanded_steps.remove(&target) {
                                    view.expanded_steps.insert(target);
                                }
                            }
                        }
                        KeyCode::Char('g') if no_ctrl_alt => {
                            view.scroll = 0;
                        }
                        KeyCode::Char('G') if no_ctrl_alt => {
                            view.scroll = max_scroll;
                        }
                        KeyCode::Char('a') if no_ctrl_alt => {
                            view.expand_all = !view.expand_all;
                        }
                        KeyCode::Char('d') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && let Some(sub) = state.active_subagents.get(&sub_id)
                                && let Some(patch_path) = sub
                                    .patch_path
                                    .clone()
                                    .filter(|p| entropy::is_worktree_patch_file(p))
                            {
                                const MAX_PATCH_VIEW_BYTES: u64 = 2 * 1024 * 1024;
                                let read_res = match std::fs::metadata(&patch_path) {
                                    Ok(meta) if meta.len() > MAX_PATCH_VIEW_BYTES => Err(
                                        std::io::Error::new(
                                            std::io::ErrorKind::InvalidData,
                                            format!(
                                                "patch file exceeds {} MiB preview cap",
                                                MAX_PATCH_VIEW_BYTES / (1024 * 1024)
                                            ),
                                        ),
                                    ),
                                    Ok(_) => std::fs::read_to_string(&patch_path),
                                    Err(e) => Err(e),
                                };
                                match read_res {
                                    Ok(diff) if !diff.trim().is_empty() => {
                                        let title = format!("Worktree patch: {}", sub.title);
                                        let lines: Vec<String> =
                                            diff.lines().map(str::to_string).collect();
                                        state.open_diff_overlay(
                                            title,
                                            lines,
                                            false,
                                            Some(Box::new(overlay)),
                                        );
                                        return LoopEffect::None;
                                    }
                                    Ok(_) => {
                                        state.push_notice("Worktree patch file is empty.", true);
                                    }
                                    Err(e) => {
                                        state.push_notice(
                                            format!("Couldn't read patch file: {e}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                        KeyCode::Char('y') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && let Some(sub) = state.active_subagents.get_mut(&sub_id)
                                && let Some(patch_path) = sub
                                    .patch_path
                                    .clone()
                                    .filter(|p| entropy::is_worktree_patch_file(p))
                                && sub.patch_status.is_none()
                            {
                                if !state.capabilities.edits {
                                    state.push_notice(
                                        "Cannot apply worktree patch while edits are disabled (Plan / `--no-edits` mode).",
                                        true,
                                    );
                                } else if state.busy {
                                    state.push_notice(
                                        "Wait for the current turn to finish before applying a worktree patch.",
                                        true,
                                    );
                                } else if !patch_path.is_file() {
                                    sub.patch_exists = false;
                                    state.push_notice(
                                        format!(
                                            "Patch file no longer exists on disk: {}",
                                            patch_path.display()
                                        ),
                                        true,
                                    );
                                } else {
                                    sub.patch_status = Some("applying…".into());
                                    let root = state.workspace_root.clone();
                                    let ws_seq = state.workspace_seq;
                                    let chat_id = state.chat.id.clone();
                                    let path_rules =
                                        state.config.permissions.path_boundary_rules();
                                    let tx = tx.clone();
                                    tokio::spawn(async move {
                                        let res = git::apply_patch_file_with_rules(
                                            &root,
                                            &patch_path,
                                            false,
                                            Some(&path_rules),
                                        )
                                        .await
                                        .map_err(|e| format!("{e:#}"));
                                        let _ = tx.send(TuiEvent::PatchApplied {
                                            workspace_seq: ws_seq,
                                            chat_id,
                                            subagent_id: sub_id,
                                            result: res,
                                        });
                                    });
                                }
                            }
                        }
                        KeyCode::Char('D') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && let Some(sub) = state.active_subagents.get_mut(&sub_id)
                                && let Some(patch_path) = sub.patch_path.clone()
                                && !matches!(
                                    sub.patch_status.as_deref(),
                                    Some("discarded") | Some("applying…")
                                )
                            {
                                let title = sub.title.clone();
                                match entropy::discard_worktree_patch(&patch_path) {
                                    Ok(_) => {
                                        sub.patch_exists = false;
                                        sub.patch_status = Some("discarded".into());
                                        state.push_notice(
                                            format!("Discarded worktree patch for `{title}`."),
                                            false,
                                        );
                                    }
                                    Err(e) => {
                                        state.push_notice(
                                            format!("Refused to discard patch for `{title}`: {e}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                        KeyCode::Char('x') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && (state
                                    .sessions
                                    .cancel_subagent_for_chat(&state.chat.id, &sub_id)
                                    || state.sessions.cancel_subagent(&sub_id))
                            {
                                state.push_notice("Cancelling selected sub-agent…", false);
                            }
                        }
                        KeyCode::Char('X') if no_ctrl_alt => {
                            cancel_all_active_subagents(state);
                        }
                        KeyCode::Char('q') if no_ctrl_alt => {
                            return LoopEffect::None;
                        }
                        _ => {}
                    }
                }
            } else {
                let no_ctrl_alt = !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if total > 0 {
                            *selected = (*selected + 1).min(total - 1);
                        }
                    }
                    KeyCode::Char('j') if no_ctrl_alt => {
                        if total > 0 {
                            *selected = (*selected + 1).min(total - 1);
                        }
                    }
                    KeyCode::Enter => {
                        if total > 0 {
                            let idx = (*selected).min(total - 1);
                            let id = state.subagent_order[idx].clone();
                            *detail = Some(AgentDetailView {
                                id,
                                scroll: 0,
                                expanded_steps: HashSet::new(),
                                focused_step: 0,
                                expand_all: false,
                            });
                        }
                    }
                    KeyCode::Char('x') if no_ctrl_alt => {
                        if total > 0 {
                            let idx = (*selected).min(total - 1);
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && (state
                                    .sessions
                                    .cancel_subagent_for_chat(&state.chat.id, &sub_id)
                                    || state.sessions.cancel_subagent(&sub_id))
                            {
                                state.push_notice("Cancelling selected sub-agent…", false);
                            }
                        }
                    }
                    KeyCode::Char('X') if no_ctrl_alt => {
                        cancel_all_active_subagents(state);
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Diff { title, lines, scroll, split_pane, return_to, .. } => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(15);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(15).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                KeyCode::Char('s') if no_ctrl_alt => {
                    *split_pane = !*split_pane;
                }
                KeyCode::Char('c') if no_ctrl_alt => {
                    let effect = LoopEffect::CopyText {
                        label: title.clone(),
                        text: lines.join("\n"),
                    };
                    state.overlay = Some(overlay);
                    return effect;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    state.diff_cache.borrow_mut().clear();
                    if let Some(prev) = return_to.take() {
                        state.overlay = Some(*prev);
                    }
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Context { breakdown, scroll } => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Esc | KeyCode::Enter => {
                    state.overlay = None;
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    state.overlay = None;
                    return LoopEffect::None;
                }
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                KeyCode::Char('r') if no_ctrl_alt => {
                    **breakdown = state.compute_context_breakdown();
                    *scroll = 0;
                }
                KeyCode::Char('[' | '-') if no_ctrl_alt => {
                    let (_, msg) = state.step_context_window(false);
                    state.set_toast(msg);
                    **breakdown = state.compute_context_breakdown();
                }
                KeyCode::Char(']' | '+' | '=') if no_ctrl_alt => {
                    let (_, msg) = state.step_context_window(true);
                    state.set_toast(msg);
                    **breakdown = state.compute_context_breakdown();
                }
                KeyCode::Char('a') if no_ctrl_alt => {
                    let (_, msg) = state.apply_context_window_override(None);
                    state.set_toast(msg);
                    **breakdown = state.compute_context_breakdown();
                }
                KeyCode::Char('s') if no_ctrl_alt => {
                    state.overlay = Some(Overlay::Status { tab: 1, scroll: 0 });
                    return LoopEffect::None;
                }
                KeyCode::Char('c') if no_ctrl_alt => {
                    state.overlay = None;
                    let action = state.handle_slash_command("/compact");
                    return dispatch_action(state, action, tx);
                }
                _ => {}
            }
        }
        Overlay::Status { tab, scroll } => {
            const STATUS_TABS: usize = 4;
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Tab | KeyCode::Right => {
                    *tab = (*tab + 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::Char('l') if no_ctrl_alt => {
                    *tab = (*tab + 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::BackTab | KeyCode::Left => {
                    *tab = (*tab + STATUS_TABS - 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::Char('h') if no_ctrl_alt => {
                    *tab = (*tab + STATUS_TABS - 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::Char('1') if no_ctrl_alt => {
                    *tab = 0;
                    *scroll = 0;
                }
                KeyCode::Char('2') if no_ctrl_alt => {
                    *tab = 1;
                    *scroll = 0;
                }
                KeyCode::Char('3') if no_ctrl_alt => {
                    *tab = 2;
                    *scroll = 0;
                }
                KeyCode::Char('4') if no_ctrl_alt => {
                    *tab = 3;
                    *scroll = 0;
                }
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                // Direct quick-jump actions from `/status` so users can change common settings in one keystroke.
                KeyCode::Char('p') if no_ctrl_alt => {
                    state.open_providers_overlay();
                    return LoopEffect::None;
                }
                KeyCode::Char('m') if no_ctrl_alt => {
                    let action = state.open_models_overlay();
                    return dispatch_action(state, action, tx);
                }
                KeyCode::Char('t') if no_ctrl_alt => {
                    state.open_themes_overlay();
                    return LoopEffect::None;
                }
                KeyCode::Char('e') if no_ctrl_alt => {
                    return LoopEffect::EditConfig;
                }
                KeyCode::Enter => {
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Settings(st) => {
            if let Some(effect) = handle_settings_key(state, st, key) {
                return effect;
            }
        }
        Overlay::Rewind { turns, selected } => {
            match key.code {
                KeyCode::Up => {
                    *selected = selected.saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *selected = selected.saturating_sub(1);
                }
                KeyCode::Down => {
                    if !turns.is_empty() {
                        *selected = (*selected + 1).min(turns.len() - 1);
                    }
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    if !turns.is_empty() {
                        *selected = (*selected + 1).min(turns.len() - 1);
                    }
                }
                KeyCode::Enter => {
                    if let Some(turn) = turns.get(*selected).cloned() {
                        state.rewind_to_turn(turn.message_index, false, true);
                    }
                    return LoopEffect::None;
                }
                KeyCode::Char('r') if no_ctrl_alt => {
                    if let Some(turn) = turns.get(*selected).cloned() {
                        state.rewind_to_turn(turn.message_index, true, true);
                        spawn_git_probe(&state.workspace_root, state.workspace_seq, tx);
                    }
                    return LoopEffect::None;
                }
                KeyCode::Char('f') if no_ctrl_alt => {
                    if let Some(turn) = turns.get(*selected).cloned() {
                        state.rewind_to_turn(turn.message_index, false, false);
                    }
                    return LoopEffect::None;
                }
                KeyCode::Char('c') if no_ctrl_alt => {
                    // "Summarize up to here": compact every turn before the selected one, keeping
                    // it and later turns verbatim (no file changes).
                    if let Some(turn) = turns.get(*selected).cloned()
                        && let Some(action) =
                            state.prepare_compact_before_turn(turn.message_index, None)
                    {
                        return dispatch_action(state, action, tx);
                    }
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Threads {
            selected,
            tab,
            archived,
            confirm_action,
        } => {
            // Pressing the `open_threads` binding (`Opt+T` / `Alt+T`) again closes the overview.
            if state.keymap.is_bound(
                key,
                "open_threads",
                state.config.macos_option_shortcuts_enabled(),
            ) {
                return LoopEffect::None;
            }
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('n') => {
                        state.open_new_thread(true);
                        return LoopEffect::None;
                    }
                    KeyCode::Char('w') if *tab == 0 => {
                        let open = state.open_thread_summaries();
                        if let Some(item) = open.get((*selected).min(open.len().saturating_sub(1))) {
                            let id = item.id.clone();
                            let force = matches!(
                                confirm_action,
                                Some(crate::state::ThreadConfirmAction::Close(cid)) if cid == &id
                            );
                            match state.close_thread(&id, force) {
                                Ok(title) => {
                                    *confirm_action = None;
                                    let new_len = state.open_thread_count();
                                    if *selected >= new_len {
                                        *selected = new_len.saturating_sub(1);
                                    }
                                    state.set_toast(format!("Closed thread `{title}`."));
                                }
                                Err("running") => {
                                    *confirm_action =
                                        Some(crate::state::ThreadConfirmAction::Close(id));
                                }
                                Err(_) => {}
                            }
                        }
                        state.overlay = Some(overlay);
                        return LoopEffect::None;
                    }
                    KeyCode::Char('d') if *tab == 1 => {
                        if let Some(item) = archived
                            .get((*selected).min(archived.len().saturating_sub(1)))
                            .cloned()
                        {
                            let confirmed = matches!(
                                confirm_action,
                                Some(crate::state::ThreadConfirmAction::DeleteArchived(cid))
                                    if cid == &item.id
                            );
                            if confirmed {
                                *confirm_action = None;
                                state.sessions.stop_and_delete(&item.id);
                                let _ = state.store.delete(&state.project_id, &item.id);
                                *archived = state.archived_sessions();
                                if *selected >= archived.len() {
                                    *selected = archived.len().saturating_sub(1);
                                }
                                state.set_toast(format!("Deleted archived thread `{}`.", item.title));
                            } else {
                                *confirm_action =
                                    Some(crate::state::ThreadConfirmAction::DeleteArchived(item.id));
                            }
                        }
                        state.overlay = Some(overlay);
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            } else if no_ctrl_alt {
                match key.code {
                    KeyCode::Tab
                    | KeyCode::BackTab
                    | KeyCode::Left
                    | KeyCode::Right
                    | KeyCode::Char('h' | 'l') => {
                        *confirm_action = None;
                        *tab = if *tab == 0 { 1 } else { 0 };
                        if *tab == 1 {
                            *archived = state.archived_sessions();
                        }
                        *selected = 0;
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        *confirm_action = None;
                        let total = if *tab == 0 {
                            state.open_thread_count()
                        } else {
                            archived.len()
                        };
                        if total > 0 {
                            *selected = if *selected == 0 { total - 1 } else { *selected - 1 };
                        }
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        *confirm_action = None;
                        let total = if *tab == 0 {
                            state.open_thread_count()
                        } else {
                            archived.len()
                        };
                        if total > 0 {
                            *selected = if *selected + 1 >= total { 0 } else { *selected + 1 };
                        }
                    }
                    KeyCode::Char('n' | 'N') => {
                        state.open_new_thread(true);
                        return LoopEffect::None;
                    }
                    KeyCode::Char('q' | 'Q') => {
                        return LoopEffect::None;
                    }
                    KeyCode::Char(d @ '1'..='9') if *tab == 0 => {
                        *confirm_action = None;
                        let idx = (d as u8 - b'1') as usize;
                        let open = state.open_thread_summaries();
                        if let Some(item) = open.get(idx) {
                            let id = item.id.clone();
                            state.switch_to_thread_or_session(&id);
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Enter if *tab == 0 => {
                        *confirm_action = None;
                        let open = state.open_thread_summaries();
                        if let Some(item) = open.get((*selected).min(open.len().saturating_sub(1))) {
                            let id = item.id.clone();
                            state.switch_to_thread_or_session(&id);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('s' | 'S') if *tab == 0 => {
                        *confirm_action = None;
                        let open = state.open_thread_summaries();
                        if let Some(item) = open.get((*selected).min(open.len().saturating_sub(1)))
                            && !state.stop_thread(&item.id)
                        {
                            state.set_info_toast("Selected thread is already idle.");
                        }
                    }
                    KeyCode::Char('c' | 'C' | 'x' | 'X') if *tab == 0 => {
                        let open = state.open_thread_summaries();
                        if let Some(item) = open.get((*selected).min(open.len().saturating_sub(1))) {
                            let id = item.id.clone();
                            let force = matches!(
                                confirm_action,
                                Some(crate::state::ThreadConfirmAction::Close(cid)) if cid == &id
                            );
                            match state.close_thread(&id, force) {
                                Ok(title) => {
                                    *confirm_action = None;
                                    let new_len = state.open_thread_count();
                                    if *selected >= new_len {
                                        *selected = new_len.saturating_sub(1);
                                    }
                                    state.set_toast(format!("Closed thread `{title}`."));
                                }
                                Err("running") => {
                                    *confirm_action =
                                        Some(crate::state::ThreadConfirmAction::Close(id));
                                }
                                Err(_) => {}
                            }
                        }
                    }
                    KeyCode::Char('a' | 'A') if *tab == 0 => {
                        let open = state.open_thread_summaries();
                        if let Some(item) = open.get((*selected).min(open.len().saturating_sub(1))) {
                            let id = item.id.clone();
                            let force = matches!(
                                confirm_action,
                                Some(crate::state::ThreadConfirmAction::Archive(cid)) if cid == &id
                            );
                            match state.archive_thread(&id, force) {
                                Ok(title) => {
                                    *confirm_action = None;
                                    *archived = state.archived_sessions();
                                    let new_len = state.open_thread_count();
                                    if *selected >= new_len {
                                        *selected = new_len.saturating_sub(1);
                                    }
                                    state.set_toast(format!("Archived thread `{title}`."));
                                }
                                Err("running") => {
                                    *confirm_action =
                                        Some(crate::state::ThreadConfirmAction::Archive(id));
                                }
                                Err("empty") => {
                                    *confirm_action = None;
                                    state.set_info_toast(
                                        "Empty unsaved thread has nothing to archive — press c to close it.",
                                    );
                                }
                                Err("io_error") => {
                                    *confirm_action = None;
                                    state.set_warn_toast(
                                        "Failed to archive thread on disk.",
                                    );
                                }
                                Err(_) => {}
                            }
                        }
                    }
                    KeyCode::Enter | KeyCode::Char('u' | 'U') if *tab == 1 => {
                        *confirm_action = None;
                        if let Some(item) = archived
                            .get((*selected).min(archived.len().saturating_sub(1)))
                            .cloned()
                        {
                            if state.unarchive_and_open_thread(&item.id) {
                                state.set_toast(format!("Restored thread `{}`.", item.title));
                            }
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Char('d' | 'D') | KeyCode::Delete if *tab == 1 => {
                        if let Some(item) = archived
                            .get((*selected).min(archived.len().saturating_sub(1)))
                            .cloned()
                        {
                            let confirmed = matches!(
                                confirm_action,
                                Some(crate::state::ThreadConfirmAction::DeleteArchived(cid))
                                    if cid == &item.id
                            );
                            if confirmed {
                                *confirm_action = None;
                                state.sessions.stop_and_delete(&item.id);
                                let _ = state.store.delete(&state.project_id, &item.id);
                                *archived = state.archived_sessions();
                                if *selected >= archived.len() {
                                    *selected = archived.len().saturating_sub(1);
                                }
                                state.set_toast(format!("Deleted archived thread `{}`.", item.title));
                            } else {
                                *confirm_action =
                                    Some(crate::state::ThreadConfirmAction::DeleteArchived(item.id));
                            }
                        }
                    }
                    _ => {}
                }
            }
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
                let filtered_wt: Vec<usize> = worktrees
                    .iter()
                    .enumerate()
                    .filter(|(_, wt)| {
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
                    .map(|(i, _)| i)
                    .collect();
                let filtered_len = filtered_wt.len();
                state.confirm_delete_session = None;
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('p') => *selected = selected.saturating_sub(1),
                        KeyCode::Char('u') => {
                            filter.clear();
                            *selected = 0;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(filter);
                            *selected = 0;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Tab | KeyCode::BackTab => {
                            *show_worktrees = false;
                            *selected = 0;
                        }
                        KeyCode::Up => *selected = selected.saturating_sub(1),
                        KeyCode::Down => {
                            if filtered_len > 0 {
                                *selected = (*selected + 1).min(filtered_len - 1);
                            }
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(filter);
                            *selected = 0;
                        }
                        KeyCode::Enter => {
                            if let Some(&wt_idx) =
                                filtered_wt.get((*selected).min(filtered_len.saturating_sub(1)))
                                && let Some(wt) = worktrees.get(wt_idx).cloned()
                            {
                                if wt.is_current {
                                    return LoopEffect::None;
                                }
                                let action = state.change_workspace(&wt.path.to_string_lossy());
                                if matches!(action, CommandAction::WorkspaceChanged { .. })
                                    && let Some(ref latest) = wt.latest_session
                                {
                                    state.switch_to_session(&latest.id);
                                }
                                return dispatch_action(state, action, tx);
                            }
                            return LoopEffect::None;
                        }
                        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                            filter.push(ch);
                            *selected = 0;
                        }
                        _ => {}
                    }
                }
            } else {
                state.session_tree_cache.borrow_mut().ensure(items, filter);
                let filtered_len = state.session_tree_cache.borrow().rows.len();
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('n') => {
                            state.confirm_delete_session = None;
                            state.start_new_chat();
                            return LoopEffect::None;
                        }
                        KeyCode::Char('d') => {
                            let chosen = {
                                let cache = state.session_tree_cache.borrow();
                                cache
                                    .rows
                                    .get((*selected).min(filtered_len.saturating_sub(1)))
                                    .and_then(|row| items.get(row.item_idx))
                                    .cloned()
                            };
                            if let Some(item) = chosen {
                                if state.confirm_delete_session.as_deref() == Some(item.id.as_str()) {
                                    state.confirm_delete_session = None;
                                    state.sessions.stop_and_delete(&item.id);
                                    let _ = state.store.delete(&state.project_id, &item.id);
                                    if state.open_thread_status(&item.id).is_some() {
                                        let _ = state.close_thread(&item.id, true);
                                    }
                                    *items = state
                                        .store
                                        .list(&state.project_id)
                                        .into_iter()
                                        .filter(|c| !c.archived)
                                        .collect();
                                    state.session_tree_cache.borrow_mut().valid = false;
                                    state.session_tree_cache.borrow_mut().ensure(items, filter);
                                    let new_len = state.session_tree_cache.borrow().rows.len();
                                    if *selected >= new_len {
                                        *selected = new_len.saturating_sub(1);
                                    }
                                    state.set_toast(format!("Deleted session `{}`.", item.title));
                                } else {
                                    state.confirm_delete_session = Some(item.id.clone());
                                }
                            }
                        }
                        KeyCode::Char('p') => {
                            state.confirm_delete_session = None;
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Char('u') => {
                            state.confirm_delete_session = None;
                            filter.clear();
                            *selected = 0;
                        }
                        KeyCode::Char('w') => {
                            state.confirm_delete_session = None;
                            pop_filter_word(filter);
                            *selected = 0;
                        }
                        _ => {
                            state.confirm_delete_session = None;
                        }
                    }
                } else {
                    state.confirm_delete_session = None;
                    match key.code {
                        KeyCode::Tab | KeyCode::BackTab if worktrees.len() > 1 => {
                            *show_worktrees = true;
                            filter.clear();
                            *selected = worktrees
                                .iter()
                                .position(|w| w.is_current)
                                .unwrap_or(0);
                        }
                        KeyCode::Up => {
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            if filtered_len > 0 {
                                *selected = (*selected + 1).min(filtered_len - 1);
                            }
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(filter);
                            *selected = 0;
                        }
                        KeyCode::Enter => {
                            let chosen = {
                                let cache = state.session_tree_cache.borrow();
                                cache
                                    .rows
                                    .get((*selected).min(filtered_len.saturating_sub(1)))
                                    .and_then(|row| items.get(row.item_idx))
                                    .map(|c| c.id.clone())
                            };
                            if let Some(id) = chosen {
                                state.switch_to_session(&id);
                            }
                            return LoopEffect::None;
                        }
                        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                            filter.push(ch);
                            *selected = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
        Overlay::Search {
            query,
            hits,
            selected,
            searching,
        } => {
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') => {
                        if !hits.is_empty() {
                            *selected = (*selected + 1).min(hits.len() - 1);
                        }
                    }
                    KeyCode::Char('u') => {
                        query.clear();
                        hits.clear();
                        *selected = 0;
                        *searching = false;
                        state.search_seq = state.search_seq.wrapping_add(1);
                        state
                            .search_cancel_gen
                            .store(state.search_seq, Ordering::Release);
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if !hits.is_empty() {
                            *selected = (*selected + 1).min(hits.len() - 1);
                        }
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(query);
                        *selected = 0;
                        if query.trim().is_empty() {
                            hits.clear();
                            *searching = false;
                            state.search_seq = state.search_seq.wrapping_add(1);
                            state
                                .search_cancel_gen
                                .store(state.search_seq, Ordering::Release);
                        } else {
                            *searching = true;
                            spawn_session_search(state, query.clone(), tx, true);
                        }
                    }
                    KeyCode::Enter => {
                        if let Some(hit) = hits.get((*selected).min(hits.len().saturating_sub(1))) {
                            let id = hit.chat_id.clone();
                            state.switch_to_session(&id);
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        query.push(ch);
                        *selected = 0;
                        *searching = true;
                        spawn_session_search(state, query.clone(), tx, true);
                    }
                    _ => {}
                }
            }
        }
        Overlay::Palette(palette) => {
            let len = palette.filtered_indices().len();
            let last = len.saturating_sub(1);
            const PAGE: usize = 10;
            palette.selected = palette.selected.min(last);
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('p') | KeyCode::Char('k') => {
                        palette.selected = palette.selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') | KeyCode::Char('j') => {
                        palette.selected = (palette.selected + 1).min(last);
                    }
                    KeyCode::Char('u') => {
                        palette.filter.clear();
                        palette.selected = 0;
                    }
                    KeyCode::Char('w') => {
                        pop_filter_word(&mut palette.filter);
                        palette.selected = 0;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => palette.selected = palette.selected.saturating_sub(1),
                    KeyCode::Down => palette.selected = (palette.selected + 1).min(last),
                    KeyCode::PageUp => palette.selected = palette.selected.saturating_sub(PAGE),
                    KeyCode::PageDown => palette.selected = (palette.selected + PAGE).min(last),
                    KeyCode::Backspace => {
                        pop_grapheme(&mut palette.filter);
                        palette.selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = palette.selected_entry().cloned();
                        state.overlay_scroll = 0;
                        if let Some(entry) = chosen {
                            return run_palette_entry(state, &entry, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        palette.filter.push(ch);
                        palette.selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::HistorySearch { query, selected } => {
            let match_indices = state.cached_history_search_indices(query);
            let len = match_indices.len();
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('r') | KeyCode::Char('n') if len > 0 => {
                        *selected = (*selected + 1) % len;
                    }
                    KeyCode::Char('p') if len > 0 => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('u') => {
                        query.clear();
                        *selected = 0;
                    }
                    KeyCode::Char('w') => {
                        pop_filter_word(query);
                        *selected = 0;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if len > 0 => {
                        *selected = (*selected + 1).min(len - 1);
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(query);
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        if let Some(&hist_idx) = match_indices.get((*selected).min(len.saturating_sub(1))) {
                            let chosen = state.composer.history[hist_idx].clone();
                            state.composer.clear();
                            state.composer.insert_str(&chosen);
                            state.on_composer_edited();
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        query.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Models { items, filter, selected, loading, error } => {
            match state
                .keymap
                .lookup_modified(key, state.config.macos_option_shortcuts_enabled())
                .map(|action| action.id)
            {
                Some("open_provider_picker") => {
                    state.open_providers_overlay();
                    return LoopEffect::None;
                }
                Some("open_model_picker") => {
                    state.overlay = None;
                    return LoopEffect::None;
                }
                _ => {}
            }
            let filtered_len = filtered_models(items, filter).len();
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('r') => {
                        *loading = true;
                        *error = None;
                        spawn_model_refresh(state, tx);
                    }
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    KeyCode::Char('u') => {
                        filter.clear();
                        *selected = 0;
                    }
                    KeyCode::Char('w') => {
                        pop_filter_word(filter);
                        *selected = 0;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if filtered_len > 0 {
                            *selected = (*selected + 1).min(filtered_len - 1);
                        }
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(filter);
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = filtered_models(items, filter)
                            .get((*selected).min(filtered_len.saturating_sub(1)))
                            .map(|m| (*m).clone());
                        if let Some(model) = chosen {
                            state.select_model(model);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        filter.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Providers {
            items,
            filter,
            selected,
            api_key_prompt,
            endpoint_editor,
            confirm_delete_profile,
        } => {
            if let Some(editor) = endpoint_editor.as_mut() {
                match editor.handle_key(key) {
                    crate::ui::EndpointEditorOutcome::Continue => {}
                    crate::ui::EndpointEditorOutcome::Cancel { return_to_picker } => {
                        *endpoint_editor = None;
                        if return_to_picker {
                            *items = state.provider_options();
                            state.overlay = Some(overlay);
                        }
                        return LoopEffect::None;
                    }
                    crate::ui::EndpointEditorOutcome::TestConnection(req) => {
                        state.endpoint_probe_seq = state.endpoint_probe_seq.wrapping_add(1);
                        let seq = state.endpoint_probe_seq;
                        editor.probe = crate::ui::EndpointProbeState::Probing { seq };
                        state.overlay = Some(overlay);
                        return dispatch_action(
                            state,
                            CommandAction::ProbeEndpoint { seq, request: req },
                            tx,
                        );
                    }
                    crate::ui::EndpointEditorOutcome::Save {
                        original_name,
                        name,
                        profile,
                    } => {
                        let action_verb = if original_name.is_some() {
                            "Updated"
                        } else {
                            "Added"
                        };
                        match state.save_custom_endpoint_profile(
                            original_name.as_deref(),
                            name.clone(),
                            *profile,
                        ) {
                            Ok(()) => {
                                let spec = ConnectionSpec::from_provider_target(
                                    &state.config,
                                    &crate::state::ProviderTarget::Profile(name.clone()),
                                )
                                .with_stream_idle_timeout_override(
                                    state.cli_overrides.stream_idle_timeout_secs,
                                )
                                .with_workspace_root(state.workspace_root.clone());
                                state.connection.connecting = true;
                                state.pin_after_connect = false;
                                state.persist_after_connect = true;
                                state.persist_api_key_after_connect = false;
                                state.push_notice(
                                    format!(
                                        "{action_verb} custom endpoint profile `{name}` — connecting…"
                                    ),
                                    false,
                                );
                                return dispatch_action(state, CommandAction::Connect(spec), tx);
                            }
                            Err(err) => {
                                editor.error = Some(format!("Couldn't save config: {err}"));
                            }
                        }
                    }
                }
            } else if let Some(prompt) = api_key_prompt.as_mut() {
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('u') => {
                            prompt.input.clear();
                            prompt.error = None;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(&mut prompt.input);
                            prompt.error = None;
                        }
                        KeyCode::Char('r') => {
                            prompt.reveal = !prompt.reveal;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Tab | KeyCode::BackTab => {
                            prompt.save_to_global = !prompt.save_to_global;
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(&mut prompt.input);
                            prompt.error = None;
                        }
                        KeyCode::Enter => {
                            let key_val = prompt.input.trim().to_string();
                            if key_val.is_empty() {
                                prompt.error = Some(
                                    "Paste or type an API key, or press Esc to go back.".into(),
                                );
                            } else {
                                let opt = prompt.option.clone();
                                let save_to_global = prompt.save_to_global;
                                let mut spec =
                                    ConnectionSpec::from_provider_target(&state.config, &opt.kind)
                                        .with_stream_idle_timeout_override(
                                            state.cli_overrides.stream_idle_timeout_secs,
                                        )
                                        .with_workspace_root(state.workspace_root.clone());
                                spec.api_key = Some(key_val);
                                state.connection.connecting = true;
                                state.pin_after_connect = false;
                                state.persist_after_connect = true;
                                state.persist_api_key_after_connect = save_to_global;
                                state.push_notice(
                                    format!("Connecting to {}…", opt.label),
                                    false,
                                );
                                return dispatch_action(state, CommandAction::Connect(spec), tx);
                            }
                        }
                        KeyCode::Char(ch)
                            if is_text_char_modifiers(key.modifiers) && !ch.is_whitespace() =>
                        {
                            prompt.input.push(ch);
                            prompt.error = None;
                        }
                        _ => {}
                    }
                }
            } else {
                match state
                    .keymap
                    .lookup_modified(key, state.config.macos_option_shortcuts_enabled())
                    .map(|action| action.id)
                {
                    Some("open_model_picker") => {
                        let action = state.open_models_overlay();
                        return dispatch_action(state, action, tx);
                    }
                    Some("open_provider_picker") => {
                        state.overlay = None;
                        return LoopEffect::None;
                    }
                    _ => {}
                }
                let filtered_len = filtered_providers(items, filter).len();
                let is_ctrl_d = is_ctrl_shortcut(key.modifiers)
                    && matches!(key.code, KeyCode::Char('d'));
                if !is_ctrl_d {
                    *confirm_delete_profile = None;
                }
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('p') => {
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Char('n') if filtered_len > 0 => {
                            *selected = (*selected + 1).min(filtered_len - 1);
                        }
                        KeyCode::Char('u') => {
                            filter.clear();
                            *selected = 0;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(filter);
                            *selected = 0;
                        }
                        KeyCode::Char('a') => {
                            let existing_names: Vec<String> =
                                state.config.profiles.keys().cloned().collect();
                            *endpoint_editor = Some(Box::new(
                                crate::ui::CustomEndpointEditor::new_empty(existing_names, true),
                            ));
                        }
                        KeyCode::Char('e') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen {
                                let existing_names: Vec<String> =
                                    state.config.profiles.keys().cloned().collect();
                                match opt.kind {
                                    crate::state::ProviderTarget::Profile(name) => {
                                        if let Some(prof) =
                                            state.config.profiles.get(&name).cloned()
                                        {
                                            let project_only =
                                                state.is_profile_project_only(&name);
                                            *endpoint_editor = Some(Box::new(
                                                crate::ui::CustomEndpointEditor::from_profile(
                                                    &name,
                                                    &prof,
                                                    existing_names,
                                                    project_only,
                                                    true,
                                                ),
                                            ));
                                        }
                                    }
                                    crate::state::ProviderTarget::Preset(id) => {
                                        if let Some(preset) = entropy::find_provider_preset(id) {
                                            *endpoint_editor = Some(Box::new(
                                                crate::ui::CustomEndpointEditor::from_preset(
                                                    preset,
                                                    existing_names,
                                                    true,
                                                ),
                                            ));
                                        }
                                    }
                                    crate::state::ProviderTarget::AddCustom
                                    | crate::state::ProviderTarget::AutoLocal
                                    | crate::state::ProviderTarget::Harness(_) => {
                                        if matches!(
                                            opt.kind,
                                            crate::state::ProviderTarget::Harness(_)
                                        ) {
                                            state.push_notice(
                                                "Built-in external CLI harnesses can be customized in `config.toml` via `[profiles.<name>]` with `harness = \"acp\"|\"claude-code\"|\"codex\"` and `command = \"...\"` (`/config edit`).",
                                                false,
                                            );
                                        } else {
                                            *endpoint_editor = Some(Box::new(
                                                crate::ui::CustomEndpointEditor::new_empty(
                                                    existing_names,
                                                    true,
                                                ),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        KeyCode::Char('d') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen
                                && let crate::state::ProviderTarget::Profile(name) = opt.kind
                            {
                                if confirm_delete_profile.as_deref() == Some(name.as_str()) {
                                    *confirm_delete_profile = None;
                                    match state.delete_custom_endpoint_profile(&name) {
                                        Ok(true) => {
                                            *items = state.provider_options();
                                            let new_len = filtered_providers(items, filter).len();
                                            if *selected >= new_len {
                                                *selected = new_len.saturating_sub(1);
                                            }
                                            state.set_toast(format!(
                                                "Deleted endpoint profile `{name}`."
                                            ));
                                        }
                                        Ok(false) => {
                                            state.set_toast(format!(
                                                "`{name}` is defined in .entropy/config.toml (edit it there)."
                                            ));
                                        }
                                        Err(err) => {
                                            state.set_toast(format!(
                                                "Couldn't delete `{name}`: {err}"
                                            ));
                                        }
                                    }
                                } else {
                                    *confirm_delete_profile = Some(name);
                                }
                            }
                        }
                        KeyCode::Char('k') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen
                                && !matches!(
                                    opt.kind,
                                    crate::state::ProviderTarget::AutoLocal
                                        | crate::state::ProviderTarget::AddCustom
                                        | crate::state::ProviderTarget::Harness(_)
                                )
                                && opt.category != "Local"
                                && opt.category != "Harness"
                            {
                                let spec = ConnectionSpec::from_provider_target(
                                    &state.config,
                                    &opt.kind,
                                );
                                *api_key_prompt = Some(crate::state::ProviderApiKeyPrompt {
                                    env_var: spec.api_key_env,
                                    option: opt,
                                    input: String::new(),
                                    save_to_global: false,
                                    reveal: false,
                                    error: None,
                                });
                            }
                        }
                        KeyCode::Char('s') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen {
                                if matches!(
                                    opt.kind,
                                    crate::state::ProviderTarget::AutoLocal
                                        | crate::state::ProviderTarget::AddCustom
                                ) {
                                    state.push_notice(
                                        "Auto-detect local servers cannot be pinned directly — pick a specific server preset or connect first and run `/config project`.",
                                        true,
                                    );
                                    return LoopEffect::None;
                                }
                                if state.pending_trust.is_some()
                                    || state.workspace_trust.is_untrusted()
                                {
                                    state.push_notice(
                                        "Workspace has untrusted settings in `.entropy/config.toml`; run `/trust` to review and approve before pinning project config.",
                                        true,
                                    );
                                    return LoopEffect::None;
                                }
                                let mut spec =
                                    ConnectionSpec::from_provider_target(&state.config, &opt.kind)
                                        .with_stream_idle_timeout_override(
                                            state.cli_overrides.stream_idle_timeout_secs,
                                        )
                                        .with_workspace_root(state.workspace_root.clone());
                                if spec.api_key.as_deref().is_none_or(|k| k.trim().is_empty())
                                    && opt.is_active
                                    && !state.connection.api_key.trim().is_empty()
                                {
                                    spec.api_key = Some(state.connection.api_key.clone());
                                }
                                state.connection.connecting = true;
                                state.pin_after_connect = true;
                                state.persist_after_connect = false;
                                state.persist_api_key_after_connect = false;
                                state.push_notice(
                                    format!("Switching to {} and pinning project config…", opt.label),
                                    false,
                                );
                                return dispatch_action(state, CommandAction::Connect(spec), tx);
                            }
                            return LoopEffect::None;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Up => {
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            if filtered_len > 0 {
                                *selected = (*selected + 1).min(filtered_len - 1);
                            }
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(filter);
                            *selected = 0;
                        }
                        KeyCode::Enter => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen {
                                if matches!(opt.kind, crate::state::ProviderTarget::AddCustom) {
                                    let existing_names: Vec<String> =
                                        state.config.profiles.keys().cloned().collect();
                                    *endpoint_editor = Some(Box::new(
                                        crate::ui::CustomEndpointEditor::new_empty(
                                            existing_names,
                                            true,
                                        ),
                                    ));
                                } else {
                                    let mut spec = ConnectionSpec::from_provider_target(
                                        &state.config,
                                        &opt.kind,
                                    )
                                    .with_stream_idle_timeout_override(
                                        state.cli_overrides.stream_idle_timeout_secs,
                                    )
                                    .with_workspace_root(state.workspace_root.clone());
                                    if spec.api_key.as_deref().is_none_or(|k| k.trim().is_empty())
                                        && opt.is_active
                                        && !state.connection.api_key.trim().is_empty()
                                    {
                                        spec.api_key = Some(state.connection.api_key.clone());
                                    }
                                    let missing_key = !opt.key_ready
                                        && spec
                                            .api_key
                                            .as_deref()
                                            .is_none_or(|k| k.trim().is_empty());
                                    if missing_key {
                                        *api_key_prompt = Some(crate::state::ProviderApiKeyPrompt {
                                            env_var: spec.api_key_env,
                                            option: opt,
                                            input: String::new(),
                                            save_to_global: false,
                                            reveal: false,
                                            error: None,
                                        });
                                    } else {
                                        state.connection.connecting = true;
                                        state.pin_after_connect = false;
                                        state.persist_after_connect = true;
                                        state.persist_api_key_after_connect = false;
                                        state.push_notice(
                                            format!("Switching to {}…", opt.label),
                                            false,
                                        );
                                        return dispatch_action(
                                            state,
                                            CommandAction::Connect(spec),
                                            tx,
                                        );
                                    }
                                }
                            } else {
                                return LoopEffect::None;
                            }
                        }
                        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                            filter.push(ch);
                            *selected = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
        Overlay::Skills {
            items,
            selected,
            detail_scroll,
        } => {
            if let Some(scroll) = detail_scroll.as_mut() {
                let max_scroll = state.overlay_max_scroll.get();
                match key.code {
                    KeyCode::Up => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down => {
                        *scroll = scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::Char('j') if no_ctrl_alt => {
                        *scroll = scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::PageUp => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::Char('b') if no_ctrl_alt => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown => {
                        *scroll = scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Home => {
                        *scroll = 0;
                    }
                    KeyCode::End => {
                        *scroll = max_scroll;
                    }
                    KeyCode::Char('g') if no_ctrl_alt => {
                        *scroll = 0;
                    }
                    KeyCode::Char('G') if no_ctrl_alt => {
                        *scroll = max_scroll;
                    }
                    KeyCode::Char('[') if no_ctrl_alt && items.len() > 1 => {
                        *selected = if *selected == 0 {
                            items.len() - 1
                        } else {
                            *selected - 1
                        };
                        *scroll = 0;
                    }
                    KeyCode::Char(']') if no_ctrl_alt && items.len() > 1 => {
                        *selected = (*selected + 1) % items.len();
                        *scroll = 0;
                    }
                    KeyCode::Left | KeyCode::Backspace => {
                        *detail_scroll = None;
                    }
                    KeyCode::Char('h' | ' ' | 'q') if no_ctrl_alt => {
                        *detail_scroll = None;
                    }
                    KeyCode::Enter => {
                        if let Some(skill) = items.get(*selected).cloned() {
                            state.composer.clear();
                            state.composer.insert_str(&format!("/{} ", skill.name));
                            state.on_composer_edited();
                        }
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if !items.is_empty() {
                            *selected = (*selected + 1).min(items.len() - 1);
                        }
                    }
                    KeyCode::Char('j') if no_ctrl_alt => {
                        if !items.is_empty() {
                            *selected = (*selected + 1).min(items.len() - 1);
                        }
                    }
                    KeyCode::Right => {
                        if !items.is_empty() {
                            *detail_scroll = Some(0);
                        }
                    }
                    KeyCode::Char(' ' | 'l') if no_ctrl_alt => {
                        if !items.is_empty() {
                            *detail_scroll = Some(0);
                        }
                    }
                    KeyCode::Enter => {
                        if let Some(skill) = items.get(*selected).cloned() {
                            state.composer.clear();
                            state.composer.insert_str(&format!("/{} ", skill.name));
                            state.on_composer_edited();
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::ThemeEditor(editor) => {
            match editor.handle_key(key) {
                crate::ui::ThemeEditorOutcome::Continue => {}
                crate::ui::ThemeEditorOutcome::Cancel { return_to_picker } => {
                    state.overlay_scroll = 0;
                    state.screen_selection = None;
                    if return_to_picker {
                        state.open_themes_overlay();
                    }
                    return LoopEffect::None;
                }
                crate::ui::ThemeEditorOutcome::Saved { slug, label } => {
                    let _ = state.commit_theme_selection(&slug);
                    state.set_toast(format!("Saved & applied theme `{label}` (`{slug}`)."));
                    state.overlay_scroll = 0;
                    state.screen_selection = None;
                    return LoopEffect::None;
                }
            }
        }
        Overlay::Themes {
            selected,
            original_theme,
            original_palette,
        } => {
            let entries = crate::ui::all_theme_entries();
            let total = entries.len();
            let mut moved = false;
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('p') if total > 0 => {
                        *selected = (*selected + total - 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('n') if total > 0 => {
                        *selected = (*selected + 1) % total;
                        moved = true;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up if total > 0 => {
                        *selected = (*selected + total - 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('k') if no_ctrl_alt && total > 0 => {
                        *selected = (*selected + total - 1) % total;
                        moved = true;
                    }
                    KeyCode::Down if total > 0 => {
                        *selected = (*selected + 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('j') if no_ctrl_alt && total > 0 => {
                        *selected = (*selected + 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('n') if no_ctrl_alt => {
                        let base_entry = entries
                            .get((*selected).min(total.saturating_sub(1)))
                            .cloned()
                            .unwrap_or_else(|| entries[0].clone());
                        let orig = (std::sync::Arc::from(original_theme.as_str()), *original_palette);
                        let editor =
                            crate::ui::ThemeEditorState::from_entry(&base_entry, false, orig, true);
                        state.overlay = Some(Overlay::ThemeEditor(Box::new(editor)));
                        return LoopEffect::None;
                    }
                    KeyCode::Char('e') if no_ctrl_alt => {
                        let base_entry = entries
                            .get((*selected).min(total.saturating_sub(1)))
                            .cloned()
                            .unwrap_or_else(|| entries[0].clone());
                        let orig = (std::sync::Arc::from(original_theme.as_str()), *original_palette);
                        let editor = crate::ui::ThemeEditorState::from_entry(
                            &base_entry,
                            base_entry.is_custom,
                            orig,
                            true,
                        );
                        state.overlay = Some(Overlay::ThemeEditor(Box::new(editor)));
                        return LoopEffect::None;
                    }
                    KeyCode::Char('d') if no_ctrl_alt => {
                        if let Some(entry) = entries.get((*selected).min(total.saturating_sub(1))) {
                            if !entry.is_custom {
                                state.set_warn_toast("Built-in presets cannot be deleted (press `e` to fork & edit).");
                            } else {
                                match crate::ui::delete_custom_theme(&entry.name) {
                                    Ok(()) => {
                                        let next_entries = crate::ui::all_theme_entries();
                                        let next_len = next_entries.len();
                                        if *selected >= next_len {
                                            *selected = next_len.saturating_sub(1);
                                        }
                                        if original_theme.eq_ignore_ascii_case(&entry.name) {
                                            *original_theme = "dark".into();
                                            *original_palette = crate::ui::Theme::dark_truecolor();
                                            let _ = state.commit_theme_selection("dark");
                                        }
                                        if let Some(next_sel) = next_entries.get(*selected) {
                                            crate::ui::apply_live_theme(
                                                next_sel.name.clone(),
                                                next_sel.palette,
                                            );
                                        }
                                        state.set_toast(format!(
                                            "Deleted custom theme `{}`.",
                                            entry.name
                                        ));
                                    }
                                    Err(err) => state.push_notice(err, true),
                                }
                            }
                        }
                    }
                    KeyCode::Enter => {
                        if let Some(entry) = entries.get((*selected).min(total.saturating_sub(1))) {
                            match state.commit_theme_selection(&entry.name) {
                                Ok(applied) => {
                                    state.set_toast(format!(
                                        "Theme switched to {} (`{applied}`).",
                                        entry.label
                                    ));
                                }
                                Err(err) => state.push_notice(err, true),
                            }
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        crate::ui::apply_live_theme(original_theme.clone(), *original_palette);
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
            if moved && let Some(entry) = entries.get(*selected) {
                crate::ui::apply_live_theme(entry.name.clone(), entry.palette);
            }
        }
        Overlay::Copy {
            items,
            tab,
            filter,
            selected,
        } => {
            if state.keymap.is_bound(
                key,
                "open_copy_picker",
                state.config.macos_option_shortcuts_enabled(),
            ) {
                state.screen_selection = None;
                return LoopEffect::None;
            }
            let filtered_len = state
                .copy_filter_cache
                .borrow_mut()
                .ensure(items, *tab, filter)
                .len();
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    KeyCode::Char('u') => {
                        filter.clear();
                        *selected = 0;
                    }
                    KeyCode::Char('w') => {
                        pop_filter_word(filter);
                        *selected = 0;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Tab => {
                        *tab = tab.next();
                        *selected = 0;
                    }
                    KeyCode::BackTab => {
                        *tab = tab.prev();
                        *selected = 0;
                    }
                    KeyCode::Right if filter.is_empty() => {
                        *tab = tab.next();
                        *selected = 0;
                    }
                    KeyCode::Left if filter.is_empty() => {
                        *tab = tab.prev();
                        *selected = 0;
                    }
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    KeyCode::PageUp => {
                        *selected = selected.saturating_sub(6);
                    }
                    KeyCode::PageDown if filtered_len > 0 => {
                        *selected = (*selected + 6).min(filtered_len - 1);
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(filter);
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = {
                            let mut cache = state.copy_filter_cache.borrow_mut();
                            let indices = cache.ensure(items, *tab, filter);
                            indices
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|&idx| {
                                    let item = &items[idx];
                                    (
                                        item.kind.toast_label(&item.badge),
                                        item.content.clone(),
                                    )
                                })
                        };
                        state.screen_selection = None;
                        if let Some((label, text)) = chosen {
                            return LoopEffect::CopyText { label, text };
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        filter.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
    }

    state.overlay = Some(overlay);
    LoopEffect::None
}

/// Runs the chosen palette entry and records it as recently used.
fn run_palette_entry(
    state: &mut AppState,
    entry: &PaletteEntry,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.record_palette_use(&entry.key);
    match &entry.target {
        PaletteTarget::Action(id) => match super::named_actions::named_action(id) {
            Some(action) => (action.handler)(state, tx),
            None => LoopEffect::None,
        },
        PaletteTarget::Run(command) => {
            let action = state.handle_slash_command(command);
            dispatch_action(state, action, tx)
        }
        PaletteTarget::Insert(text) => {
            state.insert_palette_command(text);
            LoopEffect::None
        }
    }
}

/// Keys for the `/settings` overlay. Returns `Some(effect)` when the overlay should close (or
/// hand off to another overlay) instead of being restored.
fn handle_settings_key(
    state: &mut AppState,
    st: &mut crate::state::SettingsOverlayState,
    key: KeyEvent,
) -> Option<LoopEffect> {
    let ctrl = is_ctrl_shortcut(key.modifiers);
    if let Some(input) = st.input.as_mut() {
        if ctrl {
            match key.code {
                KeyCode::Char('u') => {
                    input.buffer.clear();
                    input.error = None;
                }
                KeyCode::Char('w') => {
                    pop_filter_word(&mut input.buffer);
                    input.error = None;
                }
                _ => {}
            }
        } else {
            match key.code {
                KeyCode::Enter => state.submit_setting_input(st),
                KeyCode::Backspace => {
                    pop_grapheme(&mut input.buffer);
                    input.error = None;
                }
                KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                    input.buffer.push(ch);
                    input.error = None;
                }
                _ => {}
            }
        }
        return None;
    }
    let selected_kind = st.selected_setting().map(|i| entropy::SETTINGS[i].kind);
    let is_int = matches!(selected_kind, Some(entropy::SettingKind::Int { .. }));
    if ctrl {
        match key.code {
            KeyCode::Char('e') => return Some(LoopEffect::EditConfig),
            KeyCode::Char('d') => state.reset_selected_setting(st),
            KeyCode::Char('p') => st.move_selection(-1),
            KeyCode::Char('n') => st.move_selection(1),
            KeyCode::Char('u') => {
                st.filter.clear();
                st.selected = 0;
            }
            KeyCode::Char('w') => {
                pop_filter_word(&mut st.filter);
                st.selected = 0;
            }
            _ => {}
        }
        return None;
    }
    match key.code {
        KeyCode::Up => st.move_selection(-1),
        KeyCode::Down => st.move_selection(1),
        KeyCode::PageUp => st.move_selection(-10),
        KeyCode::PageDown => st.move_selection(10),
        KeyCode::Home => st.selected = 0,
        KeyCode::End => st.move_selection(isize::MAX / 2),
        KeyCode::Left if !is_int => state.cycle_selected_setting(st, false),
        KeyCode::Right if !is_int => state.cycle_selected_setting(st, true),
        KeyCode::Enter => {
            let key_name = st.selected_setting().map(|i| entropy::SETTINGS[i].key);
            match selected_kind {
                Some(_) if key_name == Some("theme") => {
                    state.open_themes_overlay();
                    return Some(LoopEffect::None);
                }
                Some(entropy::SettingKind::Int { .. } | entropy::SettingKind::Text { .. }) => {
                    AppState::begin_setting_input(st);
                }
                Some(_) => state.cycle_selected_setting(st, true),
                None => {}
            }
        }
        // Space edits only with an empty search; otherwise it is part of a multi-word query
        // (`web search`) and must never silently change (and save) the highlighted setting.
        KeyCode::Char(' ') if st.filter.is_empty() => state.cycle_selected_setting(st, true),
        KeyCode::Char(' ') => {
            if !st.filter.ends_with(' ') {
                st.filter.push(' ');
            }
            st.selected = 0;
        }
        KeyCode::Delete => state.reset_selected_setting(st),
        KeyCode::Backspace => {
            pop_grapheme(&mut st.filter);
            st.selected = 0;
        }
        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
            st.filter.push(ch);
            st.selected = 0;
        }
        _ => {}
    }
    None
}

/// Routes bracketed-paste text into filterable/searchable overlays instead of silently dropping it.
pub(crate) fn handle_overlay_paste(
    state: &mut AppState,
    pasted: &str,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> bool {
    let clean = crate::ui::format::sanitize_terminal_text(pasted);
    let single = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if single.is_empty() {
        return false;
    }
    let Some(mut overlay) = state.overlay.take() else {
        return false;
    };
    let handled = match &mut overlay {
        Overlay::Providers {
            endpoint_editor: Some(editor),
            ..
        } => editor.handle_paste(pasted),
        Overlay::Providers {
            api_key_prompt: Some(prompt),
            ..
        } => {
            let key_chars: String = clean.chars().filter(|c| !c.is_whitespace()).collect();
            if key_chars.is_empty() {
                false
            } else {
                prompt.input.push_str(&key_chars);
                prompt.error = None;
                true
            }
        }
        Overlay::Stats {
            cost_prompt: Some(prompt),
            ..
        } => {
            prompt.input.push_str(&single);
            prompt.error = None;
            true
        }
        Overlay::Sessions { filter, selected, .. } => {
            state.confirm_delete_session = None;
            filter.push_str(&single);
            *selected = 0;
            true
        }
        Overlay::Providers {
            filter,
            selected,
            confirm_delete_profile,
            api_key_prompt: None,
            endpoint_editor: None,
            ..
        } => {
            *confirm_delete_profile = None;
            filter.push_str(&single);
            *selected = 0;
            true
        }
        Overlay::Models { filter, selected, .. }
        | Overlay::Copy { filter, selected, .. } => {
            filter.push_str(&single);
            *selected = 0;
            true
        }
        Overlay::Search {
            query,
            selected,
            searching,
            ..
        } => {
            query.push_str(&single);
            *selected = 0;
            *searching = true;
            spawn_session_search(state, query.clone(), tx, false);
            true
        }
        Overlay::Mcp(mcp) => {
            if let Some(form) = mcp.add_form.as_mut() {
                let target_buf = match form.field {
                    0 => Some(&mut form.name),
                    2 => Some(&mut form.target),
                    3 if form.is_http => Some(&mut form.bearer_token_env),
                    _ => None,
                };
                if let Some(buf) = target_buf {
                    buf.push_str(&single);
                    form.error = None;
                    true
                } else {
                    false
                }
            } else if let Some(detail) = mcp.detail.as_mut()
                && detail.filtering
            {
                detail.filter.push_str(&single);
                detail.selected_tool = 0;
                true
            } else {
                false
            }
        }
        Overlay::ThemeEditor(editor) => editor.handle_paste(&single),
        Overlay::Settings(st) => {
            if let Some(input) = st.input.as_mut() {
                input.buffer.push_str(&single);
                input.error = None;
            } else {
                st.filter.push_str(&single);
                st.selected = 0;
            }
            true
        }
        Overlay::HistorySearch { query, selected } => {
            query.push_str(&single);
            *selected = 0;
            true
        }
        Overlay::Palette(palette) => {
            palette.filter.push_str(&single);
            palette.selected = 0;
            true
        }
        _ => false,
    };
    state.overlay = Some(overlay);
    handled
}
