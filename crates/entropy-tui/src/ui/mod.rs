//! Ratatui rendering for Entropy TUI: full-width left-accent transcript layout, adaptive
//! dark/light/ANSI/NO_COLOR themes, colored diffs, rich Markdown formatting, rounded composer
//! & modals, inline approval banner, and live context gauge.

pub(crate) mod endpoint_editor;
pub(crate) mod entropy_3d;
pub(crate) mod format;
mod markdown;
mod overlays;
pub(crate) mod theme;
pub(crate) mod theme_editor;
mod transcript;
#[cfg(test)]
mod tests;

pub use endpoint_editor::{
    CustomEndpointEditor, EndpointEditorOutcome, EndpointField, EndpointProbeRequest,
    EndpointProbeState, draw_endpoint_editor,
};
#[cfg(test)]
pub use theme::THEME_PRESETS;
pub use theme::{
    Theme, active_theme_name, active_theme_snapshot, all_theme_entries, apply_live_theme,
    blend_color, delete_custom_theme, reload_custom_themes, set_theme_by_name, theme,
    theme_generation,
};
pub use theme_editor::{ThemeEditorOutcome, ThemeEditorState};
#[cfg(test)]
pub use transcript::render_message_for_scrollback;
pub use transcript::{
    extract_transcript_line, extract_transcript_selection, format_plain_transcript,
    render_message_for_scrollback_with_completed, select_transcript_line, select_transcript_word,
};

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState, Wrap,
};
use unicode_width::UnicodeWidthStr;

use crate::state::{
    AppState, PendingApproval, QueuedTurnItem, SlashSuggestion, approval_label, truncate_inline,
};
use format::{fmt_tokens, sanitize_terminal_text, truncate_display};
use overlays::draw_overlay;
use transcript::draw_transcript;

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const BRAND_PULSE: &[&str] = &["◆", "❖", "◇", "◈"];

// Platform-appropriate modifier label (`Opt` on macOS, `Alt` on Linux/Windows).
#[cfg(target_os = "macos")]
pub const ALT_P_LABEL: &str = "Opt+P";
#[cfg(not(target_os = "macos"))]
pub const ALT_P_LABEL: &str = "Alt+P";

#[cfg(target_os = "macos")]
pub const ALT_M_LABEL: &str = "Opt+M";
#[cfg(not(target_os = "macos"))]
pub const ALT_M_LABEL: &str = "Alt+M";

#[cfg(target_os = "macos")]
pub const ALT_T_LABEL: &str = "Opt+T";
#[cfg(not(target_os = "macos"))]
pub const ALT_T_LABEL: &str = "Alt+T";

#[cfg(target_os = "macos")]
pub const ALT_ENTER_LABEL: &str = "Opt+Enter";
#[cfg(not(target_os = "macos"))]
pub const ALT_ENTER_LABEL: &str = "Alt+Enter";

#[cfg(target_os = "macos")]
pub const ALT_ARROWS_LABEL: &str = "Opt+← / Opt+→";
#[cfg(not(target_os = "macos"))]
pub const ALT_ARROWS_LABEL: &str = "Alt+← / Alt+→";

#[cfg(target_os = "macos")]
const ALT_ARROWS_COMPACT: &str = "Opt+←/→";
#[cfg(not(target_os = "macos"))]
const ALT_ARROWS_COMPACT: &str = "Alt+←/→";

pub(crate) fn border_type_for(accessible: bool) -> BorderType {
    if accessible {
        BorderType::Plain
    } else {
        BorderType::Rounded
    }
}

pub(crate) fn border_type(state: &AppState) -> BorderType {
    border_type_for(state.accessible_mode)
}

pub(crate) fn spinner_glyph(state: &AppState) -> &'static str {
    if state.accessible_mode {
        "*"
    } else {
        SPINNER[(state.tick as usize) % SPINNER.len()]
    }
}

// Theme-backed color helpers (adapt automatically to dark/light truecolor, ANSI-16, and `NO_COLOR`).
#[inline]
pub(super) fn c_accent() -> Color { theme().accent }
#[inline]
pub(super) fn c_accent_alt() -> Color { theme().accent_alt }
#[inline]
pub(super) fn c_branch() -> Color { theme().branch }
#[inline]
pub(super) fn c_muted() -> Color { theme().muted }
#[inline]
pub(super) fn c_border_subtle() -> Color { theme().border_subtle }
#[inline]
pub(super) fn c_border_focus() -> Color { theme().border_focus }
#[inline]
pub(super) fn c_ok() -> Color { theme().ok }
#[inline]
pub(super) fn c_warn() -> Color { theme().warn }
#[inline]
pub(super) fn c_err() -> Color { theme().err }
#[inline]
pub(super) fn c_code_fg() -> Color { theme().code_fg }
#[inline]
pub(super) fn c_text_fg() -> Color { theme().text_fg }
#[inline]
pub(super) fn c_surface_fg() -> Color { theme().surface_fg }
#[inline]
pub(super) fn c_user_bg() -> Color { theme().user_bg }
#[inline]
pub(super) fn c_user_border() -> Color { theme().user_border }
#[inline]
pub(super) fn c_user_fg() -> Color { theme().user_fg }
#[inline]
pub(super) fn c_surface_bg() -> Color { theme().surface_bg }
#[inline]
pub(super) fn c_tool_border() -> Color { theme().tool_border }
#[inline]
pub(super) fn c_tool_bg() -> Color { theme().tool_bg }
#[inline]
pub(super) fn c_tool_accent() -> Color { theme().tool_accent }
#[inline]
pub(super) fn c_think_border() -> Color { theme().think_border }
#[inline]
pub(super) fn c_think_fg() -> Color { theme().think_fg }
#[inline]
pub(super) fn c_think_bg() -> Color { theme().think_bg }
#[inline]
pub(super) fn c_sel_bg() -> Color { theme().sel_bg }
#[inline]
pub(super) fn c_key_bg() -> Color { theme().key_bg }
#[inline]
pub(super) fn c_code_bg() -> Color { theme().code_bg }
#[inline]
pub(super) fn c_diff_add_bg() -> Color { theme().diff_add_bg }
#[inline]
pub(super) fn c_diff_del_bg() -> Color { theme().diff_del_bg }
#[inline]
pub(super) fn c_err_bg() -> Color { theme().err_bg }
#[inline]
pub(super) fn c_badge_fg() -> Color { theme().badge_fg }


pub fn draw(frame: &mut Frame, state: &AppState) {
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }
    if let Some(overlay @ crate::state::Overlay::Entropy { fullscreen: true, .. }) = &state.overlay {
        draw_overlay(frame, area, state, overlay);
        if let Some(sel) = state.screen_selection
            && !sel.is_empty()
        {
            apply_screen_selection_highlight(frame.buffer_mut(), sel);
        }
        return;
    }
    let split_diff_active = matches!(
        state.overlay,
        Some(crate::state::Overlay::Diff { split_pane: true, .. })
    ) && area.width >= 110
        && area.height >= 8;
    // On wide terminals, dock sub-agents (violet) and/or ongoing bash commands (tool accent)
    // into a dedicated right-hand sidebar column so chat reflows cleanly beside active work.
    let subagent_sidebar_active = !state.subagent_order.is_empty()
        && !state.sidebar_hidden
        && !state.inline_mode
        && !split_diff_active
        && area.width >= 110
        && area.height >= 10;
    let command_sidebar_eligible = !state.sidebar_hidden
        && !state.inline_mode
        && !split_diff_active
        && area.width >= 110
        && area.height >= 10;
    let ongoing_commands = if state.has_running_bash_commands() {
        // Avoid cloning up to 8 KiB of bash output per frame when only the compact pill is shown
        // (or when the sidebar only sanitizes the trailing 2 KiB).
        let tail_budget = if command_sidebar_eligible { 2048 } else { 0 };
        state.ongoing_command_items_with_tail(tail_budget)
    } else {
        Vec::new()
    };
    let command_sidebar_active = !ongoing_commands.is_empty() && command_sidebar_eligible;
    let files_sidebar_active = state.files_sidebar_enabled
        && !state.sidebar_hidden
        && !state.inline_mode
        && !split_diff_active
        && area.width >= 110
        && area.height >= 10;
    let any_sidebar_active =
        subagent_sidebar_active || command_sidebar_active || files_sidebar_active;
    // Center the conversation column (transcript + warning/error banners + composer + inline
    // strips) on wide terminals (defaults to 120 cols; `/width off` or `max_conversation_width = 0`
    // uses the full terminal width) while keeping header/footer full-width.
    let conv_col = if !split_diff_active
        && !any_sidebar_active
        && !state.inline_mode
        && let Some(cap) = state.config.effective_max_conversation_width()
    {
        let w = cap.max(40).min(area.width);
        let x = area.x + (area.width.saturating_sub(w)) / 2;
        Rect {
            x,
            width: w,
            ..area
        }
    } else {
        area
    };
    let center_rect = |r: Rect| Rect {
        x: conv_col.x,
        width: conv_col.width,
        ..r
    };
    let ext_banner_height = if state.connection.is_external_harness() && area.height >= 10 {
        1
    } else {
        0
    };
    let subagent_pill_height = if state.subagent_order.is_empty() || subagent_sidebar_active {
        0
    } else {
        1
    };
    let command_pill_height = if ongoing_commands.is_empty() || command_sidebar_active {
        0
    } else {
        1
    };
    let tasks_strip_height = if state.chat.tasks.is_empty() { 0 } else { 1 };
    let search_bar_height = if state.transcript_search.is_some() { 1 } else { 0 };
    let has_queued_strip = state.queued_prompt.is_some()
        || state.queued_compact.is_some()
        || !state.queued_turn_items.is_empty();
    let queued_height = if has_queued_strip { 1 } else { 0 };
    let update_strip_height = if state.update_progress.is_some() { 1 } else { 0 };
    let attach_height = if state.pending_images.is_empty() { 0 } else { 1 };
    let threads_strip_height = if state.open_thread_count() > 1 && area.height >= 10 {
        1
    } else {
        0
    };
    let composer_inner_w = conv_col.width.saturating_sub(2).max(1) as usize;
    state.composer_width.set(composer_inner_w);
    let max_composer_lines = if area.height < 16 { 3 } else { 6 };
    let composer_lines = if state.composer.text.is_empty() {
        1
    } else {
        state
            .composer
            .with_wrapped_layout(composer_inner_w, |rows, _| {
                rows.len().clamp(1, max_composer_lines)
            })
    };
    let composer_height = (composer_lines as u16) + 2;

    // Reserve at least header(1) + ext_banner + min transcript(3) + composer + footer(1) + strips so
    // the approval bar never collapses the composer/footer on short or `--inline` viewports.
    let fixed_chrome = 1u16
        + ext_banner_height
        + 3
        + subagent_pill_height
        + command_pill_height
        + tasks_strip_height
        + search_bar_height
        + queued_height
        + update_strip_height
        + attach_height
        + threads_strip_height
        + composer_height
        + 1;
    let max_approval_h = area.height.saturating_sub(fixed_chrome);
    let approval_height = if let Some(q) = &state.pending_question {
        let opt_rows = q.option_count_with_other() as u16;
        let tabs_row = u16::from(q.questions.len() > 1);
        let wanted = (4 + tabs_row + opt_rows).min(14);
        wanted.min(max_approval_h.max(6u16.min(area.height.saturating_sub(6))))
    } else {
        match &state.pending_approval {
            Some(p) => {
                let inner_w = conv_col.width.saturating_sub(2).max(20) as usize;
                let action_rows = approval_action_rows(p, state.approval_feedback.is_some(), inner_w);
                let base = (4 + action_rows) as u16;
                let wanted = if !p.diff_preview.is_empty() {
                    let max_diff = area.height.saturating_sub(12).min(10) as usize;
                    base + p.diff_preview.len().min(max_diff) as u16
                } else {
                    base
                };
                wanted.min(max_approval_h.max(base.min(area.height.saturating_sub(6))))
            }
            None => 0,
        }
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),                    // 0: Top status bar
            Constraint::Length(ext_banner_height),    // 1: External harness notice strip (0 when native)
            Constraint::Min(3),                       // 2: Chat transcript viewport
            Constraint::Length(subagent_pill_height), // 3: Compact sub-agent status pill (0 when none)
            Constraint::Length(command_pill_height),  // 4: Compact ongoing-commands pill (0 when none)
            Constraint::Length(tasks_strip_height),   // 5: Compact task checklist bar (0 when none)
            Constraint::Length(approval_height),      // 6: Inline approval bar (0 when none)
            Constraint::Length(search_bar_height),    // 7: In-transcript search bar (`Ctrl+F`)
            Constraint::Length(queued_height),        // 8: Queued prompt / steer / follow-up strip
            Constraint::Length(update_strip_height),  // 9: Live `/update` download/install progress bar
            Constraint::Length(attach_height),        // 10: Pending image chips (0 when none)
            Constraint::Length(threads_strip_height), // 11: Multi-thread status bar (0 when 1 thread)
            Constraint::Length(composer_height),      // 12: Multi-line composer
            Constraint::Length(1),                    // 13: Bottom keybind footer
        ])
        .split(area);

    let main_activity = if state.busy {
        state.main_agent_activity()
    } else {
        None
    };
    draw_header(frame, chunks[0], state, main_activity.as_ref());
    if ext_banner_height > 0 {
        draw_external_harness_banner(frame, chunks[1], state);
    }
    // When side-by-side split-pane `/diff` or a docked right-hand sidebar (Sub-agents and/or
    // Commands) is active on a wide terminal, narrow the transcript viewport to the left side.
    let transcript_area = if split_diff_active {
        let split_w = (area.width / 2).max(52).min(area.width);
        let left_w = area.width.saturating_sub(split_w).max(20);
        state.subagent_sidebar_rect.set(Rect::default());
        state.subagent_sidebar_rows.borrow_mut().clear();
        state.command_sidebar_rect.set(Rect::default());
        state.command_sidebar_rows.borrow_mut().clear();
        Rect {
            width: left_w,
            ..chunks[2]
        }
    } else if any_sidebar_active {
        let sidebar_w = (area.width / 3)
            .clamp(32, 44)
            .min(area.width.saturating_sub(44));
        let left_w = area.width.saturating_sub(sidebar_w).max(20);
        let sidebar_area = Rect {
            x: chunks[2].x + left_w,
            y: chunks[2].y,
            width: sidebar_w,
            height: chunks[2].height,
        };
        if subagent_sidebar_active && command_sidebar_active && files_sidebar_active && sidebar_area.height >= 15 {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Percentage(34),
                    Constraint::Percentage(33),
                    Constraint::Percentage(33),
                ])
                .split(sidebar_area);
            draw_subagent_sidebar(frame, split[0], state);
            draw_commands_sidebar(frame, split[1], state, &ongoing_commands);
            draw_files_sidebar(frame, split[2], state);
        } else if subagent_sidebar_active && command_sidebar_active {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                .split(sidebar_area);
            draw_subagent_sidebar(frame, split[0], state);
            draw_commands_sidebar(frame, split[1], state, &ongoing_commands);
        } else if subagent_sidebar_active && files_sidebar_active {
            state.command_sidebar_rect.set(Rect::default());
            state.command_sidebar_rows.borrow_mut().clear();
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
                .split(sidebar_area);
            draw_subagent_sidebar(frame, split[0], state);
            draw_files_sidebar(frame, split[1], state);
        } else if command_sidebar_active && files_sidebar_active {
            state.subagent_sidebar_rect.set(Rect::default());
            state.subagent_sidebar_rows.borrow_mut().clear();
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
                .split(sidebar_area);
            draw_commands_sidebar(frame, split[0], state, &ongoing_commands);
            draw_files_sidebar(frame, split[1], state);
        } else if subagent_sidebar_active {
            state.command_sidebar_rect.set(Rect::default());
            state.command_sidebar_rows.borrow_mut().clear();
            draw_subagent_sidebar(frame, sidebar_area, state);
        } else if command_sidebar_active {
            state.subagent_sidebar_rect.set(Rect::default());
            state.subagent_sidebar_rows.borrow_mut().clear();
            draw_commands_sidebar(frame, sidebar_area, state, &ongoing_commands);
        } else {
            state.subagent_sidebar_rect.set(Rect::default());
            state.subagent_sidebar_rows.borrow_mut().clear();
            state.command_sidebar_rect.set(Rect::default());
            state.command_sidebar_rows.borrow_mut().clear();
            draw_files_sidebar(frame, sidebar_area, state);
        }
        Rect {
            width: left_w,
            ..chunks[2]
        }
    } else {
        state.subagent_sidebar_rect.set(Rect::default());
        state.subagent_sidebar_rows.borrow_mut().clear();
        state.command_sidebar_rect.set(Rect::default());
        state.command_sidebar_rows.borrow_mut().clear();
        center_rect(chunks[2])
    };
    draw_transcript(frame, transcript_area, state, main_activity.as_ref());
    if subagent_pill_height > 0 {
        let pill_rect = center_rect(chunks[3]);
        state.subagent_pill_rect.set(pill_rect);
        draw_subagent_pill(frame, pill_rect, state);
    } else {
        state.subagent_pill_rect.set(Rect::default());
    }
    if command_pill_height > 0 {
        let pill_rect = center_rect(chunks[4]);
        state.command_pill_rect.set(pill_rect);
        draw_commands_pill(frame, pill_rect, state, &ongoing_commands);
    } else {
        state.command_pill_rect.set(Rect::default());
    }
    if !state.chat.tasks.is_empty() {
        draw_tasks_strip(frame, center_rect(chunks[5]), state);
    }
    if let Some(q) = &state.pending_question {
        draw_question_card(frame, center_rect(chunks[6]), q, state.accessible_mode);
    } else if let Some(pending) = &state.pending_approval {
        draw_approval_bar(
            frame,
            center_rect(chunks[6]),
            pending,
            state.approval_feedback.as_deref(),
            state.accessible_mode,
        );
    }
    if state.transcript_search.is_some() {
        draw_transcript_search_bar(frame, center_rect(chunks[7]), state);
    }
    if has_queued_strip {
        draw_queued_prompt_strip(frame, center_rect(chunks[8]), state);
    }
    if let Some(upd) = state.update_progress.as_ref() {
        draw_update_progress_strip(frame, center_rect(chunks[9]), upd, state.tick);
    }
    if !state.pending_images.is_empty() {
        draw_attachments_strip(frame, center_rect(chunks[10]), state);
    }
    if threads_strip_height > 0 {
        let strip_rect = center_rect(chunks[11]);
        state.threads_strip_rect.set(strip_rect);
        draw_threads_strip(frame, strip_rect, state);
    } else {
        state.threads_strip_rect.set(Rect::default());
    }
    let composer_area = center_rect(chunks[12]);
    draw_composer(frame, composer_area, state, subagent_sidebar_active);
    draw_footer(frame, chunks[13], state, !ongoing_commands.is_empty());

    let drew_slash = state.with_slash_suggestions(|suggestions| {
        if !suggestions.is_empty() {
            draw_slash_popup(
                frame,
                area,
                composer_area,
                suggestions,
                state.slash_selected,
                state.accessible_mode,
            );
            true
        } else {
            false
        }
    });
    if !drew_slash {
        state.with_at_suggestions(|at_items| {
            if !at_items.is_empty() {
                draw_at_popup(
                    frame,
                    area,
                    composer_area,
                    at_items,
                    state.at_selected,
                    state.accessible_mode,
                );
            }
        });
    }

    if let Some(overlay) = &state.overlay {
        draw_overlay(frame, area, state, overlay);
        if let Some(sel) = state.screen_selection
            && !sel.is_empty()
        {
            apply_screen_selection_highlight(frame.buffer_mut(), sel);
        }
    }
}

/// Applies `Modifier::REVERSED` to screen cells inside an active overlay drag selection.
pub(crate) fn apply_screen_selection_highlight(
    buf: &mut ratatui::buffer::Buffer,
    sel: crate::state::ScreenSelection,
) {
    let area = buf.area;
    if area.width == 0 || area.height == 0 || sel.is_empty() {
        return;
    }
    let ((start_row, start_col), (end_row, end_col)) = sel.ordered_row_col();
    let r_min = start_row.max(area.y);
    let r_max = end_row.min(area.y + area.height - 1);
    for row in r_min..=r_max {
        let c_min = if row == start_row { start_col } else { area.x }.max(area.x);
        let c_max = if row == end_row {
            end_col
        } else {
            area.x + area.width
        }
        .min(area.x + area.width);
        for col in c_min..c_max {
            if let Some(cell) = buf.cell_mut((col, row)) {
                cell.set_style(cell.style().add_modifier(Modifier::REVERSED));
            }
        }
    }
}

/// Extracts plain text from a rendered ratatui `Buffer` for an active overlay `ScreenSelection`.
pub(crate) fn extract_screen_selection(
    buf: &ratatui::buffer::Buffer,
    sel: crate::state::ScreenSelection,
) -> Option<String> {
    let area = buf.area;
    if area.width == 0 || area.height == 0 || sel.is_empty() {
        return None;
    }
    let ((start_row, start_col), (end_row, end_col)) = sel.ordered_row_col();
    let r_min = start_row.max(area.y);
    let r_max = end_row.min(area.y + area.height - 1);
    let mut lines = Vec::new();
    for row in r_min..=r_max {
        let c_min = if row == start_row { start_col } else { area.x }.max(area.x);
        let c_max = if row == end_row {
            end_col
        } else {
            area.x + area.width
        }
        .min(area.x + area.width);
        let mut line = String::new();
        let mut col = c_min;
        while col < c_max {
            if let Some(cell) = buf.cell((col, row)) {
                let sym = cell.symbol();
                if !sym.is_empty() {
                    line.push_str(sym);
                    let w = sym.width().max(1) as u16;
                    col = col.saturating_add(w);
                    continue;
                }
            }
            col += 1;
        }
        lines.push(line.trim_end_matches(' ').to_string());
    }
    let joined = lines.join("\n");
    (!joined.trim().is_empty()).then_some(joined)
}

fn draw_transcript_search_bar(frame: &mut Frame, area: Rect, state: &AppState) {
    let Some(search) = &state.transcript_search else {
        return;
    };
    let matches = state.transcript_search_matches.borrow();
    let count_label = if search.query.trim().is_empty() {
        "type to search".to_string()
    } else if matches.is_empty() {
        "0 matches".to_string()
    } else {
        let cur = (search.current % matches.len()) + 1;
        format!("{cur}/{}", matches.len())
    };
    let query_budget = (area.width as usize).saturating_sub(48).max(12);
    let spans = vec![
        Span::raw(" "),
        Span::styled(
            " Find ",
            Style::default()
                .fg(c_badge_fg())
                .bg(c_accent())
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            truncate_display(&sanitize_terminal_text(&search.query), query_budget),
            Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
        ),
        Span::styled("▏", Style::default().fg(c_accent())),
        Span::styled(
            format!("  [{count_label}]"),
            Style::default().fg(if !search.query.trim().is_empty() && matches.is_empty() {
                c_err()
            } else {
                c_muted()
            }),
        ),
        Span::styled(
            "  · Enter next · Shift+Enter prev · Esc close",
            Style::default().fg(c_muted()),
        ),
    ];
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(c_surface_bg())),
        area,
    );
}

fn draw_tasks_strip(frame: &mut Frame, area: Rect, state: &AppState) {
    let tasks = &state.chat.tasks;
    if tasks.is_empty() {
        return;
    }
    let done = tasks
        .iter()
        .filter(|t| t.status == entropy::TaskStatus::Done)
        .count();
    let total = tasks.len();
    let all_done = done == total;
    let active = tasks
        .iter()
        .find(|t| t.status == entropy::TaskStatus::InProgress)
        .or_else(|| {
            tasks
                .iter()
                .find(|t| t.status == entropy::TaskStatus::Blocked)
        })
        .or_else(|| {
            tasks
                .iter()
                .find(|t| t.status == entropy::TaskStatus::Pending)
        });
    let badge_bg = if all_done { c_ok() } else { c_accent_alt() };
    let badge_label = format!(" Tasks {done}/{total} ");
    let mut spans = vec![
        Span::raw(" "),
        Span::styled(
            badge_label,
            Style::default()
                .fg(c_badge_fg())
                .bg(badge_bg)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    let max_title = area.width.saturating_sub(34) as usize;
    if let Some(item) = active {
        let prefix = match item.status {
            entropy::TaskStatus::InProgress => " ▸ ",
            entropy::TaskStatus::Blocked => " ! ",
            _ => " · ",
        };
        let fg = if item.status == entropy::TaskStatus::Blocked {
            c_warn()
        } else {
            c_text_fg()
        };
        spans.push(Span::styled(
            format!("{prefix}{}", truncate_inline(&item.title, max_title.max(12))),
            Style::default().fg(fg),
        ));
    } else if all_done {
        spans.push(Span::styled(" ✓ All tasks complete", Style::default().fg(c_ok())));
    }
    spans.push(Span::styled(" · /tasks", Style::default().fg(c_muted())));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_queued_prompt_strip(frame: &mut Frame, area: Rect, state: &AppState) {
    let spin = spinner_glyph(state);
    if let Some(queued) = &state.queued_prompt {
        let suffix = if !state.busy {
            " · waiting for backend (Esc cancels)".to_string()
        } else if state.send_now_armed {
            " · sends as soon as the turn stops (Esc cancels)".to_string()
        } else if let Some(send_now) = state.keymap.hint("send_now") {
            format!(" · runs after this turn · {send_now} send now")
        } else {
            " · runs after this turn".to_string()
        };
        let max_preview = area
            .width
            .saturating_sub(16 + suffix.chars().count() as u16) as usize;
        let preview = truncate_inline(&queued.text, max_preview.max(12));
        let spans = vec![
            Span::raw(" "),
            Span::styled(
                format!(" {spin} Queued "),
                Style::default()
                    .fg(c_badge_fg())
                    .bg(c_accent())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" \"{preview}\""), Style::default().fg(c_text_fg())),
            Span::styled(suffix, Style::default().fg(c_muted())),
        ];
        frame.render_widget(Paragraph::new(Line::from(spans)), area);
        return;
    }
    if let Some(QueuedTurnItem {
        is_steer, preview, ..
    }) = state.queued_turn_items.first()
    {
        let total = state.queued_turn_items.len();
        let kind_label = if *is_steer { "Steer" } else { "Follow-up" };
        let mut extra = if total > 1 {
            format!(" (+{} more)", total - 1)
        } else {
            String::new()
        };
        if state
            .queued_turn_items
            .iter()
            .any(|item| item.follow_up.is_some())
            && let Some(send_now) = state.keymap.hint("send_now")
        {
            extra.push_str(&format!(" · {send_now} send now"));
        }
        let max_preview = area.width.saturating_sub(36 + extra.chars().count() as u16) as usize;
        let spans = vec![
            Span::raw(" "),
            Span::styled(
                format!(" {spin} {kind_label} "),
                Style::default()
                    .fg(c_badge_fg())
                    .bg(if *is_steer { c_warn() } else { c_accent_alt() })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" \"{}\"", truncate_inline(preview, max_preview.max(12))),
                Style::default().fg(c_text_fg()),
            ),
            Span::styled(extra, Style::default().fg(c_muted())),
        ];
        frame.render_widget(Paragraph::new(Line::from(spans)), area);
        return;
    }
    if let Some(focus) = &state.queued_compact {
        let label = match focus {
            Some(f) => {
                let max_preview = area.width.saturating_sub(54) as usize;
                format!(" /compact \"{}\"", truncate_inline(f, max_preview.max(12)))
            }
            None => " /compact".to_string(),
        };
        let spans = vec![
            Span::raw(" "),
            Span::styled(
                format!(" {spin} Queued "),
                Style::default()
                    .fg(c_badge_fg())
                    .bg(c_accent_alt())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(label, Style::default().fg(c_text_fg())),
            Span::styled(
                " · runs after current turn (`/compact cancel`)",
                Style::default().fg(c_muted()),
            ),
        ];
        frame.render_widget(Paragraph::new(Line::from(spans)), area);
    }
}

fn draw_subagent_pill(frame: &mut Frame, area: Rect, state: &AppState) {
    let total = state.subagent_order.len();
    let mut running = 0usize;
    let mut done = 0usize;
    let mut failed = 0usize;
    let mut ready_patches = 0usize;
    let mut tokens = 0u64;
    let mut latest_label = String::new();

    for id in &state.subagent_order {
        if let Some(sub) = state.active_subagents.get(id) {
            tokens = tokens.saturating_add(sub.tokens);
            if sub.patch_status.is_none() && sub.patch_path.is_some() && sub.patch_exists {
                ready_patches += 1;
            }
            if sub.is_running() {
                running += 1;
                latest_label = format!("[{}] {}", sub.role, sub.title);
            } else if sub.status == "done" {
                done += 1;
            } else {
                failed += 1;
            }
        }
    }

    let spin = spinner_glyph(state);
    let (badge_icon, badge_color) = if running > 0 {
        // Distinct violet/purple (`c_branch`) so sub-agents never share the teal (`c_accent`)
        // color of the main Entropy composer directly below on narrow screens.
        (spin, c_branch())
    } else if failed > 0 {
        ("◇", c_warn())
    } else {
        ("◇", c_ok())
    };

    let mut summary_parts = Vec::new();
    if running > 0 {
        summary_parts.push(format!("{running} running"));
    }
    if done > 0 {
        summary_parts.push(format!("{done} done"));
    }
    if failed > 0 {
        summary_parts.push(format!("{failed} stopped"));
    }
    let tok_str = if tokens > 0 {
        format!(" · {} tok", fmt_tokens(tokens))
    } else {
        String::new()
    };

    let mut spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(
                " {badge_icon} {total} sub-agent{} ",
                if total == 1 { "" } else { "s" }
            ),
            Style::default()
                .fg(c_badge_fg())
                .bg(badge_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {}{tok_str}", summary_parts.join(" · ")),
            Style::default().fg(c_text_fg()),
        ),
    ];
    if ready_patches > 0 {
        spans.push(Span::styled(
            format!(
                " · {ready_patches} patch{} ready",
                if ready_patches == 1 { "" } else { "es" }
            ),
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ));
    }
    if !latest_label.is_empty() {
        spans.push(Span::styled(
            format!(" · {}", truncate_inline(&latest_label, 34)),
            Style::default().fg(c_muted()),
        ));
    }
    let agents_hint = match state.keymap.hint("open_subagents") {
        Some(key) => format!("  ({key} /agents)"),
        None => "  (/agents)".to_string(),
    };
    spans.push(Span::styled(agents_hint, Style::default().fg(c_branch())));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

/// Docked right-hand Sub-agents sidebar rendered on wide terminals (`width >= 110`) in distinct
/// violet/purple (`c_branch`) so sub-agents are spatially and visually separated from the main
/// Entropy conversation and composer.
fn draw_files_sidebar(frame: &mut Frame, area: Rect, state: &AppState) {
    let border_style = Style::default().fg(c_muted());
    let title = if state.git_changed_files.is_empty() {
        " Files (clean) ".to_string()
    } else {
        format!(" Files ({}) ", state.git_changed_files.len())
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(if state.accessible_mode {
            BorderType::Plain
        } else {
            BorderType::Rounded
        })
        .border_style(border_style)
        .title(Line::from(Span::styled(title, Style::default().fg(c_branch()).add_modifier(Modifier::BOLD))))
        .title_bottom(
            Line::from(Span::styled(
                " /diff · /sidebar files ",
                Style::default().fg(c_muted()),
            ))
            .right_aligned(),
        );
    let inner = block.inner(area);
    let max_w = inner.width.max(4) as usize;
    let lines: Vec<Line<'static>> = if state.git_changed_files.is_empty() {
        vec![Line::from(Span::styled(
            "Working tree clean.",
            Style::default().fg(c_muted()),
        ))]
    } else {
        state
            .git_changed_files
            .iter()
            .take(inner.height as usize)
            .map(|entry| {
                let status = entry.get(..2).unwrap_or("  ");
                let path = entry.get(3..).unwrap_or(entry.as_str()).trim();
                let color = if status.contains('?') || status.contains('A') {
                    c_ok()
                } else if status.contains('D') {
                    c_err()
                } else {
                    c_warn()
                };
                Line::from(vec![
                    Span::styled(format!("{status} "), Style::default().fg(color).add_modifier(Modifier::BOLD)),
                    Span::styled(
                        truncate_display(path, max_w.saturating_sub(3)),
                        Style::default().fg(c_surface_fg()),
                    ),
                ])
            })
            .collect()
    };
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn draw_subagent_sidebar(frame: &mut Frame, area: Rect, state: &AppState) {
    state.subagent_sidebar_rect.set(area);
    let mut hit_rows = state.subagent_sidebar_rows.borrow_mut();
    hit_rows.clear();

    if area.width < 12 || area.height < 4 {
        return;
    }

    let total = state.subagent_order.len();
    let mut running = 0usize;
    let mut failed = 0usize;
    for id in &state.subagent_order {
        if let Some(sub) = state.active_subagents.get(id) {
            if sub.is_running() {
                running += 1;
            } else if sub.status != "done" {
                failed += 1;
            }
        }
    }

    let spin = spinner_glyph(state);
    let (hdr_icon, accent_color) = if running > 0 {
        (spin, c_branch())
    } else if failed > 0 {
        ("◇", c_warn())
    } else {
        ("◇", c_ok())
    };
    let title = if running > 0 {
        format!(" {hdr_icon} Sub-agents ({running}/{total} active) ")
    } else {
        format!(" {hdr_icon} Sub-agents ({total}) ")
    };

    let block = Block::default()
        .title_top(Line::from(Span::styled(
            title,
            Style::default()
                .fg(accent_color)
                .add_modifier(Modifier::BOLD),
        )))
        .title_top(
            Line::from(Span::styled(
                state
                    .keymap
                    .hint("open_subagents")
                    .map(|key| format!(" {key} "))
                    .unwrap_or_default(),
                Style::default().fg(c_muted()),
            ))
            .right_aligned(),
        )
        .title_bottom(
            Line::from(Span::styled(
                " click to inspect · read-only ",
                Style::default().fg(c_muted()),
            ))
            .right_aligned(),
        )
        .borders(Borders::ALL)
        .border_type(border_type(state))
        .border_style(Style::default().fg(if running > 0 {
            c_branch()
        } else {
            c_border_subtle()
        }));

    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let inner_w = inner.width as usize;
    let max_rows = inner.height as usize;

    // Show running sub-agents first, then most recent completed ones so active work is always visible.
    let mut ordered: Vec<usize> = (0..state.subagent_order.len()).collect();
    ordered.sort_by_key(|&idx| {
        let is_running = state
            .active_subagents
            .get(&state.subagent_order[idx])
            .is_some_and(|s| s.is_running());
        (if is_running { 0u8 } else { 1u8 }, std::cmp::Reverse(idx))
    });

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut rendered_agents = 0usize;
    for idx in ordered {
        let Some(sub) = state.active_subagents.get(&state.subagent_order[idx]) else {
            continue;
        };
        let remaining = max_rows.saturating_sub(lines.len());
        if remaining < 2 {
            break;
        }
        let y_start = inner.y + (lines.len() as u16);

        let (st_icon, st_color) = if sub.is_running() {
            (spin, c_branch())
        } else if sub.status == "done" {
            ("✓", c_ok())
        } else if sub.status == "cancelled" {
            ("■", c_warn())
        } else {
            ("✗", c_err())
        };
        let elapsed_s = (sub.elapsed_ms_now() as f64) / 1000.0;
        let ctx_pct = sub.context_percent();
        let meta_str = if let Some(pct) = ctx_pct {
            format!(" {elapsed_s:.0}s · ctx {pct}%")
        } else if sub.tokens > 0 {
            format!(" {elapsed_s:.0}s · {}", fmt_tokens(sub.tokens))
        } else {
            format!(" {elapsed_s:.0}s")
        };
        let meta_color = match ctx_pct {
            Some(p) if p >= 85 => c_err(),
            Some(p) if p >= 65 => c_warn(),
            _ => c_muted(),
        };
        let clean_role = sanitize_terminal_text(&sub.role);
        let role_budget = inner_w.saturating_sub(meta_str.width() + 4).max(6);
        let role_shown = truncate_display(&clean_role, role_budget);
        lines.push(Line::from(vec![
            Span::styled(
                format!("{st_icon} "),
                Style::default().fg(st_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                role_shown,
                Style::default()
                    .fg(if sub.is_running() { c_branch() } else { c_text_fg() })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(meta_str, Style::default().fg(meta_color)),
        ]));

        // Line 2: current running step if any, else the sub-agent's task title.
        let active_step = sub
            .steps
            .iter()
            .rev()
            .find(|s| s.status == "running")
            .or_else(|| sub.steps.last().filter(|_| sub.is_running()));
        let subtitle = if let Some(step) = active_step {
            format!("↳ {}", sanitize_terminal_text(&step.label()))
        } else {
            sanitize_terminal_text(&sub.title)
        };
        lines.push(Line::from(Span::styled(
            format!("  {}", truncate_display(&subtitle, inner_w.saturating_sub(2))),
            Style::default().fg(if sub.is_running() {
                c_surface_fg()
            } else {
                c_muted()
            }),
        )));

        // Optional Line 3: worktree patch badge or latest live streaming line if space allows.
        let left_after = max_rows.saturating_sub(lines.len());
        if left_after >= 1 {
            if sub.patch_status.is_none() && sub.patch_path.is_some() && sub.patch_exists {
                lines.push(Line::from(Span::styled(
                    format!(
                        "  {}",
                        truncate_display("● worktree patch ready", inner_w.saturating_sub(2))
                    ),
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                )));
            } else if sub.is_running()
                && let Some(last_line) = sub.live_text_preview.as_deref().or_else(|| {
                    sub.live_text
                        .as_deref()
                        .and_then(|live| live.lines().rev().find(|l| !l.trim().is_empty()))
                })
            {
                lines.push(Line::from(Span::styled(
                    format!(
                        "  {}",
                        truncate_display(last_line.trim(), inner_w.saturating_sub(2))
                    ),
                    Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
                )));
            } else if sub.is_running()
                && let Some(last_line) = sub.live_thinking_preview.as_deref().or_else(|| {
                    sub.live_thinking
                        .as_deref()
                        .and_then(|thinking| thinking.lines().rev().find(|l| !l.trim().is_empty()))
                })
            {
                lines.push(Line::from(Span::styled(
                    format!(
                        "  ✦ {}",
                        truncate_display(last_line.trim(), inner_w.saturating_sub(4))
                    ),
                    Style::default()
                        .fg(c_think_fg())
                        .add_modifier(Modifier::ITALIC),
                )));
            }
        }

        let y_end = inner.y + (lines.len() as u16);
        hit_rows.push((y_start, y_end, idx));
        rendered_agents += 1;

        if lines.len() < max_rows {
            lines.push(Line::default());
        }
    }

    if rendered_agents < total && max_rows > 0 {
        let more = total - rendered_agents;
        let more_line = Line::from(Span::styled(
            format!("  +{more} more (Ctrl+A)"),
            Style::default().fg(c_branch()),
        ));
        if lines.len() >= max_rows {
            let reserved_rows = max_rows.saturating_sub(1);
            lines.truncate(reserved_rows);
            let max_hit_y = inner.y + reserved_rows as u16;
            hit_rows.retain_mut(|(y_start, y_end, _)| {
                if *y_end > max_hit_y {
                    *y_end = max_hit_y;
                }
                *y_start < *y_end
            });
        }
        lines.push(more_line);
    }

    frame.render_widget(Paragraph::new(lines), inner);
}

/// Compact 1-row clickable pill rendered on narrow terminals (`width < 110`) or `--inline`
/// whenever foreground or background `bash` commands are currently running.
fn draw_commands_pill(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    ongoing: &[crate::state::CommandViewItem],
) {
    if ongoing.is_empty() || area.width == 0 || area.height == 0 {
        return;
    }
    let count = ongoing.len();
    let spin = spinner_glyph(state);
    let primary = &ongoing[0];
    let cmd_preview = sanitize_terminal_text(
        &primary
            .command
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" ; "),
    );
    let mut spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(
                " {spin} {count} command{} ",
                if count == 1 { "" } else { "s" }
            ),
            Style::default()
                .fg(c_badge_fg())
                .bg(c_tool_accent())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {} ", primary.elapsed_display()),
            Style::default().fg(c_muted()),
        ),
    ];
    let reserved = 36usize;
    let cmd_budget = (area.width as usize).saturating_sub(reserved).max(10);
    spans.push(Span::styled(
        format!("$ {}", truncate_display(&cmd_preview, cmd_budget)),
        Style::default().fg(c_text_fg()),
    ));
    spans.push(Span::styled(
        "  (Ctrl+B /commands)",
        Style::default().fg(c_tool_accent()),
    ));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

/// Docked right-hand Commands sidebar rendered on wide terminals (`width >= 110`) whenever one or
/// more foreground or background `bash` commands are running.
fn draw_commands_sidebar(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    ongoing: &[crate::state::CommandViewItem],
) {
    state.command_sidebar_rect.set(area);
    let mut hit_rows = state.command_sidebar_rows.borrow_mut();
    hit_rows.clear();

    if area.width < 12 || area.height < 4 || ongoing.is_empty() {
        return;
    }

    let total = ongoing.len();
    let spin = spinner_glyph(state);
    let title = format!(" {spin} Commands ({total} running) ");

    let block = Block::default()
        .title_top(Line::from(Span::styled(
            title,
            Style::default()
                .fg(c_tool_accent())
                .add_modifier(Modifier::BOLD),
        )))
        .title_top(
            Line::from(Span::styled(" Ctrl+B ", Style::default().fg(c_muted()))).right_aligned(),
        )
        .title_bottom(
            Line::from(Span::styled(
                " click · Ctrl+B expand ",
                Style::default().fg(c_muted()),
            ))
            .right_aligned(),
        )
        .borders(Borders::ALL)
        .border_type(border_type(state))
        .border_style(Style::default().fg(c_tool_accent()));

    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let inner_w = inner.width as usize;
    let max_rows = inner.height as usize;
    let single = total == 1;

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut rendered = 0usize;

    for item in ongoing {
        let remaining = max_rows.saturating_sub(lines.len());
        if remaining < 2 {
            break;
        }
        let y_start = inner.y + (lines.len() as u16);

        // Header line: spinner + label (`bash` or `bg_1`) + optional [bg] + elapsed
        let elapsed_str = format!(" {}", item.elapsed_display());
        let bg_tag = if item.bg_id.is_some() { " [bg]" } else { "" };
        let desc_suffix = item
            .description
            .as_deref()
            .map(sanitize_terminal_text)
            .filter(|s| !s.is_empty());
        let mut hdr_spans = vec![
            Span::styled(
                format!("{spin} "),
                Style::default()
                    .fg(c_tool_accent())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                item.label(),
                Style::default()
                    .fg(c_tool_accent())
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        if !bg_tag.is_empty() {
            hdr_spans.push(Span::styled(
                bg_tag,
                Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
            ));
        }
        hdr_spans.push(Span::styled(elapsed_str.clone(), Style::default().fg(c_muted())));
        if let Some(desc) = desc_suffix {
            let used = 2 + item.label().width() + bg_tag.width() + elapsed_str.width() + 3;
            let budget = inner_w.saturating_sub(used);
            if budget >= 6 {
                hdr_spans.push(Span::styled(
                    format!(" · {}", truncate_display(&desc, budget)),
                    Style::default().fg(c_muted()),
                ));
            }
        }
        lines.push(Line::from(hdr_spans));

        // Command preview lines (up to 4 wrapped lines when single, 2 when multiple).
        let cmd_clean = format::sanitize_terminal_multiline(&item.command);
        let cmd_wrapped = format::wrap_plain(&cmd_clean, inner_w.saturating_sub(4).max(8));
        let max_cmd_lines = if single {
            4.min(max_rows.saturating_sub(lines.len()).saturating_sub(1).max(1))
        } else {
            2.min(max_rows.saturating_sub(lines.len()))
        };
        let cmd_shown = cmd_wrapped.len().min(max_cmd_lines);
        for (ci, cline) in cmd_wrapped.iter().take(cmd_shown).enumerate() {
            let prefix = if ci == 0 { "  $ " } else { "    " };
            lines.push(Line::from(vec![
                Span::styled(prefix, Style::default().fg(c_tool_accent())),
                Span::styled(
                    cline.clone(),
                    Style::default().fg(c_code_fg()).add_modifier(Modifier::BOLD),
                ),
            ]));
        }
        if cmd_wrapped.len() > cmd_shown && lines.len() < max_rows {
            let more_cmd = cmd_wrapped.len() - cmd_shown;
            lines.push(Line::from(Span::styled(
                format!("    … +{more_cmd} line{} (Ctrl+B)", if more_cmd == 1 { "" } else { "s" }),
                Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
            )));
        }

        // Latest live output tail lines (slice only the last 2 KiB before sanitizing so
        // 80ms redraws stay fast even for noisy commands).
        let left_after = max_rows.saturating_sub(lines.len());
        if left_after >= 1 {
            const SIDEBAR_SANITIZE_TAIL: usize = 2048;
            let raw_tail = if item.output.len() > SIDEBAR_SANITIZE_TAIL {
                let mut start = item.output.len() - SIDEBAR_SANITIZE_TAIL;
                while start < item.output.len() && !item.output.is_char_boundary(start) {
                    start += 1;
                }
                &item.output[start..]
            } else {
                item.output.as_str()
            };
            let out_clean = format::sanitize_terminal_multiline(raw_tail);
            let non_empty: Vec<&str> = out_clean
                .lines()
                .map(str::trim_end)
                .filter(|l| !l.trim().is_empty())
                .collect();
            if non_empty.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  waiting for output…",
                    Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
                )));
            } else {
                let tail_budget = if single {
                    // Use remaining panel height (minus 1 optional label row) for live output tail.
                    if left_after >= 3 {
                        lines.push(Line::from(Span::styled(
                            "  Latest output:",
                            Style::default().fg(c_muted()),
                        )));
                        max_rows.saturating_sub(lines.len())
                    } else {
                        left_after
                    }
                } else {
                    left_after.min(2)
                };
                let tail_w = inner_w.saturating_sub(2).max(8);
                let start = non_empty.len().saturating_sub(tail_budget);
                for ol in &non_empty[start..] {
                    if lines.len() >= max_rows {
                        break;
                    }
                    lines.push(Line::from(Span::styled(
                        format!("  {}", truncate_display(ol, tail_w)),
                        Style::default().fg(c_surface_fg()),
                    )));
                }
            }
        }

        let y_end = inner.y + (lines.len() as u16);
        hit_rows.push((y_start, y_end, item.id.clone()));
        rendered += 1;

        if !single && lines.len() < max_rows {
            lines.push(Line::default());
        }
    }

    if rendered < total && max_rows > 0 {
        let more = total - rendered;
        let more_line = Line::from(Span::styled(
            format!("  +{more} more (Ctrl+B)"),
            Style::default().fg(c_tool_accent()),
        ));
        if lines.len() >= max_rows {
            let reserved_rows = max_rows.saturating_sub(1);
            lines.truncate(reserved_rows);
            let max_hit_y = inner.y + reserved_rows as u16;
            hit_rows.retain_mut(|(y_start, y_end, _)| {
                if *y_end > max_hit_y {
                    *y_end = max_hit_y;
                }
                *y_start < *y_end
            });
        }
        lines.push(more_line);
    }

    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_external_harness_banner(frame: &mut Frame, area: Rect, state: &AppState) {
    let Some(ext) = state.connection.external_harness.as_ref() else {
        return;
    };
    if area.width == 0 || area.height == 0 {
        return;
    }
    let source = sanitize_terminal_text(&state.connection.source_label);
    let proto = ext.kind.protocol_label();
    let msg = if !state.connection.reachable && !state.connection.connecting {
        format!(
            "External harness `{}` not found on PATH · install/login or press {ALT_P_LABEL} (`/provider`) to switch",
            sanitize_terminal_text(&ext.command),
        )
    } else if area.width >= 104 {
        format!(
            "External harness: {source} ({proto}) · Backend owns tools/context; some Entropy features unavailable · /status"
        )
    } else {
        format!(
            "External harness: {source} · Some Entropy features unavailable · /status"
        )
    };
    let budget = (area.width as usize).saturating_sub(5).max(12);
    let spans = vec![
        Span::raw(" "),
        Span::styled(
            "⇄ ",
            Style::default()
                .fg(c_warn())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            truncate_display(&msg, budget),
            Style::default().fg(if !state.connection.reachable && !state.connection.connecting {
                c_err()
            } else {
                c_warn()
            }),
        ),
    ];
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(c_surface_bg())),
        area,
    );
}

fn draw_header(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    main_activity: Option<&crate::state::MainAgentActivity>,
) {
    let spin = if state.accessible_mode {
        "*"
    } else {
        SPINNER[(state.tick as usize) % SPINNER.len()]
    };
    let (brand_glyph, brand_color) = if state.accessible_mode {
        ("*", c_accent())
    } else if state.busy || state.connection.connecting {
        let phase = (state.tick as usize / 3) % BRAND_PULSE.len();
        let col = if phase.is_multiple_of(2) { c_accent() } else { c_accent_alt() };
        (BRAND_PULSE[phase], col)
    } else {
        ("◆", c_accent())
    };
    let mut left: Vec<Span<'static>> = vec![
        Span::raw(" "),
        Span::styled(
            format!("{brand_glyph} "),
            Style::default().fg(brand_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled("ENTROPY", Style::default().fg(c_text_fg()).add_modifier(Modifier::BOLD)),
    ];

    if let Some(ext_badge) = state.connection.external_harness_badge() {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            format!(" {ext_badge} "),
            Style::default()
                .fg(c_badge_fg())
                .bg(c_warn())
                .add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(ssh) = state.ssh_target.as_ref() {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            format!(" {} ", truncate_display(&ssh.badge(), 32)),
            Style::default()
                .fg(c_badge_fg())
                .bg(c_branch())
                .add_modifier(Modifier::BOLD),
        ));
    }

    if state.plan_mode {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            " PLAN ",
            Style::default()
                .fg(c_badge_fg())
                .bg(c_warn())
                .add_modifier(Modifier::BOLD),
        ));
    } else if state.minimal_context {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            " MINIMAL · BASH ",
            Style::default()
                .fg(c_badge_fg())
                .bg(c_warn())
                .add_modifier(Modifier::BOLD),
        ));
    }

    if state.chat.goal.is_some() {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            " GOAL ",
            Style::default()
                .fg(c_badge_fg())
                .bg(c_accent_alt())
                .add_modifier(Modifier::BOLD),
        ));
    }

    if state.sandbox.is_enabled() {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            format!(" {} ", state.sandbox.short_label().to_ascii_uppercase()),
            Style::default().fg(c_ok()).bg(c_diff_add_bg()).add_modifier(Modifier::BOLD),
        ));
    }

    if state.busy {
        if let Some(started) = state.turn_started_at {
            let total_secs = started.elapsed().as_secs_f32();
            let step_secs = state
                .step_started_at
                .map_or(0.0, |s| s.elapsed().as_secs_f32());
            let est_out_toks =
                ((state.streaming_content.len() + state.streaming_reasoning.len()) as f32) / 4.0;
            if step_secs >= 0.4 && est_out_toks >= 8.0 {
                let tps = est_out_toks / step_secs;
                left.push(Span::styled(
                    format!("  {spin} {total_secs:.1}s · "),
                    Style::default().fg(c_accent()),
                ));
                if tps >= 45.0 {
                    left.push(Span::styled(
                        format!("⚡{tps:.0} tok/s"),
                        Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
                    ));
                } else {
                    left.push(Span::styled(
                        format!("{tps:.0} tok/s"),
                        Style::default().fg(c_accent()),
                    ));
                }
            } else {
                left.push(Span::styled(
                    format!("  {spin} {total_secs:.1}s"),
                    Style::default().fg(c_accent()),
                ));
                if let Some(activity) = main_activity
                    && let Some(label) = activity.header_label()
                {
                    let act_color = match activity {
                        crate::state::MainAgentActivity::WaitingOnSubagents { .. } => c_branch(),
                        crate::state::MainAgentActivity::WaitingApproval(_) => c_warn(),
                        crate::state::MainAgentActivity::RunningTool { .. } => c_tool_accent(),
                        _ => c_muted(),
                    };
                    left.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
                    left.push(Span::styled(
                        sanitize_terminal_text(&label),
                        Style::default().fg(act_color),
                    ));
                }
            }
        } else {
            left.push(Span::styled(format!("  {spin}"), Style::default().fg(c_accent())));
        }
    }

    left.push(Span::styled("  ", Style::default()));
    left.push(Span::styled(
        sanitize_terminal_text(&state.project_name),
        Style::default().fg(c_text_fg()),
    ));

    if let Some(git) = &state.git {
        let color = if git.dirty > 0 { c_warn() } else { c_branch() };
        left.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        left.push(Span::styled(
            format!("⎇ {}", sanitize_terminal_text(&git.badge())),
            Style::default().fg(color),
        ));
    }

    // Only show non-default badges on left to keep normal sessions calm.
    let eff_approvals = state.effective_approvals();
    if eff_approvals == entropy::ApprovalPolicy::Never {
        left.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        left.push(Span::styled("auto", Style::default().fg(c_warn())));
    } else if eff_approvals == entropy::ApprovalPolicy::Everything {
        left.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        left.push(Span::styled(approval_label(eff_approvals), Style::default().fg(c_muted())));
    }
    if let Some(mgr) = &state.mcp_manager
        && mgr.tool_count() > 0
    {
        left.push(Span::styled(
            format!(" · mcp:{}", mgr.tool_count()),
            Style::default().fg(c_muted()),
        ));
    }
    if state.chat.parent_id.is_some() {
        left.push(Span::styled(" · branch", Style::default().fg(c_branch())));
    }
    if state.inline_mode {
        left.push(Span::styled(" · inline", Style::default().fg(c_muted())));
    }
    if state.raw_mode {
        left.push(Span::styled(" · raw", Style::default().fg(c_warn())));
    }

    // Right-aligned telemetry: model · source · context meter.
    let model_display = if !state.connection.model.is_empty() {
        format::sanitize_terminal_text(&state.connection.model)
    } else if state.connection.connecting {
        "connecting…".to_string()
    } else {
        "(no model)".to_string()
    };
    let clean_source = format::sanitize_terminal_text(&state.connection.source_label);

    let status_span = if state.connection.connecting {
        Span::styled(
            format!(" ({spin} {clean_source})"),
            Style::default().fg(c_accent()),
        )
    } else if state.connection.is_external_harness() {
        if state.connection.reachable {
            Span::styled(
                format!(" (external: {clean_source})"),
                Style::default().fg(c_warn()),
            )
        } else {
            Span::styled(
                format!(" ({clean_source}: not installed)"),
                Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
            )
        }
    } else if state.connection.reachable {
        Span::styled(
            format!(" ({clean_source})"),
            Style::default().fg(c_muted()),
        )
    } else if state.connection.missing_required_key() {
        Span::styled(
            format!(" ({clean_source}: key needed)"),
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            " (offline)",
            Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
        )
    };

    let pct = if state.usage_size > 0 {
        ((state.usage_used as f64 / state.usage_size as f64) * 100.0).round() as u64
    } else {
        0
    };
    let usage_color = if pct >= 80 {
        c_err()
    } else if pct >= 60 {
        c_warn()
    } else if state.usage_used > 0 {
        c_ok()
    } else {
        c_muted()
    };
    let bar = context_meter_bar(pct, 5);
    let usage_text = if state.usage_used > 0 {
        if state.usage_cached > 0 {
            let hit_pct = ((state.usage_cached.min(state.usage_used) as f64
                / state.usage_used as f64)
                * 100.0)
                .round() as u64;
            format!("{bar} {pct}% ⚡{hit_pct}%")
        } else {
            format!("{bar} {pct}%")
        }
    } else {
        format!("{bar} {}", fmt_tokens(state.usage_size))
    };

    let think_span = if state.connection.reasoning_effort != entropy::ReasoningEffort::Auto {
        Some(Span::styled(
            format!(" · think:{}", state.connection.reasoning_effort.short_label()),
            Style::default().fg(c_muted()),
        ))
    } else {
        None
    };

    let mut right: Vec<Span<'static>> = vec![
        Span::styled(model_display, Style::default().fg(c_accent_alt())),
        status_span,
    ];
    if let Some(span) = think_span {
        right.push(span);
    }
    if let Some((label, level)) = footer_budget_label(state) {
        let style = match level {
            entropy::BudgetLevel::Exhausted => {
                Style::default().fg(c_err()).add_modifier(Modifier::BOLD)
            }
            entropy::BudgetLevel::Warning => Style::default().fg(c_warn()),
            _ => Style::default().fg(c_muted()),
        };
        right.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        right.push(Span::styled(label, style));
    } else if let Some(usd) = state.total_session_cost_usd()
        && usd > 0.0
    {
        right.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        right.push(Span::styled(
            entropy::models::format_usd(usd),
            Style::default().fg(c_muted()),
        ));
    }
    right.extend([
        Span::styled(" · ", Style::default().fg(c_border_subtle())),
        Span::styled(usage_text, Style::default().fg(usage_color)),
        Span::raw(" "),
    ]);

    let total_w = area.width as usize;
    let left_w: usize = left.iter().map(|s| s.content.width()).sum();
    let right_w: usize = right.iter().map(|s| s.content.width()).sum();

    let mut combined: Vec<Span<'static>> = Vec::new();
    if left_w + right_w + 2 <= total_w {
        combined.extend(left);
        combined.push(Span::raw(" ".repeat(total_w - left_w - right_w)));
        combined.extend(right);
    } else if right_w + 10 <= total_w {
        // Truncate `left` cleanly so model name, cost, and context meter stay visible on narrow screens.
        let left_budget = total_w.saturating_sub(right_w + 2);
        let mut used = 0usize;
        for span in left {
            let sw = span.content.width();
            if used + sw <= left_budget {
                combined.push(span);
                used += sw;
            } else {
                let rem = left_budget.saturating_sub(used);
                if rem >= 2 {
                    combined.push(Span::styled(truncate_display(&span.content, rem), span.style));
                    used += rem;
                }
                break;
            }
        }
        let pad = total_w.saturating_sub(used + right_w).max(1);
        combined.push(Span::raw(" ".repeat(pad)));
        combined.extend(right);
    } else {
        // Very narrow split: keep Entropy badge + truncated model + context meter visible instead
        // of pushing telemetry off the right edge.
        let usage_span = right.iter().rev().nth(1).cloned();
        let usage_w = usage_span.as_ref().map_or(0, |s| s.content.width());
        let brand = left.into_iter().take(3).collect::<Vec<_>>();
        let brand_w: usize = brand.iter().map(|s| s.content.width()).sum();
        combined.extend(brand);
        let mid_budget = total_w.saturating_sub(brand_w + usage_w + 5);
        if mid_budget >= 4 && let Some(model_span) = right.into_iter().next() {
            combined.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
            combined.push(Span::styled(
                truncate_display(&model_span.content, mid_budget),
                model_span.style,
            ));
        }
        if let Some(u) = usage_span {
            let cur_w: usize = combined.iter().map(|s| s.content.width()).sum();
            let pad = total_w.saturating_sub(cur_w + usage_w + 1).max(1);
            combined.push(Span::raw(" ".repeat(pad)));
            combined.push(u);
            combined.push(Span::raw(" "));
        }
    }

    frame.render_widget(Paragraph::new(Line::from(combined)), area);
}

/// Renders a high-resolution fractional block gauge (`▏▎▍▌▋▊▉█` on `░`) giving 8× the visual
/// granularity of whole-cell meters in the exact same column budget.
/// Footer `$spent/$cap` budget label and level when a spending cap is set. Hidden on local
/// endpoints with no priced spend so free local models are never nagged about a cap.
pub(crate) fn footer_budget_label(state: &AppState) -> Option<(String, entropy::BudgetLevel)> {
    let snap = state.spend.snapshot();
    snap.limit_usd?;
    let local_and_free = snap.spent_usd <= 0.0
        && !state.connection.is_external_harness()
        && entropy::models::is_local_url(&state.connection.base_url);
    if local_and_free {
        return None;
    }
    Some((snap.short_label(), snap.level()))
}

pub(super) fn context_meter_bar(pct: u64, slots: usize) -> String {
    const PARTIALS: [char; 8] = ['░', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    let clamped = pct.min(100) as usize;
    let total_eighths = if clamped == 0 {
        0
    } else {
        ((clamped * slots * 8) / 100).clamp(1, slots * 8)
    };
    let full = total_eighths / 8;
    let rem = total_eighths % 8;
    let mut s = String::with_capacity(slots * 3);
    for i in 0..slots {
        if i < full {
            s.push('█');
        } else if i == full && rem > 0 {
            s.push(PARTIALS[rem]);
        } else {
            s.push('░');
        }
    }
    s
}


fn approval_action_rows(pending: &PendingApproval, has_feedback: bool, inner_w: usize) -> usize {
    if has_feedback {
        2
    } else if pending.is_sandbox_retry() {
        74usize.div_ceil(inner_w.max(20)).max(1)
    } else if pending.suggested_prefix_cached().is_some() {
        let est_cols: usize = if pending.name == "bash" { 108 } else { 84 };
        est_cols.div_ceil(inner_w.max(20)).max(1)
    } else {
        let est_cols: usize = if pending.name == "bash" { 66 } else { 54 };
        est_cols.div_ceil(inner_w.max(20)).max(1)
    }
}

fn draw_approval_bar(
    frame: &mut Frame,
    area: Rect,
    pending: &PendingApproval,
    feedback_draft: Option<&str>,
    accessible: bool,
) {
    let summary = pending.summary();
    let action_spans = if let Some(draft) = feedback_draft {
        vec![
            Span::styled(
                "Feedback: ",
                Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{}▎", sanitize_terminal_text(draft)),
                Style::default().fg(c_text_fg()),
            ),
            Span::styled("  (Enter send · Esc cancel)", Style::default().fg(c_muted())),
        ]
    } else if pending.is_sandbox_retry() {
        vec![
            Span::styled("[y]", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
            Span::raw(" Retry outside sandbox (once)  "),
            Span::styled("[v]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::raw(" Full  "),
            Span::styled("[n]", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
            Span::raw(" Keep sandboxed  "),
            Span::styled("[?]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::raw(" Explain"),
        ]
    } else {
        let mut spans = vec![
            Span::styled("[y]", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
            Span::raw(" Allow  "),
        ];
        if let Some(prefix) = pending.suggested_prefix_cached() {
            let short = truncate_inline(prefix, 16);
            spans.push(Span::styled(
                "[p]",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(format!(" Session `{short}`  ")));
            if pending.name == "bash" {
                spans.push(Span::styled(
                    "[P]",
                    Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD),
                ));
                spans.push(Span::raw(" Save  "));
            }
        }
        spans.extend([
            Span::styled("[v]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::raw(" Full  "),
            Span::styled("[a]", Style::default().fg(c_warn()).add_modifier(Modifier::BOLD)),
            Span::raw(" Auto-all  "),
            Span::styled("[n]", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
            Span::raw(" Deny  "),
            Span::styled("[f]", Style::default().fg(c_muted()).add_modifier(Modifier::BOLD)),
            Span::raw(" Feedback"),
        ]);
        if pending.name == "bash" {
            spans.extend([
                Span::raw("  "),
                Span::styled("[?]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                Span::raw(" Explain"),
            ]);
        }
        spans
    };

    let inner_w = area.width.saturating_sub(4) as usize;
    let clean_name = if pending.is_sandbox_retry() {
        "bash (outside sandbox)".to_string()
    } else {
        format::sanitize_terminal_text(&pending.name)
    };
    let summary_budget = area
        .width
        .saturating_sub((clean_name.width() + 6).min(area.width as usize) as u16)
        as usize;
    let mut lines = vec![Line::from(vec![
        Span::styled(
            format!(" {clean_name} "),
            Style::default()
                .fg(c_badge_fg())
                .bg(c_warn())
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::raw(truncate_display(summary, summary_budget.max(8))),
    ])];

    // Show colored unified-diff preview lines before approving `edit` / `write` calls.
    let inner_w_for_actions = area.width.saturating_sub(2).max(20) as usize;
    let action_rows = approval_action_rows(pending, feedback_draft.is_some(), inner_w_for_actions);
    let diff_budget = (area.height.saturating_sub(2) as usize).saturating_sub(1 + action_rows);
    if diff_budget > 0 && !pending.diff_preview.is_empty() {
        let max_cols = inner_w.saturating_sub(2).max(12);
        for raw_line in pending.diff_preview.iter().take(diff_budget) {
            let clipped = truncate_display(raw_line, max_cols);
            let style = if raw_line.starts_with('+') {
                Style::default().fg(c_ok()).bg(c_diff_add_bg())
            } else if raw_line.starts_with('-') {
                Style::default().fg(c_err()).bg(c_diff_del_bg())
            } else if raw_line.starts_with("@@") {
                Style::default().fg(c_accent())
            } else {
                Style::default().fg(c_muted())
            };
            lines.push(Line::from(Span::styled(format!("  {clipped}"), style)));
        }
    }

    lines.push(Line::from(action_spans));
    let title = if pending.is_sandbox_retry() {
        " Sandbox Blocked — One-Shot Retry Outside Sandbox? "
    } else {
        " Tool Approval Required "
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_type(border_type_for(accessible))
        .border_style(Style::default().fg(c_warn()));
    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), area);
}

fn draw_question_card(
    frame: &mut Frame,
    area: Rect,
    qstate: &crate::state::PendingQuestionState,
    accessible: bool,
) {
    if area.width < 12 || area.height < 4 {
        return;
    }
    let Some(q) = qstate.active_question() else {
        return;
    };
    let inner_w = area.width.saturating_sub(2) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    if qstate.questions.len() > 1 {
        let mut tab_spans: Vec<Span<'static>> = Vec::new();
        for idx in 0..qstate.questions.len() {
            let active = idx == qstate.current_q;
            let answered = qstate.question_has_answer(idx);
            let mark = if answered { "✓" } else { "·" };
            let label = format!(" Q{} {mark} ", idx + 1);
            let style = if active {
                Style::default()
                    .fg(c_badge_fg())
                    .bg(c_accent())
                    .add_modifier(Modifier::BOLD)
            } else if answered {
                Style::default().fg(c_ok())
            } else {
                Style::default().fg(c_muted())
            };
            tab_spans.push(Span::styled(label, style));
            tab_spans.push(Span::raw(" "));
        }
        lines.push(Line::from(tab_spans));
    }

    lines.push(Line::from(Span::styled(
        truncate_display(&sanitize_terminal_text(&q.question), inner_w),
        Style::default()
            .fg(c_surface_fg())
            .add_modifier(Modifier::BOLD),
    )));

    let selected_set = qstate.selections.get(qstate.current_q);
    for (idx, opt) in q.options.iter().enumerate() {
        let focused = idx == qstate.option_cursor;
        let checked = selected_set.is_some_and(|s| s.contains(&idx));
        let prefix = if q.multi_select {
            if checked { "[x]" } else { "[ ]" }
        } else if checked {
            "(●)"
        } else {
            "( )"
        };
        let pointer = if focused { "▸ " } else { "  " };
        let clean = sanitize_terminal_text(opt);
        let style = if focused {
            Style::default()
                .fg(c_accent())
                .add_modifier(Modifier::BOLD)
        } else if checked {
            Style::default().fg(c_ok())
        } else {
            Style::default().fg(c_text_fg())
        };
        lines.push(Line::from(Span::styled(
            truncate_display(&format!("{pointer}{}. {prefix} {clean}", idx + 1), inner_w),
            style,
        )));
    }

    // "Other…" custom freeform option at the end.
    let other_focused = qstate.is_on_other();
    let custom_val = qstate
        .custom_answers
        .get(qstate.current_q)
        .map(String::as_str)
        .unwrap_or("");
    let pointer = if other_focused { "▸ " } else { "  " };
    let other_label = if qstate.editing_custom {
        format!("{pointer}Other: {}▏", sanitize_terminal_text(custom_val))
    } else if !custom_val.trim().is_empty() {
        format!("{pointer}Other: {}", sanitize_terminal_text(custom_val))
    } else {
        format!("{pointer}Other… (custom answer)")
    };
    let other_style = if qstate.editing_custom {
        Style::default()
            .fg(c_warn())
            .add_modifier(Modifier::BOLD)
    } else if other_focused {
        Style::default()
            .fg(c_accent())
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(c_muted())
    };
    lines.push(Line::from(Span::styled(
        truncate_display(&other_label, inner_w),
        other_style,
    )));

    let hint = if qstate.editing_custom {
        "Enter confirm · Esc cancel edit"
    } else if q.multi_select {
        "↑↓ move · Space toggle · Enter confirm · Tab next · Esc skip"
    } else if qstate.questions.len() > 1 {
        "↑↓/1-6 choose · Enter confirm · Tab switch · Esc skip"
    } else {
        "↑↓/1-6 choose · Enter confirm · Esc skip"
    };
    lines.push(Line::from(Span::styled(
        truncate_display(hint, inner_w),
        Style::default().fg(c_muted()),
    )));

    let title = format!(
        " Clarify ({}/{}) ",
        qstate.current_q + 1,
        qstate.questions.len()
    );
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_type(border_type_for(accessible))
        .border_style(Style::default().fg(c_accent()));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn format_bytes_short(bytes: u64) -> String {
    if bytes >= 1_048_576 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn draw_update_progress_strip(
    frame: &mut Frame,
    area: Rect,
    upd: &crate::state::UpdateProgressState,
    tick: u64,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let spin = SPINNER[(tick as usize) % SPINNER.len()];
    let bar_w: usize = if area.width >= 90 {
        18
    } else if area.width >= 60 {
        12
    } else {
        0
    };
    let elapsed_s = upd.started_at.elapsed().as_secs_f64();

    let mut spans: Vec<Span<'static>> = vec![
        Span::raw(" "),
        Span::styled(
            format!("{spin} "),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ),
    ];

    let push_shimmer_bar = |spans: &mut Vec<Span<'static>>, width: usize, tick: u64| {
        if width == 0 {
            return;
        }
        let pulse = 4usize.min(width);
        let travel = width.saturating_sub(pulse).max(1);
        let cycle = travel * 2;
        let step = (tick as usize) % cycle.max(1);
        let pos = if step <= travel { step } else { cycle - step };
        let left = "░".repeat(pos);
        let mid = "█".repeat(pulse);
        let right = "░".repeat(width.saturating_sub(pos + pulse));
        spans.push(Span::raw(" "));
        if !left.is_empty() {
            spans.push(Span::styled(left, Style::default().fg(c_border_subtle())));
        }
        spans.push(Span::styled(mid, Style::default().fg(c_accent_alt())));
        if !right.is_empty() {
            spans.push(Span::styled(right, Style::default().fg(c_border_subtle())));
        }
    };

    match &upd.stage {
        entropy::UpdateProgress::FetchingMetadata { target } => {
            let label = match target {
                Some(t) => format!(
                    "Update {} · Checking release",
                    sanitize_terminal_text(t)
                ),
                None => format!("Update v{} · Checking GitHub Releases", entropy::CURRENT_VERSION),
            };
            spans.push(Span::styled(
                label,
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ));
            push_shimmer_bar(&mut spans, bar_w, tick);
            spans.push(Span::styled(
                format!(" · {elapsed_s:.1}s"),
                Style::default().fg(c_muted()),
            ));
        }
        entropy::UpdateProgress::FetchingChecksums { tag } => {
            let clean_tag = sanitize_terminal_text(tag);
            spans.push(Span::styled(
                format!("Update {clean_tag} · Fetching SHA256SUMS.txt"),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ));
            push_shimmer_bar(&mut spans, bar_w, tick);
            spans.push(Span::styled(
                format!(" · {elapsed_s:.1}s"),
                Style::default().fg(c_muted()),
            ));
        }
        entropy::UpdateProgress::Downloading {
            tag,
            downloaded_bytes,
            total_bytes,
            ..
        } => {
            let clean_tag = sanitize_terminal_text(tag);
            spans.push(Span::styled(
                format!("Update v{} → {clean_tag}", entropy::CURRENT_VERSION),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(" · Downloading", Style::default().fg(c_accent())));
            if let Some(total) = total_bytes.filter(|&t| t > 0) {
                let pct = ((downloaded_bytes.saturating_mul(100)) / total).min(100);
                if bar_w > 0 {
                    let filled = ((pct as usize) * bar_w) / 100;
                    spans.push(Span::raw(" "));
                    if filled > 0 {
                        spans.push(Span::styled("█".repeat(filled), Style::default().fg(c_accent())));
                    }
                    if bar_w > filled {
                        spans.push(Span::styled(
                            "░".repeat(bar_w - filled),
                            Style::default().fg(c_border_subtle()),
                        ));
                    }
                }
                spans.push(Span::styled(
                    format!(" {pct:>3}%"),
                    Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                ));
                let mut meta = format!(
                    " · {} / {}",
                    format_bytes_short(*downloaded_bytes),
                    format_bytes_short(total)
                );
                if upd.bytes_per_sec > 1024.0 {
                    meta.push_str(&format!(
                        " · {:.1} MB/s",
                        upd.bytes_per_sec / 1_048_576.0
                    ));
                    if total > *downloaded_bytes {
                        let eta = ((total - *downloaded_bytes) as f64 / upd.bytes_per_sec).ceil() as u64;
                        meta.push_str(&format!(" · ~{eta}s"));
                    }
                }
                spans.push(Span::styled(meta, Style::default().fg(c_muted())));
            } else {
                push_shimmer_bar(&mut spans, bar_w, tick);
                let mut meta = format!(" · {}", format_bytes_short(*downloaded_bytes));
                if upd.bytes_per_sec > 1024.0 {
                    meta.push_str(&format!(" · {:.1} MB/s", upd.bytes_per_sec / 1_048_576.0));
                }
                spans.push(Span::styled(meta, Style::default().fg(c_muted())));
            }
        }
        entropy::UpdateProgress::VerifyingChecksum { tag } => {
            let clean_tag = sanitize_terminal_text(tag);
            spans.push(Span::styled(
                format!("Update {clean_tag} · Verifying SHA-256"),
                Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
            ));
            push_shimmer_bar(&mut spans, bar_w, tick);
        }
        entropy::UpdateProgress::Installing { tag } => {
            let clean_tag = sanitize_terminal_text(tag);
            spans.push(Span::styled(
                format!("Update {clean_tag} · Extracting & installing"),
                Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
            ));
            push_shimmer_bar(&mut spans, bar_w, tick);
        }
    }

    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(c_surface_bg())),
        area,
    );
}

fn draw_threads_strip(frame: &mut Frame, area: Rect, state: &AppState) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let counts = state.thread_counts();
    if counts.total <= 1 {
        return;
    }
    let spin = spinner_glyph(state);
    let mut spans: Vec<Span<'static>> = vec![Span::raw(" ")];

    if counts.asking > 0 {
        spans.push(Span::styled(
            "⚠ ",
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ));
    } else if counts.working > 0 {
        spans.push(Span::styled(
            format!("{spin} "),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ));
    } else {
        spans.push(Span::styled("◈ ", Style::default().fg(c_muted())));
    }

    let compact = area.width < 84;
    if compact {
        spans.push(Span::styled(
            format!("{} threads", counts.total),
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD),
        ));
        if counts.working > 0 {
            spans.push(Span::styled(
                format!(" · {} working", counts.working),
                Style::default().fg(c_accent()),
            ));
        }
        if counts.asking > 0 {
            spans.push(Span::styled(
                format!(" · {} asking", counts.asking),
                Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
            ));
        }
        if counts.idle > 0 {
            spans.push(Span::styled(
                format!(" · {} idle", counts.idle),
                Style::default().fg(c_muted()),
            ));
        }
        spans.push(Span::styled(" | ", Style::default().fg(c_border_subtle())));
        spans.push(Span::styled(
            ALT_T_LABEL,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ));
    } else {
        spans.push(Span::styled(
            format!("{} threads open.", counts.total),
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD),
        ));
        if counts.working > 0 {
            spans.push(Span::styled(
                format!(" {} working.", counts.working),
                Style::default().fg(c_accent()),
            ));
        }
        if counts.asking > 0 {
            spans.push(Span::styled(
                format!(" {} asking for input.", counts.asking),
                Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
            ));
        }
        if counts.idle > 0 {
            spans.push(Span::styled(
                format!(" {} idle.", counts.idle),
                Style::default().fg(c_muted()),
            ));
        }
        spans.push(Span::styled(" | Press ", Style::default().fg(c_border_subtle())));
        spans.push(Span::styled(
            ALT_T_LABEL,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            " to show threads",
            Style::default().fg(c_muted()),
        ));
    }

    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(c_surface_bg())),
        area,
    );
}

fn draw_composer(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    subagent_sidebar_active: bool,
) {
    let has_running_subagents = state.running_subagent_count() > 0;
    let has_compact_subagent_strip = !state.subagent_order.is_empty() && !subagent_sidebar_active;
    let (title, border_color) = if state.pending_approval.is_some() {
        (" Approval ", c_warn())
    } else if state.composer.text.starts_with('!') && !state.busy {
        (" Shell ! ", c_warn())
    } else if state.busy {
        (
            if has_running_subagents {
                if cfg!(target_os = "macos") {
                    " Steer Entropy (main) · Opt+Enter follow-up "
                } else {
                    " Steer Entropy (main) · Alt+Enter follow-up "
                }
            } else if cfg!(target_os = "macos") {
                " Steer · Opt+Enter follow-up "
            } else {
                " Steer · Alt+Enter follow-up "
            },
            c_accent(),
        )
    } else if state.connection.connecting {
        (" Connecting… (Enter queues) ", c_border_focus())
    } else if state.plan_mode {
        (" Plan (read-only) ", c_warn())
    } else if state.minimal_context {
        if state.effective_approvals() == entropy::ApprovalPolicy::Never {
            (" Minimal (bash-only · auto-run) ", c_warn())
        } else {
            (" Minimal (bash-only) ", c_warn())
        }
    } else if has_compact_subagent_strip {
        (
            " Prompt → Entropy (main) ",
            if !state.composer.text.is_empty() {
                c_border_focus()
            } else {
                c_border_subtle()
            },
        )
    } else if !state.composer.text.is_empty() {
        (" Prompt ", c_border_focus())
    } else {
        (" Prompt ", c_border_subtle())
    };

    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(if border_color == c_border_subtle() {
                c_muted()
            } else {
                border_color
            }),
        ))
        .borders(Borders::ALL)
        .border_type(border_type(state))
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);

    let vim_hint = state.vim_composer_enabled.then_some(if state.composer_vim_normal {
        "NORMAL"
    } else {
        "INSERT"
    });

    if state.composer.text.is_empty() {
        let block = if let Some(v) = vim_hint {
            block.title_top(
                Line::from(Span::styled(format!(" {v} "), Style::default().fg(c_muted())))
                    .right_aligned(),
            )
        } else {
            block
        };
        let placeholder = if state.busy {
            if has_running_subagents {
                if cfg!(target_os = "macos") {
                    "Message main Entropy agent (sub-agents run independently) · Opt+Enter follow-up…"
                } else {
                    "Message main Entropy agent (sub-agents run independently) · Alt+Enter follow-up…"
                }
            } else if cfg!(target_os = "macos") {
                "Type to steer mid-turn · Opt+Enter to queue follow-up…"
            } else {
                "Type to steer mid-turn · Alt+Enter to queue follow-up…"
            }
        } else if state.plan_mode {
            "Ask Entropy to inspect, plan, or review…"
        } else if state.minimal_context {
            if state.effective_approvals() == entropy::ApprovalPolicy::Never {
                "Minimal bash-only mode (approvals OFF; /minimal off to restore)…"
            } else {
                "Minimal bash-only mode (/minimal off to restore)…"
            }
        } else {
            "Ask Entropy to inspect, edit, or run tests…"
        };
        let shown = truncate_display(placeholder, inner.width.max(1) as usize);
        let display = Paragraph::new(Span::styled(shown, Style::default().fg(c_muted())));
        frame.render_widget(display.block(block), area);
        if state.overlay.is_none()
            && state.pending_approval.is_none()
            && state.pending_question.is_none()
            && state.transcript_search.is_none()
            && state.transcript_copy_mode.is_none()
            && inner.width > 0
            && inner.height > 0
        {
            frame.set_cursor_position((inner.x, inner.y));
        }
        return;
    }

    let inner_w = inner.width.max(1) as usize;
    let inner_h = inner.height.max(1) as usize;
    let (total_rows, cursor_row, cursor_col, scroll_y, mut visible_lines) =
        state
            .composer
            .with_wrapped_layout(inner_w, |wrapped_rows, (cursor_row, cursor_col)| {
                let total_rows = wrapped_rows.len();
                let scroll_y = if cursor_row >= inner_h {
                    cursor_row + 1 - inner_h
                } else {
                    0
                };
                let visible_lines: Vec<Line<'static>> = wrapped_rows
                    .iter()
                    .enumerate()
                    .skip(scroll_y)
                    .take(inner_h)
                    .map(|(row_idx, row)| style_composer_row(row, row_idx == 0))
                    .collect();
                (total_rows, cursor_row, cursor_col, scroll_y, visible_lines)
            });
    // Render Fish-style inline history ghost-text suffix in dim style on single-line drafts.
    if total_rows == 1
        && let Some(ghost) = state.composer.history_ghost_suffix()
        && let Some(first_line) = visible_lines.first_mut()
    {
        let avail = inner_w.saturating_sub(cursor_col);
        if avail > 1 {
            first_line.spans.push(Span::styled(
                truncate_display(ghost, avail),
                Style::default().fg(c_muted()),
            ));
        }
    }
    let est_draft_chars = state.composer.expanded_char_estimate();
    let draft_tok_hint = (est_draft_chars >= 240).then(|| format!("~{} tok", est_draft_chars.div_ceil(4)));
    let right_badge = match (total_rows > inner_h, draft_tok_hint, vim_hint) {
        (true, Some(tok), Some(v)) => {
            let above = if scroll_y > 0 { "↑" } else { "" };
            let below = if scroll_y + inner_h < total_rows { "↓" } else { "" };
            Some(format!(" {v} · {tok} · {above}{below} {}/{total_rows} ", cursor_row + 1))
        }
        (true, Some(tok), None) => {
            let above = if scroll_y > 0 { "↑" } else { "" };
            let below = if scroll_y + inner_h < total_rows { "↓" } else { "" };
            Some(format!(" {tok} · {above}{below} {}/{total_rows} ", cursor_row + 1))
        }
        (true, None, Some(v)) => {
            let above = if scroll_y > 0 { "↑" } else { "" };
            let below = if scroll_y + inner_h < total_rows { "↓" } else { "" };
            Some(format!(" {v} · {above}{below} {}/{total_rows} ", cursor_row + 1))
        }
        (true, None, None) => {
            let above = if scroll_y > 0 { "↑" } else { "" };
            let below = if scroll_y + inner_h < total_rows { "↓" } else { "" };
            Some(format!(" {above}{below} {}/{total_rows} ", cursor_row + 1))
        }
        (false, Some(tok), Some(v)) => Some(format!(" {v} · {tok} ")),
        (false, Some(tok), None) => Some(format!(" {tok} ")),
        (false, None, Some(v)) => Some(format!(" {v} ")),
        (false, None, None) => None,
    };
    let block = if let Some(badge) = right_badge {
        block.title_top(
            Line::from(Span::styled(badge, Style::default().fg(c_muted()))).right_aligned(),
        )
    } else {
        block
    };
    frame.render_widget(Paragraph::new(visible_lines).block(block), area);

    if state.overlay.is_none()
        && state.pending_approval.is_none()
        && state.pending_question.is_none()
        && state.transcript_search.is_none()
        && state.transcript_copy_mode.is_none()
        && inner.width > 0
        && inner.height > 0
    {
        let vis_row = cursor_row.saturating_sub(scroll_y);
        let x = inner.x + (cursor_col as u16).min(inner.width.saturating_sub(1));
        let y = inner.y + (vis_row as u16).min(inner.height.saturating_sub(1));
        frame.set_cursor_position((x, y));
    }
}

/// Applies subtle token highlighting in the composer for leading `/commands`, `!shell` prefixes,
/// `@file` mentions, and `[Pasted text #...]` collapsed paste chips.
fn style_composer_row(row: &str, is_first_row: bool) -> Line<'static> {
    if row.is_empty() {
        return Line::from("");
    }
    let plain = Style::default().fg(c_text_fg());
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut cursor = 0usize;

    if is_first_row && row.starts_with('!') {
        spans.push(Span::styled(
            "!".to_string(),
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ));
        cursor = 1;
    } else if is_first_row && row.starts_with('/') {
        let cmd_end = row
            .find(char::is_whitespace)
            .unwrap_or(row.len());
        spans.push(Span::styled(
            row[..cmd_end].to_string(),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ));
        cursor = cmd_end;
    }

    let bytes = row.as_bytes();
    let mut seg_start = cursor;
    while cursor < bytes.len() {
        let b = bytes[cursor];
        // Collapsed large-paste chip `[Pasted #1 · 42 lines]`
        if b == b'['
            && row[cursor..].starts_with("[Pasted #")
            && let Some(rel_end) = row[cursor..].find(']')
        {
            if cursor > seg_start {
                spans.push(Span::styled(row[seg_start..cursor].to_string(), plain));
            }
            let chip_end = cursor + rel_end + 1;
            spans.push(Span::styled(
                row[cursor..chip_end].to_string(),
                Style::default()
                    .fg(c_accent_alt())
                    .bg(c_surface_bg())
                    .add_modifier(Modifier::BOLD),
            ));
            cursor = chip_end;
            seg_start = cursor;
            continue;
        }
        // `@file` mention at start or after whitespace.
        let at_word_start = cursor == 0 || bytes[cursor - 1].is_ascii_whitespace();
        if b == b'@' && at_word_start && cursor + 1 < bytes.len() && !bytes[cursor + 1].is_ascii_whitespace() {
            if cursor > seg_start {
                spans.push(Span::styled(row[seg_start..cursor].to_string(), plain));
            }
            let mut end = cursor + 1;
            while end < bytes.len() && !bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            let mention = &row[cursor..end];
            if let Some(hash_idx) = mention.rfind('#')
                && hash_idx > 1
                && entropy::mentions::parse_file_range_mention(&mention[1..]).is_some()
            {
                spans.push(Span::styled(
                    mention[..hash_idx].to_string(),
                    Style::default().fg(c_branch()),
                ));
                spans.push(Span::styled(
                    mention[hash_idx..].to_string(),
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ));
            } else {
                spans.push(Span::styled(
                    mention.to_string(),
                    Style::default().fg(c_branch()),
                ));
            }
            cursor = end;
            seg_start = cursor;
            continue;
        }
        cursor += row[cursor..].chars().next().map_or(1, char::len_utf8);
    }
    if seg_start < row.len() {
        spans.push(Span::styled(row[seg_start..].to_string(), plain));
    }
    Line::from(spans)
}

/// Computes a centered scroll window `(start, end)` of up to `inner_rows` items over `total`
/// entries so the selected row stays near the vertical midpoint with equal context above and
/// below, clamping cleanly at the top and bottom edges of the list.
pub(super) fn centered_scroll_window(
    total: usize,
    selected: usize,
    inner_rows: usize,
) -> (usize, usize) {
    if total == 0 || inner_rows == 0 {
        return (0, 0);
    }
    let visible = inner_rows.min(total);
    let sel = selected.min(total - 1);
    let start = sel.saturating_sub(visible / 2).min(total - visible);
    (start, start + visible)
}

fn draw_slash_popup(
    frame: &mut Frame,
    screen: Rect,
    composer_area: Rect,
    suggestions: &[SlashSuggestion],
    selected: usize,
    accessible: bool,
) {
    const MAX_VISIBLE: usize = 9;
    let visible_count = suggestions.len().min(MAX_VISIBLE);
    let height = (visible_count as u16) + 2;
    let min_y = screen.y.saturating_add(1);
    let max_above = composer_area.y.saturating_sub(min_y);
    if max_above < 3 {
        return;
    }
    let popup_h = height.min(max_above);
    let popup_w = composer_area.width.clamp(34, 78).min(screen.width);
    let popup_y = composer_area.y.saturating_sub(popup_h);
    let popup_area = Rect {
        x: composer_area.x,
        y: popup_y,
        width: popup_w,
        height: popup_h,
    }
    .intersection(screen);
    if popup_area.width == 0 || popup_area.height < 3 {
        return;
    }
    let popup_h = popup_area.height;
    let popup_w = popup_area.width;

    frame.render_widget(Clear, popup_area);

    let sel = selected.min(suggestions.len().saturating_sub(1));
    let inner_rows = popup_h.saturating_sub(2) as usize;
    let (window_start, window_end) = centered_scroll_window(suggestions.len(), sel, inner_rows);

    let inner_w = popup_w.saturating_sub(2) as usize;
    let items: Vec<ListItem> = suggestions[window_start..window_end]
        .iter()
        .enumerate()
        .map(|(offset, item)| {
            let is_sel = window_start + offset == sel;
            let sel_uses_reverse = is_sel && c_user_bg() == Color::Reset;
            let row_bg = if is_sel { c_user_bg() } else { c_surface_bg() };
            let row_mod = if sel_uses_reverse {
                Modifier::REVERSED
            } else {
                Modifier::empty()
            };
            let prefix = if is_sel { "▸ " } else { "  " };

            let clean_label = format::sanitize_terminal_text(&item.label);
            let mut spans = vec![
                Span::styled(
                    prefix,
                    Style::default()
                        .fg(if is_sel { c_accent() } else { c_muted() })
                        .bg(row_bg)
                        .add_modifier(row_mod),
                ),
                Span::styled(
                    clean_label.clone(),
                    Style::default()
                        .fg(if is_sel { c_user_fg() } else { c_accent() })
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD | row_mod),
                ),
            ];
            let mut used = prefix.width() + clean_label.width();

            if !item.arg_hint.is_empty() {
                let clean_hint = format::sanitize_terminal_text(&item.arg_hint);
                if !clean_hint.is_empty() {
                    let hint = format!(" {clean_hint}");
                    used += hint.width();
                    spans.push(Span::styled(
                        hint,
                        Style::default().fg(c_muted()).bg(row_bg).add_modifier(row_mod),
                    ));
                }
            }

            let col_target = 24usize.min(inner_w / 2);
            let gap = col_target.saturating_sub(used).max(2);
            spans.push(Span::styled(
                " ".repeat(gap),
                Style::default().bg(row_bg).add_modifier(row_mod),
            ));
            used += gap;

            let badge_text = item.badge.as_ref().and_then(|b| {
                let clean = format::sanitize_terminal_text(b);
                (!clean.is_empty()).then(|| format!(" [{clean}]"))
            });
            let badge_w = badge_text.as_ref().map_or(0, |b| b.width());
            let desc_budget = inner_w.saturating_sub(used + badge_w + 1);
            if desc_budget > 3 {
                let desc = truncate_display(&item.description, desc_budget);
                used += desc.width();
                spans.push(Span::styled(
                    desc,
                    Style::default()
                        .fg(if is_sel { c_user_fg() } else { c_muted() })
                        .bg(row_bg)
                        .add_modifier(row_mod),
                ));
            }
            if let Some(badge) = badge_text
                && used + badge_w <= inner_w
            {
                used += badge_w;
                spans.push(Span::styled(
                    badge,
                    Style::default().fg(c_accent_alt()).bg(row_bg).add_modifier(row_mod),
                ));
            }
            if used < inner_w {
                spans.push(Span::styled(
                    " ".repeat(inner_w - used),
                    Style::default().bg(row_bg).add_modifier(row_mod),
                ));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();

    let count_label = if suggestions.len() > inner_rows {
        format!(" ({}/{}) ", sel + 1, suggestions.len())
    } else {
        String::new()
    };
    let title = format!(" Commands{count_label}· Tab complete · Enter run · Esc hide ");
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_type(border_type_for(accessible))
        .border_style(Style::default().fg(c_accent()))
        .style(Style::default().fg(c_surface_fg()).bg(c_surface_bg()));

    frame.render_widget(List::new(items).block(block), popup_area);
}

fn draw_attachments_strip(frame: &mut Frame, area: Rect, state: &AppState) {
    let mut spans = vec![Span::styled(" Attached: ", Style::default().fg(c_muted()))];
    for img in &state.pending_images {
        spans.push(Span::styled(
            format!(
                " {} ({}KB) ",
                sanitize_terminal_text(&img.name),
                img.size_bytes.div_ceil(1024)
            ),
            Style::default().fg(c_user_fg()).bg(c_user_bg()),
        ));
        spans.push(Span::raw(" "));
    }
    spans.push(Span::styled("(/detach to clear)", Style::default().fg(c_muted())));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_at_popup(
    frame: &mut Frame,
    screen: Rect,
    composer_area: Rect,
    items: &[String],
    selected: usize,
    accessible: bool,
) {
    const MAX_VISIBLE: usize = 9;
    let visible_count = items.len().min(MAX_VISIBLE);
    let height = (visible_count as u16) + 2;
    let min_y = screen.y.saturating_add(1);
    let max_above = composer_area.y.saturating_sub(min_y);
    if max_above < 3 {
        return;
    }
    let popup_h = height.min(max_above);
    let popup_w = composer_area.width.clamp(32, 74).min(screen.width);
    let popup_y = composer_area.y.saturating_sub(popup_h);
    let popup_area = Rect {
        x: composer_area.x,
        y: popup_y,
        width: popup_w,
        height: popup_h,
    }
    .intersection(screen);
    if popup_area.width == 0 || popup_area.height < 3 {
        return;
    }
    let popup_h = popup_area.height;
    let popup_w = popup_area.width;

    frame.render_widget(Clear, popup_area);

    let sel = selected.min(items.len().saturating_sub(1));
    let inner_rows = popup_h.saturating_sub(2) as usize;
    let (window_start, window_end) = centered_scroll_window(items.len(), sel, inner_rows);
    let inner_w = popup_w.saturating_sub(2) as usize;

    let list_items: Vec<ListItem> = items[window_start..window_end]
        .iter()
        .enumerate()
        .map(|(offset, path)| {
            let is_sel = window_start + offset == sel;
            let sel_uses_reverse = is_sel && c_user_bg() == Color::Reset;
            let row_bg = if is_sel { c_user_bg() } else { c_surface_bg() };
            let row_mod = if sel_uses_reverse {
                Modifier::REVERSED
            } else {
                Modifier::empty()
            };
            let prefix = if is_sel { "▸ @" } else { "  @" };
            let shown = truncate_display(path, inner_w.saturating_sub(prefix.width() + 1));
            let used = prefix.width() + shown.width();
            let mut spans = vec![
                Span::styled(
                    prefix,
                    Style::default()
                        .fg(if is_sel { c_accent() } else { c_muted() })
                        .bg(row_bg)
                        .add_modifier(row_mod),
                ),
                Span::styled(
                    shown,
                    Style::default()
                        .fg(if is_sel { c_user_fg() } else { c_surface_fg() })
                        .bg(row_bg)
                        .add_modifier(row_mod),
                ),
            ];
            if used < inner_w {
                spans.push(Span::styled(
                    " ".repeat(inner_w - used),
                    Style::default().bg(row_bg).add_modifier(row_mod),
                ));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();

    let block = Block::default()
        .title(" Files (@mention · Tab/Enter insert · ↑↓ pick · Esc hide) ")
        .borders(Borders::ALL)
        .border_type(border_type_for(accessible))
        .border_style(Style::default().fg(c_accent_alt()))
        .style(Style::default().fg(c_surface_fg()).bg(c_surface_bg()));
    frame.render_widget(List::new(list_items).block(block), popup_area);
}

fn draw_footer(frame: &mut Frame, area: Rect, state: &AppState, has_ongoing_commands: bool) {
    let max_scroll = state.max_scroll.get();
    let clamped = if state.auto_follow || max_scroll == 0 {
        0
    } else if let Some(top) = state.scroll_top_anchor.get() {
        max_scroll.saturating_sub(top.min(max_scroll))
    } else {
        state.scroll_from_bottom.min(max_scroll)
    };
    let mut left: Vec<Span<'static>> = vec![Span::raw(" ")];
    // Effective (possibly remapped) key for an action; empty when unbound (hint is skipped).
    let key_hint = |id: &str| state.keymap.hint(id).unwrap_or_default();

    let push_hint = |spans: &mut Vec<Span<'static>>, key: &str, label: &str| {
        if key.is_empty() {
            return;
        }
        if spans.len() > 1 {
            spans.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        }
        spans.push(Span::styled(
            key.to_string(),
            Style::default().fg(c_text_fg()).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(format!(" {label}"), Style::default().fg(c_muted())));
    };

    if let Some((toast, kind)) = state.active_toast() {
        let max_toast = (area.width as usize).saturating_sub(4).max(16);
        let (icon, icon_color, text_color) = match kind {
            crate::state::ToastKind::Ok => ("✓ ", c_ok(), c_accent()),
            crate::state::ToastKind::Info => ("ℹ ", c_accent_alt(), c_text_fg()),
            crate::state::ToastKind::Warn => ("⚠ ", c_warn(), c_warn()),
            crate::state::ToastKind::Error => ("✖ ", c_err(), c_err()),
        };
        let spans = vec![
            Span::raw(" "),
            Span::styled(icon, Style::default().fg(icon_color).add_modifier(Modifier::BOLD)),
            Span::styled(
                truncate_display(&sanitize_terminal_text(toast), max_toast),
                Style::default().fg(text_color),
            ),
        ];
        frame.render_widget(Paragraph::new(Line::from(spans)), area);
        return;
    }

    if state.pending_approval.is_some() {
        push_hint(&mut left, "y", "allow");
        push_hint(&mut left, "p", "allow prefix");
        push_hint(&mut left, "v", "full diff");
        push_hint(&mut left, "f", "feedback");
        push_hint(&mut left, "n", "deny");
    } else if state.busy {
        push_hint(&mut left, "Enter", "steer");
        push_hint(&mut left, ALT_ENTER_LABEL, "follow-up");
        if has_ongoing_commands {
            push_hint(&mut left, &key_hint("open_commands_view"), "commands");
        }
        push_hint(&mut left, "Esc", "stop");
    } else if state.queued_prompt.is_some() {
        push_hint(&mut left, "Esc", "cancel queued");
        push_hint(&mut left, &key_hint("open_provider_picker"), "provider");
    } else {
        push_hint(
            &mut left,
            &key_hint("toggle_plan_mode"),
            if state.plan_mode { "build" } else { "plan" },
        );
        push_hint(&mut left, &key_hint("open_provider_picker"), "provider");
        push_hint(&mut left, &key_hint("open_model_picker"), "model");
        push_hint(&mut left, &key_hint("open_sessions"), "sessions");
        if area.width >= 155 {
            push_hint(&mut left, &key_hint("open_command_palette"), "palette");
            push_hint(&mut left, &key_hint("open_threads"), "threads");
            push_hint(&mut left, &key_hint("open_transcript_search"), "find");
        }
    }

    if !state.auto_follow && clamped > 0 {
        left.push(Span::styled(
            format!(" · +{clamped} (End)"),
            Style::default().fg(c_warn()),
        ));
    }

    // Session USD cost is already displayed in the top header; keep footer focused on turn latency + tok/s.
    let tok_rate = |last: &entropy::TurnMetrics| -> Option<String> {
        if last.completion_tokens > 0 && last.llm_ms >= 200 {
            let tps = (last.completion_tokens as f64) / (last.llm_ms as f64 / 1000.0);
            if tps >= 45.0 {
                return Some(format!("⚡{tps:.0} tok/s"));
            }
            if tps >= 0.5 {
                return Some(format!("{tps:.0} tok/s"));
            }
        }
        None
    };
    let full_chip = if !state.busy
        && let Some(last) = &state.last_turn_metrics
    {
        let mut chip = if last.tool_ms > 0 {
            format!(
                "{} (llm {} · tools {})",
                crate::state::fmt_duration_ms(last.elapsed_ms),
                crate::state::fmt_duration_ms(last.llm_ms),
                crate::state::fmt_duration_ms(last.tool_ms),
            )
        } else {
            crate::state::fmt_duration_ms(last.elapsed_ms)
        };
        if let Some(rate) = tok_rate(last) {
            chip.push_str(&format!(" · {rate}"));
        }
        Some(chip)
    } else {
        None
    };

    let short_chip = if !state.busy
        && let Some(last) = &state.last_turn_metrics
    {
        let mut s = crate::state::fmt_duration_ms(last.elapsed_ms);
        if let Some(rate) = tok_rate(last) {
            s.push_str(&format!(" · {rate}"));
        }
        Some(s)
    } else {
        None
    };

    let build_right = |chip: Option<&str>, include_commands: bool| -> Vec<Span<'static>> {
        let mut r = Vec::new();
        if let Some(c) = chip {
            r.push(Span::styled(c.to_string(), Style::default().fg(c_muted())));
            r.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        }
        r.push(Span::styled(
            "?",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ));
        r.push(Span::styled(" shortcuts", Style::default().fg(c_muted())));
        if include_commands && !state.busy {
            r.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
            r.push(Span::styled(
                "/",
                Style::default().fg(c_text_fg()).add_modifier(Modifier::BOLD),
            ));
            r.push(Span::styled(" commands", Style::default().fg(c_muted())));
        }
        r.push(Span::raw(" "));
        r
    };

    let total_w = area.width as usize;
    let left_w: usize = left.iter().map(|s| s.content.width()).sum();

    let candidates: Vec<Vec<Span<'static>>> = match (&full_chip, &short_chip) {
        (Some(full), Some(short)) => vec![
            build_right(Some(full), true),
            build_right(Some(short), true),
            build_right(Some(short), false),
            build_right(None, true),
        ],
        _ => vec![build_right(None, true)],
    };

    let mut combined = left;
    if let Some((right, right_w)) = candidates
        .into_iter()
        .map(|r| {
            let w: usize = r.iter().map(|s| s.content.width()).sum();
            (r, w)
        })
        .find(|(_, w)| left_w + *w + 2 <= total_w)
    {
        combined.push(Span::raw(" ".repeat(total_w - left_w - right_w)));
        combined.extend(right);
    } else if left_w + 12 <= total_w {
        combined.push(Span::styled(" · ", Style::default().fg(c_border_subtle())));
        combined.push(Span::styled(
            "?",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ));
        combined.push(Span::styled(" keys", Style::default().fg(c_muted())));
    }

    frame.render_widget(Paragraph::new(Line::from(combined)), area);
}

/// Renders a consistent vertical scrollbar across the transcript and all scrollable overlays,
/// matching the Tool Inspector design (accent thumb over a subtle border track with proportional
/// viewport sizing).
pub(crate) fn render_scrollbar(
    frame: &mut Frame,
    area: Rect,
    max_scroll: usize,
    scroll_pos: usize,
    viewport_len: usize,
) {
    if max_scroll == 0 || area.width == 0 || area.height == 0 {
        return;
    }
    let mut sb_state = ScrollbarState::new(max_scroll.saturating_add(1))
        .position(scroll_pos.min(max_scroll))
        .viewport_content_length(viewport_len.max(1));
    frame.render_stateful_widget(
        Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .thumb_style(Style::default().fg(c_accent()))
            .track_style(Style::default().fg(c_border_subtle())),
        area,
        &mut sb_state,
    );
}

