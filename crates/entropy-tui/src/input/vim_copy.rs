//! Vim-style keyboard navigation and visual copy mode for the transcript viewport.

use crossterm::event::{KeyCode, KeyEvent};

use crate::state::AppState;

use super::{LoopEffect, is_ctrl_shortcut};

/// Handles Vim-style keyboard navigation, visual selection (`v`/`V`), yank (`y`), and
/// link/file opening (`Enter`/`o`) inside the transcript viewport.
pub(super) fn handle_vim_copy_mode_key(state: &mut AppState, key: KeyEvent) -> LoopEffect {
    use crate::state::VimVisualKind;
    use unicode_width::UnicodeWidthStr as _;

    let Some(mut mode) = state.transcript_copy_mode else {
        return LoopEffect::None;
    };
    let total = state.transcript_total_lines.get();
    if total == 0 {
        state.exit_transcript_copy_mode();
        return LoopEffect::None;
    }
    let half_page = (state.transcript_viewport.get().height as usize / 2).max(1);
    let max_line = total.saturating_sub(1);

    let line_width = |state: &AppState, abs_line: usize| -> usize {
        crate::ui::extract_transcript_line(state, abs_line)
            .map(|s| s.width())
            .unwrap_or(0)
    };
    let clamp_col = |state: &AppState, line: usize, col: usize| -> usize {
        let w = line_width(state, line);
        if w == 0 {
            0
        } else {
            col.min(w - 1)
        }
    };

    if is_ctrl_shortcut(key.modifiers) {
        match key.code {
            KeyCode::Char('d') => {
                mode.cursor.line = mode.cursor.line.saturating_add(half_page).min(max_line);
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            KeyCode::Char('u') => {
                mode.cursor.line = mode.cursor.line.saturating_sub(half_page);
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            KeyCode::Char('f') => {
                mode.cursor.line = mode
                    .cursor
                    .line
                    .saturating_add(half_page.saturating_mul(2))
                    .min(max_line);
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            KeyCode::Char('b') => {
                mode.cursor.line = mode
                    .cursor
                    .line
                    .saturating_sub(half_page.saturating_mul(2));
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            _ => {}
        }
        state.transcript_copy_mode = Some(mode);
        state.sync_copy_mode_selection();
        return LoopEffect::None;
    }

    match key.code {
        KeyCode::Esc => {
            if mode.visual != VimVisualKind::None {
                mode.visual = VimVisualKind::None;
                state.transcript_copy_mode = Some(mode);
                state.sync_copy_mode_selection();
            } else {
                state.exit_transcript_copy_mode();
            }
            return LoopEffect::None;
        }
        KeyCode::Char('q') => {
            state.exit_transcript_copy_mode();
            return LoopEffect::None;
        }
        KeyCode::Char('j') | KeyCode::Down => {
            mode.cursor.line = mode.cursor.line.saturating_add(1).min(max_line);
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::Char('k') | KeyCode::Up => {
            mode.cursor.line = mode.cursor.line.saturating_sub(1);
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::Char('h') | KeyCode::Left => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                mode.cursor.col = prev_grapheme_col(&line_text, mode.cursor.col);
            } else {
                mode.cursor.col = mode.cursor.col.saturating_sub(1);
            }
        }
        KeyCode::Char('l') | KeyCode::Right => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                mode.cursor.col = next_grapheme_col(&line_text, mode.cursor.col);
            }
        }
        KeyCode::Char('0') | KeyCode::Home => {
            mode.cursor.col = 0;
        }
        KeyCode::Char('$') | KeyCode::End => {
            mode.cursor.col = line_width(state, mode.cursor.line).saturating_sub(1);
        }
        KeyCode::Char('g') => {
            mode.cursor.line = 0;
            mode.cursor.col = 0;
        }
        KeyCode::Char('G') => {
            mode.cursor.line = max_line;
            mode.cursor.col = 0;
        }
        KeyCode::Char('{' | '[') => {
            state.copy_mode_jump_user_message(false);
            return LoopEffect::None;
        }
        KeyCode::Char('}' | ']') => {
            state.copy_mode_jump_user_message(true);
            return LoopEffect::None;
        }
        KeyCode::PageDown => {
            mode.cursor.line = mode
                .cursor
                .line
                .saturating_add(half_page.saturating_mul(2))
                .min(max_line);
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::PageUp => {
            mode.cursor.line = mode
                .cursor
                .line
                .saturating_sub(half_page.saturating_mul(2));
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::Char('w') => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                let next_col = next_word_col(&line_text, mode.cursor.col);
                mode.cursor.col = next_col;
            }
        }
        KeyCode::Char('b') => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                let prev_col = prev_word_col(&line_text, mode.cursor.col);
                mode.cursor.col = prev_col;
            }
        }
        KeyCode::Char('v') => {
            if mode.visual == VimVisualKind::Char {
                mode.visual = VimVisualKind::None;
            } else {
                mode.visual = VimVisualKind::Char;
                mode.anchor = mode.cursor;
            }
        }
        KeyCode::Char('V') => {
            if mode.visual == VimVisualKind::Line {
                mode.visual = VimVisualKind::None;
            } else {
                mode.visual = VimVisualKind::Line;
                mode.anchor = mode.cursor;
            }
        }
        KeyCode::Char('y') => {
            let copied = if let Some(sel) = mode.selection() {
                crate::ui::extract_transcript_selection(state, sel)
            } else {
                crate::ui::extract_transcript_line(state, mode.cursor.line)
                    .map(|s| s.trim_end().to_string())
                    .filter(|s| !s.is_empty())
            };
            state.exit_transcript_copy_mode();
            if let Some(text) = copied {
                return LoopEffect::CopyText {
                    label: "transcript selection".into(),
                    text,
                };
            }
            state.set_info_toast("Nothing to copy on this line.");
            return LoopEffect::None;
        }
        KeyCode::Enter | KeyCode::Char('o') => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line)
                && let Some(target) = crate::platform::extract_link_from_line(
                    &line_text,
                    Some(mode.cursor.col),
                    &state.workspace_root,
                    true,
                )
            {
                return LoopEffect::OpenLink(target);
            }
            state.set_info_toast("No file path or URL found on this line.");
            return LoopEffect::None;
        }
        _ => {}
    }

    state.transcript_copy_mode = Some(mode);
    state.sync_copy_mode_selection();
    LoopEffect::None
}

fn next_word_col(line: &str, cur_col: usize) -> usize {
    use unicode_width::UnicodeWidthChar as _;
    let mut cols: Vec<(usize, bool)> = Vec::new();
    let mut c = 0usize;
    for ch in line.chars() {
        let w = ch.width().unwrap_or(0);
        cols.push((c, ch.is_whitespace()));
        c += w;
    }
    if cols.is_empty() {
        return 0;
    }
    let idx = cols.partition_point(|(col, _)| *col <= cur_col).saturating_sub(1);
    let mut i = idx;
    // Skip current non-whitespace run, then skip whitespace run.
    while i < cols.len() && !cols[i].1 {
        i += 1;
    }
    while i < cols.len() && cols[i].1 {
        i += 1;
    }
    cols.get(i)
        .or_else(|| cols.last())
        .map_or(cur_col, |(col, _)| *col)
}

fn prev_word_col(line: &str, cur_col: usize) -> usize {
    use unicode_width::UnicodeWidthChar as _;
    let mut cols: Vec<(usize, bool)> = Vec::new();
    let mut c = 0usize;
    for ch in line.chars() {
        let w = ch.width().unwrap_or(0);
        cols.push((c, ch.is_whitespace()));
        c += w;
    }
    if cols.is_empty() || cur_col == 0 {
        return 0;
    }
    let mut i = cols.partition_point(|(col, _)| *col < cur_col);
    while i > 0 && cols[i - 1].1 {
        i -= 1;
    }
    while i > 0 && !cols[i - 1].1 {
        i -= 1;
    }
    cols.get(i).map_or(0, |(col, _)| *col)
}

fn next_grapheme_col(line: &str, cur_col: usize) -> usize {
    use unicode_segmentation::UnicodeSegmentation as _;
    use unicode_width::UnicodeWidthStr as _;
    let mut col = 0usize;
    let mut last_start = 0usize;
    for g in line.graphemes(true) {
        let gw = g.width();
        if gw == 0 {
            continue;
        }
        if col > cur_col {
            return col;
        }
        last_start = col;
        col += gw;
    }
    last_start
}

fn prev_grapheme_col(line: &str, cur_col: usize) -> usize {
    use unicode_segmentation::UnicodeSegmentation as _;
    use unicode_width::UnicodeWidthStr as _;
    if cur_col == 0 {
        return 0;
    }
    let mut col = 0usize;
    let mut prev_start = 0usize;
    for g in line.graphemes(true) {
        let gw = g.width();
        if gw == 0 {
            continue;
        }
        if col >= cur_col {
            return prev_start;
        }
        prev_start = col;
        col += gw;
    }
    prev_start
}
