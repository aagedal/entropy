//! Multi-line text composer and live `/` + `@file` autosuggest logic.

use std::cell::RefCell;
use std::path::PathBuf;

use entropy::files;
use unicode_segmentation::UnicodeSegmentation as _;
use unicode_width::UnicodeWidthStr as _;

use super::{AppState, SlashSuggestion};

const MAX_UNDO_SNAPSHOTS: usize = 64;
const MAX_PERSISTED_HISTORY: usize = 200;

/// Returns true for path/identifier separators where word-jump and word-delete stop.
fn is_word_separator(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_whitespace() || matches!(c, '/' | '\\' | '.' | '-' | '_' | ':' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'))
}

fn history_file_path() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|b| {
        b.home_dir()
            .join(".config")
            .join("entropy")
            .join("history.txt")
    })
}

#[derive(Debug, Clone)]
struct ComposerSnapshot {
    text: String,
    cursor: usize,
    pasted_blocks: Vec<(String, std::sync::Arc<str>)>,
}

#[derive(Debug, Default)]
struct ComposerLayoutCache {
    valid: bool,
    text_gen: u64,
    text_ptr: usize,
    text_len: usize,
    width: usize,
    rows: Vec<String>,
    ranges: Vec<WrappedRowRange>,
}

/// Multi-line text composer with cursor, undo/redo stack, large-paste chips & prompt history.
#[derive(Debug, Default)]
pub struct Composer {
    pub text: String,
    /// Byte offset into `text` (always on a UTF-8 grapheme boundary).
    pub cursor: usize,
    pub history: Vec<String>,
    pub history_idx: Option<usize>,
    pub draft_before_history: String,
    draft_pasted_blocks_before_history: Vec<(String, std::sync::Arc<str>)>,
    undo_stack: Vec<ComposerSnapshot>,
    redo_stack: Vec<ComposerSnapshot>,
    /// Collapsed large-paste chips (`[Pasted #1 · 42 lines]` -> full text), expanded on submit or `$EDITOR`.
    pasted_blocks: Vec<(String, std::sync::Arc<str>)>,
    next_paste_id: usize,
    text_gen: u64,
    layout_cache: RefCell<ComposerLayoutCache>,
    /// Draft wiped by `Esc` / `Ctrl+C` (text + large-paste chips), restorable with `Up` on an
    /// empty composer until the next submit or context switch.
    cleared_draft: Option<ComposerSnapshot>,
}

impl Composer {
    /// Marks `self.text` as mutated when callers modify `composer.text` directly.
    #[inline]
    pub fn bump_text_gen(&mut self) {
        self.text_gen = self.text_gen.wrapping_add(1);
    }

    pub fn push_undo_snapshot(&mut self) {
        self.redo_stack.clear();
        if self
            .undo_stack
            .last()
            .is_some_and(|prev| prev.text == self.text)
        {
            return;
        }
        if self.undo_stack.len() >= MAX_UNDO_SNAPSHOTS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(ComposerSnapshot {
            text: self.text.clone(),
            cursor: self.cursor,
            pasted_blocks: self.pasted_blocks.clone(),
        });
    }

    /// Reverts the last composer edit (`Ctrl+Z`). Returns `true` if state changed.
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        if self.redo_stack.len() >= MAX_UNDO_SNAPSHOTS {
            self.redo_stack.remove(0);
        }
        self.redo_stack.push(ComposerSnapshot {
            text: self.text.clone(),
            cursor: self.cursor,
            pasted_blocks: self.pasted_blocks.clone(),
        });
        self.text = prev.text;
        self.cursor = prev.cursor.min(self.text.len());
        self.pasted_blocks = prev.pasted_blocks;
        self.history_idx = None;
        self.bump_text_gen();
        true
    }

    /// Re-applies the last undone composer edit (`Ctrl+Y`). Returns `true` if state changed.
    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        if self.undo_stack.len() >= MAX_UNDO_SNAPSHOTS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(ComposerSnapshot {
            text: self.text.clone(),
            cursor: self.cursor,
            pasted_blocks: self.pasted_blocks.clone(),
        });
        self.text = next.text;
        self.cursor = next.cursor.min(self.text.len());
        self.pasted_blocks = next.pasted_blocks;
        self.history_idx = None;
        self.bump_text_gen();
        true
    }

    pub fn insert_char(&mut self, ch: char) {
        self.snap_cursor_outside_paste_chip(false);
        let should_checkpoint = ch == '\n'
            || self.text.is_empty()
            || !self.redo_stack.is_empty()
            || self.undo_stack.last().is_none_or(|prev| {
                self.text.len().abs_diff(prev.text.len()) >= 16
            });
        if should_checkpoint {
            self.push_undo_snapshot();
        }
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
        self.history_idx = None;
        self.bump_text_gen();
    }

    pub fn insert_str(&mut self, s: &str) {
        self.snap_cursor_outside_paste_chip(false);
        // Normalize CRLF/CR, expand tabs to spaces, and strip ANSI escape/control sequences so
        // pasted logs or tabbed code never corrupt composer wrapping or write raw escapes to TTY.
        let normalized = s
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .split('\n')
            .map(crate::ui::format::sanitize_terminal_text)
            .collect::<Vec<_>>()
            .join("\n");
        if !normalized.is_empty() {
            self.push_undo_snapshot();
        }
        self.text.insert_str(self.cursor, &normalized);
        self.cursor += normalized.len();
        self.history_idx = None;
        self.bump_text_gen();
    }

    /// Inserts bracketed-paste text, collapsing large pastes (`>= 6` lines or `>= 500` chars) into
    /// a compact `[Pasted #N · M lines]` chip that expands transparently on submit or `Ctrl+G`.
    pub fn insert_paste(&mut self, s: &str) {
        self.snap_cursor_outside_paste_chip(false);
        let normalized = s
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .split('\n')
            .map(crate::ui::format::sanitize_terminal_text)
            .collect::<Vec<_>>()
            .join("\n");
        if normalized.is_empty() {
            return;
        }
        let line_count = normalized.lines().count().max(1);
        if line_count >= 6 || normalized.chars().count() >= 500 {
            self.push_undo_snapshot();
            self.next_paste_id = self.next_paste_id.saturating_add(1);
            let chip = format!(
                "[Pasted #{} · {line_count} line{}]",
                self.next_paste_id,
                if line_count == 1 { "" } else { "s" }
            );
            self.pasted_blocks
                .push((chip.clone(), std::sync::Arc::<str>::from(normalized)));
            self.text.insert_str(self.cursor, &chip);
            self.cursor += chip.len();
            self.history_idx = None;
            self.bump_text_gen();
        } else {
            self.insert_str(&normalized);
        }
    }

    /// Returns the composer text with all collapsed `[Pasted #...]` chips expanded back to full text.
    ///
    /// Substitutes chips in a single pass over `self.text` so literal chip-like text inside an
    /// earlier paste cannot be mis-expanded by a later paste block.
    pub fn expanded_text(&self) -> String {
        if self.pasted_blocks.is_empty() {
            return self.text.clone();
        }
        let mut used = vec![false; self.pasted_blocks.len()];
        let mut out = String::with_capacity(self.expanded_char_estimate());
        let mut cursor = 0usize;
        while cursor < self.text.len() {
            let mut next_match: Option<(usize, usize)> = None;
            for (idx, (chip, _)) in self.pasted_blocks.iter().enumerate() {
                if used[idx] || chip.is_empty() {
                    continue;
                }
                if let Some(rel) = self.text[cursor..].find(chip.as_str()) {
                    let abs = cursor + rel;
                    if next_match.is_none_or(|(best_pos, _)| abs < best_pos) {
                        next_match = Some((abs, idx));
                    }
                }
            }
            let Some((pos, idx)) = next_match else {
                out.push_str(&self.text[cursor..]);
                break;
            };
            out.push_str(&self.text[cursor..pos]);
            let (chip, full) = &self.pasted_blocks[idx];
            out.push_str(full);
            used[idx] = true;
            cursor = pos + chip.len();
        }
        out
    }

    /// Cheap O(1)-allocation-free byte-length estimate of the expanded composer draft (used for
    /// the live composer token-budget chip without copying large pastes on every render frame).
    pub fn expanded_char_estimate(&self) -> usize {
        let mut total = self.text.len();
        for (chip, full) in &self.pasted_blocks {
            if self.text.contains(chip.as_str()) {
                total = total.saturating_sub(chip.len()).saturating_add(full.len());
            }
        }
        total
    }

    /// Searches prompt history in reverse chronological order (newest first) for entries
    /// matching all whitespace-separated query tokens (case-insensitive).
    pub fn filtered_history(&self, query: &str) -> Vec<&str> {
        let needles: Vec<String> = query
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        self.history
            .iter()
            .rev()
            .map(String::as_str)
            .filter(|entry| {
                if needles.is_empty() {
                    return true;
                }
                let lower = entry.to_ascii_lowercase();
                needles.iter().all(|n| lower.contains(n.as_str()))
            })
            .collect()
    }

    /// Finds the byte span `(start, end)` of any collapsed `[Pasted #...]` chip touched by `pos`
    /// (`is_backspace = true` matches when `pos` is inside or immediately at the end of a chip;
    /// `is_backspace = false` matches when `pos` is at the start or inside a chip).
    fn paste_chip_span_at(&self, pos: usize, is_backspace: bool) -> Option<(usize, usize)> {
        for (chip, _) in &self.pasted_blocks {
            let mut search_from = 0usize;
            while let Some(rel) = self.text[search_from..].find(chip.as_str()) {
                let start = search_from + rel;
                let end = start + chip.len();
                let hit = if is_backspace {
                    pos > start && pos <= end
                } else {
                    pos >= start && pos < end
                };
                if hit {
                    return Some((start, end));
                }
                search_from = end;
            }
        }
        None
    }

    /// Finds the byte span `(start, end)` of any collapsed `[Pasted #...]` chip strictly
    /// containing `pos` (`start < pos < end`).
    fn paste_chip_strictly_containing(&self, pos: usize) -> Option<(usize, usize)> {
        for (chip, _) in &self.pasted_blocks {
            if chip.is_empty() {
                continue;
            }
            let mut search_from = 0usize;
            while let Some(rel) = self.text[search_from..].find(chip.as_str()) {
                let start = search_from + rel;
                let end = start + chip.len();
                if pos > start && pos < end {
                    return Some((start, end));
                }
                search_from = end;
            }
        }
        None
    }

    /// Keeps `self.cursor` outside any collapsed `[Pasted #...]` chip so edits cannot corrupt
    /// chip tokens and silently lose their pasted payload on submit.
    fn snap_cursor_outside_paste_chip(&mut self, bias_left: bool) {
        if let Some((start, end)) = self.paste_chip_strictly_containing(self.cursor) {
            self.cursor = if bias_left { start } else { end };
        }
    }

    /// Expands `[start, end)` so it never splits a collapsed `[Pasted #...]` chip in half.
    fn expand_range_over_paste_chips(&self, mut start: usize, mut end: usize) -> (usize, usize) {
        if self.pasted_blocks.is_empty() || start >= end {
            return (start, end);
        }
        for (chip, _) in &self.pasted_blocks {
            if chip.is_empty() {
                continue;
            }
            let mut search_from = 0usize;
            while let Some(rel) = self.text[search_from..].find(chip.as_str()) {
                let c_start = search_from + rel;
                let c_end = c_start + chip.len();
                if start < c_end && end > c_start {
                    start = start.min(c_start);
                    end = end.max(c_end);
                }
                search_from = c_end;
            }
        }
        (start, end)
    }

    /// Drops `pasted_blocks` entries whose chip tokens are no longer present in `self.text`.
    fn prune_stale_paste_blocks(&mut self) {
        if self.pasted_blocks.is_empty() {
            return;
        }
        let text = &self.text;
        self.pasted_blocks
            .retain(|(chip, _)| !chip.is_empty() && text.contains(chip.as_str()));
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if let Some((start, end)) = self.paste_chip_span_at(self.cursor, true) {
            self.push_undo_snapshot();
            self.text.drain(start..end);
            self.cursor = start;
            self.prune_stale_paste_blocks();
            self.history_idx = None;
            self.bump_text_gen();
            return;
        }
        if !self.redo_stack.is_empty()
            || self
                .undo_stack
                .last()
                .is_none_or(|prev| self.text.len().abs_diff(prev.text.len()) >= 12)
        {
            self.push_undo_snapshot();
        }
        let prev = prev_char_boundary(&self.text, self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
        self.history_idx = None;
        self.bump_text_gen();
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        if let Some((start, end)) = self.paste_chip_span_at(self.cursor, false) {
            self.push_undo_snapshot();
            self.text.drain(start..end);
            self.cursor = start;
            self.prune_stale_paste_blocks();
            self.history_idx = None;
            self.bump_text_gen();
            return;
        }
        if !self.redo_stack.is_empty()
            || self
                .undo_stack
                .last()
                .is_none_or(|prev| self.text.len().abs_diff(prev.text.len()) >= 12)
        {
            self.push_undo_snapshot();
        }
        let next = next_char_boundary(&self.text, self.cursor);
        self.text.drain(self.cursor..next);
        self.history_idx = None;
        self.bump_text_gen();
    }

    pub fn move_left(&mut self) {
        self.history_idx = None;
        if self.cursor > 0 {
            self.cursor = prev_char_boundary(&self.text, self.cursor);
            self.snap_cursor_outside_paste_chip(true);
        }
    }

    pub fn move_right(&mut self) {
        self.history_idx = None;
        if self.cursor < self.text.len() {
            self.cursor = next_char_boundary(&self.text, self.cursor);
            self.snap_cursor_outside_paste_chip(false);
        }
    }

    pub fn move_home(&mut self) {
        self.history_idx = None;
        let before = &self.text[..self.cursor];
        self.cursor = before.rfind('\n').map_or(0, |i| i + 1);
    }

    pub fn move_end(&mut self) {
        self.history_idx = None;
        let after = &self.text[self.cursor..];
        if let Some(rel) = after.find('\n') {
            self.cursor += rel;
        } else {
            self.cursor = self.text.len();
        }
    }

    /// Moves cursor up one logical line, preserving visual column. Returns `false` if already on line 0.
    pub fn move_up(&mut self) -> bool {
        let before = &self.text[..self.cursor];
        let Some(cur_line_start) = before.rfind('\n').map(|i| i + 1) else {
            return false;
        };
        let target_col = unicode_width::UnicodeWidthStr::width(&self.text[cur_line_start..self.cursor]);
        let prev_line_end = cur_line_start - 1;
        let prev_line_start = self.text[..prev_line_end].rfind('\n').map_or(0, |i| i + 1);
        self.cursor = byte_offset_for_col(&self.text[prev_line_start..prev_line_end], target_col)
            + prev_line_start;
        self.snap_cursor_outside_paste_chip(true);
        true
    }

    /// Moves cursor down one logical line, preserving visual column. Returns `false` if already on last line.
    pub fn move_down(&mut self) -> bool {
        let after = &self.text[self.cursor..];
        let Some(rel_nl) = after.find('\n') else {
            return false;
        };
        let before = &self.text[..self.cursor];
        let cur_line_start = before.rfind('\n').map_or(0, |i| i + 1);
        let target_col = unicode_width::UnicodeWidthStr::width(&self.text[cur_line_start..self.cursor]);
        let next_line_start = self.cursor + rel_nl + 1;
        let next_line_end = self.text[next_line_start..]
            .find('\n')
            .map_or(self.text.len(), |r| next_line_start + r);
        self.cursor = byte_offset_for_col(&self.text[next_line_start..next_line_end], target_col)
            + next_line_start;
        self.snap_cursor_outside_paste_chip(false);
        true
    }

    pub fn move_word_left(&mut self) {
        self.history_idx = None;
        let mut idx = self.cursor;
        while idx > 0 {
            let p = prev_char_boundary(&self.text, idx);
            if !is_word_separator(&self.text[p..idx]) {
                break;
            }
            idx = p;
        }
        while idx > 0 {
            let p = prev_char_boundary(&self.text, idx);
            if is_word_separator(&self.text[p..idx]) {
                break;
            }
            idx = p;
        }
        self.cursor = idx;
        self.snap_cursor_outside_paste_chip(true);
    }

    pub fn move_word_right(&mut self) {
        self.history_idx = None;
        let mut idx = self.cursor;
        while idx < self.text.len() {
            let n = next_char_boundary(&self.text, idx);
            if !is_word_separator(&self.text[idx..n]) {
                break;
            }
            idx = n;
        }
        while idx < self.text.len() {
            let n = next_char_boundary(&self.text, idx);
            if is_word_separator(&self.text[idx..n]) {
                break;
            }
            idx = n;
        }
        self.cursor = idx;
        self.snap_cursor_outside_paste_chip(false);
    }

    pub fn kill_to_end(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        self.push_undo_snapshot();
        let after = &self.text[self.cursor..];
        let end = match after.find('\n') {
            Some(0) => self.cursor + 1,
            Some(rel) => self.cursor + rel,
            None => self.text.len(),
        };
        let (start, end) = self.expand_range_over_paste_chips(self.cursor, end);
        self.text.drain(start..end);
        self.cursor = start;
        self.prune_stale_paste_blocks();
        self.history_idx = None;
        self.bump_text_gen();
    }

    /// Kills from the start of the current line (or preceding newline if at column 0) to the cursor (`Ctrl+U`).
    pub fn kill_to_start(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.push_undo_snapshot();
        let before = &self.text[..self.cursor];
        let start = match before.rfind('\n') {
            Some(idx) if idx + 1 == self.cursor => idx,
            Some(idx) => idx + 1,
            None => 0,
        };
        let (start, end) = self.expand_range_over_paste_chips(start, self.cursor);
        self.text.drain(start..end);
        self.cursor = start;
        self.prune_stale_paste_blocks();
        self.history_idx = None;
        self.bump_text_gen();
    }

    pub fn delete_word_back(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.push_undo_snapshot();
        let mut idx = self.cursor;
        while idx > 0 {
            let p = prev_char_boundary(&self.text, idx);
            if !is_word_separator(&self.text[p..idx]) {
                break;
            }
            idx = p;
        }
        while idx > 0 {
            let p = prev_char_boundary(&self.text, idx);
            if is_word_separator(&self.text[p..idx]) {
                break;
            }
            idx = p;
        }
        let (start, end) = self.expand_range_over_paste_chips(idx, self.cursor);
        self.text.drain(start..end);
        self.cursor = start;
        self.prune_stale_paste_blocks();
        self.history_idx = None;
        self.bump_text_gen();
    }

    pub fn delete_word_forward(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        self.push_undo_snapshot();
        let mut idx = self.cursor;
        while idx < self.text.len() {
            let n = next_char_boundary(&self.text, idx);
            if !is_word_separator(&self.text[idx..n]) {
                break;
            }
            idx = n;
        }
        while idx < self.text.len() {
            let n = next_char_boundary(&self.text, idx);
            if is_word_separator(&self.text[idx..n]) {
                break;
            }
            idx = n;
        }
        let (start, end) = self.expand_range_over_paste_chips(self.cursor, idx);
        self.text.drain(start..end);
        self.cursor = start;
        self.prune_stale_paste_blocks();
        self.history_idx = None;
        self.bump_text_gen();
    }

    /// Replaces the whole draft with `text` (cursor at the end) as a single undoable edit.
    pub fn replace_all(&mut self, text: &str) {
        if self.text.is_empty() {
            self.clear();
            self.insert_str(text);
            return;
        }
        self.clear();
        let undo_len = self.undo_stack.len();
        self.insert_str(text);
        self.undo_stack.truncate(undo_len);
    }

    pub fn clear(&mut self) {
        if !self.text.is_empty() {
            self.push_undo_snapshot();
        }
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
        self.draft_before_history.clear();
        self.draft_pasted_blocks_before_history.clear();
        self.pasted_blocks.clear();
        self.bump_text_gen();
    }

    /// Clears the draft like [`Self::clear`] but remembers it so [`Self::restore_cleared_draft`]
    /// (`Up` on an empty composer) can bring it back. Returns `true` if a draft was kept.
    pub fn clear_recoverable(&mut self) -> bool {
        let kept = (!self.text.trim().is_empty()).then(|| ComposerSnapshot {
            text: self.text.clone(),
            cursor: self.cursor,
            pasted_blocks: self.pasted_blocks.clone(),
        });
        self.clear();
        let had_draft = kept.is_some();
        if had_draft {
            self.cleared_draft = kept;
        }
        had_draft
    }

    /// Restores the draft last wiped by [`Self::clear_recoverable`] into an empty composer.
    pub fn restore_cleared_draft(&mut self) -> bool {
        if !self.text.is_empty() || self.history_idx.is_some() {
            return false;
        }
        let Some(snap) = self.cleared_draft.take() else {
            return false;
        };
        self.push_undo_snapshot();
        self.text = snap.text;
        self.cursor = snap.cursor.min(self.text.len());
        self.pasted_blocks = snap.pasted_blocks;
        self.bump_text_gen();
        true
    }

    /// Resets the composer for a thread or workspace context switch, replacing the draft without
    /// pushing an undo snapshot and clearing `undo_stack`/`redo_stack` so unsent drafts or paste
    /// chips from another thread/workspace can never be restored via `Ctrl+Z`.
    pub fn reset_for_context_switch(&mut self, draft: &str) {
        self.text.clear();
        self.text.push_str(draft);
        self.cursor = self.text.len();
        self.history_idx = None;
        self.draft_before_history.clear();
        self.draft_pasted_blocks_before_history.clear();
        self.pasted_blocks.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.cleared_draft = None;
        self.bump_text_gen();
    }

    /// Loads persisted single/multiline prompt history from `~/.config/entropy/history.txt`.
    pub fn load_persisted_history(&mut self) {
        if cfg!(test) {
            return;
        }
        let Some(path) = history_file_path() else {
            return;
        };
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return;
        };
        let entries: Vec<String> = raw
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    return None;
                }
                serde_json::from_str::<String>(trimmed).ok()
            })
            .collect();
        let start = entries.len().saturating_sub(MAX_PERSISTED_HISTORY);
        self.history = entries[start..].to_vec();
    }

    fn persist_history_entry(&self, entry: &str) {
        if cfg!(test) {
            return;
        }
        let Some(path) = history_file_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        // Compact the on-disk history file once it grows well past `MAX_PERSISTED_HISTORY` so
        // `load_persisted_history` never reads an unbounded file.
        if let Ok(meta) = std::fs::metadata(&path)
            && meta.len() > 64 * 1024
        {
            self.rewrite_history_file(&path);
            return;
        }
        let Ok(encoded) = serde_json::to_string(entry) else {
            return;
        };
        use std::io::Write as _;
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        if let Ok(mut f) = opts.open(&path) {
            let _ = writeln!(f, "{encoded}");
        }
    }

    pub(super) fn rewrite_history_file(&self, path: &std::path::Path) {
        use std::io::Write as _;
        let mut payload = String::new();
        for item in &self.history {
            if let Ok(encoded) = serde_json::to_string(item) {
                payload.push_str(&encoded);
                payload.push('\n');
            }
        }
        let tmp = path.with_extension(format!("txt.tmp.{}", std::process::id()));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let wrote = {
            if let Ok(mut f) = opts.open(&tmp) {
                f.write_all(payload.as_bytes()).is_ok() && f.flush().is_ok()
            } else {
                false
            }
        };
        if !wrote || std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    pub fn take_and_record(&mut self) -> String {
        self.cleared_draft = None;
        let submitted = self.expanded_text().trim().to_string();
        let mut was_sensitive = false;
        if !submitted.is_empty() {
            // Never record plaintext API keys passed to `/connect <target> <key>` in Up-arrow history.
            let history_entry = redact_sensitive_command_for_history(&submitted);
            was_sensitive = history_entry != submitted;
            if self.history.last().map(String::as_str) != Some(history_entry.as_str()) {
                self.history.push(history_entry.clone());
                if self.history.len() > MAX_PERSISTED_HISTORY {
                    let excess = self.history.len() - MAX_PERSISTED_HISTORY;
                    self.history.drain(..excess);
                }
                self.persist_history_entry(&history_entry);
            }
        }
        if was_sensitive {
            // Never retain plaintext API keys from `/connect` or `/provider` in undo/redo stacks.
            self.text.clear();
            self.cursor = 0;
            self.history_idx = None;
            self.draft_before_history.clear();
            self.draft_pasted_blocks_before_history.clear();
            self.pasted_blocks.clear();
            self.undo_stack.retain(|snap| {
                let trimmed = snap.text.trim();
                redact_sensitive_command_for_history(trimmed) == trimmed
            });
            self.redo_stack.retain(|snap| {
                let trimmed = snap.text.trim();
                redact_sensitive_command_for_history(trimmed) == trimmed
            });
            self.bump_text_gen();
        } else {
            self.clear();
        }
        submitted
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => {
                self.push_undo_snapshot();
                self.draft_before_history = self.text.clone();
                self.draft_pasted_blocks_before_history = std::mem::take(&mut self.pasted_blocks);
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.text.len();
        self.bump_text_gen();
    }

    pub fn history_next(&mut self) {
        let Some(idx) = self.history_idx else {
            return;
        };
        if idx + 1 < self.history.len() {
            self.history_idx = Some(idx + 1);
            self.text = self.history[idx + 1].clone();
        } else {
            self.history_idx = None;
            self.text = std::mem::take(&mut self.draft_before_history);
            self.pasted_blocks = std::mem::take(&mut self.draft_pasted_blocks_before_history);
        }
        self.cursor = self.text.len();
        self.bump_text_gen();
    }

    /// Fish/Zsh-style inline history ghost-text suffix: when the cursor is at the end of a
    /// non-empty single-line draft (and not browsing history), returns the trailing suffix of
    /// the most recent matching prompt history entry.
    pub fn history_ghost_suffix(&self) -> Option<&str> {
        if self.history_idx.is_some()
            || self.text.is_empty()
            || self.cursor != self.text.len()
            || self.text.contains('\n')
        {
            return None;
        }
        let prefix = self.text.as_str();
        self.history.iter().rev().find_map(|entry| {
            if entry.contains('\n') || entry.len() <= prefix.len() {
                return None;
            }
            entry.strip_prefix(prefix).filter(|s| !s.is_empty())
        })
    }

    /// Accepts the active inline history ghost-text suggestion, moving the cursor to the end.
    pub fn accept_history_ghost(&mut self) -> bool {
        let Some(suffix) = self.history_ghost_suffix().map(str::to_string) else {
            return false;
        };
        self.push_undo_snapshot();
        self.text.push_str(&suffix);
        self.cursor = self.text.len();
        self.bump_text_gen();
        true
    }

    /// Deletes the current line in the composer (used by Vim composer `dd`).
    pub fn delete_current_line(&mut self) -> bool {
        if self.text.is_empty() {
            return false;
        }
        self.push_undo_snapshot();
        let line_start = self.text[..self.cursor]
            .rfind('\n')
            .map_or(0, |i| i + 1);
        let line_end = self.text[self.cursor..]
            .find('\n')
            .map_or(self.text.len(), |rel| self.cursor + rel + 1);
        let remove_start = if line_end == self.text.len() && line_start > 0 {
            line_start - 1
        } else {
            line_start
        };
        self.text.drain(remove_start..line_end);
        self.cursor = remove_start.min(self.text.len());
        self.pasted_blocks
            .retain(|(chip, _)| self.text.contains(chip.as_str()));
        self.history_idx = None;
        self.bump_text_gen();
        true
    }

    /// Inserts a Markdown blockquote snippet into the composer (used by `Q` in `Alt+V` copy mode).
    pub fn insert_quote(&mut self, snippet: &str) {
        let trimmed = snippet.trim();
        if trimmed.is_empty() {
            return;
        }
        self.push_undo_snapshot();
        let quoted: String = trimmed
            .lines()
            .take(12)
            .map(|l| format!("> {l}"))
            .collect::<Vec<_>>()
            .join("\n");
        let insertion = if self.text.is_empty() || self.text.ends_with('\n') {
            format!("{quoted}\n\n")
        } else {
            format!("\n{quoted}\n\n")
        };
        self.text.push_str(&insertion);
        self.cursor = self.text.len();
        self.history_idx = None;
        self.bump_text_gen();
    }

    pub fn is_multiline(&self) -> bool {
        self.text.contains('\n')
    }

    /// Returns `(line_index, column_chars)` of the cursor in `text`.
    #[allow(dead_code)]
    pub fn cursor_line_col(&self) -> (usize, usize) {
        let before = &self.text[..self.cursor];
        let line = before.matches('\n').count();
        let line_start = before.rfind('\n').map_or(0, |i| i + 1);
        let col = unicode_width::UnicodeWidthStr::width(&before[line_start..]);
        (line, col)
    }

    /// Populates `self.layout_cache` for `(text_gen, width)` using grapheme-aware wrapping.
    /// Decoupled from `self.cursor` so Left/Right/Up/Down cursor moves never re-wrap rows.
    fn ensure_wrapped_layout_cached(&self, width: usize) {
        let max_w = width.max(1);
        let text_ptr = self.text.as_ptr() as usize;
        let text_len = self.text.len();
        {
            let cache = self.layout_cache.borrow();
            if cache.valid
                && cache.text_gen == self.text_gen
                && cache.text_ptr == text_ptr
                && cache.text_len == text_len
                && cache.width == max_w
            {
                return;
            }
        }

        let mut rows: Vec<String> = Vec::new();
        let mut ranges: Vec<WrappedRowRange> = Vec::new();
        let mut cur_row = String::new();
        let mut row_start = 0usize;
        let mut cur_w = 0usize;

        for (byte_idx, g) in self.text.grapheme_indices(true) {
            let end_idx = byte_idx + g.len();
            if g == "\n" || g == "\r\n" {
                rows.push(std::mem::take(&mut cur_row));
                ranges.push(WrappedRowRange {
                    start: row_start,
                    end: byte_idx,
                    soft_wrapped: false,
                });
                row_start = end_idx;
                cur_w = 0;
                continue;
            }
            let gw = g.width();
            if cur_w + gw > max_w && !cur_row.is_empty() {
                rows.push(std::mem::take(&mut cur_row));
                ranges.push(WrappedRowRange {
                    start: row_start,
                    end: byte_idx,
                    soft_wrapped: true,
                });
                row_start = byte_idx;
                cur_w = 0;
            }
            cur_row.push_str(g);
            cur_w += gw;
        }
        rows.push(cur_row);
        ranges.push(WrappedRowRange {
            start: row_start,
            end: self.text.len(),
            soft_wrapped: false,
        });

        let mut cache = self.layout_cache.borrow_mut();
        cache.valid = true;
        cache.text_gen = self.text_gen;
        cache.text_ptr = text_ptr;
        cache.text_len = text_len;
        cache.width = max_w;
        cache.rows = rows;
        cache.ranges = ranges;
    }

    /// Computes `(cursor_row, cursor_col)` from cached `ranges` in `O(log rows + row_len)`.
    fn cursor_pos_in_ranges(&self, ranges: &[WrappedRowRange]) -> (usize, usize) {
        if ranges.is_empty() {
            return (0, 0);
        }
        let cursor = self.cursor.min(self.text.len());
        let row_idx = ranges
            .partition_point(|r| r.start <= cursor)
            .saturating_sub(1);
        let row = ranges[row_idx];
        let mut slice_end = cursor.clamp(row.start, row.end);
        while slice_end > row.start && !self.text.is_char_boundary(slice_end) {
            slice_end -= 1;
        }
        let col = unicode_width::UnicodeWidthStr::width(&self.text[row.start..slice_end]);
        (row_idx, col)
    }

    /// Borrows the cached grapheme-wrapped rows and `(row, col)` cursor without cloning.
    pub fn with_wrapped_layout<R>(
        &self,
        width: usize,
        f: impl FnOnce(&[String], (usize, usize)) -> R,
    ) -> R {
        self.ensure_wrapped_layout_cached(width);
        let cache = self.layout_cache.borrow();
        let cursor_pos = self.cursor_pos_in_ranges(&cache.ranges);
        f(&cache.rows, cursor_pos)
    }

    /// Computes visually wrapped rows and the `(row, col)` cursor position for a composer box of `width` columns.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn wrapped_layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        self.ensure_wrapped_layout_cached(width);
        let cache = self.layout_cache.borrow();
        let cursor_pos = self.cursor_pos_in_ranges(&cache.ranges);
        (cache.rows.clone(), cursor_pos)
    }

    /// Moves cursor up one visually wrapped row at `width` columns, preserving visual column.
    /// Returns `false` if already on the top visual row (so caller can jump into prompt history).
    pub fn move_visual_up(&mut self, width: usize) -> bool {
        if width == 0 {
            return self.move_up();
        }
        self.ensure_wrapped_layout_cached(width);
        let (cur_row, target_col, prev) = {
            let cache = self.layout_cache.borrow();
            let (cur_row, target_col) = self.cursor_pos_in_ranges(&cache.ranges);
            if cur_row == 0 {
                return false;
            }
            (cur_row, target_col, cache.ranges[cur_row - 1])
        };
        let _ = cur_row;
        let mut pos = prev.start + byte_offset_for_col(&self.text[prev.start..prev.end], target_col);
        if prev.soft_wrapped && pos == prev.end && prev.start < prev.end {
            pos = prev_char_boundary(&self.text, prev.end);
        }
        self.cursor = pos;
        self.snap_cursor_outside_paste_chip(true);
        true
    }

    /// Moves cursor down one visually wrapped row at `width` columns, preserving visual column.
    /// Returns `false` if already on the bottom visual row (so caller can navigate prompt history).
    pub fn move_visual_down(&mut self, width: usize) -> bool {
        if width == 0 {
            return self.move_down();
        }
        self.ensure_wrapped_layout_cached(width);
        let (target_col, next) = {
            let cache = self.layout_cache.borrow();
            let (cur_row, target_col) = self.cursor_pos_in_ranges(&cache.ranges);
            if cur_row + 1 >= cache.ranges.len() {
                return false;
            }
            (target_col, cache.ranges[cur_row + 1])
        };
        let mut pos = next.start + byte_offset_for_col(&self.text[next.start..next.end], target_col);
        if next.soft_wrapped && pos == next.end && next.start < next.end {
            pos = prev_char_boundary(&self.text, next.end);
        }
        self.cursor = pos;
        self.snap_cursor_outside_paste_chip(false);
        true
    }
}

#[derive(Debug, Clone, Copy)]
struct WrappedRowRange {
    start: usize,
    end: usize,
    soft_wrapped: bool,
}

fn byte_offset_for_col(line: &str, target_col: usize) -> usize {
    let mut col = 0usize;
    for (idx, g) in line.grapheme_indices(true) {
        let gw = g.width();
        if col + gw > target_col {
            return idx;
        }
        col += gw;
    }
    line.len()
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let clamped = idx.min(s.len());
    if clamped == 0 {
        return 0;
    }
    s[..clamped]
        .grapheme_indices(true)
        .next_back()
        .map_or(0, |(bi, _)| bi)
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let clamped = idx.min(s.len());
    if clamped >= s.len() {
        return s.len();
    }
    s[clamped..]
        .graphemes(true)
        .next()
        .map_or(s.len(), |g| clamped + g.len())
}

#[cfg(target_os = "macos")]
const PROVIDER_CMD_DESC: &str = "Switch local server, cloud API provider, or profile (Opt+P)";
#[cfg(not(target_os = "macos"))]
const PROVIDER_CMD_DESC: &str = "Switch local server, cloud API provider, or profile (Alt+P)";

#[cfg(target_os = "macos")]
const MODEL_CMD_DESC: &str = "Pick or switch the active model (Opt+M)";
#[cfg(not(target_os = "macos"))]
const MODEL_CMD_DESC: &str = "Pick or switch the active model (Alt+M)";

#[cfg(target_os = "macos")]
const COPY_CMD_DESC: &str = "Pick & copy latest bash commands, outputs, code, or replies (Opt+C)";
#[cfg(not(target_os = "macos"))]
const COPY_CMD_DESC: &str = "Pick & copy latest bash commands, outputs, code, or replies (Alt+C)";

/// Built-in slash commands as `(name, arg_hint, description, needs_arg)` rows.
pub(super) fn builtin_slash_commands() -> &'static [(&'static str, &'static str, &'static str, bool)] {
    BUILTIN_SLASH_COMMANDS
}

/// Formats an MCP prompt's arguments as a dimmed hint (`<required> [optional]`).
pub(super) fn mcp_prompt_arg_hint(prompt: &entropy::McpPromptInfo) -> String {
    prompt
        .arguments
        .iter()
        .map(|a| {
            if a.required {
                format!("<{}>", a.name)
            } else {
                format!("[{}]", a.name)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn is_builtin_slash_command(lower: &str) -> bool {
    BUILTIN_SLASH_COMMANDS.iter().any(|&(name, _, _, _)| name == lower)
}

const BUILTIN_SLASH_COMMANDS: &[(&str, &str, &str, bool)] = &[
    ("provider", "[name|add|edit|delete]", PROVIDER_CMD_DESC, false),
    ("model", "[id]", MODEL_CMD_DESC, false),
    ("plan", "", "Toggle read-only Plan mode vs Build mode (Shift+Tab)", false),
    ("minimal", "[on|off]", "Toggle minimal context (bash-only) mode with auto-approvals (shows security warning)", false),
    ("goal", "<objective|status|clear>", "Autonomous Goal mode: work thoroughly & verify until complete", true),
    ("persistent", "[on|off]", "Toggle lightweight Persistent mode (verifies edits with build/test before stopping)", false),
    ("automations", "[list|run <name>]", "Inspect or trigger configured [[automations]] routines", false),
    ("vim", "[on|off]", "Toggle modal Vim editing inside the prompt composer", false),
    ("status", "", "Open tabbed live status panel (overview, context/cost, sandbox, tools)", false),
    ("stats", "[csv|json|cost]", "Inspect per-model token usage, API/local costs, and export CSV/JSON", false),
    ("budget", "[<usd>|off|reset|status]", "Show or set the session spending cap for priced cloud usage", false),
    ("context", "[text|<size>|auto]", "Open visual context breakdown or override context window (e.g. /context 128k)", false),
    ("connect", "[target] [key]", "Connect to local, preset (openai/anthropic/openrouter/...), profile, or URL", false),
    ("agents", "", "Inspect, navigate, or cancel sub-agents (Ctrl+A)", false),
    ("commands", "", "Inspect ongoing & recent bash commands and live output (Ctrl+B / F6)", false),
    ("agent", "[name] [task]", "List or run custom Markdown subagent roles (.entropy/agents/*.md)", true),
    ("diff", "[turn [N]|last|args]", "Show working-tree git diff or per-turn checkpoint diff", false),
    ("review", "[staged|base] [focus]", "Run isolated read-only code review on git diff", false),
    ("oracle", "<question>", "Consult configured [oracle] advisor (read-only second opinion)", true),
    ("btw", "<question>", "Ask a quick tool-free side question without polluting chat history", true),
    ("doctor", "", "Audit prompt, memory, secrets, path boundaries, and verification setup", false),
    ("undo", "", "Revert file edits from the last agent turn", false),
    ("redo", "", "Re-apply the last undone turn checkpoint", false),
    ("rewind", "", "Rewind or fork from any prior user turn (Esc Esc)", false),
    ("check", "[cmd|lsp|auto|off]", "Set post-edit checker (e.g. `lsp`, `auto`, or `cargo check`)", false),
    ("sessions", "", "Browse, resume, or delete saved sessions (Ctrl+S)", false),
    ("threads", "", "Overview of open & archived threads: switch, close, archive (Opt+T / Alt+T)", false),
    ("search", "[query]", "Full-text search across saved project sessions", false),
    ("tasks", "[clear]", "Show or clear the active session task checklist", false),
    ("web-search", "[on|off|status]", "Enable, disable, or inspect opt-in web search (default: duckduckgo)", false),
    ("memory", "[add|review|edit|clear]", "View, add to, review, edit, or clear .entropy/MEMORY.md", false),
    ("learn", "[focus]", "Distill durable project lessons from this session into .entropy/MEMORY.md", false),
    ("init", "[focus]", "Generate or improve AGENTS.md for this workspace (agent explores build/test/layout)", false),
    ("continue", "", "Resume an interrupted turn (replays safe read-only calls)", false),
    ("new", "", "Start a fresh session", false),
    ("clear", "", "Reset model context in-thread while keeping scrollback history", false),
    ("fork", "", "Branch the current chat into a new session", false),
    ("rename", "[title]", "Rename the current session (suggests a title when omitted)", false),
    ("compact", "[focus|before <N>]", "Compact earlier turns into a summary checkpoint (optional focus; `before N` keeps turn N onward)", false),
    ("handoff", "<next goal>", "Distill session into a fresh linked chat for the next goal", true),
    ("export", "[md|json] [path]", "Export full session transcript to Markdown or JSON", false),
    ("copy", "[bash|outputs|code|last|#]", COPY_CMD_DESC, false),
    ("select", "", "Enter Vim transcript copy & link-open mode (Alt+V / F8)", false),
    ("commit", "[message|split]", "Stage all & commit (auto-drafts message if omitted); `split` splits changes into logical commits", false),
    ("push", "", "Push current branch to remote (auto-sets upstream)", false),
    ("pr", "[--draft] [title]", "Push & open a GitHub PR via `gh` (or show open PR)", false),
    ("git", "", "Show Git working tree status and current PR", false),
    ("approvals", "<mode>", "Set approvals: commands | everything | never", true),
    ("sandbox", "<mode>", "Set OS shell sandbox: workspace | workspace-net | off", true),
    ("attach", "<path>", "Attach a PNG/JPEG/WebP/GIF image to next message", true),
    ("detach", "", "Clear pending image attachments", false),
    ("tools", "[preset|grouped|normal|verbose|all|errors|none|zen]", "Open tools & presets overlay (read-only on external harnesses) or filter tool cards", false),
    ("sidebar", "[show|hide|files]", "Toggle docked right-hand Sub-agents, Commands, or Changed-Files sidebars (F7)", false),
    ("fold", "[all|none|N]", "Fold or expand completed multi-step turns", false),
    ("stash", "[pop]", "Stash or restore the current composer draft", false),
    ("mcp", "[auth <server>|reconnect]", "Inspect, OAuth-login, or reconnect MCP servers", false),
    ("import", "[skills] [source] [--apply|--adapt]", "Import MCP servers or skills from other harnesses, local paths, or Git", false),
    ("settings", "[search]", "Search & edit common settings inline (saved to config.toml, applied live)", false),
    ("config", "[save|project|show|edit]", "Open settings, save defaults, pin project config, inspect, or edit config.toml", false),
    ("trust", "[status|revoke]", "Review, trust, or revoke sensitive .entropy/config.toml settings", false),
    ("skills", "[show <name>|auto on|off|import ...]", "Browse/read skills, toggle auto-loading into context, or import skills", false),
    ("think", "<level>", "Set model reasoning budget: auto | off | low | medium | high | xhigh", true),
    ("thinking", "", "Toggle reasoning visibility (Ctrl+T)", false),
    ("theme", "[preset|new|edit]", "Open live theme picker, create/edit custom themes, or switch palette", false),
    ("entropy", "[full|loop|stop]", "Replay 3D animation once, `full` for hi-res fullscreen, or `loop` to toggle", false),
    ("width", "[cols|auto|off]", "Cap max conversation column width on wide terminals (default 120; /width off for full)", false),
    ("cd", "[path|-|~]", "Switch active workspace directory (resets trust, approvals, & session)", false),
    ("update", "[check|<version>|--force]", "Check for or install a new verified Entropy release", false),
    ("palette", "", "Fuzzy-search every command, skill, agent & keybinding action (Ctrl+P)", false),
    ("keys", "", "Open keyboard shortcuts viewer (? or F1)", false),
    ("help", "", "Show slash commands", false),
    ("quit", "", "Exit Entropy", false),
];

const APPROVAL_OPTIONS: &[(&str, &str)] = &[
    ("commands", "Ask before shell commands (auto-allows safe read/test commands)"),
    ("everything", "Ask before both file edits and shell commands"),
    ("never", "Auto-run all tools (destructive safety denylist still enforced)"),
    ("show", "Show active policy, [permissions] rules, and session-allowed prefixes"),
    ("reset", "Clear session-allowed command prefixes and tool overrides"),
];

const SANDBOX_OPTIONS: &[(&str, &str)] = &[
    ("workspace", "OS sandbox: workspace+temp writes only, no outbound network"),
    ("workspace-net", "OS sandbox: workspace+temp writes only, network allowed"),
    ("off", "Host shell without OS sandbox wrapper"),
];

const CONFIG_OPTIONS: &[(&str, &str)] = &[
    ("settings", "Search & edit common settings inline (same as /settings)"),
    ("save", "Save current defaults to ~/.config/entropy/config.toml"),
    ("project", "Pin active profile/provider/model to .entropy/config.toml (no secrets)"),
    ("show", "Show active endpoint, profile, approvals, and extensions"),
    ("edit", "Open ~/.config/entropy/config.toml in $EDITOR"),
];

const UPDATE_OPTIONS: &[(&str, &str)] = &[
    ("check", "Check GitHub Releases for a newer version without installing"),
    ("--force", "Force reinstall even if already up to date or managed externally"),
];

const THINK_LEVELS: &[(&str, &str)] = &[
    ("auto", "Use model/server default reasoning behavior"),
    ("off", "Disable thinking tokens where supported (fast local replies)"),
    ("low", "Light reasoning budget (Anthropic 2k / OpenAI low)"),
    (
        "medium",
        "Balanced reasoning budget (Anthropic 8k / OpenAI medium)",
    ),
    (
        "high",
        "Deep reasoning budget (Anthropic 16k / OpenAI high)",
    ),
    (
        "xhigh",
        "Maximum reasoning budget (Anthropic 32k / OpenAI xhigh)",
    ),
];

const THINK_SUMMARY_OPTIONS: &[(&str, &str)] = &[
    ("auto", "Responses API reasoning summary: server default"),
    ("concise", "Responses API reasoning summary: concise"),
    ("detailed", "Responses API reasoning summary: detailed"),
    ("none", "Responses API reasoning summary: disabled"),
];

const PERSISTENT_OPTIONS: &[(&str, &str)] = &[
    (
        "on",
        "Enable persistent edit-verification nudges before stopping",
    ),
    ("off", "Disable persistent mode"),
];

const VIM_OPTIONS: &[(&str, &str)] = &[
    ("on", "Enable modal Vim Normal/Insert composer keybindings"),
    ("off", "Disable modal Vim composer keybindings"),
    (
        "copy",
        "Enter Vim transcript copy & quote mode (Alt+V / F8)",
    ),
];

const SIDEBAR_OPTIONS: &[(&str, &str)] = &[
    ("show", "Show docked right-hand sidebars"),
    ("hide", "Hide docked right-hand sidebars"),
    ("files", "Toggle the live Changed-Files sidebar"),
];

const MINIMAL_OPTIONS: &[(&str, &str)] = &[
    (
        "on",
        "Enable bash-only minimal context mode (prompts security warning)",
    ),
    (
        "off",
        "Disable minimal context mode and restore full tools + approvals",
    ),
    (
        "status",
        "Show current minimal context mode & safety guard status",
    ),
];

const FOLD_OPTIONS: &[(&str, &str)] = &[
    (
        "all",
        "Fold every completed multi-step turn into a summary banner",
    ),
    ("none", "Expand all folded turns"),
];

const CHECK_OPTIONS: &[(&str, &str)] = &[
    ("lsp", "Use LSP diagnostics after edits"),
    (
        "auto",
        "Auto-detect a project checker (cargo check, tsc, ...)",
    ),
    ("off", "Disable the post-edit checker"),
];

const TRUST_OPTIONS: &[(&str, &str)] = &[
    (
        "status",
        "Show workspace trust status for .entropy/config.toml",
    ),
    (
        "allow",
        "Review and trust sensitive project config settings",
    ),
    ("revoke", "Revoke trust for this workspace"),
];

const WIDTH_OPTIONS: &[(&str, &str)] = &[
    ("auto", "Reset to the default conversation width cap"),
    ("off", "Use the full terminal width"),
];

const DIFF_OPTIONS: &[(&str, &str)] = &[
    ("turn", "Per-turn checkpoint diff (`/diff turn [N]`)"),
    ("last", "Diff of the last agent turn"),
];

const WEB_SEARCH_OPTIONS: &[(&str, &str)] = &[
    ("status", "Show web search status and active provider"),
    (
        "on",
        "Enable web search (optionally `/web-search on <provider>`)",
    ),
    ("off", "Disable web search"),
];

const WEB_SEARCH_PROVIDERS: &[(&str, &str)] = &[
    ("duckduckgo", "Zero-key DuckDuckGo HTML search (default)"),
    ("searxng", "Self-hosted SearXNG JSON API"),
    ("firecrawl", "Local or cloud Firecrawl search"),
    ("brave", "Brave Search API (BRAVE_API_KEY)"),
    ("tavily", "Tavily Search API (TAVILY_API_KEY)"),
    ("exa", "Exa Search API"),
    ("kagi", "Kagi Search API"),
];

/// Fixed-value argument completion for one slash command: typing `/<alias> <partial>` offers
/// `/<canonical> <value>` for every value containing `<partial>`. Commands whose values are
/// dynamic (models, themes, profiles, agents, ...) are handled in `compute_slash_suggestions`.
struct StaticArgSpec {
    aliases: &'static [&'static str],
    canonical: &'static str,
    badge: &'static str,
    options: &'static [(&'static str, &'static str)],
}

/// Add a row here to give a slash command Tab-completable arguments.
const STATIC_ARG_SPECS: &[StaticArgSpec] = &[
    StaticArgSpec {
        aliases: &["approvals", "approve"],
        canonical: "approvals",
        badge: "Policy",
        options: APPROVAL_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["sandbox"],
        canonical: "sandbox",
        badge: "Sandbox",
        options: SANDBOX_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["persistent"],
        canonical: "persistent",
        badge: "Mode",
        options: PERSISTENT_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["vim"],
        canonical: "vim",
        badge: "Vim",
        options: VIM_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["sidebar"],
        canonical: "sidebar",
        badge: "View",
        options: SIDEBAR_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["minimal", "minimal-context"],
        canonical: "minimal",
        badge: "Mode",
        options: MINIMAL_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["config"],
        canonical: "config",
        badge: "Config",
        options: CONFIG_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["update"],
        canonical: "update",
        badge: "Update",
        options: UPDATE_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["copy"],
        canonical: "copy",
        badge: "Copy",
        options: COPY_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["goal"],
        canonical: "goal",
        badge: "Goal",
        options: GOAL_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["fold"],
        canonical: "fold",
        badge: "View",
        options: FOLD_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["check"],
        canonical: "check",
        badge: "Check",
        options: CHECK_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["trust"],
        canonical: "trust",
        badge: "Trust",
        options: TRUST_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["width"],
        canonical: "width",
        badge: "View",
        options: WIDTH_OPTIONS,
    },
    StaticArgSpec {
        aliases: &["diff"],
        canonical: "diff",
        badge: "Diff",
        options: DIFF_OPTIONS,
    },
];

fn arg_suggestion(
    insert: String,
    description: &str,
    badge: &str,
    arg_hint: &str,
    needs_more_input: bool,
) -> SlashSuggestion {
    SlashSuggestion {
        label: insert.trim_end().to_string(),
        insert,
        arg_hint: arg_hint.to_string(),
        description: description.to_string(),
        badge: Some(badge.to_string()),
        needs_more_input,
    }
}

/// Filters `options` by `arg_q` (case-insensitive substring) into `/<canonical> <value>` rows.
fn static_arg_suggestions(
    canonical: &str,
    badge: &str,
    options: &[(&str, &str)],
    arg_q: &str,
) -> Vec<SlashSuggestion> {
    options
        .iter()
        .filter(|(opt, _)| arg_q.is_empty() || opt.to_ascii_lowercase().contains(arg_q))
        .map(|(opt, desc)| arg_suggestion(format!("/{canonical} {opt}"), desc, badge, "", false))
        .collect()
}

/// Returns the remainder after `sub` when `arg_q` is `<sub><whitespace>...`.
fn strip_sub_arg<'a>(arg_q: &'a str, sub: &str) -> Option<&'a str> {
    arg_q
        .strip_prefix(sub)
        .filter(|rest| rest.starts_with(char::is_whitespace))
        .map(str::trim_start)
}

fn web_search_arg_suggestions(arg_q: &str) -> Vec<SlashSuggestion> {
    if let Some(q) = strip_sub_arg(arg_q, "on").or_else(|| strip_sub_arg(arg_q, "enable")) {
        if q.contains(char::is_whitespace) {
            return Vec::new();
        }
        return static_arg_suggestions("web-search on", "Search", WEB_SEARCH_PROVIDERS, q);
    }
    static_arg_suggestions("web-search", "Search", WEB_SEARCH_OPTIONS, arg_q)
}

const IMPORT_OPTIONS: &[(&str, &str)] = &[
    ("skills", "Scan skills from Claude, Codex, Pi, OpenCode, Agents, Gemini, Cursor, path, or Git (dry run)"),
    ("all", "Scan Claude Code, Codex CLI, Pi, and OpenCode MCP configs (dry run)"),
    ("claude", "Scan Claude Code MCP servers (~/.claude.json, .mcp.json)"),
    ("codex", "Scan Codex CLI MCP servers (~/.codex/config.toml)"),
    ("pi", "Scan Pi MCP servers (~/.pi/agent/mcp.json, .pi/mcp.json)"),
    ("opencode", "Scan OpenCode MCP servers (~/.config/opencode/opencode.json)"),
    ("--apply", "Scan all harnesses and save discovered MCP servers to config.toml"),
];

const SKILL_IMPORT_OPTIONS: &[(&str, &str, bool)] = &[
    ("all", "Scan all harnesses for skills (dry run)", false),
    ("claude", "Scan Claude Code (~/.claude/skills, ~/.claude/commands)", false),
    ("codex", "Scan Codex CLI (~/.codex/skills)", false),
    ("pi", "Scan Pi (~/.pi/agent/skills)", false),
    ("opencode", "Scan OpenCode (~/.config/opencode/skills, commands)", false),
    ("agents", "Scan Agents standard (~/.agents/skills)", false),
    ("gemini", "Scan Gemini / Antigravity (~/.gemini/antigravity/skills)", false),
    ("cursor", "Scan Cursor (~/.cursor/skills, rules/*.mdc)", false),
    ("--apply", "Copy discovered skills into ~/.config/entropy/skills/", false),
    ("--adapt", "Adapt harness-specific skills for Entropy with the active model and save", false),
    ("--project", "Scan & import workspace-local skills into .entropy/skills/", false),
    ("--only", "Filter to specific skill slug(s) (e.g. --only deploy)", true),
];

const REVIEW_OPTIONS: &[(&str, &str)] = &[
    ("staged", "Review staged index changes (`git diff --cached`)"),
    ("HEAD~1", "Review the latest commit (`HEAD~1...HEAD`)"),
    ("main", "Review current branch against `main` (`main...HEAD`)"),
];

const MEMORY_OPTIONS: &[(&str, &str, bool)] = &[
    ("show", "Display current .entropy/MEMORY.md and token usage", false),
    ("add", "Append a compact note to .entropy/MEMORY.md", true),
    ("review", "Inspect, approve, or dismiss staged memory/skill suggestions", false),
    ("edit", "Open .entropy/MEMORY.md in $EDITOR", false),
    ("clear", "Delete .entropy/MEMORY.md (0 prompt tokens)", false),
];

const COPY_OPTIONS: &[(&str, &str)] = &[
    ("bash", "Open picker filtered to bash code blocks & shell commands"),
    ("outputs", "Open picker filtered to bash tool outputs"),
    ("code", "Open picker filtered to all fenced code blocks"),
    ("last", "Copy the last assistant response immediately (Ctrl+O)"),
    ("all", "Open picker showing all snippets, commands, outputs & replies"),
];

const GOAL_OPTIONS: &[(&str, &str)] = &[
    ("status", "Show active goal, step budget, and task checklist progress"),
    ("clear", "Clear active goal and return to normal turn mode"),
];

const SPECIAL_AT_MENTIONS: &[&str] = &["diff", "staged", "problems", "git:HEAD"];

impl AppState {
    /// Finds the active `@query` token ending at `self.composer.cursor`, returning `(at_byte_index, query)`.
    pub fn active_at_mention(&self) -> Option<(usize, &str)> {
        if self.at_dismissed
            || self.overlay.is_some()
            || self.pending_approval.is_some()
        {
            return None;
        }
        let before = &self.composer.text[..self.composer.cursor];
        let token_start = before
            .rmatch_indices(char::is_whitespace)
            .next()
            .map_or(0, |(i, s)| i + s.len());
        let token = &before[token_start..];
        let query = token.strip_prefix('@')?;
        // Once the user starts typing a `#start-end` line-range suffix, dismiss path completion
        // so Enter/Tab doesn't clobber the pinned range.
        if query.contains('#') {
            return None;
        }
        Some((token_start, query))
    }

    /// Refreshes `at_suggest_cache` when needed and invokes `f` with a zero-clone slice reference.
    pub fn with_at_suggestions<R>(&self, f: impl FnOnce(&[String]) -> R) -> R {
        let Some((_, query)) = self.active_at_mention() else {
            return f(&[]);
        };
        let files_gen = self.workspace_files_gen;
        let cache_hit = {
            let cache = self.at_suggest_cache.borrow();
            cache.files_gen == Some(files_gen) && cache.query == query
        };
        if !cache_hit {
            let q_lower = query.to_ascii_lowercase();
            let mut items: Vec<String> = Vec::new();
            if !q_lower.is_empty() {
                for &special in SPECIAL_AT_MENTIONS {
                    if special.to_ascii_lowercase().starts_with(&q_lower)
                        || special.to_ascii_lowercase().contains(&q_lower)
                    {
                        items.push(special.to_string());
                    }
                }
            }
            let file_limit = 10usize.saturating_sub(items.len());
            if file_limit > 0 && !self.workspace_files.is_empty() {
                for f in files::match_files(&self.workspace_files, query, file_limit) {
                    if !items.contains(&f) {
                        items.push(f);
                    }
                }
            }
            if q_lower.is_empty() && self.workspace_files.is_empty() {
                for &special in SPECIAL_AT_MENTIONS {
                    items.push(special.to_string());
                }
            }
            let mut cache = self.at_suggest_cache.borrow_mut();
            cache.query.clear();
            cache.query.push_str(query);
            cache.files_gen = Some(files_gen);
            cache.items = items;
        }
        let cache = self.at_suggest_cache.borrow();
        f(&cache.items)
    }

    pub fn has_at_suggestions(&self) -> bool {
        self.with_at_suggestions(|items| !items.is_empty())
    }

    /// Returns matching special context mentions (`@diff`, `@staged`, `@problems`, `@git:HEAD`)
    /// plus workspace file paths for the active `@` mention at the cursor (cached).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn at_suggestions(&self) -> Vec<String> {
        self.with_at_suggestions(|items| items.to_vec())
    }

    pub fn move_at_selection(&mut self, delta: isize) -> bool {
        let len = self.with_at_suggestions(|items| items.len());
        if len == 0 {
            return false;
        }
        let cur = self.at_selected.min(len - 1) as isize;
        self.at_selected = (cur + delta).rem_euclid(len as isize) as usize;
        true
    }

    /// Replaces the active `@query` at the cursor with `@selected/path `.
    pub fn apply_at_suggestion(&mut self) -> bool {
        let Some((start, _)) = self.active_at_mention() else {
            return false;
        };
        let selected_idx = self.at_selected;
        let Some(chosen) = self.with_at_suggestions(|items| {
            (!items.is_empty()).then(|| items[selected_idx.min(items.len() - 1)].clone())
        }) else {
            return false;
        };
        let replacement = format!("@{chosen} ");
        let end = self.composer.cursor;
        self.composer.push_undo_snapshot();
        self.composer.text.replace_range(start..end, &replacement);
        self.composer.cursor = start + replacement.len();
        self.composer.bump_text_gen();
        self.at_selected = 0;
        self.at_dismissed = false;
        true
    }

    /// Returns cached indices into `self.composer.history` (newest first) matching `query` for
    /// `Overlay::HistorySearch`, avoiding re-allocating and lowercasing on every 80ms frame.
    pub fn cached_history_search_indices(&self, query: &str) -> Vec<usize> {
        let hist_len = self.composer.history.len();
        let hist_last = self.composer.history.last().map(String::as_str).unwrap_or("");
        {
            let cache = self.history_search_cache.borrow();
            if cache.valid
                && cache.history_len == hist_len
                && cache.history_last == hist_last
                && cache.query == query
            {
                return cache.match_indices.clone();
            }
        }
        let needles: Vec<String> = query
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        let match_indices: Vec<usize> = self
            .composer
            .history
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(idx, entry)| {
                if needles.is_empty() {
                    return Some(idx);
                }
                let lower = entry.to_ascii_lowercase();
                needles.iter().all(|n| lower.contains(n.as_str())).then_some(idx)
            })
            .collect();
        let mut cache = self.history_search_cache.borrow_mut();
        cache.valid = true;
        cache.history_len = hist_len;
        cache.history_last.clear();
        cache.history_last.push_str(hist_last);
        cache.query.clear();
        cache.query.push_str(query);
        cache.match_indices = match_indices.clone();
        match_indices
    }

    /// Refreshes `slash_suggest_cache` when needed and invokes `f` with a zero-clone slice reference.
    pub fn with_slash_suggestions<R>(&self, f: impl FnOnce(&[SlashSuggestion]) -> R) -> R {
        if self.slash_dismissed
            || self.overlay.is_some()
            || self.pending_approval.is_some()
            || self.composer.is_multiline()
            || !self.composer.text.starts_with('/')
        {
            return f(&[]);
        }
        let skills_len = self.skills.len();
        let skills_first = self.skills.first().map(|s| s.name.as_str()).unwrap_or("");
        let models_len = self.connection.available_models.len();
        let models_first = self
            .connection
            .available_models
            .first()
            .map(|m| m.id.as_str())
            .unwrap_or("");
        let theme_gen = crate::ui::theme_generation();
        let profiles_len = self.config.profiles.len();
        let mcp_prompts_len = self
            .mcp_manager
            .as_ref()
            .map_or(0, |m| m.prompt_count());
        let cache_hit = {
            let cache = self.slash_suggest_cache.borrow();
            cache.valid
                && cache.workspace_seq == self.workspace_seq
                && cache.composer_text == self.composer.text
                && cache.skills_len == skills_len
                && cache.skills_first_name == skills_first
                && cache.models_len == models_len
                && cache.models_first_id == models_first
                && cache.active_model == self.connection.model
                && cache.active_source == self.connection.source_label
                && cache.reasoning_effort == Some(self.connection.reasoning_effort)
                && cache.theme_gen == theme_gen
                && cache.profiles_len == profiles_len
                && cache.mcp_seq == self.mcp_seq
                && cache.mcp_prompts_len == mcp_prompts_len
        };
        if !cache_hit {
            let items = self.compute_slash_suggestions();
            let mut cache = self.slash_suggest_cache.borrow_mut();
            cache.valid = true;
            cache.workspace_seq = self.workspace_seq;
            cache.composer_text.clear();
            cache.composer_text.push_str(&self.composer.text);
            cache.skills_len = skills_len;
            cache.skills_first_name.clear();
            cache.skills_first_name.push_str(skills_first);
            cache.models_len = models_len;
            cache.models_first_id.clear();
            cache.models_first_id.push_str(models_first);
            cache.active_model.clear();
            cache.active_model.push_str(&self.connection.model);
            cache.active_source.clear();
            cache.active_source.push_str(&self.connection.source_label);
            cache.reasoning_effort = Some(self.connection.reasoning_effort);
            cache.theme_gen = theme_gen;
            cache.profiles_len = profiles_len;
            cache.mcp_seq = self.mcp_seq;
            cache.mcp_prompts_len = mcp_prompts_len;
            cache.items = items;
        }
        let cache = self.slash_suggest_cache.borrow();
        f(&cache.items)
    }

    pub fn has_slash_suggestions(&self) -> bool {
        self.with_slash_suggestions(|items| !items.is_empty())
    }

    /// Returns matching slash-command / argument / skill suggestions for the current composer text
    /// (cached across frames so 80ms ticks don't re-scan commands or query env vars).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn slash_suggestions(&self) -> Vec<SlashSuggestion> {
        self.with_slash_suggestions(|items| items.to_vec())
    }

    fn compute_slash_suggestions(&self) -> Vec<SlashSuggestion> {
        let Some(after_slash) = self.composer.text.strip_prefix('/') else {
            return Vec::new();
        };

        // Sub-command argument suggestions (e.g. `/approvals <mode>` or `/model <id>`).
        if let Some((cmd_raw, rest_raw)) = after_slash.split_once(char::is_whitespace) {
            let cmd = cmd_raw.trim().to_ascii_lowercase();
            let arg_q = rest_raw.trim_start().to_ascii_lowercase();
            if let Some(spec) = STATIC_ARG_SPECS
                .iter()
                .find(|spec| spec.aliases.contains(&cmd.as_str()))
            {
                return static_arg_suggestions(spec.canonical, spec.badge, spec.options, &arg_q);
            }
            match cmd.as_str() {
                "entropy" => {
                    let loop_desc = if self.config.welcome_animation_loop_enabled() {
                        "Toggle continuous welcome animation loop (currently ON; saved to config)"
                    } else {
                        "Toggle continuous welcome animation loop (currently OFF; saved to config)"
                    };
                    let opts: [(&str, &str); 3] = [
                        (
                            "full",
                            "Full-screen high-resolution 3D Braille animation (infinite loop; Esc to exit)",
                        ),
                        ("loop", loop_desc),
                        ("stop", "Pause any running entropy animation"),
                    ];
                    return opts
                        .iter()
                        .filter(|(opt, _)| arg_q.is_empty() || opt.contains(&arg_q))
                        .map(|(opt, desc)| SlashSuggestion {
                            insert: format!("/entropy {opt}"),
                            label: format!("/entropy {opt}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some("Animation".into()),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "automations" | "automation" => {
                    let mut items = Vec::new();
                    for a in &self.config.automations {
                        let insert = format!("/automations run {}", a.name);
                        if arg_q.is_empty()
                            || format!("run {}", a.name).to_ascii_lowercase().contains(&arg_q)
                        {
                            items.push(SlashSuggestion {
                                insert,
                                label: format!("/automations run {}", a.name),
                                arg_hint: String::new(),
                                description: format!(
                                    "{} · {}",
                                    if a.enabled { "enabled" } else { "disabled" },
                                    a.schedule
                                ),
                                badge: Some("Auto".into()),
                                needs_more_input: false,
                            });
                        }
                    }
                    return items;
                }
                "export" => {
                    const EXPORT_OPTIONS: &[(&str, &str)] = &[
                        ("md", "Export full session transcript to a Markdown (.md) file"),
                        ("json", "Export full session transcript to a structured JSON (.json) file"),
                    ];
                    if !arg_q.contains(char::is_whitespace) {
                        return EXPORT_OPTIONS
                            .iter()
                            .filter(|(fmt, _)| arg_q.is_empty() || fmt.contains(&arg_q))
                            .map(|(fmt, desc)| SlashSuggestion {
                                insert: format!("/export {fmt}"),
                                label: format!("/export {fmt}"),
                                arg_hint: "[path]".into(),
                                description: (*desc).to_string(),
                                badge: Some("Export".into()),
                                needs_more_input: false,
                            })
                            .collect();
                    }
                    return Vec::new();
                }
                "stats" => {
                    const STATS_OPTIONS: &[(&str, &str, &str, bool)] = &[
                        ("csv", "[path]", "Export per-model token & cost stats to CSV", false),
                        ("json", "[path]", "Export per-model token & cost stats to JSON", false),
                        (
                            "cost",
                            "<model> <$/1M>",
                            "Set or clear optional custom $/1M rate (e.g. local power cost)",
                            true,
                        ),
                    ];
                    if !arg_q.contains(char::is_whitespace) {
                        return STATS_OPTIONS
                            .iter()
                            .filter(|(opt, _, _, _)| arg_q.is_empty() || opt.contains(&arg_q))
                            .map(|(opt, hint, desc, needs_more)| SlashSuggestion {
                                insert: if *needs_more {
                                    format!("/stats {opt} ")
                                } else {
                                    format!("/stats {opt}")
                                },
                                label: format!("/stats {opt}"),
                                arg_hint: (*hint).to_string(),
                                description: (*desc).to_string(),
                                badge: Some("Stats".into()),
                                needs_more_input: *needs_more,
                            })
                            .collect();
                    }
                    return Vec::new();
                }
                "context" | "ctx" => {
                    let cap = self.connection.max_context_window_capability();
                    let mut opts: Vec<(&str, String)> = vec![
                        ("auto", "Reset context window to backend-detected default".into()),
                        ("text", "Print context token breakdown in transcript".into()),
                    ];
                    for (lbl, val) in [
                        ("16k", 16_384u64),
                        ("32k", 32_768),
                        ("64k", 65_536),
                        ("128k", 131_072),
                        ("256k", 262_144),
                        ("512k", 524_288),
                        ("1m", 1_048_576),
                    ] {
                        if cap.is_none_or(|c| val <= c) {
                            opts.push((lbl, format!("Set context window to {lbl} ({val} tokens)")));
                        }
                    }
                    return opts
                        .into_iter()
                        .filter(|(opt, _)| arg_q.is_empty() || opt.contains(&arg_q))
                        .map(|(opt, desc)| SlashSuggestion {
                            insert: format!("/context {opt}"),
                            label: format!("/context {opt}"),
                            arg_hint: String::new(),
                            description: desc,
                            badge: Some("Context".into()),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "tools" => {
                    const TOOLS_OPTS: &[(&str, &str, &str)] = &[
                        ("default", "Preset", "Balanced core + workflow tools (works well with small local models)"),
                        ("lean", "Preset", "Core 4 primitives (read, write, edit, bash) for low token overhead"),
                        ("minimal", "Preset", "Bash-only mode for maximum context efficiency"),
                        ("read-only", "Preset", "Read-only inspection and search (no edits or shell execution)"),
                        ("chat-only", "Preset", "No tools enabled (0 schema tokens; pure chat and Q&A)"),
                        ("all-tools", "Preset", "Every built-in, swarm, memory, git & web tool enabled"),
                        ("grouped", "View", "Collapse tool runs into expandable activity rows (default)"),
                        ("normal", "View", "One compact card per tool call"),
                        ("verbose", "View", "Fully expanded tool cards (same as Ctrl+E)"),
                        ("all", "View", "Show all tool calls in transcript"),
                        ("errors", "View", "Hide successful tool calls; show only failures"),
                        ("none", "View", "Hide all completed tool cards"),
                        ("zen", "View", "Zen mode: hide tool cards and thinking blocks"),
                    ];
                    return TOOLS_OPTS
                        .iter()
                        .filter(|(opt, _, _)| arg_q.is_empty() || opt.contains(&arg_q))
                        .map(|(opt, badge, desc)| SlashSuggestion {
                            insert: format!("/tools {opt}"),
                            label: format!("/tools {opt}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some((*badge).to_string()),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "cd" => {
                    return self.cd_directory_suggestions(rest_raw.trim_start());
                }
                "import" => {
                    if let Some(skill_sub) = arg_q
                        .strip_prefix("skills ")
                        .or_else(|| arg_q.strip_prefix("skill "))
                    {
                        let sub_q = skill_sub.trim_start();
                        if sub_q.contains(' ') {
                            return Vec::new();
                        }
                        return SKILL_IMPORT_OPTIONS
                            .iter()
                            .filter(|(opt, _, _)| sub_q.is_empty() || opt.contains(sub_q))
                            .map(|(opt, desc, needs_more)| SlashSuggestion {
                                insert: if *needs_more {
                                    format!("/import skills {opt} ")
                                } else {
                                    format!("/import skills {opt}")
                                },
                                label: format!("/import skills {opt}"),
                                arg_hint: if *needs_more { "<name>".into() } else { String::new() },
                                description: (*desc).to_string(),
                                badge: Some("Skill".into()),
                                needs_more_input: *needs_more,
                            })
                            .collect();
                    }
                    return IMPORT_OPTIONS
                        .iter()
                        .filter(|(opt, _)| arg_q.is_empty() || opt.contains(&arg_q))
                        .map(|(opt, desc)| SlashSuggestion {
                            insert: format!("/import {opt}"),
                            label: format!("/import {opt}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some(if *opt == "skills" {
                                "Skills".into()
                            } else {
                                "Import".into()
                            }),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "skills" => {
                    if let Some(sub) = arg_q.strip_prefix("import ") {
                        let sub_q = sub.trim_start();
                        if sub_q.contains(' ') {
                            return Vec::new();
                        }
                        return SKILL_IMPORT_OPTIONS
                            .iter()
                            .filter(|(opt, _, _)| sub_q.is_empty() || opt.contains(sub_q))
                            .map(|(opt, desc, needs_more)| SlashSuggestion {
                                insert: if *needs_more {
                                    format!("/skills import {opt} ")
                                } else {
                                    format!("/skills import {opt}")
                                },
                                label: format!("/skills import {opt}"),
                                arg_hint: if *needs_more { "<name>".into() } else { String::new() },
                                description: (*desc).to_string(),
                                badge: Some("Skill".into()),
                                needs_more_input: *needs_more,
                            })
                            .collect();
                    }
                    if let Some(sub) = arg_q.strip_prefix("show ") {
                        let sub_q = sub.trim_start().trim_start_matches('/');
                        return self
                            .skills
                            .iter()
                            .filter(|s| sub_q.is_empty() || s.name.to_ascii_lowercase().contains(sub_q))
                            .map(|s| SlashSuggestion {
                                insert: format!("/skills show {}", s.name),
                                label: format!("/skills show {}", s.name),
                                arg_hint: String::new(),
                                description: s.description.clone(),
                                badge: Some(s.scope.label().to_string()),
                                needs_more_input: false,
                            })
                            .collect();
                    }
                    if let Some(sub) = arg_q.strip_prefix("auto ") {
                        let sub_q = sub.trim_start();
                        return [
                            ("on", "Include discovered skill index in system prompt for proactive agent use"),
                            ("off", "Load skills on demand via `/<skill>` only (default, 0 base prompt tokens)"),
                            ("status", "Show whether skills auto-load into agent context"),
                        ]
                        .iter()
                        .filter(|(opt, _)| sub_q.is_empty() || opt.contains(sub_q))
                        .map(|(opt, desc)| SlashSuggestion {
                            insert: format!("/skills auto {opt}"),
                            label: format!("/skills auto {opt}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some("Skill".into()),
                            needs_more_input: false,
                        })
                        .collect();
                    }
                    let mut out = Vec::new();
                    if arg_q.is_empty() || "auto".contains(&arg_q) {
                        out.push(SlashSuggestion {
                            insert: "/skills auto ".into(),
                            label: "/skills auto".into(),
                            arg_hint: "[on|off|status]".into(),
                            description: "Toggle automatic loading of skills into agent context (default off)".into(),
                            badge: Some("Skill".into()),
                            needs_more_input: true,
                        });
                    }
                    if arg_q.is_empty() || "show".contains(&arg_q) {
                        out.push(SlashSuggestion {
                            insert: "/skills show ".into(),
                            label: "/skills show".into(),
                            arg_hint: "<name>".into(),
                            description: "Open a skill's full SKILL.md instructions in the reader".into(),
                            badge: Some("Skill".into()),
                            needs_more_input: true,
                        });
                    }
                    if arg_q.is_empty() || "import".contains(&arg_q) {
                        out.push(SlashSuggestion {
                            insert: "/skills import ".into(),
                            label: "/skills import".into(),
                            arg_hint: "[source] [--apply|--adapt]".into(),
                            description: "Import skills from Claude, Codex, Pi, OpenCode, Cursor, Gemini, path, or Git".into(),
                            badge: Some("Import".into()),
                            needs_more_input: true,
                        });
                    }
                    return out;
                }
                "think" | "effort" => {
                    return self.think_arg_suggestions(&arg_q);
                }
                "theme" => {
                    let active = crate::ui::active_theme_name();
                    let mut out: Vec<SlashSuggestion> = crate::ui::all_theme_entries()
                        .into_iter()
                        .filter(|e| {
                            arg_q.is_empty()
                                || e.name.contains(&arg_q)
                                || e.label.to_ascii_lowercase().contains(&arg_q)
                        })
                        .map(|e| {
                            let is_active = e.name.eq_ignore_ascii_case(&active);
                            let badge = if is_active {
                                "Active"
                            } else if e.is_custom {
                                "Custom"
                            } else {
                                "Theme"
                            };
                            SlashSuggestion {
                                insert: format!("/theme {}", e.name),
                                label: format!("/theme {}", e.name),
                                arg_hint: String::new(),
                                description: format!("{} — {}", e.label, e.tagline),
                                badge: Some(badge.into()),
                                needs_more_input: false,
                            }
                        })
                        .collect();
                    for (opt, desc, badge) in [
                        ("new", "Create a new custom theme in the live TUI theme editor", "Editor"),
                        ("edit", "Edit the active theme (or fork a built-in) in the TUI theme editor", "Editor"),
                        ("auto", "Auto-detect palette from terminal environment", "Theme"),
                    ] {
                        if arg_q.is_empty() || opt.contains(&arg_q) {
                            out.push(SlashSuggestion {
                                insert: format!("/theme {opt}"),
                                label: format!("/theme {opt}"),
                                arg_hint: String::new(),
                                description: desc.to_string(),
                                badge: Some(badge.into()),
                                needs_more_input: false,
                            });
                        }
                    }
                    return out;
                }
                "review" => {
                    return REVIEW_OPTIONS
                        .iter()
                        .filter(|(opt, _)| arg_q.is_empty() || opt.to_ascii_lowercase().contains(&arg_q))
                        .map(|(opt, desc)| SlashSuggestion {
                            insert: format!("/review {opt}"),
                            label: format!("/review {opt}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some("Review".into()),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "memory" | "mem" => {
                    // Stop suggesting once the user is already typing a note after `/memory add `.
                    if arg_q.starts_with("add ") {
                        return Vec::new();
                    }
                    return MEMORY_OPTIONS
                        .iter()
                        .filter(|(opt, _, _)| arg_q.is_empty() || opt.contains(&arg_q))
                        .map(|(opt, desc, needs_more)| SlashSuggestion {
                            insert: if *needs_more {
                                format!("/memory {opt} ")
                            } else {
                                format!("/memory {opt}")
                            },
                            label: format!("/memory {opt}"),
                            arg_hint: if *needs_more { "<note>".into() } else { String::new() },
                            description: (*desc).to_string(),
                            badge: Some("Memory".into()),
                            needs_more_input: *needs_more,
                        })
                        .collect();
                }
                "connect" | "provider" | "providers" | "profile" | "profiles" => {
                    let prefix_cmd = if cmd == "connect" { "/connect" } else { "/provider" };
                    let mut out = Vec::new();
                    if cmd != "connect" {
                        let subcmds = [
                            ("add", "[name] [url]", "Add a custom local or remote API endpoint", false),
                            ("edit", "[name]", "Edit a saved endpoint profile (or save active URL)", false),
                            ("delete", "<name>", "Delete a saved custom endpoint profile", true),
                        ];
                        for (sub, hint, desc, needs_more) in subcmds {
                            if arg_q.is_empty() || sub.contains(&arg_q) || desc.to_ascii_lowercase().contains(&arg_q) {
                                out.push(SlashSuggestion {
                                    insert: if needs_more {
                                        format!("{prefix_cmd} {sub} ")
                                    } else {
                                        format!("{prefix_cmd} {sub}")
                                    },
                                    label: format!("{prefix_cmd} {sub}"),
                                    arg_hint: hint.into(),
                                    description: desc.into(),
                                    badge: Some("Custom".into()),
                                    needs_more_input: needs_more,
                                });
                            }
                        }
                    }
                    for opt in self.provider_options() {
                        if matches!(opt.kind, super::ProviderTarget::AddCustom) {
                            continue;
                        }
                        let hay = format!("{} {} {}", opt.target, opt.label, opt.detail).to_ascii_lowercase();
                        if arg_q.is_empty() || hay.contains(&arg_q) {
                            out.push(SlashSuggestion {
                                insert: format!("{prefix_cmd} {}", opt.target),
                                label: format!("{prefix_cmd} {}", opt.target),
                                arg_hint: String::new(),
                                description: format!("{} · {}", opt.label, opt.status),
                                badge: Some(if opt.is_active {
                                    "Active".into()
                                } else {
                                    opt.category.into()
                                }),
                                needs_more_input: false,
                            });
                        }
                    }
                    return out;
                }
                "model" | "models" => {
                    let mut matches: Vec<SlashSuggestion> = self
                        .connection
                        .available_models
                        .iter()
                        .filter(|m| arg_q.is_empty() || m.id.to_ascii_lowercase().contains(&arg_q))
                        .map(|m| SlashSuggestion {
                            insert: format!("/model {}", m.id),
                            label: format!("/model {}", m.id),
                            arg_hint: String::new(),
                            description: m
                                .context_window
                                .map(|c| format!("{}k ctx", c / 1_000))
                                .unwrap_or_else(|| "loaded model".into()),
                            badge: (m.id == self.connection.model).then(|| "Active".into()),
                            needs_more_input: false,
                        })
                        .collect();
                    matches.sort_by_key(|s| {
                        let id = s.label.trim_start_matches("/model ").to_ascii_lowercase();
                        (!id.starts_with(&arg_q), id)
                    });
                    return matches;
                }
                "agent" => {
                    return self.agent_arg_suggestions(&arg_q);
                }
                "mcp" => {
                    return self.mcp_arg_suggestions(&arg_q);
                }
                "web-search" | "websearch" | "web" => {
                    return web_search_arg_suggestions(&arg_q);
                }
                _ => return Vec::new(),
            }
        }

        let query = after_slash.to_ascii_lowercase();
        let mut prefix_matches = Vec::new();
        let mut contains_matches = Vec::new();

        for &(name, hint, desc, needs_arg) in BUILTIN_SLASH_COMMANDS {
            let is_prefix = query.is_empty() || name.starts_with(&query);
            if !is_prefix && !name.contains(&query) && !desc.to_ascii_lowercase().contains(&query) {
                continue;
            }
            let item = SlashSuggestion {
                insert: if needs_arg {
                    format!("/{name} ")
                } else {
                    format!("/{name}")
                },
                label: format!("/{name}"),
                arg_hint: hint.to_string(),
                description: desc.to_string(),
                badge: None,
                needs_more_input: needs_arg,
            };
            if is_prefix {
                prefix_matches.push(item);
            } else {
                contains_matches.push(item);
            }
        }

        for skill in &self.skills {
            let name_l = skill.name.to_ascii_lowercase();
            let is_prefix = query.is_empty() || name_l.starts_with(&query);
            if !is_prefix
                && !name_l.contains(&query)
                && !skill.description.to_ascii_lowercase().contains(&query)
            {
                continue;
            }
            let item = SlashSuggestion {
                insert: format!("/{} ", skill.name),
                label: format!("/{}", skill.name),
                arg_hint: "[args]".into(),
                description: skill.description.clone(),
                badge: Some(format!("Skill · {}", skill.scope.label())),
                needs_more_input: false,
            };
            if is_prefix {
                prefix_matches.push(item);
            } else {
                contains_matches.push(item);
            }
        }

        if let Some(mcp) = &self.mcp_manager {
            for prompt in mcp.live_prompts() {
                let cmd_name = format!("{}:{}", prompt.server, prompt.name);
                let cmd_lower = cmd_name.to_ascii_lowercase();
                let is_prefix = query.is_empty()
                    || cmd_lower.starts_with(&query)
                    || prompt.name.to_ascii_lowercase().starts_with(&query);
                if !is_prefix
                    && !cmd_lower.contains(&query)
                    && !prompt.description.to_ascii_lowercase().contains(&query)
                {
                    continue;
                }
                let has_required = prompt.arguments.iter().any(|a| a.required);
                let arg_hint = mcp_prompt_arg_hint(&prompt);
                let desc = if prompt.description.is_empty() {
                    format!("Run MCP prompt `{}` from `{}`", prompt.name, prompt.server)
                } else {
                    prompt.description.clone()
                };
                let item = SlashSuggestion {
                    insert: if prompt.arguments.is_empty() {
                        format!("/{cmd_name}")
                    } else {
                        format!("/{cmd_name} ")
                    },
                    label: format!("/{cmd_name}"),
                    arg_hint,
                    description: desc,
                    badge: Some(format!("MCP · {}", prompt.server)),
                    needs_more_input: has_required,
                };
                if is_prefix {
                    prefix_matches.push(item);
                } else {
                    contains_matches.push(item);
                }
            }
        }

        prefix_matches.extend(contains_matches);
        prefix_matches
    }

    /// Moves selection up or down in the active slash autosuggest list (wrapping cleanly).
    fn cd_directory_suggestions(&self, raw_arg: &str) -> Vec<SlashSuggestion> {
        let mut out = Vec::new();
        let trimmed = raw_arg.trim_start();

        // Quick shortcuts when the user hasn't typed a path separator yet.
        if (trimmed.is_empty() || trimmed == "-")
            && let Some(prev) = &self.previous_workspace_root
        {
            out.push(SlashSuggestion {
                insert: "/cd -".into(),
                label: "/cd -".into(),
                arg_hint: String::new(),
                description: format!("Switch back to {}", prev.display()),
                badge: Some("Prev".into()),
                needs_more_input: false,
            });
        }
        if trimmed.is_empty() {
            out.push(SlashSuggestion {
                insert: "/cd ..".into(),
                label: "/cd ..".into(),
                arg_hint: String::new(),
                description: "Parent directory".into(),
                badge: Some("Dir".into()),
                needs_more_input: false,
            });
            out.push(SlashSuggestion {
                insert: "/cd ~".into(),
                label: "/cd ~".into(),
                arg_hint: String::new(),
                description: "Home directory".into(),
                badge: Some("Dir".into()),
                needs_more_input: false,
            });
        }

        // Split typed path into `(dir_prefix, name_prefix)` for fast single-level directory completion.
        // Strip matching surrounding quotes so Tab-completing `/cd "my dir/"` continues completing inside it.
        let unquoted = if let Some(rest) = trimmed.strip_prefix('"') {
            rest.strip_suffix('"').unwrap_or(rest)
        } else if let Some(rest) = trimmed.strip_prefix('\'') {
            rest.strip_suffix('\'').unwrap_or(rest)
        } else {
            trimmed
        };
        let sep_pos = unquoted.rfind(['/', '\\']);
        let (typed_dir, name_prefix) = match sep_pos {
            Some(pos) => (&unquoted[..=pos], &unquoted[pos + 1..]),
            None => ("", unquoted),
        };
        let search_dir = if typed_dir.is_empty() {
            self.workspace_root.clone()
        } else if typed_dir == "~/" || typed_dir == "~\\" || typed_dir.starts_with("~/") || typed_dir.starts_with("~\\") {
            let Some(home) = directories::BaseDirs::new()
                .map(|b| b.home_dir().to_path_buf())
                .or_else(|| std::env::var_os("HOME").map(std::path::PathBuf::from))
                .or_else(|| std::env::var_os("USERPROFILE").map(std::path::PathBuf::from))
            else {
                return out;
            };
            let rest = typed_dir
                .strip_prefix("~/")
                .or_else(|| typed_dir.strip_prefix("~\\"))
                .unwrap_or("");
            if rest.is_empty() { home } else { home.join(rest) }
        } else {
            let p = std::path::Path::new(typed_dir);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.workspace_root.join(p)
            }
        };

        let prefix_lower = name_prefix.to_ascii_lowercase();
        let show_hidden = name_prefix.starts_with('.');
        let dir_mtime = std::fs::metadata(&search_dir)
            .ok()
            .and_then(|m| m.modified().ok());
        let cached_dirs = {
            let cache = self.slash_suggest_cache.borrow();
            cache
                .cd_dir_cache
                .as_ref()
                .filter(|(dir, mtime, _)| *dir == search_dir && *mtime == dir_mtime)
                .map(|(_, _, names)| names.clone())
        };
        let all_dirs: Vec<String> = match cached_dirs {
            Some(cached) => cached,
            None => {
                let Ok(entries) = std::fs::read_dir(&search_dir) else {
                    return out;
                };
                let mut found: Vec<String> = Vec::new();
                for entry in entries.take(256).flatten() {
                    let Ok(ft) = entry.file_type() else {
                        continue;
                    };
                    let is_dir = ft.is_dir()
                        || (ft.is_symlink()
                            && std::fs::metadata(entry.path()).is_ok_and(|m| m.is_dir()));
                    if !is_dir {
                        continue;
                    }
                    if let Some(name) = entry.file_name().to_str().map(str::to_string) {
                        found.push(name);
                    }
                }
                found.sort_by_key(|a| a.to_ascii_lowercase());
                self.slash_suggest_cache.borrow_mut().cd_dir_cache =
                    Some((search_dir, dir_mtime, found.clone()));
                found
            }
        };
        let cap = 14usize.saturating_sub(out.len());
        let mut added = 0usize;
        for name in &all_dirs {
            if added >= cap {
                break;
            }
            if !show_hidden
                && (name.starts_with('.') || matches!(name.as_str(), "target" | "node_modules"))
            {
                continue;
            }
            if !prefix_lower.is_empty() && !name.to_ascii_lowercase().starts_with(&prefix_lower) {
                continue;
            }
            let display = format!("{typed_dir}{name}/");
            let insert = if display.contains(char::is_whitespace) {
                format!("/cd \"{display}\"")
            } else {
                format!("/cd {display}")
            };
            out.push(SlashSuggestion {
                insert,
                label: format!("/cd {display}"),
                arg_hint: String::new(),
                description: format!("Switch workspace to {display}"),
                badge: Some("Dir".into()),
                needs_more_input: false,
            });
            added += 1;
        }
        out
    }

    /// `/think` argument completion: effort levels plus `first <effort|clear>` and
    /// `summary <mode>` subforms.
    fn think_arg_suggestions(&self, arg_q: &str) -> Vec<SlashSuggestion> {
        let badge = |is_active: bool| if is_active { "Active" } else { "Think" };
        if let Some(q) = strip_sub_arg(arg_q, "first") {
            let active = self.connection.first_step_effort.map(|e| e.config_value());
            return THINK_LEVELS
                .iter()
                .copied()
                .chain([(
                    "clear",
                    "Remove the first-step override (every step uses the main budget)",
                )])
                .filter(|(opt, _)| q.is_empty() || opt.contains(q))
                .map(|(opt, desc)| {
                    let is_active = active == Some(opt) || (active.is_none() && opt == "clear");
                    arg_suggestion(
                        format!("/think first {opt}"),
                        desc,
                        badge(is_active),
                        "",
                        false,
                    )
                })
                .collect();
        }
        if let Some(q) = strip_sub_arg(arg_q, "summary") {
            let active = self.connection.reasoning_summary.config_value();
            return THINK_SUMMARY_OPTIONS
                .iter()
                .filter(|(opt, _)| q.is_empty() || opt.contains(q))
                .map(|(opt, desc)| {
                    arg_suggestion(
                        format!("/think summary {opt}"),
                        desc,
                        badge(*opt == active),
                        "",
                        false,
                    )
                })
                .collect();
        }
        let active = self.connection.reasoning_effort.config_value();
        let mut out: Vec<SlashSuggestion> = THINK_LEVELS
            .iter()
            .filter(|(opt, _)| arg_q.is_empty() || opt.contains(arg_q))
            .map(|(opt, desc)| {
                arg_suggestion(
                    format!("/think {opt}"),
                    desc,
                    badge(*opt == active),
                    "",
                    false,
                )
            })
            .collect();
        for (sub, hint, desc) in [
            (
                "first",
                "<effort|clear>",
                "Override the reasoning budget for the first step of each turn only",
            ),
            (
                "summary",
                "<auto|concise|detailed|none>",
                "Set the Responses API reasoning summary mode",
            ),
        ] {
            if arg_q.is_empty() || sub.contains(arg_q) {
                out.push(arg_suggestion(
                    format!("/think {sub} "),
                    desc,
                    "Think",
                    hint,
                    true,
                ));
            }
        }
        out
    }

    /// `/agent` argument completion: `list` plus discovered custom agent names.
    fn agent_arg_suggestions(&self, arg_q: &str) -> Vec<SlashSuggestion> {
        if arg_q.contains(char::is_whitespace) {
            return Vec::new();
        }
        let mut out = Vec::new();
        if arg_q.is_empty() || "list".contains(arg_q) {
            out.push(arg_suggestion(
                "/agent list".into(),
                "List custom agent roles",
                "Agent",
                "",
                false,
            ));
        }
        let agents =
            entropy::discover_agents(Some(&self.workspace_root), self.is_workspace_trusted());
        for agent in agents {
            if arg_q.is_empty() || agent.name.to_ascii_lowercase().contains(arg_q) {
                out.push(arg_suggestion(
                    format!("/agent {} ", agent.name),
                    &agent.description,
                    agent.scope.label(),
                    "<task>",
                    true,
                ));
            }
        }
        out
    }

    /// `/mcp` argument completion: `auth <http server>` and `reconnect`.
    fn mcp_arg_suggestions(&self, arg_q: &str) -> Vec<SlashSuggestion> {
        if let Some(q) = strip_sub_arg(arg_q, "auth").or_else(|| strip_sub_arg(arg_q, "login")) {
            if q.contains(char::is_whitespace) {
                return Vec::new();
            }
            return self
                .config
                .mcp
                .iter()
                .filter(|(name, server)| {
                    server.is_http() && (q.is_empty() || name.to_ascii_lowercase().contains(q))
                })
                .map(|(name, _)| {
                    arg_suggestion(
                        format!("/mcp auth {name}"),
                        "OAuth-login to this HTTP MCP server",
                        "MCP",
                        "",
                        false,
                    )
                })
                .collect();
        }
        let mut out = Vec::new();
        if arg_q.is_empty() || "auth".contains(arg_q) {
            out.push(arg_suggestion(
                "/mcp auth ".into(),
                "OAuth-login to an HTTP MCP server",
                "MCP",
                "<server>",
                true,
            ));
        }
        if arg_q.is_empty() || "reconnect".contains(arg_q) {
            out.push(arg_suggestion(
                "/mcp reconnect".into(),
                "Reconnect configured MCP servers",
                "MCP",
                "",
                false,
            ));
        }
        out
    }

    pub fn move_slash_selection(&mut self, delta: isize) -> bool {
        let len = self.with_slash_suggestions(|items| items.len());
        if len == 0 {
            return false;
        }
        let cur = self.slash_selected.min(len - 1) as isize;
        let next = (cur + delta).rem_euclid(len as isize) as usize;
        self.slash_selected = next;
        true
    }

    /// Applies the currently highlighted slash suggestion into the composer (used by `Tab`).
    pub fn apply_slash_suggestion(&mut self) -> Option<SlashSuggestion> {
        let selected_idx = self.slash_selected;
        let chosen = self.with_slash_suggestions(|items| {
            (!items.is_empty()).then(|| items[selected_idx.min(items.len() - 1)].clone())
        })?;
        self.composer.push_undo_snapshot();
        self.composer.text = chosen.insert.clone();
        self.composer.cursor = self.composer.text.len();
        self.composer.history_idx = None;
        self.composer.bump_text_gen();
        self.slash_selected = 0;
        self.slash_dismissed = false;
        Some(chosen)
    }
}

/// Strips inline API keys from `/connect`, `/provider`, `/providers`, `/profile`, and `/profiles`
/// commands before storing them in prompt history.
/// Splits a command string into raw quote-preserving tokens (so `"Authorization: Bearer abc"`
/// stays a single token for redaction). If a quote is unclosed, the entire trailing slice is kept
/// as one token so partial/mid-typing secrets are still stripped atomically.
fn split_raw_tokens_preserving_quotes(input: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut quote: Option<u8> = None;
        while i < bytes.len() {
            let b = bytes[i];
            match quote {
                Some(q) => {
                    if b == b'\\' && q == b'"' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if b == q {
                        quote = None;
                    }
                    i += 1;
                }
                None => {
                    if b.is_ascii_whitespace() {
                        break;
                    }
                    if b == b'"' || b == b'\'' {
                        quote = Some(b);
                    }
                    i += 1;
                }
            }
        }
        out.push(&input[start..i]);
    }
    out
}

fn redact_sensitive_command_for_history(submitted: &str) -> String {
    let tokens = split_raw_tokens_preserving_quotes(submitted);
    let Some(&cmd) = tokens.first() else {
        return submitted.to_string();
    };
    let lower = cmd.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "/connect" | "/provider" | "/providers" | "/profile" | "/profiles"
    ) {
        let Some(&first) = tokens.get(1) else {
            return submitted.to_string();
        };
        if lower != "/connect"
            && matches!(
                first.to_ascii_lowercase().as_str(),
                "add" | "new" | "edit" | "delete" | "remove" | "rm"
            )
        {
            // Keep non-secret `/provider add <name> <url>` args in history, but strip any
            // inline `--key` / `--api-key` value or `--header` / `-H` value (preserving quotes).
            let mut kept = vec![cmd, first];
            let mut skip_next = false;
            for &tok in &tokens[2..] {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                let tok_lower = tok.to_ascii_lowercase();
                if matches!(tok_lower.as_str(), "--key" | "--api-key") {
                    skip_next = true;
                    continue;
                }
                if tok_lower.starts_with("--key=") || tok_lower.starts_with("--api-key=") {
                    continue;
                }
                if tok_lower == "--header" || tok == "-H" {
                    skip_next = true;
                    continue;
                }
                if tok_lower.starts_with("--header=") || tok.starts_with("-H=") {
                    continue;
                }
                kept.push(tok);
            }
            return kept.join(" ");
        }
        if tokens.len() > 2 {
            return format!("{cmd} {first}");
        }
    }
    submitted.to_string()
}

/// Fast zero-subprocess check for whether `text` contains any special context mention
/// (`@diff`, `@staged`, `@problems`, `@git:<ref>`).
pub(crate) fn has_special_at_mentions(text: &str) -> bool {
    entropy::has_special_at_mentions(text)
}

/// Expands special `@` context mentions (`@diff`, `@staged`, `@problems`, `@git:<ref>`) in a
/// submitted user prompt into bounded context attachments. Returns `text` unchanged with zero
/// subprocesses when no special mentions are present.
#[cfg(test)]
pub(crate) fn expand_special_at_mentions(
    text: &str,
    workspace_root: &std::path::Path,
    lsp: Option<&entropy::LspManager>,
) -> String {
    entropy::expand_special_at_mentions(text, workspace_root, lsp)
}

#[cfg(test)]
mod special_at_tests {
    use super::*;

    #[test]
    fn expand_special_at_mentions_leaves_plain_prompts_untouched_and_validates_git_refs() {
        let dir = std::env::temp_dir();
        assert_eq!(
            expand_special_at_mentions("Fix the parser in @src/main.rs", &dir, None),
            "Fix the parser in @src/main.rs"
        );
        // Leading `-` git ref option injection must be ignored.
        assert_eq!(
            expand_special_at_mentions("Inspect @git:--exec=id", &dir, None),
            "Inspect @git:--exec=id"
        );
        assert!(entropy::is_safe_git_ref("HEAD~2"));
        assert!(entropy::is_safe_git_ref("main"));
        assert!(!entropy::is_safe_git_ref("--upload-pack=evil"));
        assert!(!entropy::is_safe_git_ref("a..b"));

        // `@problems` without an LSP server still expands cleanly.
        let expanded = expand_special_at_mentions("Fix @problems please", &dir, None);
        assert!(expanded.contains("<context source=\"@problems (LSP diagnostics)\">"), "{expanded}");
        assert!(expanded.contains("no cached LSP"), "{expanded}");
    }

    #[test]
    fn sensitive_connect_command_is_purged_from_composer_undo_stack() {
        let mut c = Composer::default();
        c.insert_str("/connect openai ");
        c.insert_str("sk-super-secret-12345");
        let submitted = c.take_and_record();
        assert_eq!(submitted, "/connect openai sk-super-secret-12345");
        assert_eq!(c.history.last().map(String::as_str), Some("/connect openai"));
        // Pressing Ctrl+Z must never recover the plaintext API key.
        while c.undo() {
            assert!(
                !c.text.contains("sk-super-secret-12345"),
                "plaintext API key leaked via undo: {:?}",
                c.text
            );
        }
    }

    #[test]
    fn small_edit_after_undo_clears_redo_stack_and_checkpoints_branch() {
        let mut c = Composer::default();
        for ch in "hello".chars() {
            c.insert_char(ch);
        }
        c.insert_char('\n');
        for ch in "world".chars() {
            c.insert_char(ch);
        }
        assert_eq!(c.text, "hello\nworld");

        // Undo back to "hello".
        assert!(c.undo());
        assert_eq!(c.text, "hello");

        // A single-character edit must invalidate redo and checkpoint the branch point.
        c.insert_char('!');
        assert_eq!(c.text, "hello!");
        assert!(!c.redo(), "redo after a new edit must not clobber the branch");
        assert_eq!(c.text, "hello!");

        // Undoing now reverts back to the branch point "hello" rather than skipping to "".
        assert!(c.undo());
        assert_eq!(c.text, "hello");

        // Same invariant for single-character backspace after undo.
        assert!(c.redo());
        assert_eq!(c.text, "hello!");
        assert!(c.undo());
        assert_eq!(c.text, "hello");
        c.backspace();
        assert_eq!(c.text, "hell");
        assert!(!c.redo(), "redo after backspace must not restore old branch");
        assert_eq!(c.text, "hell");
    }
}
