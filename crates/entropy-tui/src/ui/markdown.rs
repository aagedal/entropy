//! Rich Markdown renderer for Entropy TUI: fenced code blocks with syntax highlighting and
//! soft-wrap, GFM tables with width balancing, nested lists, blockquotes, horizontal rules,
//! headings, parse-before-wrap inline formatting, and display-width-bounded span wrapping.

use std::collections::HashMap;

use ratatui::style::{Modifier, Style};
use ratatui::text::Span;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::format::{sanitize_terminal_text, sanitize_terminal_text_cow};
use super::{
    c_accent, c_accent_alt, c_border_subtle, c_code_bg, c_code_fg, c_muted, c_ok, c_text_fg,
};

/// Splits `s` identically to `str::lines()` while returning `(line, next_byte_offset, terminated_by_nl)`.
pub(super) fn split_lines_with_offsets(s: &str) -> Vec<(&str, usize, bool)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = s.as_bytes();
    while start < bytes.len() {
        if let Some(rel_nl) = s[start..].find('\n') {
            let nl_pos = start + rel_nl;
            let line = s[start..nl_pos]
                .strip_suffix('\r')
                .unwrap_or(&s[start..nl_pos]);
            out.push((line, nl_pos + 1, true));
            start = nl_pos + 1;
        } else {
            let line = s[start..].strip_suffix('\r').unwrap_or(&s[start..]);
            out.push((line, bytes.len(), false));
            break;
        }
    }
    out
}

/// Stateful Markdown block stepper shared by full `render_markdown_rows` and incremental streaming.
/// Parses one block starting at `raw_lines[*i]`, appends its styled rows to `rows`, advances `*i`,
/// and returns `true` when the parsed block was a GFM table (whose width depends on future rows
/// until a non-table line follows).
#[allow(clippy::too_many_arguments)]
pub(super) fn parse_markdown_block_step(
    raw_lines: &[&str],
    i: &mut usize,
    width: usize,
    active_fence: &mut Option<(char, usize)>,
    code_lang: &mut crate::highlight::Lang,
    in_block_comment: &mut bool,
    rows: &mut Vec<Vec<Span<'static>>>,
) -> bool {
    let raw_line = raw_lines[*i];
    let trimmed = raw_line.trim_start();

    // Fenced code blocks (supports 3+ backticks ```` ``` ```` / ```` ```` ```` and `~~~`).
    // CommonMark §4.5: backtick info strings cannot contain backticks (prevents inline
    // spans like ```` ```foo``` ```` at line start from opening an unclosed code block).
    let fence_marker = if trimmed.starts_with("```") {
        let count = trimmed.bytes().take_while(|&b| b == b'`').count();
        let rest = &trimmed[count..];
        if active_fence.is_none() && rest.contains('`') {
            None
        } else {
            Some(('`', count, rest))
        }
    } else if trimmed.starts_with("~~~") {
        let count = trimmed.bytes().take_while(|&b| b == b'~').count();
        Some(('~', count, &trimmed[count..]))
    } else {
        None
    };
    if let Some((fch, fcount, fence_rest)) = fence_marker {
        if let Some((open_ch, open_count)) = *active_fence {
            if fch == open_ch && fcount >= open_count && fence_rest.trim().is_empty() {
                *active_fence = None;
                *code_lang = crate::highlight::Lang::Generic;
                *in_block_comment = false;
                rows.push(vec![Span::styled("└─", Style::default().fg(c_muted()))]);
                *i += 1;
                return false;
            }
        } else {
            *active_fence = Some((fch, fcount));
            let label = sanitize_terminal_text(fence_rest.trim());
            *code_lang = crate::highlight::detect_lang(&label);
            *in_block_comment = false;
            let hdr = if label.is_empty() {
                "┌─ code".to_string()
            } else {
                format!("┌─ {label}")
            };
            rows.push(vec![Span::styled(hdr, Style::default().fg(c_muted()))]);
            *i += 1;
            return false;
        }
    }

    if active_fence.is_some() {
        let code_w = width.saturating_sub(2).max(10);
        let clean = sanitize_terminal_text_cow(raw_line);
        let highlighted =
            crate::highlight::highlight_line_stateful(*code_lang, &clean, in_block_comment);
        let wrapped_rows = wrap_highlighted_code_spans(&highlighted, code_w);
        let bg_style = Style::default().bg(c_code_bg());
        for (chunk_idx, row_spans) in wrapped_rows.into_iter().enumerate() {
            let gutter = if chunk_idx == 0 { "│ " } else { "↳ " };
            let mut spans = vec![Span::styled(
                gutter,
                Style::default().fg(c_muted()).bg(c_code_bg()),
            )];
            let used: usize = row_spans.iter().map(|s| s.content.width()).sum();
            spans.extend(row_spans);
            if used < code_w {
                spans.push(Span::styled(" ".repeat(code_w - used), bg_style));
            }
            rows.push(spans);
        }
        *i += 1;
        return false;
    }

    if raw_line.trim().is_empty() {
        rows.push(vec![]);
        *i += 1;
        return false;
    }

    // Horizontal rules (`---`, `***`, `___`).
    if is_horizontal_rule(trimmed) {
        rows.push(vec![Span::styled(
            "─".repeat(width.min(64)),
            Style::default().fg(c_border_subtle()),
        )]);
        *i += 1;
        return false;
    }

    // GFM tables: header row with `|` followed by a `|---|` separator row.
    if *i + 1 < raw_lines.len()
        && looks_like_table_row(raw_line)
        && is_table_separator(raw_lines[*i + 1])
    {
        let mut table_rows: Vec<Vec<String>> = vec![split_table_cells(raw_line)];
        *i += 2;
        while *i < raw_lines.len() && looks_like_table_row(raw_lines[*i]) {
            table_rows.push(split_table_cells(raw_lines[*i]));
            *i += 1;
        }
        render_gfm_table(rows, &table_rows, width);
        return true;
    }

    // Headings (`#` through `######`).
    if let Some((level, heading)) = parse_heading(trimmed) {
        let style = match level {
            1 => Style::default()
                .fg(c_accent())
                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            2 => Style::default()
                .fg(c_accent())
                .add_modifier(Modifier::BOLD),
            _ => Style::default()
                .fg(c_accent_alt())
                .add_modifier(Modifier::BOLD),
        };
        let styled = parse_inline_spans_with_base(heading, style);
        rows.extend(wrap_styled_spans(&styled, width));
        *i += 1;
        return false;
    }

    // Blockquotes (`> text`).
    if let Some(quoted) = trimmed
        .strip_prefix("> ")
        .or_else(|| (trimmed == ">").then_some(""))
    {
        let quote_style = Style::default()
            .fg(c_muted())
            .add_modifier(Modifier::ITALIC);
        let styled = parse_inline_spans_with_base(quoted, quote_style);
        let wrapped = wrap_styled_spans(&styled, width.saturating_sub(2).max(10));
        for wrow in wrapped {
            let mut row = vec![Span::styled("▎ ", Style::default().fg(c_border_subtle()))];
            row.extend(wrow);
            rows.push(row);
        }
        *i += 1;
        return false;
    }

    // Unordered & ordered lists (including GFM task-list checkboxes `[ ]` / `[x]`).
    if let Some((indent, marker, content)) = parse_list_item(raw_line) {
        let (display_marker, marker_color, body_text, body_style) =
            if let Some(rest) = content.strip_prefix("[ ] ") {
                (
                    "☐ ".to_string(),
                    c_muted(),
                    rest,
                    Style::default().fg(c_text_fg()),
                )
            } else if let Some(rest) = content
                .strip_prefix("[x] ")
                .or_else(|| content.strip_prefix("[X] "))
            {
                (
                    "☑ ".to_string(),
                    c_ok(),
                    rest,
                    Style::default()
                        .fg(c_muted())
                        .add_modifier(Modifier::CROSSED_OUT),
                )
            } else {
                (marker, c_accent(), content, Style::default().fg(c_text_fg()))
            };
        let prefix_w = indent.width() + display_marker.width();
        let avail = width.saturating_sub(prefix_w).max(10);
        let styled = parse_inline_spans_with_base(body_text, body_style);
        let wrapped = wrap_styled_spans(&styled, avail);
        let cont_pad = " ".repeat(prefix_w);
        for (idx, wrow) in wrapped.into_iter().enumerate() {
            let mut row = if idx == 0 {
                vec![
                    Span::raw(indent.to_string()),
                    Span::styled(display_marker.clone(), Style::default().fg(marker_color)),
                ]
            } else {
                vec![Span::raw(cont_pad.clone())]
            };
            row.extend(wrow);
            rows.push(row);
        }
        *i += 1;
        return false;
    }

    // Normal paragraph line: parse inline formatting BEFORE wrapping so bold/italic/code
    // spans preserve styling cleanly across wrapped lines.
    let styled = parse_inline_spans_with_base(raw_line, Style::default().fg(c_text_fg()));
    rows.extend(wrap_styled_spans(&styled, width));
    *i += 1;
    false
}


/// Renders rich Markdown (code blocks with soft-wrap & uniform backgrounds, GFM tables, nested
/// bullet/numbered lists with hanging indents, blockquotes, horizontal rules, H1–H6 headings, and
/// parse-before-wrap inline bold/italic/strikethrough/code/links) into display-width-bounded rows.
pub(super) fn render_markdown_rows(text: &str, width: usize) -> Vec<Vec<Span<'static>>> {
    let width = width.max(12);
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut active_fence: Option<(char, usize)> = None;
    let mut code_lang = crate::highlight::Lang::Generic;
    let mut in_block_comment = false;
    let mut i = 0usize;

    while i < raw_lines.len() {
        parse_markdown_block_step(
            &raw_lines,
            &mut i,
            width,
            &mut active_fence,
            &mut code_lang,
            &mut in_block_comment,
            &mut rows,
        );
    }
    rows
}

/// Wraps `line` to fit within `max_width` columns while reserving `prefix.width()` columns on
/// continuation lines so prepending `prefix` never overflows or drops trailing characters.
pub(super) fn wrap_with_continuation_prefix(
    line: &str,
    max_width: usize,
    prefix: &str,
) -> Vec<String> {
    let max_w = max_width.max(8);
    if line.is_empty() || line.width() <= max_w {
        return vec![line.to_string()];
    }
    let prefix_w = prefix.width();
    let cont_w = max_w.saturating_sub(prefix_w).max(4);
    let mut out = Vec::new();
    let mut rest = line;
    let mut first = true;
    while !rest.is_empty() {
        let budget = if first { max_w } else { cont_w };
        let mut take_bytes = 0usize;
        let mut used_w = 0usize;
        let mut last_ws_bytes: Option<usize> = None;
        for (bi, g) in rest.grapheme_indices(true) {
            let gw = g.width();
            if used_w + gw > budget && take_bytes > 0 {
                break;
            }
            take_bytes = bi + g.len();
            used_w += gw;
            if g.chars().all(char::is_whitespace) {
                last_ws_bytes = Some(take_bytes);
            }
        }
        if take_bytes == 0 {
            if let Some(g) = rest.graphemes(true).next() {
                take_bytes = g.len();
            } else {
                break;
            }
        }
        let split_at = if take_bytes < rest.len() {
            last_ws_bytes
                .filter(|&ws| ws > 0 && ws < take_bytes)
                .unwrap_or(take_bytes)
        } else {
            take_bytes
        };
        let chunk = rest[..split_at].trim_end();
        if first {
            out.push(chunk.to_string());
            first = false;
        } else {
            out.push(format!("{prefix}{chunk}"));
        }
        rest = rest[split_at..].trim_start();
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

/// Splits syntax-highlighted code spans into `max_width`-column visual rows while preserving
/// span styles seamlessly across soft-wrapped continuation lines.
fn wrap_highlighted_code_spans(
    spans: &[Span<'static>],
    max_width: usize,
) -> Vec<Vec<Span<'static>>> {
    let max_width = max_width.max(8);
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut cur_row: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    for span in spans {
        let style = span.style;
        let mut seg = String::new();
        for g in span.content.graphemes(true) {
            let gw = g.width();
            if cur_w + gw > max_width && (cur_w > 0 || !seg.is_empty()) {
                if !seg.is_empty() {
                    cur_row.push(Span::styled(std::mem::take(&mut seg), style));
                }
                rows.push(std::mem::take(&mut cur_row));
                cur_w = 0;
            }
            seg.push_str(g);
            cur_w += gw;
        }
        if !seg.is_empty() {
            cur_row.push(Span::styled(seg, style));
        }
    }
    if !cur_row.is_empty() || rows.is_empty() {
        rows.push(cur_row);
    }
    rows
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let mut first = None;
    let mut count = 0usize;
    for c in trimmed.chars() {
        if c.is_whitespace() {
            continue;
        }
        match first {
            None => {
                if !matches!(c, '-' | '*' | '_') {
                    return false;
                }
                first = Some(c);
                count = 1;
            }
            Some(f) if c == f => count += 1,
            Some(_) => return false,
        }
    }
    count >= 3
}

fn parse_heading(trimmed: &str) -> Option<(usize, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if let Some(after) = rest.strip_prefix(' ') {
            return Some((hashes, after.trim()));
        }
    }
    None
}

fn parse_list_item(raw_line: &str) -> Option<(&str, String, &str)> {
    let lead_bytes = raw_line.len() - raw_line.trim_start_matches(' ').len();
    let indent = &raw_line[..lead_bytes.min(12)];
    let rest = &raw_line[lead_bytes..];
    if let Some(after) = rest
        .strip_prefix("- ")
        .or_else(|| rest.strip_prefix("* "))
        .or_else(|| rest.strip_prefix("+ "))
    {
        let bullet = if lead_bytes >= 2 { "◦ " } else { "• " };
        return Some((indent, bullet.to_string(), after));
    }
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits > 0 && digits <= 4 {
        let after_num = &rest[digits..];
        if let Some(after) = after_num
            .strip_prefix(". ")
            .or_else(|| after_num.strip_prefix(") "))
        {
            return Some((indent, format!("{}. ", &rest[..digits]), after));
        }
    }
    None
}

pub(super) fn looks_like_table_row(line: &str) -> bool {
    let t = line.trim();
    t.contains('|') && t.len() >= 3
}

fn is_table_separator(line: &str) -> bool {
    let cells = split_table_cells(line);
    !cells.is_empty()
        && cells.iter().all(|c| {
            let t = c.trim();
            !t.is_empty()
                && t.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
                && t.contains('-')
        })
}

fn split_table_cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let stripped = t.strip_prefix('|').unwrap_or(t);
    let stripped = if let Some(prefix) = stripped.strip_suffix('|') {
        let trailing_bs = prefix.bytes().rev().take_while(|&b| b == b'\\').count();
        if trailing_bs.is_multiple_of(2) {
            prefix
        } else {
            stripped
        }
    } else {
        stripped
    };
    // Split on unescaped `|` outside inline backtick code spans so `` `a | b` `` and `\|` stay intact.
    // Only unescape `\|`; preserve all other backslashes (Windows paths, regexes, Markdown escapes
    // such as `\*`) verbatim for downstream inline parsing.
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_code = false;
    let mut escaped = false;
    for ch in stripped.chars() {
        if escaped {
            if ch == '|' {
                cur.push('|');
            } else {
                cur.push('\\');
                cur.push(ch);
            }
            escaped = false;
        } else if ch == '\\' && !in_code {
            escaped = true;
        } else if ch == '`' {
            in_code = !in_code;
            cur.push(ch);
        } else if ch == '|' && !in_code {
            cells.push(sanitize_terminal_text(cur.trim()));
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if escaped {
        cur.push('\\');
    }
    cells.push(sanitize_terminal_text(cur.trim()));
    cells
}

fn truncate_styled_spans_to_width(spans: Vec<Span<'static>>, max_w: usize) -> (Vec<Span<'static>>, usize) {
    let total_w: usize = spans.iter().map(|s| s.content.width()).sum();
    if total_w <= max_w {
        return (spans, total_w);
    }
    if max_w == 0 {
        return (Vec::new(), 0);
    }
    let mut out = Vec::new();
    let mut used = 0usize;
    let target = max_w.saturating_sub(1);
    for span in spans {
        let sw = span.content.width();
        if used + sw <= target {
            used += sw;
            out.push(span);
        } else {
            let rem = target.saturating_sub(used);
            if rem > 0 {
                let mut part = String::new();
                let mut pw = 0usize;
                for g in span.content.graphemes(true) {
                    let gw = g.width();
                    if pw + gw > rem {
                        break;
                    }
                    part.push_str(g);
                    pw += gw;
                }
                if !part.is_empty() {
                    used += pw;
                    out.push(Span::styled(part, span.style));
                }
            }
            out.push(Span::styled("…".to_string(), span.style));
            used += 1;
            break;
        }
    }
    (out, used)
}

fn render_gfm_table(rows: &mut Vec<Vec<Span<'static>>>, table: &[Vec<String>], width: usize) {
    let ncols = table.iter().map(Vec::len).max().unwrap_or(0);
    if ncols == 0 {
        return;
    }
    // Parse inline markdown per cell first so column widths reflect visible text (not raw `**`/`).
    let parsed_rows: Vec<Vec<Vec<Span<'static>>>> = table
        .iter()
        .enumerate()
        .map(|(r_idx, row)| {
            let base = if r_idx == 0 {
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(c_text_fg())
            };
            (0..ncols)
                .map(|c| {
                    let raw_cell = row.get(c).map(String::as_str).unwrap_or("");
                    parse_inline_spans_with_base(raw_cell, base)
                })
                .collect()
        })
        .collect();

    let mut col_w = vec![3usize; ncols];
    for row in &parsed_rows {
        for (c, cell_spans) in row.iter().enumerate() {
            let w: usize = cell_spans.iter().map(|s| s.content.width()).sum();
            col_w[c] = col_w[c].max(w);
        }
    }
    // Fit columns inside available width (` │ ` takes 3 cols between each pair of columns)
    // using O(ncols log ncols) water-filling so huge cells (e.g. minified JSON/URLs) never
    // execute O(cell_len * ncols) 1-column decrements on the UI thread.
    let sep_overhead = ncols.saturating_sub(1) * 3;
    let avail = width.saturating_sub(sep_overhead).max(ncols * 3);
    let mut sum: usize = col_w.iter().sum();
    if sum > avail {
        let mut order: Vec<usize> = (0..ncols).collect();
        order.sort_by(|&a, &b| col_w[b].cmp(&col_w[a]).then_with(|| a.cmp(&b)));
        let mut excess = sum - avail;
        for k in 0..ncols {
            let cur = col_w[order[k]];
            if cur <= 4 {
                break;
            }
            let next = if k + 1 < ncols {
                col_w[order[k + 1]].max(4)
            } else {
                4
            };
            let drop_per_col = cur.saturating_sub(next);
            let width_count = k + 1;
            let max_drop = drop_per_col.saturating_mul(width_count);
            if excess <= max_drop {
                let q = excess / width_count;
                let rem = excess % width_count;
                for (j, &idx) in order[..=k].iter().enumerate() {
                    col_w[idx] = cur - q - usize::from(j < rem);
                }
                sum = avail;
                break;
            }
            for &idx in &order[..=k] {
                col_w[idx] = next;
            }
            excess -= max_drop;
            sum -= max_drop;
        }
        let _ = sum;
    }

    let border_style = Style::default().fg(c_border_subtle());
    for (r_idx, row) in parsed_rows.into_iter().enumerate() {
        let mut line_spans: Vec<Span<'static>> = Vec::new();
        for (c, cell_spans) in row.into_iter().enumerate() {
            let w = col_w[c];
            if c > 0 {
                line_spans.push(Span::styled(" │ ", border_style));
            }
            let (clipped, used_w) = truncate_styled_spans_to_width(cell_spans, w);
            line_spans.extend(clipped);
            if used_w < w {
                line_spans.push(Span::raw(" ".repeat(w - used_w)));
            }
        }
        rows.push(line_spans);
        if r_idx == 0 {
            let mut div = Vec::new();
            for (c, &w) in col_w.iter().enumerate() {
                if c > 0 {
                    div.push(Span::styled("─┼─", border_style));
                }
                div.push(Span::styled("─".repeat(w), border_style));
            }
            rows.push(div);
        }
    }
}

/// Precomputed O(L) closing-delimiter index for a single Markdown line so inline parsing never
/// degrades to O(L²) on lines with thousands of unclosed `_`, `*`, `~`, or backticks.
struct InlineDelimIndex {
    /// Maps each opening backtick-run start index to the index immediately after its matching
    /// closing backtick run (only present for backtick runs that have a closing match).
    backtick_close_after: HashMap<usize, usize>,
    /// Contiguous segments separated by unclosed backtick runs, storing the largest valid closing
    /// position for each delimiter kind (`**`, `~~`, `*`, `_`) within `[start, end)`.
    segments: Vec<InlineDelimSegment>,
}

#[derive(Clone, Copy)]
struct InlineDelimSegment {
    end: usize,
    last_bold: usize,
    last_strike: usize,
    last_star: usize,
    last_under: usize,
}

impl InlineDelimIndex {
    fn build(chars: &[char]) -> Self {
        let len = chars.len();
        // 1. Collect all backtick runs `(start, run_len)` and link each run to the next run of the
        //    same length in one O(L) reverse pass.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < len {
            if chars[i] == '`' {
                let mut count = 1usize;
                while i + count < len && chars[i + count] == '`' {
                    count += 1;
                }
                runs.push((i, count));
                i += count;
            } else {
                i += 1;
            }
        }
        let mut backtick_close_after: HashMap<usize, usize> = HashMap::new();
        if !runs.is_empty() {
            let mut next_by_len: HashMap<usize, usize> = HashMap::new();
            for &(start, count) in runs.iter().rev() {
                let mut bs = 0usize;
                while bs < start && chars[start - 1 - bs] == '\\' {
                    bs += 1;
                }
                let escaped_opener = bs % 2 == 1;
                if !escaped_opener {
                    if let Some(&close_end) = next_by_len.get(&count) {
                        backtick_close_after.insert(start, close_end);
                    }
                } else if count > 1
                    && let Some(&close_end) = next_by_len.get(&(count - 1))
                {
                    // `\` consumes the first backtick outside inline code, leaving `count - 1`
                    // unescaped backticks starting at `start + 1`.
                    backtick_close_after.insert(start + 1, close_end);
                }
                // Backslashes are literal inside inline code spans, so every run can still close
                // an earlier opening run of the same length (e.g. `` `foo\` ``).
                next_by_len.insert(count, start + count);
            }
        }

        // 2. One O(L) forward pass skipping matched backtick spans and backslash escapes,
        //    splitting segments at unclosed backticks and recording the last valid closing
        //    position of each delimiter per segment.
        let mut segments: Vec<InlineDelimSegment> = Vec::new();
        let mut cur = InlineDelimSegment {
            end: len,
            last_bold: 0,
            last_strike: 0,
            last_star: 0,
            last_under: 0,
        };
        let mut j = 0usize;
        while j < len {
            let ch = chars[j];
            if ch == '\\'
                && j + 1 < len
                && matches!(chars[j + 1], '*' | '_' | '`' | '~' | '\\' | '[' | ']' | '|')
            {
                j += 2;
                continue;
            }
            if ch == '`' {
                if let Some(&after) = backtick_close_after.get(&j) {
                    j = after;
                    continue;
                }
                // Unclosed backtick ends the current lookahead segment (matching `skip_backtick_span`
                // returning `None`).
                cur.end = j;
                segments.push(cur);
                let mut ticks = 1usize;
                while j + ticks < len && chars[j + ticks] == '`' {
                    ticks += 1;
                }
                j += ticks;
                cur = InlineDelimSegment {
                    end: len,
                    last_bold: 0,
                    last_strike: 0,
                    last_star: 0,
                    last_under: 0,
                };
                continue;
            }
            if ch == '*' {
                let mut run_len = 1usize;
                while j + run_len < len && chars[j + run_len] == '*' {
                    run_len += 1;
                }
                if j > 0 && !chars[j - 1].is_whitespace() {
                    if run_len >= 2 {
                        cur.last_bold = j + run_len - 2;
                    }
                    // Even `*` runs (`**`, `****`) are always consumed as `**` bold delimiters by
                    // `parse_inline_spans_with_base` and can never close a single-`*` italic span.
                    if run_len % 2 == 1 {
                        cur.last_star = j + run_len - 1;
                    }
                }
                j += run_len;
                continue;
            }
            if ch == '~' {
                let mut run_len = 1usize;
                while j + run_len < len && chars[j + run_len] == '~' {
                    run_len += 1;
                }
                if j > 0 && !chars[j - 1].is_whitespace() && run_len >= 2 {
                    cur.last_strike = j + run_len - 2;
                }
                j += run_len;
                continue;
            }
            if j > 0
                && !chars[j - 1].is_whitespace()
                && ch == '_'
                && !(j + 1 < len && chars[j + 1].is_alphanumeric())
            {
                cur.last_under = j;
            }
            j += 1;
        }
        cur.end = len;
        segments.push(cur);

        Self {
            backtick_close_after,
            segments,
        }
    }

    #[inline]
    fn has_closing_backticks(&self, opening_pos: usize) -> bool {
        self.backtick_close_after.contains_key(&opening_pos)
    }

    #[inline]
    fn segment_for(&self, seg_cursor: &mut usize, start: usize) -> InlineDelimSegment {
        while *seg_cursor + 1 < self.segments.len() && start >= self.segments[*seg_cursor].end {
            *seg_cursor += 1;
        }
        self.segments[*seg_cursor]
    }
}

/// Parses inline Markdown spans (`**bold**`, `*italic*`, `_italic_`, `~~strike~~`, `` `code` ``,
/// and `[label](url)`) using `base_style` BEFORE wrapping, in guaranteed O(L) time.
pub(super) fn parse_inline_spans_with_base(line: &str, base_style: Style) -> Vec<Span<'static>> {
    // Fast path: plain prose lines without any inline Markdown markers skip `Vec<char>` allocation.
    if !line
        .bytes()
        .any(|b| matches!(b, b'`' | b'*' | b'_' | b'~' | b'[' | b'\\'))
    {
        if line.is_empty() {
            return Vec::new();
        }
        return vec![Span::styled(line.to_string(), base_style)];
    }
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let delim_index = InlineDelimIndex::build(&chars);
    let mut seg_cursor = 0usize;
    let mut i = 0usize;
    let mut in_code = false;
    let mut in_bold = false;
    let mut italic_delim: Option<char> = None;
    let mut in_strike = false;

    let current_style = |in_code: bool, in_bold: bool, in_italic: bool, in_strike: bool| {
        if in_code {
            return Style::default().fg(c_code_fg()).bg(c_code_bg());
        }
        let mut s = base_style;
        if in_bold {
            s = s.add_modifier(Modifier::BOLD);
        }
        if in_italic {
            s = s.add_modifier(Modifier::ITALIC);
        }
        if in_strike {
            s = s.add_modifier(Modifier::CROSSED_OUT);
        }
        s
    };

    let flush = |spans: &mut Vec<Span<'static>>, buf: &mut String, style: Style| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), style));
        }
    };

    let mut code_delim_len = 0usize;
    let mut no_link_paren_before = 0usize;

    while i < len {
        let ch = chars[i];
        // Backslash escape outside inline code (`\*`, `\_`, `` \` ``, `\\`, `\[`, `\~`).
        if !in_code
            && ch == '\\'
            && i + 1 < len
            && matches!(chars[i + 1], '*' | '_' | '`' | '~' | '\\' | '[' | ']' | '|')
        {
            buf.push(chars[i + 1]);
            i += 2;
            continue;
        }
        // Inline code spans (supports single `` `...` `` and double `` ``...`` `` backticks, O(1) lookup).
        if ch == '`' {
            let mut ticks = 1usize;
            while i + ticks < len && chars[i + ticks] == '`' {
                ticks += 1;
            }
            if in_code {
                if ticks == code_delim_len {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
                    in_code = false;
                    code_delim_len = 0;
                    i += ticks;
                    continue;
                }
            } else if delim_index.has_closing_backticks(i) {
                flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
                in_code = true;
                code_delim_len = ticks;
                i += ticks;
                continue;
            }
            for _ in 0..ticks {
                buf.push('`');
            }
            i += ticks;
            continue;
        }
        if !in_code {
            // Markdown link: `[label](url)` (with furthest-failed `)` bound to guarantee O(L))
            if ch == '['
                && let Some((label, url, next_i)) =
                    try_parse_md_link(&chars, i, &mut no_link_paren_before)
            {
                flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
                spans.push(Span::styled(
                    label,
                    Style::default()
                        .fg(c_accent_alt())
                        .add_modifier(Modifier::UNDERLINED),
                ));
                if !url.is_empty() {
                    spans.push(Span::styled(format!(" ({url})"), Style::default().fg(c_muted())));
                }
                i = next_i;
                continue;
            }
            // Bold `**...**` (require closing `**` when opening so `glob **/*.rs` stays literal).
            if ch == '*' && i + 1 < len && chars[i + 1] == '*' {
                let start = i + 2;
                let can_close = i > 0 && !chars[i - 1].is_whitespace();
                if in_bold {
                    if can_close {
                        flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
                        in_bold = false;
                    } else {
                        buf.push_str("**");
                    }
                } else if start < len
                    && !chars[start].is_whitespace()
                    && delim_index.segment_for(&mut seg_cursor, start).last_bold > start
                {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
                    in_bold = true;
                } else {
                    buf.push_str("**");
                }
                i += 2;
                continue;
            }
            // Strikethrough `~~...~~`
            if ch == '~' && i + 1 < len && chars[i + 1] == '~' {
                let start = i + 2;
                let can_close = i > 0 && !chars[i - 1].is_whitespace();
                if in_strike {
                    if can_close {
                        flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
                        in_strike = false;
                    } else {
                        buf.push_str("~~");
                    }
                } else if start < len
                    && !chars[start].is_whitespace()
                    && delim_index.segment_for(&mut seg_cursor, start).last_strike > start
                {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
                    in_strike = true;
                } else {
                    buf.push_str("~~");
                }
                i += 2;
                continue;
            }
            // Italic `*...*` (only close a matching `*` span on a non-whitespace-preceded `*`).
            if ch == '*' {
                let start = i + 1;
                let can_close = i > 0 && !chars[i - 1].is_whitespace();
                if italic_delim == Some('*') && can_close {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, true, in_strike));
                    italic_delim = None;
                    i += 1;
                    continue;
                } else if italic_delim.is_none()
                    && start < len
                    && !chars[start].is_whitespace()
                    && delim_index.segment_for(&mut seg_cursor, start).last_star > start
                {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, false, in_strike));
                    italic_delim = Some('*');
                    i += 1;
                    continue;
                }
            }
            if ch == '_' {
                let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
                let next_alnum = i + 1 < len && chars[i + 1].is_alphanumeric();
                let can_close = i > 0 && !chars[i - 1].is_whitespace();
                let start = i + 1;
                if italic_delim == Some('_') && !next_alnum && can_close {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, true, in_strike));
                    italic_delim = None;
                    i += 1;
                    continue;
                } else if italic_delim.is_none()
                    && !prev_alnum
                    && start < len
                    && !chars[start].is_whitespace()
                    && delim_index.segment_for(&mut seg_cursor, start).last_under > start
                {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, false, in_strike));
                    italic_delim = Some('_');
                    i += 1;
                    continue;
                }
            }
        }
        buf.push(ch);
        i += 1;
    }
    flush(&mut spans, &mut buf, current_style(in_code, in_bold, italic_delim.is_some(), in_strike));
    spans
}

fn try_parse_md_link(
    chars: &[char],
    start: usize,
    no_paren_before: &mut usize,
) -> Option<(String, String, usize)> {
    let mut j = start + 1;
    while j < chars.len() && chars[j] != ']' {
        if chars[j] == '[' || chars[j] == '\n' {
            return None;
        }
        j += 1;
    }
    if j >= chars.len() || j == start + 1 || j + 1 >= chars.len() || chars[j + 1] != '(' {
        return None;
    }
    let url_start = j + 2;
    if url_start < *no_paren_before {
        // An earlier scan already proved there is no `)` between `url_start` and the
        // whitespace/EOF at `*no_paren_before`, so this candidate cannot succeed either.
        return None;
    }
    let mut k = url_start;
    while k < chars.len() && chars[k] != ')' {
        if chars[k].is_whitespace() {
            *no_paren_before = (*no_paren_before).max(k);
            return None;
        }
        k += 1;
    }
    if k >= chars.len() {
        // Reached end of line without any `)`; no subsequent `[` on this line can find a `)` either.
        *no_paren_before = chars.len();
        return None;
    }
    let label: String = chars[start + 1..j].iter().collect();
    let url: String = chars[url_start..k].iter().collect();
    Some((label, url, k + 1))
}

/// Wraps an already-styled span sequence cleanly at word boundaries (falling back to grapheme
/// splits for long unbroken tokens) without losing inline styles across wrapped lines.
fn wrap_styled_spans(spans: &[Span<'static>], max_width: usize) -> Vec<Vec<Span<'static>>> {
    use unicode_segmentation::UnicodeSegmentation as _;

    let max_width = max_width.max(8);
    if spans.is_empty() {
        return vec![vec![]];
    }

    // Fast path: sanitize spans once and measure display width; when the entire line already fits
    // (the common case during streaming & resizes), skip per-word tokenization & double sanitization.
    let mut sanitized_total_w = 0usize;
    let mut needs_wrap = false;
    let mut leading_ws_only = true;
    let mut cleaned_spans: Vec<(std::borrow::Cow<'_, str>, Style)> = Vec::with_capacity(spans.len());
    for span in spans {
        let clean = sanitize_terminal_text_cow(&span.content);
        let effective = if leading_ws_only {
            let trimmed = clean.trim_start();
            if !trimmed.is_empty() {
                leading_ws_only = false;
            }
            trimmed
        } else {
            clean.as_ref()
        };
        sanitized_total_w += effective.width();
        cleaned_spans.push((clean, span.style));
        if sanitized_total_w > max_width {
            needs_wrap = true;
            break;
        }
    }
    if !needs_wrap {
        let mut row: Vec<Span<'static>> = Vec::with_capacity(cleaned_spans.len());
        let mut stripping_leading = true;
        for (clean, style) in cleaned_spans {
            let slice = if stripping_leading {
                let trimmed = clean.trim_start();
                if trimmed.is_empty() {
                    continue;
                }
                stripping_leading = false;
                trimmed
            } else {
                clean.as_ref()
            };
            if slice.is_empty() {
                continue;
            }
            if let Some(last) = row.last_mut()
                && last.style == style
            {
                last.content.to_mut().push_str(slice);
            } else {
                row.push(Span::styled(slice.to_string(), style));
            }
        }
        return vec![row];
    }

    // Tokenize into styled chunks split on whitespace runs so word wrapping preserves styles.
    let mut pieces: Vec<(String, Style, bool)> = Vec::new();
    for span in spans {
        let clean = sanitize_terminal_text_cow(&span.content);
        let mut cur = String::new();
        let mut cur_ws: Option<bool> = None;
        for ch in clean.chars() {
            let is_ws = ch.is_whitespace();
            if cur_ws.is_some_and(|prev| prev != is_ws) && !cur.is_empty() {
                pieces.push((std::mem::take(&mut cur), span.style, cur_ws.unwrap()));
            }
            cur.push(ch);
            cur_ws = Some(is_ws);
        }
        if !cur.is_empty() {
            pieces.push((cur, span.style, cur_ws.unwrap_or(false)));
        }
    }

    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut cur_row: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    let push_styled = |row: &mut Vec<Span<'static>>, text: String, style: Style| {
        if text.is_empty() {
            return;
        }
        if let Some(last) = row.last_mut()
            && last.style == style
        {
            last.content.to_mut().push_str(&text);
        } else {
            row.push(Span::styled(text, style));
        }
    };

    for (piece, style, is_ws) in pieces {
        let pw = piece.width();
        if is_ws && cur_row.is_empty() {
            continue;
        }
        if cur_w + pw <= max_width {
            push_styled(&mut cur_row, piece, style);
            cur_w += pw;
            continue;
        }
        if is_ws {
            rows.push(std::mem::take(&mut cur_row));
            cur_w = 0;
            continue;
        }
        if !cur_row.is_empty() && pw <= max_width {
            rows.push(std::mem::take(&mut cur_row));
            push_styled(&mut cur_row, piece, style);
            cur_w = pw;
            continue;
        }
        // Long word exceeding `max_width`: split by Unicode grapheme cluster display width
        // so ZWJ emoji and combining marks are never torn across lines.
        if !cur_row.is_empty() {
            rows.push(std::mem::take(&mut cur_row));
            cur_w = 0;
        }
        let mut chunk = String::new();
        let mut chunk_w = 0usize;
        for g in piece.graphemes(true) {
            let gw = g.width();
            if chunk_w + gw > max_width && !chunk.is_empty() {
                push_styled(&mut cur_row, std::mem::take(&mut chunk), style);
                rows.push(std::mem::take(&mut cur_row));
                chunk_w = 0;
            }
            chunk.push_str(g);
            chunk_w += gw;
        }
        if !chunk.is_empty() {
            push_styled(&mut cur_row, chunk, style);
            cur_w = chunk_w;
        }
    }

    if !cur_row.is_empty() || rows.is_empty() {
        rows.push(cur_row);
    }
    rows
}
