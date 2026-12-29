//! Text sanitization, wrapping, truncation, and tool/token formatting helpers for the TUI.

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::Value;
use unicode_segmentation::UnicodeSegmentation as _;
use unicode_width::UnicodeWidthStr;

use crate::state::truncate_inline;

/// Lightweight borrowing view over tool-call JSON arguments so summarizing multi-100KB `write` /
/// `edit` / `bash` payloads skips large body fields (`content`, `old_string`, `new_string`,
/// `edits`, `patch`) via `IgnoredAny` without building a full `serde_json::Value` DOM.
#[derive(Default, Deserialize)]
struct ToolSummaryArgs<'a> {
    #[serde(default, borrow)]
    path: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    paths: Option<Vec<Option<Cow<'a, str>>>>,
    #[serde(default)]
    outline: Option<bool>,
    #[serde(default)]
    offset: Option<u64>,
    #[serde(default)]
    start_line: Option<u64>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    end_line: Option<u64>,
    #[serde(default, borrow)]
    pattern: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    op: Option<Cow<'a, str>>,
    #[serde(default)]
    line: Option<u64>,
    #[serde(default, borrow)]
    symbol: Option<Cow<'a, str>>,
    #[serde(default)]
    files_only: Option<bool>,
    #[serde(default)]
    context: Option<u64>,
    #[serde(default, borrow)]
    bg: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    description: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    command: Option<Cow<'a, str>>,
    #[serde(default)]
    background: Option<bool>,
    #[serde(default, borrow)]
    cwd: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    workdir: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    role: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    mode: Option<Cow<'a, str>>,
}

impl ToolSummaryArgs<'_> {
    fn from_value_fallback(v: &Value) -> ToolSummaryArgs<'static> {
        let s = |k: &str| v[k].as_str().map(|s| Cow::Owned(s.to_owned()));
        ToolSummaryArgs {
            path: s("path"),
            paths: v["paths"].as_array().map(|a| {
                a.iter()
                    .map(|item| item.as_str().map(|x| Cow::Owned(x.to_owned())))
                    .collect()
            }),
            outline: v["outline"].as_bool(),
            offset: v["offset"].as_u64(),
            start_line: v["start_line"].as_u64(),
            limit: v["limit"].as_u64(),
            end_line: v["end_line"].as_u64(),
            pattern: s("pattern"),
            op: s("op"),
            line: v["line"].as_u64(),
            symbol: s("symbol"),
            files_only: v["files_only"].as_bool(),
            context: v["context"].as_u64(),
            bg: s("bg"),
            description: s("description"),
            command: s("command"),
            background: v["background"].as_bool(),
            cwd: s("cwd"),
            workdir: s("workdir"),
            role: s("role"),
            mode: s("mode"),
        }
    }
}

pub(crate) fn summarize_tool_args(name: &str, raw_args: &str) -> String {
    if !matches!(
        name,
        "read" | "write" | "edit" | "glob" | "lsp" | "grep" | "bash" | "subagent"
    ) {
        return truncate_inline(raw_args, 80);
    }
    let args: ToolSummaryArgs<'_> = match serde_json::from_str(raw_args) {
        Ok(a) => a,
        Err(_) => serde_json::from_str::<Value>(raw_args)
            .map(|v| ToolSummaryArgs::from_value_fallback(&v))
            .unwrap_or_default(),
    };
    match name {
        "read" => {
            if let Some(arr) = args.paths.as_deref().filter(|a| !a.is_empty()) {
                let mut names: Vec<&str> = Vec::new();
                if let Some(p) = args.path.as_deref().filter(|s| !s.is_empty()) {
                    names.push(p);
                }
                for item in arr {
                    if let Some(s) = item.as_deref().filter(|s| !s.is_empty())
                        && !names.contains(&s)
                    {
                        names.push(s);
                    }
                }
                let shown = if names.len() <= 2 {
                    names.join(", ")
                } else {
                    format!("{}, {} (+{})", names[0], names[1], names.len() - 2)
                };
                if args.outline.unwrap_or(false) {
                    format!("{shown} (outline)")
                } else {
                    shown
                }
            } else {
                let path = args.path.as_deref().unwrap_or("");
                if args.outline.unwrap_or(false) {
                    format!("{path} (outline)")
                } else {
                    let start = args.offset.or(args.start_line);
                    let limit = args.limit;
                    let end = args.end_line;
                    match (start, end, limit) {
                        (Some(s), Some(e), _) => format!("{path}:{s}-{e}"),
                        (Some(s), None, Some(l)) => format!("{path}:{s}+{}", l),
                        (Some(s), None, None) => format!("{path}:{s}+"),
                        _ => path.to_string(),
                    }
                }
            }
        }
        "write" | "edit" => args.path.as_deref().unwrap_or("").to_string(),
        "glob" => args.pattern.as_deref().unwrap_or("").to_string(),
        "lsp" => {
            let op = args.op.as_deref().unwrap_or("query");
            let path = args.path.as_deref().unwrap_or("");
            let line = args.line;
            let sym = args.symbol.as_deref().filter(|s| !s.is_empty());
            match (line, sym) {
                (Some(l), Some(s)) => format!("{op} {path}:{l} ({s})"),
                (Some(l), None) => format!("{op} {path}:{l}"),
                (None, Some(s)) => format!("{op} {path} ({s})"),
                (None, None) => format!("{op} {path}"),
            }
        }
        "grep" => {
            let pat = args.pattern.as_deref().unwrap_or("");
            let mut out = if let Some(p) = args.path.as_deref().filter(|s| !s.is_empty()) {
                format!("/{pat}/ in {p}")
            } else {
                format!("/{pat}/")
            };
            if args.files_only.unwrap_or(false) {
                out.push_str(" (files)");
            } else if let Some(c) = args.context.filter(|&n| n > 0) {
                out.push_str(&format!(" (-C {c})"));
            }
            out
        }
        "bash" => {
            if let Some(bg) = args.bg.as_deref().filter(|s| !s.trim().is_empty()) {
                format!("bg {bg}")
            } else if let Some(desc) = args
                .description
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let short = truncate_inline(desc, 86);
                if args.background.unwrap_or(false) {
                    format!("& {short}")
                } else {
                    short
                }
            } else {
                let cmd = truncate_inline(args.command.as_deref().unwrap_or(""), 86);
                if args.background.unwrap_or(false) {
                    format!("& {cmd}")
                } else {
                    cmd
                }
            }
        }
        "subagent" => {
            let role = args.role.as_deref().unwrap_or("Explore");
            let desc = args.description.as_deref().unwrap_or("");
            match args.mode.as_deref() {
                Some(m) if !m.is_empty() && m != "read_only" => format!("[{role} · {m}] {desc}"),
                _ => format!("[{role}] {desc}"),
            }
        }
        _ => truncate_inline(raw_args, 80),
    }
}

/// Approval-safe summary for tool calls shown in the interactive approval banner.
///
/// For `bash`, **always** displays the real shell command (or `bg` action) and optional `cwd`,
/// never letting a model-supplied `description` string replace or hide the command being executed.
pub(crate) fn summarize_tool_args_for_approval(name: &str, raw_args: &str) -> String {
    if name == "bash" || name == entropy::SANDBOX_RETRY_TOOL_NAME {
        let parsed = serde_json::from_str::<ToolSummaryArgs<'_>>(raw_args).ok();
        if let Some(bg) = parsed
            .as_ref()
            .and_then(|v| v.bg.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return format!("bg {bg}");
        }
        let raw_cmd = entropy::extract_bash_command(raw_args);
        let cmd_text = if raw_cmd.trim().is_empty() {
            raw_args
        } else {
            raw_cmd.as_str()
        };
        let mut out = truncate_inline(cmd_text, 86);
        if let Some(cwd) = parsed
            .as_ref()
            .and_then(|v| v.cwd.as_deref().or(v.workdir.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let short_cwd = truncate_inline(cwd, 32);
            out = format!("[in {short_cwd}] {out}");
        }
        if parsed.as_ref().and_then(|v| v.background).unwrap_or(false) {
            return format!("& {out}");
        }
        return out;
    }
    summarize_tool_args(name, raw_args)
}

pub(super) fn extract_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                    && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub(super) fn extract_image_names(content: &Value) -> Vec<String> {
    let Some(parts) = content.as_array() else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        if matches!(
            part.get("type").and_then(Value::as_str),
            Some("image_url" | "input_image" | "image")
        ) {
            let name = part
                .get("entropy_image_name")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("image-{}", idx + 1));
            names.push(name);
        }
    }
    names
}

pub(crate) fn fmt_tokens(n: u64) -> String {
    // Thresholds account for rounding so `999_999` renders as `1.00M`, not `1000.0k`.
    if n >= 999_950 {
        format!("{:.2}M", (n as f64) / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", (n as f64) / 1_000.0)
    } else {
        n.to_string()
    }
}

/// Formats token counts with Mistral Vibe-style adaptive precision (`29`, `4.59k`, `10.6k`, `389k`, `1.05M`).
///
/// Bucket thresholds sit at the rounding boundary so e.g. `9_999` renders as `10.0k`, not `10.00k`.
pub(super) fn fmt_tokens_detailed(n: u64) -> String {
    if n >= 999_500 {
        let m = (n as f64) / 1_000_000.0;
        if n >= 9_995_000 {
            format!("{m:.1}M")
        } else {
            format!("{m:.2}M")
        }
    } else if n >= 99_950 {
        format!("{}k", ((n as f64) / 1_000.0).round() as u64)
    } else if n >= 9_995 {
        format!("{:.1}k", (n as f64) / 1_000.0)
    } else if n >= 1_000 {
        format!("{:.2}k", (n as f64) / 1_000.0)
    } else {
        n.to_string()
    }
}

/// Formats a percentage compactly (`0%`, `<1%`, `1%`, `37%`).
pub(super) fn fmt_pct_compact(tokens: u64, window: u64) -> String {
    if tokens == 0 || window == 0 {
        return "0%".into();
    }
    let pct = (tokens as f64 / window as f64) * 100.0;
    if pct < 0.5 {
        "<1%".into()
    } else {
        format!("{}%", pct.round() as u64)
    }
}

pub(super) fn fmt_relative_age(now_secs: u64, ts_secs: u64) -> String {
    let diff = now_secs.saturating_sub(ts_secs);
    if diff < 60 {
        "now".into()
    } else if diff < 3_600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86_400 {
        format!("{}h ago", diff / 3_600)
    } else {
        format!("{}d ago", diff / 86_400)
    }
}

/// Returns `Some(s.len())` in a single byte scan when `s` contains only printable ASCII
/// (`0x20..=0x7E`), simultaneously proving `s` needs no terminal sanitization and its display
/// width equals `s.len()`.
#[inline]
pub(crate) fn clean_ascii_width(s: &str) -> Option<usize> {
    if s.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
        Some(s.len())
    } else {
        None
    }
}

/// Fast display-width measurement that skips `unicode-width` table lookups for printable ASCII.
#[inline]
pub(crate) fn display_width_fast(s: &str) -> usize {
    if let Some(w) = clean_ascii_width(s) {
        w
    } else {
        s.width()
    }
}

/// Fast check: returns `true` when `s` contains no ESC, tab, control chars, or (when
/// `!preserve_newlines`) newlines, so sanitization can borrow `s` with zero heap allocation.
#[inline]
fn is_clean_terminal_text(s: &str, preserve_newlines: bool) -> bool {
    if !preserve_newlines && clean_ascii_width(s).is_some() {
        return true;
    }
    if s.is_ascii() {
        return s.bytes().all(|b| {
            (b >= 0x20 && b != 0x7f) || (preserve_newlines && b == b'\n')
        });
    }
    s.chars()
        .all(|c| (!c.is_control() && c != '\x1b') || (preserve_newlines && c == '\n'))
}

/// Zero-allocation fast-path variant of [`sanitize_terminal_text`] that borrows `s` when clean.
#[inline]
pub(crate) fn sanitize_terminal_text_cow(s: &str) -> Cow<'_, str> {
    if is_clean_terminal_text(s, false) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(sanitize_terminal_text_inner(s, false))
    }
}

/// Zero-allocation fast-path variant of [`sanitize_terminal_multiline`] that borrows `s` when clean.
#[inline]
pub(crate) fn sanitize_terminal_multiline_cow(s: &str) -> Cow<'_, str> {
    if is_clean_terminal_text(s, true) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(sanitize_terminal_text_inner(s, true))
    }
}

/// Strips ANSI escape sequences, expands tabs to spaces, and removes control chars on one line
/// so `ratatui`'s cell buffer never desynchronizes from the terminal emulator during scrolling.
pub(crate) fn sanitize_terminal_text(s: &str) -> String {
    if is_clean_terminal_text(s, false) {
        return s.to_owned();
    }
    sanitize_terminal_text_inner(s, false)
}

/// Like [`sanitize_terminal_text`], but preserves `\n` line breaks for raw scrollback output.
pub(crate) fn sanitize_terminal_multiline(s: &str) -> String {
    if is_clean_terminal_text(s, true) {
        return s.to_owned();
    }
    sanitize_terminal_text_inner(s, true)
}

fn sanitize_terminal_text_inner(s: &str, preserve_newlines: bool) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\x1b' => {
                // Skip CSI (`ESC [ ... <final>`) or OSC (`ESC ] ... BEL/ST`) or single escape byte.
                match chars.peek().copied() {
                    Some('[') => {
                        chars.next();
                        for c in chars.by_ref() {
                            if ('@'..='~').contains(&c) {
                                break;
                            }
                        }
                    }
                    Some(']') => {
                        chars.next();
                        while let Some(c) = chars.next() {
                            if c == '\x07' {
                                break;
                            }
                            if c == '\x1b' && chars.peek() == Some(&'\\') {
                                chars.next();
                                break;
                            }
                        }
                    }
                    Some(_) => {
                        chars.next();
                    }
                    None => {}
                }
            }
            '\t' => out.push_str("  "),
            '\n' if preserve_newlines => out.push('\n'),
            '\r' | '\n' => {}
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Truncates `s` to fit within `max_width` terminal display columns in a single streaming pass
/// (stripping ANSI escapes, expanding tabs to 2 spaces, keeping Unicode grapheme clusters intact,
/// and stopping immediately once `max_width` is exceeded so multi-megabyte single lines never stall).
pub(crate) fn truncate_display(s: &str, max_width: usize) -> String {
    truncate_graphemes_impl(s, max_width, false)
}

/// Like [`truncate_display`], but trims leading/trailing whitespace and collapses internal
/// whitespace runs (including newlines and tabs) into a single space for compact single-line labels.
pub(crate) fn truncate_inline_display(s: &str, max_width: usize) -> String {
    truncate_graphemes_impl(s, max_width, true)
}

/// Skips one ANSI escape sequence starting at `bytes[esc_idx] == b'\x1b'`, returning the byte
/// index immediately after the sequence.
fn skip_ansi_escape(s: &str, esc_idx: usize) -> usize {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = esc_idx + 1;
    if i >= len {
        return len;
    }
    match bytes[i] {
        b'[' => {
            i += 1;
            while i < len {
                let b = bytes[i];
                i += 1;
                if (b'@'..=b'~').contains(&b) {
                    break;
                }
            }
            i
        }
        b']' => {
            i += 1;
            while i < len {
                if bytes[i] == 0x07 {
                    return i + 1;
                }
                if bytes[i] == 0x1b && i + 1 < len && bytes[i + 1] == b'\\' {
                    return i + 2;
                }
                i += 1;
            }
            len
        }
        _ => {
            // Advance past one UTF-8 scalar after ESC.
            if let Some(ch) = s[i..].chars().next() {
                i + ch.len_utf8()
            } else {
                len
            }
        }
    }
}

fn truncate_graphemes_impl(s: &str, max_width: usize, collapse_ws: bool) -> String {
    if max_width == 0 {
        return String::new();
    }
    let limit = max_width.saturating_sub(1);
    let mut out = String::with_capacity(max_width.min(s.len()).saturating_add(4));
    let mut used = 0usize;
    // Track the byte offset in `out` where `used <= limit` so we can append `'…'` cleanly only if
    // the sanitized string actually exceeds `max_width`.
    let mut limit_byte_len = 0usize;
    let mut overflowed = false;
    let mut pending_space = false;
    let mut seen_non_ws = false;

    let mut push_grapheme = |g: &str| -> bool {
        let gw = g.width();
        if used + gw > max_width {
            overflowed = true;
            return false;
        }
        out.push_str(g);
        used += gw;
        if used <= limit {
            limit_byte_len = out.len();
        }
        true
    };

    // Walk clean UTF-8 slices between ESC/control characters so multi-MB inputs stream lazily via
    // `UnicodeSegmentation::graphemes(true)` with zero full-string allocation.
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    'outer: while pos < len {
        let b = bytes[pos];
        if b == 0x1b {
            pos = skip_ansi_escape(s, pos);
            continue;
        }
        if b == b'\t' {
            pos += 1;
            if collapse_ws {
                if seen_non_ws {
                    pending_space = true;
                }
            } else if !push_grapheme(" ") || !push_grapheme(" ") {
                break 'outer;
            }
            continue;
        }
        if b == b'\r' || b == b'\n' {
            pos += 1;
            if collapse_ws && seen_non_ws {
                pending_space = true;
            }
            continue;
        }
        if b < 0x20 || b == 0x7f {
            pos += 1;
            continue;
        }
        // Scan a contiguous span without ASCII control chars or ESC (or C1 controls).
        let seg_start = pos;
        while pos < len {
            let cur = bytes[pos];
            if cur < 0x20 || cur == 0x7f {
                break;
            }
            if cur < 0x80 {
                pos += 1;
            } else if let Some(ch) = s[pos..].chars().next() {
                if ch.is_control() {
                    break;
                }
                pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if pos == seg_start {
            // Skip a non-ASCII control char (e.g. C1 U+0080..=U+009F).
            if let Some(ch) = s[pos..].chars().next() {
                pos += ch.len_utf8();
            } else {
                break;
            }
            continue;
        }
        let seg = &s[seg_start..pos];
        for g in seg.graphemes(true) {
            if collapse_ws && g.chars().all(char::is_whitespace) {
                if seen_non_ws {
                    pending_space = true;
                }
                continue;
            }
            if collapse_ws {
                if pending_space {
                    pending_space = false;
                    if !push_grapheme(" ") {
                        break 'outer;
                    }
                }
                seen_non_ws = true;
            }
            if !push_grapheme(g) {
                break 'outer;
            }
        }
    }

    if overflowed {
        if max_width <= 1 {
            return "…".into();
        }
        out.truncate(limit_byte_len);
        out.push('…');
    }
    out
}

/// Display-width-aware word wrapper (clamped to a minimum of 8 columns for chat bubbles).
pub(super) fn wrap_plain(text: &str, max_width: usize) -> Vec<String> {
    wrap_plain_exact(text, max_width.max(8))
}

/// Display-width-aware grapheme-safe word wrapper honoring exact widths down to 1 column.
pub(super) fn wrap_plain_exact(text: &str, max_width: usize) -> Vec<String> {
    let clean = sanitize_terminal_multiline_cow(text);
    let max_w = max_width.max(1);
    let mut lines = Vec::new();
    for para in clean.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        // Fast path: short ASCII lines that already fit within `max_w` avoid per-word scanning.
        if para.len() <= max_w && para.is_ascii() {
            lines.push(para.trim_end().to_string());
            continue;
        }
        let is_ascii_para = para.is_ascii();
        let mut line_start: Option<usize> = None;
        let mut line_end = 0usize;
        let mut current_w = 0usize;
        let mut byte_pos = 0usize;

        for word in para.split_inclusive(char::is_whitespace) {
            let word_start = byte_pos;
            byte_pos += word.len();
            let word_w = if is_ascii_para { word.len() } else { word.width() };
            let trimmed_word = word.trim_end();
            let trimmed_w = if is_ascii_para {
                trimmed_word.len()
            } else {
                trimmed_word.width()
            };

            // Trailing whitespace is trimmed at line end, so only the visible part must fit.
            if line_start.is_some() && current_w + trimmed_w > max_w {
                let s = line_start.unwrap();
                let pending = para[s..line_end].trim_end();
                // A pending run of pure indentation would otherwise become a spurious blank row.
                if !pending.is_empty() {
                    lines.push(pending.to_string());
                }
                line_start = None;
                current_w = 0;
            }
            if trimmed_w > max_w {
                // Hard-wrap very long unbroken tokens (URLs, paths, hashes).
                if is_ascii_para {
                    let mut rem = word;
                    while !rem.is_empty() {
                        let space_left = max_w.saturating_sub(current_w).max(1);
                        if rem.len() <= space_left {
                            if line_start.is_none() {
                                let offset = word_start + (word.len() - rem.len());
                                line_start = Some(offset);
                                line_end = byte_pos;
                                current_w = rem.len();
                            } else {
                                line_end = byte_pos;
                                current_w += rem.len();
                            }
                            break;
                        }
                        if let Some(s) = line_start.take() {
                            lines.push(para[s..line_end].trim_end().to_string());
                            current_w = 0;
                        }
                        let take = max_w.min(rem.len());
                        lines.push(rem[..take].trim_end().to_string());
                        rem = &rem[take..];
                    }
                } else {
                    if let Some(s) = line_start.take() {
                        lines.push(para[s..line_end].trim_end().to_string());
                        current_w = 0;
                    }
                    let mut current = String::new();
                    for g in word.graphemes(true) {
                        let gw = g.width();
                        if current_w + gw > max_w && !current.is_empty() {
                            lines.push(current.trim_end().to_string());
                            current.clear();
                            current_w = 0;
                        }
                        current.push_str(g);
                        current_w += gw;
                    }
                    if !current.is_empty() {
                        lines.push(current.trim_end().to_string());
                        current_w = 0;
                    }
                }
            } else {
                if line_start.is_none() {
                    line_start = Some(word_start);
                }
                line_end = byte_pos;
                current_w += word_w;
            }
        }
        if let Some(s) = line_start {
            lines.push(para[s..line_end].trim_end().to_string());
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

