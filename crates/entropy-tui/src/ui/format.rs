//! Text sanitization, wrapping, truncation, and tool/token formatting helpers for the TUI.

use std::borrow::Cow;

use serde_json::Value;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::state::truncate_inline;

pub(super) fn summarize_tool_args(name: &str, raw_args: &str) -> String {
    let args: Value = serde_json::from_str(raw_args).unwrap_or_default();
    match name {
        "read" => {
            let path = args["path"].as_str().unwrap_or("");
            if args["outline"].as_bool().unwrap_or(false) {
                format!("{path} (outline)")
            } else {
                let start = args["offset"].as_u64().or_else(|| args["start_line"].as_u64());
                let limit = args["limit"].as_u64();
                let end = args["end_line"].as_u64();
                match (start, end, limit) {
                    (Some(s), Some(e), _) => format!("{path}:{s}-{e}"),
                    (Some(s), None, Some(l)) => format!("{path}:{s}+{}", l),
                    (Some(s), None, None) => format!("{path}:{s}+"),
                    _ => path.to_string(),
                }
            }
        }
        "write" | "edit" => args["path"].as_str().unwrap_or("").to_string(),
        "glob" => args["pattern"].as_str().unwrap_or("").to_string(),
        "lsp" => {
            let op = args["op"].as_str().unwrap_or("query");
            let path = args["path"].as_str().unwrap_or("");
            let line = args["line"].as_u64();
            let sym = args["symbol"].as_str().filter(|s| !s.is_empty());
            match (line, sym) {
                (Some(l), Some(s)) => format!("{op} {path}:{l} ({s})"),
                (Some(l), None) => format!("{op} {path}:{l}"),
                (None, Some(s)) => format!("{op} {path} ({s})"),
                (None, None) => format!("{op} {path}"),
            }
        }
        "grep" => {
            let pat = args["pattern"].as_str().unwrap_or("");
            let mut out = if let Some(p) = args["path"].as_str().filter(|s| !s.is_empty()) {
                format!("/{pat}/ in {p}")
            } else {
                format!("/{pat}/")
            };
            if args["files_only"].as_bool().unwrap_or(false) {
                out.push_str(" (files)");
            } else if let Some(c) = args["context"].as_u64().filter(|&n| n > 0) {
                out.push_str(&format!(" (-C {c})"));
            }
            out
        }
        "bash" => {
            if let Some(bg) = args["bg"].as_str().filter(|s| !s.trim().is_empty()) {
                format!("bg {bg}")
            } else {
                let cmd = truncate_inline(args["command"].as_str().unwrap_or(""), 86);
                if args["background"].as_bool().unwrap_or(false) {
                    format!("& {cmd}")
                } else {
                    cmd
                }
            }
        }
        "subagent" => {
            let role = args["role"].as_str().unwrap_or("Explore");
            let desc = args["description"].as_str().unwrap_or("");
            match args["mode"].as_str() {
                Some(m) if !m.is_empty() && m != "read_only" => format!("[{role} · {m}] {desc}"),
                _ => format!("[{role}] {desc}"),
            }
        }
        _ => truncate_inline(raw_args, 80),
    }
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

pub(super) fn fmt_tokens(n: u64) -> String {
    if n >= 1_000 {
        format!("{:.1}k", (n as f64) / 1_000.0)
    } else {
        n.to_string()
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

/// Fast check: returns `true` when `s` contains no ESC, tab, control chars, or (when
/// `!preserve_newlines`) newlines, so sanitization can borrow `s` with zero heap allocation.
#[inline]
fn is_clean_terminal_text(s: &str, preserve_newlines: bool) -> bool {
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
/// (stripping ANSI escapes, expanding tabs, and stopping immediately once `max_width` is exceeded
/// so multi-megabyte single lines never stall rendering).
pub(super) fn truncate_display(s: &str, max_width: usize) -> String {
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

    let mut push_clean = |ch: char| -> bool {
        let w = ch.width().unwrap_or(0);
        if used + w > max_width {
            overflowed = true;
            return false;
        }
        out.push(ch);
        used += w;
        if used <= limit {
            limit_byte_len = out.len();
        }
        true
    };

    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\x1b' => match chars.peek().copied() {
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
            },
            '\t' => {
                if !push_clean(' ') || !push_clean(' ') {
                    break;
                }
            }
            '\r' | '\n' => {}
            c if c.is_control() => {}
            c => {
                if !push_clean(c) {
                    break;
                }
            }
        }
    }

    if overflowed {
        out.truncate(limit_byte_len);
        out.push('…');
    }
    out
}

/// Display-width-aware word wrapper so rounded bubbles never overflow or misalign.
pub(super) fn wrap_plain(text: &str, max_width: usize) -> Vec<String> {
    let clean = sanitize_terminal_multiline_cow(text);
    let max_w = max_width.max(8);
    let mut lines = Vec::new();
    for para in clean.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        // Fast path: short lines that already fit within `max_w` avoid per-word scanning.
        if para.len() <= max_w && para.is_ascii() {
            lines.push(para.trim_end().to_string());
            continue;
        }
        let mut current = String::new();
        let mut current_w = 0usize;
        for word in para.split_inclusive(char::is_whitespace) {
            let word_w = word.width();
            if !current.is_empty() && current_w + word_w > max_w {
                lines.push(current.trim_end().to_string());
                current.clear();
                current_w = 0;
            }
            if word.trim_end().width() > max_w {
                // Hard-wrap very long unbroken tokens (URLs, paths, hashes).
                for ch in word.chars() {
                    let cw = ch.width().unwrap_or(0);
                    if current_w + cw > max_w && !current.is_empty() {
                        lines.push(current.trim_end().to_string());
                        current.clear();
                        current_w = 0;
                    }
                    current.push(ch);
                    current_w += cw;
                }
            } else {
                current.push_str(word);
                current_w += word_w;
            }
        }
        if !current.is_empty() {
            lines.push(current.trim_end().to_string());
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

