//! Deterministic, lossless-signal output compaction for noisy build & test runners (`bash` tool).
//!
//! Strips ANSI escape codes and carriage-return progress bars, and collapses repetitive
//! `Compiling ...` / passing-test boilerplate from `cargo`, `pytest`, `go test`, and `jest`/`vitest`
//! while preserving every error, warning, panic, failure block, assertion, and summary line verbatim.
//!
//! Zero prompt/schema overhead: runs transparently inside `Workspace::bash`.

use std::borrow::Cow;

#[inline]
fn starts_with_ignore_ascii_case_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .get(..needle.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(needle))
}

/// Zero-allocation ASCII case-insensitive substring check.
/// Safe on arbitrary UTF-8 strings because ASCII bytes (`0x00..=0x7F`) never occur inside
/// multi-byte UTF-8 codepoints.
fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let first_lo = n[0].to_ascii_lowercase();
    let first_hi = n[0].to_ascii_uppercase();
    let limit = h.len() - n.len();
    for i in 0..=limit {
        let b = h[i];
        if (b == first_lo || b == first_hi) && starts_with_ignore_ascii_case_bytes(&h[i..], n) {
            return true;
        }
    }
    false
}

fn join_lines(lines: &[Cow<'_, str>]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let total_len: usize = lines.iter().map(|l| l.len()).sum::<usize>() + lines.len() - 1;
    let mut out = String::with_capacity(total_len);
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
    out
}

/// Compacts noisy shell output (ANSI escapes, `\r` progress spinners, and repetitive build/test
/// boilerplate) while keeping all failures, errors, warnings, panics, and summary lines intact.
///
/// Runs build-progress and test-runner compactors as a composable pipeline so compound commands
/// (`cargo nextest`, `cargo build && pytest`, `cmake && ctest`, etc.) compact every stage cleanly.
pub fn compact_command_output(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let mut cur = clean_ansi_and_cr(raw);
    if cur.len() < 300 && cur.lines().take(8).count() < 8 {
        return cur;
    }

    type LineCompactor = fn(&[&str]) -> Option<String>;
    let compactors: &[LineCompactor] = &[
        compact_cargo_output,
        compact_cargo_nextest_output,
        compact_build_progress_output,
        compact_pkg_manager_output,
        compact_git_transfer_output,
        compact_swift_test_output,
        compact_pytest_output,
        compact_unittest_output,
        compact_go_test_output,
        compact_js_test_output,
        compact_node_tap_output,
    ];
    let mut idx = 0;
    while idx < compactors.len() {
        let lines: Vec<&str> = cur.lines().collect();
        let mut updated = None;
        while idx < compactors.len() {
            let compact = compactors[idx];
            idx += 1;
            if let Some(next) = compact(&lines) {
                updated = Some(next);
                break;
            }
        }
        if let Some(next) = updated {
            cur = next;
        }
    }
    cur
}

/// Strips ANSI CSI/OSC escape sequences and resolves `\r` progress-bar overwrites per line.
pub fn clean_ansi_and_cr(raw: &str) -> String {
    let has_esc = raw.contains('\x1b');
    let has_cr = raw.contains('\r');
    if !has_esc && !has_cr {
        return raw.to_string();
    }

    let stripped: std::borrow::Cow<'_, str> = if has_esc {
        std::borrow::Cow::Owned(strip_ansi(raw))
    } else {
        std::borrow::Cow::Borrowed(raw)
    };

    if !stripped.contains('\r') {
        return stripped.into_owned();
    }

    // Handle `\r\n` line endings and bare `\r` progress-bar overwrites in a single pass.
    let mut out = String::with_capacity(stripped.len());
    for (i, raw_line) in stripped.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.contains('\r') {
            let final_frame = line
                .split('\r')
                .rev()
                .find(|seg| !seg.trim().is_empty())
                .unwrap_or("");
            out.push_str(final_frame);
        } else {
            out.push_str(line);
        }
    }
    out
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                // CSI sequence: `ESC [ <0x20..=0x3F>* <final byte 0x40..=0x7E>`.
                // Stop immediately if a newline/control or non-CSI byte appears (e.g. when a 64 KiB
                // head/tail cut slices mid-sequence) so subsequent output lines are never swallowed.
                Some('[') => {
                    chars.next();
                    while let Some(&c) = chars.peek() {
                        if ('@'..='~').contains(&c) {
                            chars.next();
                            break;
                        }
                        if (' '..='?').contains(&c) {
                            chars.next();
                            continue;
                        }
                        break;
                    }
                }
                // OSC sequence: `ESC ] ... (BEL | ESC \)`, bounded so an unterminated OSC split by
                // head/tail truncation never eats across newlines into the error/summary tail.
                Some(']') => {
                    chars.next();
                    let mut consumed = 0usize;
                    while let Some(&c) = chars.peek() {
                        if c == '\n' || c == '\r' || consumed >= 512 {
                            break;
                        }
                        chars.next();
                        consumed += 1;
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                // 3-byte charset designation sequences (`ESC ( B`, `ESC ) 0`, `ESC * ...`, `ESC + ...`).
                Some('(' | ')' | '*' | '+') => {
                    chars.next();
                    if let Some(&c) = chars.peek()
                        && c != '\n'
                        && c != '\r'
                    {
                        chars.next();
                    }
                }
                Some(c) if c != '\n' && c != '\r' => {
                    chars.next();
                }
                _ => {}
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_cargo_progress_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    const PREFIXES: &[&str] = &[
        "Compiling ",
        "Checking ",
        "Documenting ",
        "Packaging ",
        "Archiving ",
        "Scraping ",
        "Unpacking ",
        "Downloading ",
        "Downloaded ",
        "Updating ",
        "Locking ",
        "Adding ",
        "Fresh ",
        "Blocking waiting for file lock ",
    ];
    let Some(prefix) = PREFIXES.iter().find(|p| trimmed.starts_with(**p)) else {
        return false;
    };
    // Avoid rejecting benign crate names such as `thiserror`, `quick-error`, or `fail`;
    // only exclude lines carrying actual diagnostic markers.
    if contains_ignore_ascii_case(trimmed, "error:")
        || contains_ignore_ascii_case(trimmed, "error[")
        || contains_ignore_ascii_case(trimmed, "warning:")
        || contains_ignore_ascii_case(trimmed, "panicked")
        || contains_ignore_ascii_case(trimmed, "failed")
    {
        return false;
    }
    if *prefix == "Blocking waiting for file lock " {
        return true;
    }
    // Cargo progress lines are either indented right-aligned status lines or follow Cargo's
    // `Verb <crate> v<ver>` / `crates.io` / `packages` / `lockfile` shapes.
    let rest = &trimmed[prefix.len()..];
    let has_leading_indent = line.len() > trimmed.len();
    has_leading_indent
        || rest.contains(" v0.")
        || rest.contains(" v1.")
        || rest.contains(" v2.")
        || rest.contains(" v3.")
        || rest.contains(" v4.")
        || rest.contains(" v5.")
        || rest.contains(" v6.")
        || rest.contains(" v7.")
        || rest.contains(" v8.")
        || rest.contains(" v9.")
        || rest.contains("crates.io")
        || rest.contains("packages")
        || rest.contains("lockfile")
}

fn is_cargo_passing_test_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("test ") && trimmed.ends_with(" ... ok")
}

/// Compacts verbose Cargo build/test output while preserving every error, warning, panic,
/// failure output block, `Finished`, `Running`, and `test result:` summary line.
fn compact_cargo_output(lines: &[&str]) -> Option<String> {
    let mut progress_count = 0usize;
    let mut passing_count = 0usize;
    for l in lines {
        if progress_count < 4 && is_cargo_progress_line(l) {
            progress_count += 1;
        } else if passing_count < 6 && is_cargo_passing_test_line(l) {
            passing_count += 1;
        }
        if progress_count >= 4 || passing_count >= 6 {
            break;
        }
    }

    if progress_count < 4 && passing_count < 6 {
        return None;
    }

    let mut out: Vec<Cow<'_, str>> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut in_failure_stdout = false;
    let mut compacted_any = false;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Track Rust `---- test::name stdout ----` failure detail blocks so nothing inside them is touched.
        if trimmed.starts_with("---- ") && trimmed.ends_with(" stdout ----") {
            in_failure_stdout = true;
            out.push(Cow::Borrowed(line));
            i += 1;
            continue;
        }
        if in_failure_stdout && (trimmed == "failures:" || trimmed.starts_with("test result:")) {
            in_failure_stdout = false;
        }

        if !in_failure_stdout && is_cargo_progress_line(line) {
            let start = i;
            while i < lines.len() && is_cargo_progress_line(lines[i]) {
                i += 1;
            }
            let count = i - start;
            if count >= 4 {
                out.push(Cow::Owned(format!(
                    "[cargo: {count} build/check progress lines omitted]"
                )));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push(Cow::Borrowed(*l));
                }
            }
            continue;
        }

        if !in_failure_stdout && is_cargo_passing_test_line(line) {
            let start = i;
            while i < lines.len() && is_cargo_passing_test_line(lines[i]) {
                i += 1;
            }
            let count = i - start;
            if count >= 6 {
                out.push(Cow::Owned(format!(
                    "[cargo test: {count} passing tests omitted]"
                )));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push(Cow::Borrowed(*l));
                }
            }
            continue;
        }

        out.push(Cow::Borrowed(line));
        i += 1;
    }

    compacted_any.then(|| join_lines(&out))
}

/// Generic line-run compactor that collapses contiguous runs of lines matching `pred` (of length
/// `>= min_run`) using `emit_run`, while protecting Rust `---- <test> stdout ----` failure blocks.
fn compact_line_runs(
    lines: &[&str],
    pred: fn(&str) -> bool,
    min_run: usize,
    emit_run: impl Fn(&[&str]) -> String,
) -> Option<String> {
    if lines.iter().filter(|l| pred(l)).take(min_run).count() < min_run {
        return None;
    }
    let mut out: Vec<Cow<'_, str>> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut in_failure_stdout = false;
    let mut compacted_any = false;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.starts_with("---- ") && trimmed.ends_with(" stdout ----") {
            in_failure_stdout = true;
            out.push(Cow::Borrowed(line));
            i += 1;
            continue;
        }
        if in_failure_stdout && (trimmed == "failures:" || trimmed.starts_with("test result:")) {
            in_failure_stdout = false;
        }
        if !in_failure_stdout && pred(line) {
            let start = i;
            while i < lines.len() && pred(lines[i]) {
                i += 1;
            }
            let run = &lines[start..i];
            if run.len() >= min_run {
                out.push(Cow::Owned(emit_run(run)));
                compacted_any = true;
            } else {
                for l in run {
                    out.push(Cow::Borrowed(*l));
                }
            }
            continue;
        }
        out.push(Cow::Borrowed(line));
        i += 1;
    }
    compacted_any.then(|| join_lines(&out))
}

fn is_pytest_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.contains("::") && (trimmed.ends_with(" PASSED") || trimmed.contains(" PASSED ["))
}

fn compact_pytest_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_pytest_passing_line, 6, |run| {
        format!("[pytest: {} passing tests omitted]", run.len())
    })
}

fn is_go_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("=== RUN ") || trimmed.starts_with("--- PASS: ")
}

fn is_go_pkg_ok_or_notest_line(line: &str) -> bool {
    let trimmed = line.trim();
    (trimmed.starts_with("ok  \t") || trimmed.starts_with("ok\t"))
        || (trimmed.starts_with("?   \t") && trimmed.ends_with("[no test files]"))
}

fn compact_go_test_output(lines: &[&str]) -> Option<String> {
    let mut pass_lines = 0usize;
    let mut pkg_lines = 0usize;
    for l in lines {
        if pass_lines < 6 && l.trim().starts_with("--- PASS: ") {
            pass_lines += 1;
        } else if pkg_lines < 6 && is_go_pkg_ok_or_notest_line(l) {
            pkg_lines += 1;
        }
        if pass_lines >= 6 || pkg_lines >= 6 {
            break;
        }
    }
    if pass_lines < 6 && pkg_lines < 6 {
        return None;
    }

    let mut out: Vec<Cow<'_, str>> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut in_failure_stdout = false;
    let mut compacted_any = false;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with("---- ") && trimmed.ends_with(" stdout ----") {
            in_failure_stdout = true;
            out.push(Cow::Borrowed(lines[i]));
            i += 1;
            continue;
        }
        if in_failure_stdout && (trimmed == "failures:" || trimmed.starts_with("test result:")) {
            in_failure_stdout = false;
        }
        if in_failure_stdout {
            out.push(Cow::Borrowed(lines[i]));
            i += 1;
            continue;
        }
        if is_go_passing_line(lines[i]) {
            let start = i;
            let mut passes = 0usize;
            let mut last_pass_end = start;
            while i < lines.len() && is_go_passing_line(lines[i]) {
                if lines[i].trim().starts_with("--- PASS: ") {
                    passes += 1;
                    last_pass_end = i + 1;
                }
                i += 1;
            }
            if passes >= 6 {
                out.push(Cow::Owned(format!(
                    "[go test: {passes} passing tests omitted]"
                )));
                compacted_any = true;
                // Never swallow trailing `=== RUN <Test>` lines after the last `--- PASS:`
                // (e.g. a subsequent failing, panicking, or timed-out test).
                for l in &lines[last_pass_end..i] {
                    out.push(Cow::Borrowed(*l));
                }
            } else {
                for l in &lines[start..i] {
                    out.push(Cow::Borrowed(*l));
                }
            }
            continue;
        }
        if is_go_pkg_ok_or_notest_line(lines[i]) {
            let start = i;
            while i < lines.len() && is_go_pkg_ok_or_notest_line(lines[i]) {
                i += 1;
            }
            let count = i - start;
            if count >= 6 {
                out.push(Cow::Owned(format!(
                    "[go test: {count} passing/empty packages omitted]"
                )));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push(Cow::Borrowed(*l));
                }
            }
            continue;
        }
        out.push(Cow::Borrowed(lines[i]));
        i += 1;
    }
    compacted_any.then(|| join_lines(&out))
}

fn is_js_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("✓ ")
        || trimmed.starts_with("✔ ")
        || trimmed.starts_with("PASS ")
        || trimmed.starts_with("(pass) ")
}

fn compact_js_test_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_js_passing_line, 8, |run| {
        format!("[test runner: {} passing tests omitted]", run.len())
    })
}

fn is_unittest_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.ends_with(" ... ok") && trimmed.contains(" (") && !trimmed.starts_with("test ")
}

fn compact_unittest_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_unittest_passing_line, 6, |run| {
        format!("[unittest: {} passing tests omitted]", run.len())
    })
}

fn is_cargo_nextest_pass_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with("PASS [") && trimmed.contains(']')
}

fn compact_cargo_nextest_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_cargo_nextest_pass_line, 6, |run| {
        format!("[nextest: {} passing tests omitted]", run.len())
    })
}

fn is_build_progress_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    // Check cheap ASCII structural prefixes first so ordinary lines return in O(1) without scanning.
    let matched = if let Some(after_open) = trimmed.strip_prefix('[')
        && let Some(close) = after_open.find(']')
    {
        // CMake / Ninja / SwiftPM bracketed progress: `[ 12%] Building ...`, `[14/50] Compiling ...`
        let inside = after_open[..close].trim();
        let rest = after_open[close + 1..].trim_start();
        let pct_digits = inside.strip_suffix('%').map(str::trim);
        let is_pct =
            pct_digits.is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
        let is_frac = inside.split_once('/').is_some_and(|(a, b)| {
            !a.is_empty()
                && !b.is_empty()
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit())
        });
        (is_pct || is_frac)
            && (rest.starts_with("Building ")
                || rest.starts_with("Compiling ")
                || rest.starts_with("Linking ")
                || rest.starts_with("Scanning ")
                || rest.starts_with("Built target ")
                || rest.starts_with("Generating ")
                || rest.starts_with("Consolidate "))
    } else {
        // GNU Make directory churn.
        trimmed.starts_with("make[")
            && (trimmed.contains("Entering directory ")
                || trimmed.contains("Leaving directory "))
    };
    if !matched {
        return false;
    }
    !contains_ignore_ascii_case(trimmed, "error")
        && !contains_ignore_ascii_case(trimmed, "warning")
        && !contains_ignore_ascii_case(trimmed, "failed")
        && !contains_ignore_ascii_case(trimmed, "fatal")
}

fn compact_build_progress_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_build_progress_line, 6, |run| {
        format!("[build: {} progress lines omitted]", run.len())
    })
}

fn is_pkg_manager_noise_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    let matched = trimmed.starts_with("Collecting ")
        || trimmed.starts_with("Using cached ")
        || trimmed.starts_with("Requirement already satisfied:")
        || trimmed.starts_with("Downloading ")
        || trimmed.starts_with("Progress: resolved ")
        || trimmed.starts_with("Packages: +");
    if !matched {
        return false;
    }
    !contains_ignore_ascii_case(trimmed, "error")
        && !contains_ignore_ascii_case(trimmed, "warn")
        && !contains_ignore_ascii_case(trimmed, "fail")
}

fn compact_pkg_manager_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_pkg_manager_noise_line, 6, |run| {
        format!("[package manager: {} install/fetch lines omitted]", run.len())
    })
}

fn is_git_transfer_progress_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    (trimmed.starts_with("remote: Counting objects:")
        || trimmed.starts_with("remote: Compressing objects:")
        || trimmed.starts_with("Receiving objects:")
        || trimmed.starts_with("Resolving deltas:"))
        && trimmed.contains('%')
}

fn compact_git_transfer_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_git_transfer_progress_line, 6, |run| {
        run.last().copied().unwrap_or_default().to_string()
    })
}

fn is_swift_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("Test Case '") && trimmed.contains("' passed (")
}

fn compact_swift_test_output(lines: &[&str]) -> Option<String> {
    compact_line_runs(lines, is_swift_passing_line, 6, |run| {
        format!("[swift test: {} passing test cases omitted]", run.len())
    })
}

fn is_tap_ok_line(line: &str) -> bool {
    let Some(rest) = line.trim().strip_prefix("ok ") else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    let after = &rest[digits..];
    // Keep `# SKIP` / `# TODO` directive lines visible: they are not plain passes.
    if let Some((_, directive)) = after.split_once('#') {
        let directive = directive.trim_start().to_ascii_lowercase();
        if directive.starts_with("skip") || directive.starts_with("todo") {
            return false;
        }
    }
    after.is_empty() || after.starts_with(" - ") || after.starts_with(' ')
}

fn is_tap_metadata_only_yaml_block(lines: &[&str], start: usize) -> Option<usize> {
    if start >= lines.len() || lines[start].trim() != "---" {
        return None;
    }
    let mut j = start + 1;
    while j < lines.len() {
        let t = lines[j].trim();
        if t == "..." {
            return Some(j + 1);
        }
        if t.starts_with("duration_ms:") || t.starts_with("type:") {
            j += 1;
            continue;
        }
        return None;
    }
    None
}

fn compact_node_tap_output(lines: &[&str]) -> Option<String> {
    if lines.iter().filter(|l| is_tap_ok_line(l)).take(6).count() < 6 {
        return None;
    }

    let mut out: Vec<Cow<'_, str>> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut in_failure_stdout = false;
    let mut compacted_any = false;
    while i < lines.len() {
        let cur_trimmed = lines[i].trim();
        if cur_trimmed.starts_with("---- ") && cur_trimmed.ends_with(" stdout ----") {
            in_failure_stdout = true;
            out.push(Cow::Borrowed(lines[i]));
            i += 1;
            continue;
        }
        if in_failure_stdout
            && (cur_trimmed == "failures:" || cur_trimmed.starts_with("test result:"))
        {
            in_failure_stdout = false;
        }
        if in_failure_stdout {
            out.push(Cow::Borrowed(lines[i]));
            i += 1;
            continue;
        }
        let start = i;
        let mut run_ok = 0usize;
        let mut last_ok_end = start;
        let mut cursor = i;
        while cursor < lines.len() {
            let trimmed = lines[cursor].trim();
            if trimmed.starts_with("# Subtest: ") {
                cursor += 1;
                continue;
            }
            if is_tap_ok_line(lines[cursor]) {
                run_ok += 1;
                cursor += 1;
                if let Some(after_yaml) = is_tap_metadata_only_yaml_block(lines, cursor) {
                    cursor = after_yaml;
                }
                last_ok_end = cursor;
                continue;
            }
            break;
        }
        if run_ok >= 6 {
            out.push(Cow::Owned(format!(
                "[node test: {run_ok} passing tests omitted]"
            )));
            compacted_any = true;
            // Preserve any trailing `# Subtest:` headers that precede a non-passing entry.
            for l in &lines[last_ok_end..cursor] {
                out.push(Cow::Borrowed(*l));
            }
            i = cursor;
            continue;
        }
        if cursor > start {
            for l in &lines[start..cursor] {
                out.push(Cow::Borrowed(*l));
            }
            i = cursor;
        } else {
            out.push(Cow::Borrowed(lines[i]));
            i += 1;
        }
    }
    compacted_any.then(|| join_lines(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tap_skip_and_todo_directives_are_not_folded_as_passes() {
        assert!(is_tap_ok_line("ok 1 - adds numbers"));
        assert!(is_tap_ok_line("ok 2"));
        assert!(!is_tap_ok_line("ok 3 - needs db # SKIP no database"));
        assert!(!is_tap_ok_line("ok 4 # todo later"));
    }

    #[test]
    fn strips_ansi_escapes_and_cr_progress_spinners() {
        let raw = "\x1b[32mCompiling\x1b[0m foo\r\x1b[32mCompiling\x1b[0m bar\nplain line\n";
        let cleaned = clean_ansi_and_cr(raw);
        assert_eq!(cleaned, "Compiling bar\nplain line\n");
    }

    #[test]
    fn compacts_cargo_compile_and_passing_tests_while_preserving_failures_and_summaries() {
        let mut raw = String::new();
        for i in 1..=25 {
            raw.push_str(&format!("   Compiling dep_{i:02} v0.1.0\n"));
        }
        raw.push_str("    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.20s\n");
        raw.push_str("     Running unittests src/lib.rs\n\nrunning 12 tests\n");
        for i in 1..=10 {
            raw.push_str(&format!("test context::tests::passing_{i:02} ... ok\n"));
        }
        raw.push_str("test context::tests::failing_calibrator ... FAILED\n");
        raw.push_str("test context::tests::failing_dedup ... FAILED\n\n");
        raw.push_str("failures:\n\n");
        raw.push_str("---- context::tests::failing_calibrator stdout ----\n");
        raw.push_str("thread panicked at crates/entropy/src/context.rs:128:9:\nassertion failed: ratio <= 1.6\n\n");
        raw.push_str("failures:\n    context::tests::failing_calibrator\n    context::tests::failing_dedup\n\n");
        raw.push_str("test result: FAILED. 10 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out\n");

        let compacted = compact_command_output(&raw);
        assert!(compacted.len() < raw.len() / 2, "expected significant reduction: {} vs {}", compacted.len(), raw.len());
        assert!(compacted.contains("[cargo: 25 build/check progress lines omitted]"), "{compacted}");
        assert!(compacted.contains("[cargo test: 10 passing tests omitted]"), "{compacted}");
        // Every failure, panic location, and test summary must remain intact.
        assert!(compacted.contains("test context::tests::failing_calibrator ... FAILED"), "{compacted}");
        assert!(compacted.contains("test context::tests::failing_dedup ... FAILED"), "{compacted}");
        assert!(compacted.contains("crates/entropy/src/context.rs:128:9"), "{compacted}");
        assert!(compacted.contains("test result: FAILED. 10 passed; 2 failed"), "{compacted}");
    }

    #[test]
    fn compacts_pytest_and_go_test_passing_runs_and_preserves_failures() {
        let mut pytest = String::new();
        for i in 1..=10 {
            pytest.push_str(&format!("tests/test_app.py::test_case_{i:02} PASSED [ {i}0%]\n"));
        }
        pytest.push_str("tests/test_app.py::test_broken FAILED [100%]\n");
        pytest.push_str("AssertionError: expected 2 == 3\n");
        let py_out = compact_command_output(&pytest);
        assert!(py_out.contains("[pytest: 10 passing tests omitted]"), "{py_out}");
        assert!(py_out.contains("test_broken FAILED"), "{py_out}");
        assert!(py_out.contains("AssertionError: expected 2 == 3"), "{py_out}");

        let mut gotest = String::new();
        for i in 1..=8 {
            gotest.push_str(&format!("=== RUN   TestOk{i}\n--- PASS: TestOk{i} (0.00s)\n"));
        }
        gotest.push_str("=== RUN   TestBad\n--- FAIL: TestBad (0.01s)\n    app_test.go:42: boom\nFAIL\n");
        let go_out = compact_command_output(&gotest);
        assert!(go_out.contains("[go test: 8 passing tests omitted]"), "{go_out}");
        assert!(go_out.contains("--- FAIL: TestBad"), "{go_out}");
        assert!(go_out.contains("app_test.go:42: boom"), "{go_out}");
    }

    #[test]
    fn leaves_short_or_regular_command_outputs_untouched() {
        let plain = "src/main.rs\nsrc/lib.rs\n(exit code 0)";
        assert_eq!(compact_command_output(plain), plain);
    }

    #[test]
    fn go_test_compaction_preserves_trailing_run_line_before_panic_or_timeout() {
        let mut raw = String::new();
        for i in 1..=8 {
            raw.push_str(&format!("=== RUN   TestOk{i}\n--- PASS: TestOk{i} (0.00s)\n"));
        }
        raw.push_str("=== RUN   TestPanics\n");
        raw.push_str("panic: runtime error: invalid memory address or nil pointer dereference\n");
        raw.push_str("exit status 2\n");

        let compacted = compact_command_output(&raw);
        assert!(compacted.contains("[go test: 8 passing tests omitted]"), "{compacted}");
        assert!(compacted.contains("=== RUN   TestPanics"), "must not swallow panicking test header:\n{compacted}");
        assert!(compacted.contains("panic: runtime error"), "{compacted}");
    }

    #[test]
    fn compacts_unittest_and_node_tap_passing_runs_while_preserving_failures() {
        let mut unittest = String::new();
        for i in 1..=10 {
            unittest.push_str(&format!(
                "test_case_{i:02} (tests.test_router.RouterTests.test_case_{i:02}) ... ok\n"
            ));
        }
        unittest.push_str("test_broken (tests.test_router.RouterTests.test_broken) ... FAIL\n");
        unittest.push_str("AssertionError: 404 != 200\nRan 11 tests in 0.012s\nFAILED (failures=1)\n");
        let py_out = compact_command_output(&unittest);
        assert!(py_out.contains("[unittest: 10 passing tests omitted]"), "{py_out}");
        assert!(py_out.contains("test_broken"), "{py_out}");
        assert!(py_out.contains("AssertionError: 404 != 200"), "{py_out}");

        let mut tap = String::from("TAP version 13\n");
        for i in 1..=8 {
            tap.push_str(&format!(
                "# Subtest: case {i}\nok {i} - case {i}\n  ---\n  duration_ms: 0.42\n  ...\n"
            ));
        }
        tap.push_str("# Subtest: broken case\nnot ok 9 - broken case\n  ---\n  duration_ms: 1.1\n  error: 'expected 2'\n  ...\n");
        tap.push_str("# tests 9\n# pass 8\n# fail 1\n");
        let tap_out = compact_command_output(&tap);
        assert!(tap_out.contains("[node test: 8 passing tests omitted]"), "{tap_out}");
        assert!(tap_out.contains("# Subtest: broken case"), "{tap_out}");
        assert!(tap_out.contains("not ok 9 - broken case"), "{tap_out}");
        assert!(tap_out.contains("error: 'expected 2'"), "{tap_out}");
        assert!(tap_out.contains("# fail 1"), "{tap_out}");
    }

    #[test]
    fn unterminated_osc_or_csi_before_newline_never_swallows_tail_errors() {
        // Simulates a 64 KiB head/tail cut landing inside an OSC 8 hyperlink or CSI SGR code.
        let raw_osc = "prefix \x1b]8;;file:///src/lib.rs\n… [1024 bytes cut] …\nerror[E0308]: mismatched types\ntest result: FAILED.\n";
        let cleaned_osc = clean_ansi_and_cr(raw_osc);
        assert!(cleaned_osc.contains("error[E0308]: mismatched types"), "{cleaned_osc}");
        assert!(cleaned_osc.contains("test result: FAILED."), "{cleaned_osc}");

        let raw_csi = "prefix \x1b[38;5\n… [512 bytes cut] …\nAssertionError: boom\n";
        let cleaned_csi = clean_ansi_and_cr(raw_csi);
        assert!(cleaned_csi.contains("AssertionError: boom"), "{cleaned_csi}");
    }

    #[test]
    fn non_cargo_checking_errors_are_preserved_and_zero_omission_does_not_block_pytest() {
        let mut custom = String::new();
        for i in 1..=10 {
            custom.push_str(&format!("Checking module_{i}.rs: ERROR invalid token\n"));
        }
        let custom_out = compact_command_output(&custom);
        assert!(custom_out.contains("Checking module_1.rs: ERROR invalid token"), "{custom_out}");
        assert!(!custom_out.contains("progress lines omitted"), "{custom_out}");

        // Scattered indented Cargo-like lines (runs < 4) must not prevent pytest compaction.
        let mut pytest = String::new();
        for i in 1..=4 {
            pytest.push_str(&format!("   Checking dep_{i} v0.1.0\nstep {i}\n"));
        }
        for i in 1..=8 {
            pytest.push_str(&format!("tests/test_api.py::test_case_{i} PASSED [ 12%]\n"));
        }
        pytest.push_str("8 passed in 0.10s\n");
        let py_out = compact_command_output(&pytest);
        assert!(py_out.contains("[pytest: 8 passing tests omitted]"), "{py_out}");
    }

    #[test]
    fn cargo_thiserror_crate_and_go_pkg_summary_compact_cleanly() {
        let cargo = "   Compiling serde v1.0.200\n\
   Compiling syn v2.0.90\n\
   Compiling quote v1.0.37\n\
   Compiling thiserror-impl v2.0.0\n\
   Compiling thiserror v2.0.0\n\
   Compiling quick-error v2.0.1\n\
   Compiling fail v0.5.1\n\
   Compiling app v0.1.0 (/tmp/app)\n\
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.23s\n";
        let out = compact_command_output(cargo);
        assert!(
            out.contains("[cargo: 8 build/check progress lines omitted]"),
            "benign crate names like thiserror/fail must not split cargo runs:\n{out}"
        );
        assert!(out.contains("Finished `dev` profile"), "{out}");

        let mut go = String::new();
        for i in 1..=7 {
            go.push_str(&format!("ok  \texample.com/pkg{i}\t0.01{i}s\n"));
        }
        go.push_str("?   \texample.com/empty\t[no test files]\n");
        go.push_str("FAIL\texample.com/broken [build failed]\n");
        let go_out = compact_command_output(&go);
        assert!(
            go_out.contains("[go test: 8 passing/empty packages omitted]"),
            "{go_out}"
        );
        assert!(go_out.contains("FAIL\texample.com/broken"), "{go_out}");

        // Empty percentage `[%]` must not match build progress, and Rust failure stdout blocks
        // must remain intact across downstream compactors.
        assert!(!is_build_progress_line("[%] Building target"));
        let mut rust_fail = String::from("---- tests::logs stdout ----\n");
        for i in 1..=8 {
            rust_fail.push_str(&format!("PASS [0.01s] fake::nextest_{i}\n"));
        }
        rust_fail.push_str("failures:\n    tests::logs\ntest result: FAILED. 0 passed; 1 failed\n");
        let preserved = compact_command_output(&rust_fail);
        assert!(
            preserved.contains("PASS [0.01s] fake::nextest_1"),
            "failure stdout block must not be compacted:\n{preserved}"
        );
    }

    #[test]
    fn zero_alloc_prefix_and_case_insensitive_helpers_match_build_and_pkg_lines() {
        assert!(contains_ignore_ascii_case("🦀 ErRoR: boom", "error:"));
        assert!(contains_ignore_ascii_case("WARNING in foo", "warning"));
        assert!(!contains_ignore_ascii_case("all good 🦀", "error"));
        assert!(!contains_ignore_ascii_case("short", "longer_needle"));

        assert!(is_build_progress_line("[ 12%] Building CXX object foo.cpp.o"));
        assert!(is_build_progress_line("[14/50] Compiling Swift module Core"));
        assert!(is_build_progress_line("make[2]: Entering directory '/tmp/build'"));
        assert!(!is_build_progress_line("[ 12%] Building foo: FATAL issue"));
        assert!(!is_build_progress_line("[14/50] Linking target: WaRnInG unused"));
        assert!(!is_build_progress_line("plain log line without bracket prefix"));

        assert!(is_pkg_manager_noise_line("Collecting requests==2.32.0"));
        assert!(is_pkg_manager_noise_line("  Using cached wheel.whl"));
        assert!(is_pkg_manager_noise_line("Packages: +42"));
        assert!(!is_pkg_manager_noise_line("Downloading foo: ERROR 404"));
        assert!(!is_pkg_manager_noise_line("Collecting bar: WaRn deprecated"));
        assert!(!is_pkg_manager_noise_line("Downloading baz: FAILED checksum"));
        assert!(!is_pkg_manager_noise_line("ordinary output line"));
    }
}
