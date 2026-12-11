//! Deterministic, lossless-signal output compaction for noisy build & test runners (`bash` tool).
//!
//! Strips ANSI escape codes and carriage-return progress bars, and collapses repetitive
//! `Compiling ...` / passing-test boilerplate from `cargo`, `pytest`, `go test`, and `jest`/`vitest`
//! while preserving every error, warning, panic, failure block, assertion, and summary line verbatim.
//!
//! Zero prompt/schema overhead: runs transparently inside `Workspace::bash`.

/// Compacts noisy shell output (ANSI escapes, `\r` progress spinners, and repetitive build/test
/// boilerplate) while keeping all failures, errors, warnings, panics, and summary lines intact.
pub fn compact_command_output(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let cleaned = clean_ansi_and_cr(raw);
    if cleaned.len() < 300 && cleaned.lines().count() < 8 {
        return cleaned;
    }

    if let Some(compacted) = compact_cargo_output(&cleaned) {
        return compacted;
    }
    if let Some(compacted) = compact_pytest_output(&cleaned) {
        return compacted;
    }
    if let Some(compacted) = compact_unittest_output(&cleaned) {
        return compacted;
    }
    if let Some(compacted) = compact_go_test_output(&cleaned) {
        return compacted;
    }
    if let Some(compacted) = compact_js_test_output(&cleaned) {
        return compacted;
    }
    if let Some(compacted) = compact_node_tap_output(&cleaned) {
        return compacted;
    }
    cleaned
}

/// Strips ANSI CSI/OSC escape sequences and resolves `\r` progress-bar overwrites per line.
pub fn clean_ansi_and_cr(raw: &str) -> String {
    let has_esc = raw.contains('\x1b');
    let has_cr = raw.contains('\r');
    if !has_esc && !has_cr {
        return raw.to_string();
    }

    let stripped = if has_esc {
        strip_ansi(raw)
    } else {
        raw.to_string()
    };

    if !stripped.contains('\r') {
        return stripped;
    }

    // Normalize `\r\n` -> `\n` first, then for bare `\r` progress overwrites keep only the last
    // non-empty frame on each line.
    let normalized = stripped.replace("\r\n", "\n");
    let mut out = String::with_capacity(normalized.len());
    for (i, line) in normalized.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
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
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("error")
        || lower.contains("fail")
        || lower.contains("panic")
        || lower.contains("warning")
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
fn compact_cargo_output(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let progress_count = lines.iter().filter(|l| is_cargo_progress_line(l)).count();
    let passing_count = lines.iter().filter(|l| is_cargo_passing_test_line(l)).count();

    if progress_count < 4 && passing_count < 6 {
        return None;
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut in_failure_stdout = false;
    let mut compacted_any = false;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Track Rust `---- test::name stdout ----` failure detail blocks so nothing inside them is touched.
        if trimmed.starts_with("---- ") && trimmed.ends_with(" stdout ----") {
            in_failure_stdout = true;
            out.push(line.to_string());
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
                out.push(format!("[cargo: {count} build/check progress lines omitted]"));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push((*l).to_string());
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
                out.push(format!("[cargo test: {count} passing tests omitted]"));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push((*l).to_string());
                }
            }
            continue;
        }

        out.push(line.to_string());
        i += 1;
    }

    compacted_any.then(|| out.join("\n"))
}

fn is_pytest_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.contains("::") && (trimmed.ends_with(" PASSED") || trimmed.contains(" PASSED ["))
}

fn compact_pytest_output(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let passing = lines.iter().filter(|l| is_pytest_passing_line(l)).count();
    if passing < 6 {
        return None;
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut compacted_any = false;
    while i < lines.len() {
        if is_pytest_passing_line(lines[i]) {
            let start = i;
            while i < lines.len() && is_pytest_passing_line(lines[i]) {
                i += 1;
            }
            let count = i - start;
            if count >= 6 {
                out.push(format!("[pytest: {count} passing tests omitted]"));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push((*l).to_string());
                }
            }
            continue;
        }
        out.push(lines[i].to_string());
        i += 1;
    }
    compacted_any.then(|| out.join("\n"))
}

fn is_go_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("=== RUN ") || trimmed.starts_with("--- PASS: ")
}

fn compact_go_test_output(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let pass_lines = lines
        .iter()
        .filter(|l| l.trim().starts_with("--- PASS: "))
        .count();
    if pass_lines < 6 {
        return None;
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut compacted_any = false;
    while i < lines.len() {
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
                out.push(format!("[go test: {passes} passing tests omitted]"));
                compacted_any = true;
                // Never swallow trailing `=== RUN <Test>` lines after the last `--- PASS:`
                // (e.g. a subsequent failing, panicking, or timed-out test).
                for l in &lines[last_pass_end..i] {
                    out.push((*l).to_string());
                }
            } else {
                for l in &lines[start..i] {
                    out.push((*l).to_string());
                }
            }
            continue;
        }
        out.push(lines[i].to_string());
        i += 1;
    }
    compacted_any.then(|| out.join("\n"))
}

fn is_js_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("✓ ") || trimmed.starts_with("✔ ") || trimmed.starts_with("PASS ")
}

fn compact_js_test_output(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let passing = lines.iter().filter(|l| is_js_passing_line(l)).count();
    if passing < 8 {
        return None;
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut compacted_any = false;
    while i < lines.len() {
        if is_js_passing_line(lines[i]) {
            let start = i;
            while i < lines.len() && is_js_passing_line(lines[i]) {
                i += 1;
            }
            let count = i - start;
            if count >= 8 {
                out.push(format!("[test runner: {count} passing tests omitted]"));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push((*l).to_string());
                }
            }
            continue;
        }
        out.push(lines[i].to_string());
        i += 1;
    }
    compacted_any.then(|| out.join("\n"))
}

fn is_unittest_passing_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.ends_with(" ... ok") && trimmed.contains(" (") && !trimmed.starts_with("test ")
}

fn compact_unittest_output(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let passing = lines.iter().filter(|l| is_unittest_passing_line(l)).count();
    if passing < 6 {
        return None;
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut compacted_any = false;
    while i < lines.len() {
        if is_unittest_passing_line(lines[i]) {
            let start = i;
            while i < lines.len() && is_unittest_passing_line(lines[i]) {
                i += 1;
            }
            let count = i - start;
            if count >= 6 {
                out.push(format!("[unittest: {count} passing tests omitted]"));
                compacted_any = true;
            } else {
                for l in &lines[start..i] {
                    out.push((*l).to_string());
                }
            }
            continue;
        }
        out.push(lines[i].to_string());
        i += 1;
    }
    compacted_any.then(|| out.join("\n"))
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

fn compact_node_tap_output(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let ok_count = lines.iter().filter(|l| is_tap_ok_line(l)).count();
    if ok_count < 6 {
        return None;
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut compacted_any = false;
    while i < lines.len() {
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
                if let Some(after_yaml) = is_tap_metadata_only_yaml_block(&lines, cursor) {
                    cursor = after_yaml;
                }
                last_ok_end = cursor;
                continue;
            }
            break;
        }
        if run_ok >= 6 {
            out.push(format!("[node test: {run_ok} passing tests omitted]"));
            compacted_any = true;
            // Preserve any trailing `# Subtest:` headers that precede a non-passing entry.
            for l in &lines[last_ok_end..cursor] {
                out.push((*l).to_string());
            }
            i = cursor;
            continue;
        }
        out.push(lines[i].to_string());
        i += 1;
    }
    compacted_any.then(|| out.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
