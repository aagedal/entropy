//! Zero-dependency structural symbol outline fallback for `read(outline: true)`.
//!
//! Used when no language server is configured/installed or when an LSP server returns no symbols.
//! Extracts concise top-level and indented declarations with 1-based line numbers so models can
//! locate functions, types, and methods in large files without burning context on full-file reads.

use std::path::Path;

/// Returns `true` when `path` has a file extension supported by [`heuristic_outline`].
pub(super) fn supports_outline(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "rs" | "ts"
            | "tsx"
            | "js"
            | "jsx"
            | "mts"
            | "cts"
            | "mjs"
            | "cjs"
            | "py"
            | "pyi"
            | "go"
            | "md"
            | "markdown"
            | "c"
            | "cc"
            | "cpp"
            | "cxx"
            | "h"
            | "hpp"
    )
}

/// Builds a compact structural outline of `text` for `path`, capped to `byte_budget`.
/// Returns `None` when no structural declarations are recognized (e.g. plain data/text files).
pub(super) fn heuristic_outline(path: &Path, text: &str, byte_budget: usize) -> Option<String> {
    heuristic_outline_after(path, text, 0, byte_budget)
}

/// Builds a compact structural outline restricted to declarations strictly after `after_line`
/// (1-based), capped to `byte_budget`. Used to append jump hints onto budget-truncated `read`
/// outputs without duplicating symbols already shown in the returned slice.
pub(super) fn heuristic_outline_after(
    path: &Path,
    text: &str,
    after_line: usize,
    byte_budget: usize,
) -> Option<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let entries: Vec<(usize, usize, String)> = match ext.as_str() {
        "rs" => outline_rust(text),
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" => outline_js_ts(text),
        "py" | "pyi" => outline_python(text),
        "go" => outline_go(text),
        "md" | "markdown" => outline_markdown(text),
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => outline_c_cpp(text),
        _ => return None,
    }
    .into_iter()
    .filter(|(line_no, _, _)| *line_no > after_line)
    .collect();

    if entries.is_empty() {
        return None;
    }

    let body_budget = byte_budget.saturating_sub(80).max(256);
    let mut out = String::new();
    let mut omitted = 0usize;
    let total_entries = entries.len();
    for (idx, (line_no, indent_level, summary)) in entries.into_iter().enumerate() {
        let indent = "  ".repeat(indent_level.min(3));
        let mut line = format!("{indent}L{line_no} {summary}\n");
        if out.is_empty() && line.len() > body_budget {
            let cap = body_budget.saturating_sub(4);
            let mut end = cap.min(line.len());
            while end > 0 && !line.is_char_boundary(end) {
                end -= 1;
            }
            line.truncate(end);
            line.push_str("…\n");
        }
        if !out.is_empty() && out.len() + line.len() > body_budget {
            omitted = total_entries - idx;
            break;
        }
        out.push_str(&line);
    }
    if omitted > 0 {
        out.push_str(&format!("… ({omitted} more symbol(s) omitted)\n"));
    }
    (!out.is_empty()).then_some(out)
}

fn trim_signature(line: &str) -> String {
    let trimmed = line.trim();
    // Strip trailing opening brace or body after `{` for concise single-line signatures.
    let head = trimmed
        .split_once('{')
        .map_or(trimmed, |(before, _)| before.trim_end());
    if head.chars().count() <= 100 {
        head.to_string()
    } else {
        let truncated: String = head.chars().take(99).collect();
        format!("{truncated}…")
    }
}

fn leading_spaces(line: &str) -> usize {
    line.bytes()
        .take_while(|b| *b == b' ' || *b == b'\t')
        .map(|b| if b == b'\t' { 4 } else { 1 })
        .sum()
}

fn outline_rust(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let spaces = leading_spaces(line);
        // Only top-level and 1-level nested (e.g. methods inside `impl` / `trait` / `mod`).
        if spaces > 8 {
            continue;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') || t.starts_with('#') {
            continue;
        }
        let rest = strip_rust_vis(t);
        let rest = rest
            .strip_prefix("default ")
            .unwrap_or(rest);
        let rest = rest
            .strip_prefix("async ")
            .unwrap_or(rest);
        let rest = rest
            .strip_prefix("unsafe ")
            .unwrap_or(rest);
        let rest = rest
            .strip_prefix("const ")
            .map_or(rest, |after| if after.starts_with("fn ") { after } else { rest });

        let is_decl = rest.starts_with("fn ")
            || rest.starts_with("struct ")
            || rest.starts_with("enum ")
            || rest.starts_with("trait ")
            || rest.starts_with("impl ")
            || rest.starts_with("impl<")
            || rest.starts_with("mod ")
            || rest.starts_with("type ")
            || (spaces == 0 && (rest.starts_with("const ") || rest.starts_with("static ") || rest.starts_with("macro_rules!")));

        if is_decl {
            let level = usize::from(spaces >= 4);
            out.push((idx + 1, level, trim_signature(t)));
        }
    }
    out
}

fn strip_rust_vis(s: &str) -> &str {
    if let Some(after) = s.strip_prefix("pub") {
        if let Some(rest) = after.strip_prefix(' ') {
            return rest.trim_start();
        }
        if let Some(after_paren) = after.strip_prefix('(')
            && let Some((_, rest)) = after_paren.split_once(')')
        {
            return rest.trim_start();
        }
    }
    s
}

fn outline_js_ts(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let spaces = leading_spaces(line);
        if spaces > 4 {
            continue;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
            continue;
        }
        let rest = t
            .strip_prefix("export default ")
            .or_else(|| t.strip_prefix("export "))
            .unwrap_or(t);
        let rest = rest.strip_prefix("declare ").unwrap_or(rest);
        let rest = rest.strip_prefix("abstract ").unwrap_or(rest);
        let rest = rest.strip_prefix("async ").unwrap_or(rest);

        let is_top_decl = rest.starts_with("function ")
            || rest.starts_with("function*")
            || rest.starts_with("class ")
            || rest.starts_with("interface ")
            || rest.starts_with("type ")
            || rest.starts_with("enum ")
            || (spaces == 0
                && t.starts_with("export ")
                && (rest.starts_with("const ") || rest.starts_with("let ") || rest.starts_with("var ")));

        let is_method = spaces >= 2
            && !t.starts_with("if ")
            && !t.starts_with("if(")
            && !t.starts_with("for ")
            && !t.starts_with("for(")
            && !t.starts_with("while ")
            && !t.starts_with("switch ")
            && !t.starts_with("catch")
            && !t.starts_with("return ")
            && t.contains('(')
            && t.ends_with('{');

        if is_top_decl || is_method {
            let level = usize::from(spaces >= 2);
            out.push((idx + 1, level, trim_signature(t)));
        }
    }
    out
}

fn outline_python(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let spaces = leading_spaces(line);
        if spaces > 8 {
            continue;
        }
        let t = line.trim();
        if t.starts_with("class ") || t.starts_with("def ") || t.starts_with("async def ") {
            let level = spaces / 4;
            let sig = t.trim_end_matches(':');
            out.push((idx + 1, level, trim_signature(sig)));
        }
    }
    out
}

fn outline_go(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if leading_spaces(line) > 0 {
            continue;
        }
        let t = line.trim();
        if t.starts_with("func ") || t.starts_with("type ") {
            out.push((idx + 1, 0, trim_signature(t)));
        }
    }
    out
}

fn outline_c_cpp(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let spaces = leading_spaces(line);
        if spaces > 4 {
            continue;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') || t.starts_with('#') {
            continue;
        }
        let is_decl = t.starts_with("struct ")
            || t.starts_with("class ")
            || t.starts_with("enum ")
            || t.starts_with("namespace ")
            || t.starts_with("typedef ")
            || (spaces == 0 && t.contains('(') && !t.starts_with("if") && !t.starts_with("for") && !t.starts_with("while") && t.ends_with('{'));
        if is_decl {
            let level = usize::from(spaces >= 2);
            out.push((idx + 1, level, trim_signature(t)));
        }
    }
    out
}

fn outline_markdown(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let hashes = t.bytes().take_while(|b| *b == b'#').count();
        if (1..=3).contains(&hashes) && t.as_bytes().get(hashes) == Some(&b' ') {
            out.push((idx + 1, hashes - 1, trim_signature(t)));
        }
    }
    out
}
