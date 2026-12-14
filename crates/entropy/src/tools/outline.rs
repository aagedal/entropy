//! Zero-dependency structural symbol outline fallback for `read(outline: true)`.
//!
//! Used when no language server is configured/installed or when an LSP server returns no symbols.
//! Extracts concise top-level and indented declarations with 1-based line numbers so models can
//! locate functions, types, and methods in large files without burning context on full-file reads.

use std::collections::HashSet;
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

/// Extracts a concise single-line module doc summary from the top of `text` (e.g. Rust `//!`,
/// Python leading docstring, or leading `//` / `/** ... */` comments).
pub(super) fn module_doc_summary(path: &Path, text: &str) -> Option<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let raw = match ext.as_str() {
        "rs" => extract_prefix_doc_lines(text, "//!"),
        "py" | "pyi" => extract_python_module_doc(text),
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" | "go" | "c" | "cc" | "cpp"
        | "cxx" | "h" | "hpp" => extract_c_style_module_doc(text),
        "md" | "markdown" => text
            .lines()
            .map(str::trim)
            .find(|l| l.starts_with("# "))
            .map(|l| l.trim_start_matches("# ").trim().to_string()),
        _ => None,
    }?;
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    Some(truncate_chars(&collapsed, 140))
}

/// Builds a compact structural outline of `text` for `path`, capped to `byte_budget`.
/// Returns `None` when no structural declarations are recognized (e.g. plain data/text files).
pub(super) fn heuristic_outline(path: &Path, text: &str, byte_budget: usize) -> Option<String> {
    heuristic_outline_after(path, text, 0, byte_budget)
}

/// Builds a compact 1–2 line per-file summary (module doc + prioritized public/top-level symbols)
/// for directory-level `read(path="dir", outline=true)` surveys.
pub(super) fn compact_file_summary(path: &Path, text: &str, max_symbols: usize) -> Option<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let doc = module_doc_summary(path, text);
    let (pub_syms, other_syms) = match ext.as_str() {
        "rs" => compact_rust_symbols(text),
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" => compact_js_ts_symbols(text),
        "py" | "pyi" => compact_python_symbols(text),
        "go" => compact_go_symbols(text),
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => compact_c_cpp_symbols(text),
        "md" | "markdown" => {
            let headings: Vec<String> = outline_markdown(text)
                .into_iter()
                .map(|(_, _, h)| h)
                .collect();
            (headings, Vec::new())
        }
        _ => return None,
    };

    if doc.is_none() && pub_syms.is_empty() && other_syms.is_empty() {
        return None;
    }

    let mut out = String::new();
    if let Some(d) = doc {
        out.push_str(&format!("  doc: {d}\n"));
    }
    let limit = max_symbols.max(1);
    if !pub_syms.is_empty() {
        let shown: Vec<&str> = pub_syms.iter().take(limit).map(String::as_str).collect();
        let rem = pub_syms.len().saturating_sub(shown.len());
        if rem > 0 {
            out.push_str(&format!("  pub: {} (+{rem} more)\n", shown.join(", ")));
        } else {
            out.push_str(&format!("  pub: {}\n", shown.join(", ")));
        }
    } else if !other_syms.is_empty() {
        let shown: Vec<&str> = other_syms.iter().take(limit).map(String::as_str).collect();
        let rem = other_syms.len().saturating_sub(shown.len());
        if rem > 0 {
            out.push_str(&format!("  items: {} (+{rem} more)\n", shown.join(", ")));
        } else {
            out.push_str(&format!("  items: {}\n", shown.join(", ")));
        }
    }
    Some(out)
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

    let doc_header = if after_line == 0 {
        module_doc_summary(path, text)
    } else {
        None
    };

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

    if entries.is_empty() && doc_header.is_none() {
        return None;
    }

    let body_budget = byte_budget.saturating_sub(80).max(256);
    let mut out = String::new();
    if let Some(doc) = doc_header {
        let doc_line = format!("// {doc}\n");
        if doc_line.len() <= body_budget {
            out.push_str(&doc_line);
        }
    }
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

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

fn extract_prefix_doc_lines(text: &str, prefix: &str) -> Option<String> {
    let mut parts = Vec::new();
    for line in text.lines().take(24) {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(prefix) {
            let clean = rest.trim();
            if !clean.is_empty() {
                parts.push(clean);
                if parts.len() >= 2 {
                    break;
                }
            }
        } else if t.is_empty() || t.starts_with("#![") {
            if !parts.is_empty() {
                break;
            }
        } else {
            break;
        }
    }
    (!parts.is_empty()).then(|| parts.join(" "))
}

fn extract_python_module_doc(text: &str) -> Option<String> {
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.peek() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            lines.next();
        } else {
            break;
        }
    }
    let first = lines.next()?.trim();
    for quote in ["\"\"\"", "'''"] {
        if let Some(after) = first.strip_prefix(quote) {
            if let Some(inner) = after.strip_suffix(quote) {
                let clean = inner.trim();
                return (!clean.is_empty()).then(|| clean.to_string());
            }
            let mut parts = Vec::new();
            if !after.trim().is_empty() {
                parts.push(after.trim());
            }
            for next in lines.take(4) {
                let nt = next.trim();
                if let Some(before) = nt.strip_suffix(quote) {
                    if !before.trim().is_empty() {
                        parts.push(before.trim());
                    }
                    break;
                }
                if !nt.is_empty() {
                    parts.push(nt);
                    if parts.len() >= 2 {
                        break;
                    }
                }
            }
            return (!parts.is_empty()).then(|| parts.join(" "));
        }
    }
    None
}

fn extract_c_style_module_doc(text: &str) -> Option<String> {
    let mut parts = Vec::new();
    let mut in_block = false;
    for line in text.lines().take(16) {
        let t = line.trim();
        if in_block {
            let before_end = t.split("*/").next().unwrap_or(t);
            let stripped = before_end.trim_start_matches('*').trim();
            if !stripped.is_empty() && !stripped.starts_with('@') {
                parts.push(stripped);
            }
            if t.contains("*/") || parts.len() >= 2 {
                break;
            }
            continue;
        }
        if t.is_empty() || t.starts_with("#!") {
            continue;
        }
        if t.starts_with("/**/") {
            break;
        }
        if let Some(rest) = t.strip_prefix("/**") {
            let before_end = rest.split("*/").next().unwrap_or(rest);
            let clean = before_end.trim_start_matches('*').trim();
            if !clean.is_empty() && !clean.starts_with('@') {
                parts.push(clean);
            }
            if rest.contains("*/") {
                break;
            }
            in_block = true;
            continue;
        }
        if let Some(rest) = t.strip_prefix("//") {
            let clean = rest.trim_start_matches('/').trim();
            if !clean.is_empty() {
                parts.push(clean);
                if parts.len() >= 2 {
                    break;
                }
            }
            continue;
        }
        break;
    }
    (!parts.is_empty()).then(|| parts.join(" "))
}

fn extract_ident(s: &str) -> &str {
    let end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(s.len());
    &s[..end]
}

fn push_unique(vec: &mut Vec<String>, seen: &mut HashSet<String>, item: String) {
    if !item.is_empty() && !seen.contains(&item) {
        seen.insert(item.clone());
        vec.push(item);
    }
}

fn compact_rust_symbols(text: &str) -> (Vec<String>, Vec<String>) {
    let mut pub_types = Vec::new();
    let mut pub_types_seen = HashSet::new();
    let mut pub_other = Vec::new();
    let mut pub_other_seen = HashSet::new();
    let mut internal_items = Vec::new();
    let mut internal_seen = HashSet::new();
    for line in text.lines() {
        if leading_spaces(line) > 0 {
            continue;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') || t.starts_with('#') {
            continue;
        }
        let is_crate_pub = t.starts_with("pub ") && !t.starts_with("pub(");
        let rest = strip_rust_vis(t);
        let rest = rest.strip_prefix("default ").unwrap_or(rest);
        let rest = rest.strip_prefix("async ").unwrap_or(rest);
        let rest = rest.strip_prefix("unsafe ").unwrap_or(rest);
        let rest = rest
            .strip_prefix("const ")
            .map_or(rest, |after| if after.starts_with("fn ") { after } else { rest });

        let (is_type, label) = if let Some(after) = rest.strip_prefix("struct ") {
            (true, format!("struct {}", extract_ident(after)))
        } else if let Some(after) = rest.strip_prefix("enum ") {
            (true, format!("enum {}", extract_ident(after)))
        } else if let Some(after) = rest.strip_prefix("trait ") {
            (true, format!("trait {}", extract_ident(after)))
        } else if let Some(after) = rest.strip_prefix("type ") {
            (true, format!("type {}", extract_ident(after)))
        } else if let Some(after) = rest.strip_prefix("fn ") {
            (false, format!("fn {}", extract_ident(after)))
        } else if let Some(after) = rest.strip_prefix("const ") {
            (false, format!("const {}", extract_ident(after)))
        } else if let Some(after) = rest.strip_prefix("static ") {
            (false, format!("static {}", extract_ident(after)))
        } else if let Some(after) = rest.strip_prefix("mod ") {
            let name = extract_ident(after);
            if name == "tests" {
                continue;
            }
            (false, format!("mod {name}"))
        } else if let Some(after) = rest.strip_prefix("macro_rules! ") {
            (false, format!("macro {}", extract_ident(after)))
        } else {
            continue;
        };

        if label.ends_with(' ') {
            continue;
        }
        if is_crate_pub {
            if is_type {
                push_unique(&mut pub_types, &mut pub_types_seen, label);
            } else {
                push_unique(&mut pub_other, &mut pub_other_seen, label);
            }
        } else {
            push_unique(&mut internal_items, &mut internal_seen, label);
        }
    }
    pub_types.extend(pub_other);
    (pub_types, internal_items)
}

fn compact_js_ts_symbols(text: &str) -> (Vec<String>, Vec<String>) {
    let mut exported = Vec::new();
    let mut exported_seen = HashSet::new();
    let mut internal = Vec::new();
    let mut internal_seen = HashSet::new();
    for line in text.lines() {
        if leading_spaces(line) > 0 {
            continue;
        }
        let t = line.trim();
        let is_export = t.starts_with("export ");
        let rest = t
            .strip_prefix("export default ")
            .or_else(|| t.strip_prefix("export "))
            .unwrap_or(t);
        let rest = rest.strip_prefix("declare ").unwrap_or(rest);
        let rest = rest.strip_prefix("abstract ").unwrap_or(rest);
        let rest = rest.strip_prefix("async ").unwrap_or(rest);
        let label = if let Some(after) = rest.strip_prefix("class ") {
            format!("class {}", extract_ident(after))
        } else if let Some(after) = rest.strip_prefix("interface ") {
            format!("interface {}", extract_ident(after))
        } else if let Some(after) = rest.strip_prefix("type ") {
            format!("type {}", extract_ident(after))
        } else if let Some(after) = rest.strip_prefix("enum ") {
            format!("enum {}", extract_ident(after))
        } else if let Some(after) = rest.strip_prefix("function ") {
            format!("fn {}", extract_ident(after))
        } else if is_export && let Some(after) = rest.strip_prefix("const ") {
            format!("const {}", extract_ident(after))
        } else {
            continue;
        };
        if label.ends_with(' ') {
            continue;
        }
        if is_export {
            push_unique(&mut exported, &mut exported_seen, label);
        } else {
            push_unique(&mut internal, &mut internal_seen, label);
        }
    }
    (exported, internal)
}

fn compact_python_symbols(text: &str) -> (Vec<String>, Vec<String>) {
    let mut pub_syms = Vec::new();
    let mut pub_seen = HashSet::new();
    let mut priv_syms = Vec::new();
    let mut priv_seen = HashSet::new();
    for line in text.lines() {
        if leading_spaces(line) > 0 {
            continue;
        }
        let t = line.trim();
        let (name, label) = if let Some(after) = t.strip_prefix("class ") {
            let id = extract_ident(after);
            (id, format!("class {id}"))
        } else if let Some(after) = t.strip_prefix("async def ") {
            let id = extract_ident(after);
            (id, format!("def {id}"))
        } else if let Some(after) = t.strip_prefix("def ") {
            let id = extract_ident(after);
            (id, format!("def {id}"))
        } else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        if name.starts_with('_') {
            push_unique(&mut priv_syms, &mut priv_seen, label);
        } else {
            push_unique(&mut pub_syms, &mut pub_seen, label);
        }
    }
    (pub_syms, priv_syms)
}

fn compact_go_symbols(text: &str) -> (Vec<String>, Vec<String>) {
    let mut pub_syms = Vec::new();
    let mut pub_seen = HashSet::new();
    let mut priv_syms = Vec::new();
    let mut priv_seen = HashSet::new();
    for line in text.lines() {
        if leading_spaces(line) > 0 {
            continue;
        }
        let t = line.trim();
        let (name, label) = if let Some(after) = t.strip_prefix("type ") {
            let id = extract_ident(after);
            (id, format!("type {id}"))
        } else if let Some(after) = t.strip_prefix("func ") {
            if after.starts_with('(') {
                continue;
            }
            let id = extract_ident(after);
            (id, format!("func {id}"))
        } else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            push_unique(&mut pub_syms, &mut pub_seen, label);
        } else {
            push_unique(&mut priv_syms, &mut priv_seen, label);
        }
    }
    (pub_syms, priv_syms)
}

fn compact_c_cpp_symbols(text: &str) -> (Vec<String>, Vec<String>) {
    let mut syms = Vec::new();
    let mut seen = HashSet::new();
    for (_, _, sig) in outline_c_cpp(text) {
        push_unique(&mut syms, &mut seen, truncate_chars(&sig, 48));
    }
    (syms, Vec::new())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_unique_preserves_insertion_order_and_deduplicates_linearly() {
        let mut vec = Vec::new();
        let mut seen = HashSet::new();
        for item in ["alpha", "", "beta", "alpha", "gamma", "beta", "delta"] {
            push_unique(&mut vec, &mut seen, item.to_string());
        }
        assert_eq!(vec, vec!["alpha", "beta", "gamma", "delta"]);

        // Verify compact symbol extraction preserves first-seen order and drops duplicates across
        // public types, public functions, and internal items.
        let rust_src = "\
pub struct Beta {}
pub fn zeta() {}
pub struct Alpha {}
pub struct Beta {}
pub fn alpha_fn() {}
pub fn zeta() {}
fn helper_one() {}
fn helper_two() {}
fn helper_one() {}
";
        let (pub_syms, internal) = compact_rust_symbols(rust_src);
        assert_eq!(
            pub_syms,
            vec!["struct Beta", "struct Alpha", "fn zeta", "fn alpha_fn"]
        );
        assert_eq!(internal, vec!["fn helper_one", "fn helper_two"]);
    }

    #[test]
    fn compact_file_summary_deduplicates_large_symbol_lists_in_order() {
        let mut src = String::new();
        for i in 0..500 {
            src.push_str(&format!("export function fn_{i}() {{}}\n"));
            src.push_str(&format!("export function fn_{}() {{}}\n", i / 2));
        }
        let (exported, internal) = compact_js_ts_symbols(&src);
        assert!(internal.is_empty());
        assert_eq!(exported.len(), 500);
        assert_eq!(exported[0], "fn fn_0");
        assert_eq!(exported[1], "fn fn_1");
        assert_eq!(exported[499], "fn fn_499");
    }
}
