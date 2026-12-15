//! Zero-dependency structural symbol outline fallback for `read(outline: true)`.
//!
//! Used when no language server is configured/installed or when an LSP server returns no symbols.
//! Extracts concise top-level and indented declarations with 1-based line numbers so models can
//! locate functions, types, and methods in large files without burning context on full-file reads.

use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Maximum number of files analyzed for cross-file reference ranking in a single directory outline.
pub(super) const MAX_RANK_FILES: usize = 256;
/// Maximum bytes scanned per file when counting cross-file identifier references.
const MAX_RANK_BYTES_PER_FILE: usize = 64 * 1024;
/// Symbols defined in more than this many files are treated as generic and excluded from ranking.
const MAX_SYMBOL_FILE_FREQ: usize = 8;

/// Extracts notable defined identifier names (structs, classes, traits, interfaces, functions,
/// constants) from a source file for lightweight cross-file reference ranking.
#[cfg(test)]
fn extract_defined_identifiers(path: &Path, text: &str) -> Vec<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (pub_syms, other_syms) = match ext.as_str() {
        "rs" => compact_rust_symbols(text),
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" => compact_js_ts_symbols(text),
        "py" | "pyi" => compact_python_symbols(text),
        "go" => compact_go_symbols(text),
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => compact_c_cpp_symbols(text),
        _ => return Vec::new(),
    };
    let is_c_cpp = matches!(ext.as_str(), "c" | "cc" | "cpp" | "cxx" | "h" | "hpp");
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for sym in pub_syms.into_iter().chain(other_syms) {
        // Entries look like `"struct Engine"`, `"fn run_turn"`, `"class Worker"`, `"type Foo"`,
        // or full signatures for C/C++ (e.g. `"int compute_score(int a, int b)"`, `"struct Node : Base"`).
        let name = if is_c_cpp {
            extract_c_cpp_declared_ident(&sym).unwrap_or("")
        } else {
            sym.split_whitespace().last().unwrap_or("").trim()
        };
        if name.len() < 4 || is_generic_rank_ident(name) {
            continue;
        }
        if seen.insert(name.to_string()) {
            out.push(name.to_string());
        }
    }
    out
}

fn extract_c_cpp_declared_ident(sig: &str) -> Option<&str> {
    let trimmed = sig.trim();
    for kw in ["struct ", "class ", "enum class ", "enum ", "namespace ", "union "] {
        if let Some(rest) = trimmed.strip_prefix(kw) {
            let ident = rest
                .trim_start()
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .next()
                .filter(|s| !s.is_empty());
            if ident.is_some() {
                return ident;
            }
        }
    }
    // Function signature: take the identifier immediately preceding `(` (handling `Class::method(`).
    let before_paren = trimmed.split_once('(').map_or(trimmed, |(b, _)| b).trim_end();
    let tail = before_paren
        .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .next()
        .filter(|s| !s.is_empty())?;
    Some(tail)
}

fn is_generic_rank_ident(ident: &str) -> bool {
    matches!(
        ident,
        "main"
            | "init"
            | "default"
            | "from"
            | "into"
            | "test"
            | "tests"
            | "error"
            | "Error"
            | "Result"
            | "result"
            | "config"
            | "Config"
            | "state"
            | "State"
            | "value"
            | "Value"
            | "data"
            | "item"
            | "Item"
            | "type"
            | "self"
            | "Self"
            | "index"
            | "helper"
            | "setup"
            | "build"
            | "parse"
            | "format"
            | "render"
            | "update"
            | "handle"
            | "create"
            | "delete"
            | "clone"
            | "drop"
            | "next"
            | "read"
            | "write"
    )
}

/// Tokenizes unique ASCII identifier tokens (`[A-Za-z_][A-Za-z0-9_]*`, length >= 4) in `text`
/// up to `MAX_RANK_BYTES_PER_FILE`.
#[cfg(test)]
fn collect_unique_identifiers(text: &str) -> HashSet<&str> {
    let limit = text.len().min(MAX_RANK_BYTES_PER_FILE);
    let mut end = limit;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let slice = &text[..end];
    let bytes = slice.as_bytes();
    let mut idents = HashSet::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i - start >= 4 {
                idents.insert(&slice[start..i]);
            }
        } else {
            i += 1;
        }
    }
    idents
}

/// Tokenizes unique ASCII identifier tokens (`[A-Za-z_][A-Za-z0-9_]*`, length >= 4) in `text`
/// directly into FNV-1a 64-bit hashes in a single pass (avoiding an intermediate `HashSet<&str>`).
fn collect_unique_identifier_hashes(text: &str) -> HashSet<u64> {
    let limit = text.len().min(MAX_RANK_BYTES_PER_FILE);
    let mut end = limit;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let slice = &text[..end];
    let bytes = slice.as_bytes();
    let mut hashes = HashSet::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i - start >= 4 {
                hashes.insert(fnv1a_ident_hash(&slice[start..i]));
            }
        } else {
            i += 1;
        }
    }
    hashes
}

/// Ranks directory source files by cross-file symbol reference centrality (a lightweight,
/// zero-dependency analogue of Aider's PageRank repo map).
///
/// Returns `(ordered_indices, ref_counts)` where `ordered_indices` is sorted by descending
/// centrality score with deterministic tie-breaking by original (alphabetical) index.
/// When no cross-file references exist among the files, the original alphabetical order is
/// preserved verbatim.
#[cfg(test)]
pub(super) fn rank_directory_files(files: &[(&Path, &str)]) -> (Vec<usize>, Vec<usize>) {
    let n = files.len();
    if n <= 1 {
        return ((0..n).collect(), vec![0; n]);
    }

    // 1. Build symbol -> defining file indices.
    let mut sym_defs: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, (path, text)) in files.iter().enumerate() {
        for ident in extract_defined_identifiers(path, text) {
            sym_defs.entry(ident).or_default().push(idx);
        }
    }
    sym_defs.retain(|_, defs| !defs.is_empty() && defs.len() <= MAX_SYMBOL_FILE_FREQ);

    if sym_defs.is_empty() {
        return ((0..n).collect(), vec![0; n]);
    }

    // 2. Count directed cross-file edges (file `src` references symbols defined in `dst`).
    let mut edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut in_refs: Vec<usize> = vec![0; n];
    for (src, (_, text)) in files.iter().enumerate() {
        let tokens = collect_unique_identifiers(text);
        let mut target_counts: HashMap<usize, usize> = HashMap::new();
        for tok in tokens {
            if let Some(defs) = sym_defs.get(tok) {
                for &dst in defs {
                    if dst != src {
                        *target_counts.entry(dst).or_insert(0) += 1;
                    }
                }
            }
        }
        for (dst, weight) in target_counts {
            in_refs[dst] = in_refs[dst].saturating_add(weight);
            edges[src].push((dst, weight));
        }
    }

    if in_refs.iter().all(|&r| r == 0) {
        return ((0..n).collect(), in_refs);
    }

    // 3. Lightweight 2-iteration damped centrality propagation (PageRank-style) so core files
    //    referenced by other central files rank highest.
    let mut scores: Vec<f64> = vec![1.0 / (n as f64); n];
    let damping = 0.85_f64;
    for _ in 0..3 {
        let mut next = vec![(1.0 - damping) / (n as f64); n];
        for (src, out_edges) in edges.iter().enumerate() {
            let total_w: usize = out_edges.iter().map(|(_, w)| *w).sum();
            if total_w == 0 {
                continue;
            }
            let share = damping * scores[src] / (total_w as f64);
            for &(dst, w) in out_edges {
                next[dst] += share * (w as f64);
            }
        }
        scores = next;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        // Primary: files with >0 incoming references ahead of 0-ref files;
        // Secondary: PageRank centrality score (quantized to avoid float-noise ties);
        // Tertiary: raw incoming ref count; Final: original alphabetical index.
        let has_ref_a = in_refs[a] > 0;
        let has_ref_b = in_refs[b] > 0;
        has_ref_b
            .cmp(&has_ref_a)
            .then_with(|| {
                let sa = (scores[a] * 1_000_000.0).round() as i64;
                let sb = (scores[b] * 1_000_000.0).round() as i64;
                sb.cmp(&sa)
            })
            .then_with(|| in_refs[b].cmp(&in_refs[a]))
            .then_with(|| a.cmp(&b))
    });
    (order, in_refs)
}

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

#[inline]
fn fnv1a_ident_hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Pre-extracted per-file data for bounded-memory, single-pass directory outlining & ranking.
pub(super) struct PreextractedOutlineFile {
    pub(super) line_count: usize,
    pub(super) summary: Option<String>,
    pub(super) defined_ident_hashes: Vec<u64>,
    pub(super) ref_token_hashes: HashSet<u64>,
}

/// Extracts summary, line count, defined identifiers, and cross-file reference tokens in a single
/// pass over `text` so callers can drop/reuse the raw file buffer immediately.
pub(super) fn preextract_for_directory_outline(
    path: &Path,
    text: &str,
    max_symbols: usize,
) -> PreextractedOutlineFile {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let line_count = text.lines().count();
    let doc = module_doc_summary(path, text);
    let is_c_cpp = matches!(ext.as_str(), "c" | "cc" | "cpp" | "cxx" | "h" | "hpp");
    let (pub_syms, other_syms, rank_syms) = match ext.as_str() {
        "rs" => {
            let (p, o) = compact_rust_symbols(text);
            (p, o, true)
        }
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" => {
            let (p, o) = compact_js_ts_symbols(text);
            (p, o, true)
        }
        "py" | "pyi" => {
            let (p, o) = compact_python_symbols(text);
            (p, o, true)
        }
        "go" => {
            let (p, o) = compact_go_symbols(text);
            (p, o, true)
        }
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => {
            let (p, o) = compact_c_cpp_symbols(text);
            (p, o, true)
        }
        "md" | "markdown" => {
            let headings: Vec<String> = outline_markdown(text)
                .into_iter()
                .map(|(_, _, h)| h)
                .collect();
            (headings, Vec::new(), false)
        }
        _ => (Vec::new(), Vec::new(), false),
    };

    let summary = format_compact_summary(doc, &pub_syms, &other_syms, max_symbols);
    let mut defined_ident_hashes = Vec::new();
    if rank_syms {
        let mut seen: HashSet<u64> = HashSet::new();
        for sym in pub_syms.iter().chain(other_syms.iter()) {
            let name = if is_c_cpp {
                extract_c_cpp_declared_ident(sym).unwrap_or("")
            } else {
                sym.split_whitespace().last().unwrap_or("").trim()
            };
            if name.len() < 4 || is_generic_rank_ident(name) {
                continue;
            }
            let h = fnv1a_ident_hash(name);
            if seen.insert(h) {
                defined_ident_hashes.push(h);
            }
        }
    }
    let ref_token_hashes = collect_unique_identifier_hashes(text);

    PreextractedOutlineFile {
        line_count,
        summary,
        defined_ident_hashes,
        ref_token_hashes,
    }
}

/// Ranks pre-extracted directory files using the same centrality propagation as
/// [`rank_directory_files`], without keeping full raw file buffers in RAM.
pub(super) fn rank_preextracted_files(
    files: &[&PreextractedOutlineFile],
) -> (Vec<usize>, Vec<usize>) {
    let n = files.len();
    if n <= 1 {
        return ((0..n).collect(), vec![0; n]);
    }
    let mut sym_defs: HashMap<u64, Vec<usize>> = HashMap::new();
    for (idx, file) in files.iter().enumerate() {
        for &ident_hash in &file.defined_ident_hashes {
            sym_defs.entry(ident_hash).or_default().push(idx);
        }
    }
    sym_defs.retain(|_, defs| !defs.is_empty() && defs.len() <= MAX_SYMBOL_FILE_FREQ);
    if sym_defs.is_empty() {
        return ((0..n).collect(), vec![0; n]);
    }

    let mut edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut in_refs: Vec<usize> = vec![0; n];
    for (src, file) in files.iter().enumerate() {
        let mut target_counts: HashMap<usize, usize> = HashMap::new();
        for &tok_hash in &file.ref_token_hashes {
            if let Some(defs) = sym_defs.get(&tok_hash) {
                for &dst in defs {
                    if dst != src {
                        *target_counts.entry(dst).or_insert(0) += 1;
                    }
                }
            }
        }
        for (dst, weight) in target_counts {
            in_refs[dst] = in_refs[dst].saturating_add(weight);
            edges[src].push((dst, weight));
        }
    }
    if in_refs.iter().all(|&r| r == 0) {
        return ((0..n).collect(), in_refs);
    }

    let mut scores: Vec<f64> = vec![1.0 / (n as f64); n];
    let damping = 0.85_f64;
    for _ in 0..3 {
        let mut next = vec![(1.0 - damping) / (n as f64); n];
        for (src, out_edges) in edges.iter().enumerate() {
            let total_w: usize = out_edges.iter().map(|(_, w)| *w).sum();
            if total_w == 0 {
                continue;
            }
            let share = damping * scores[src] / (total_w as f64);
            for &(dst, w) in out_edges {
                next[dst] += share * (w as f64);
            }
        }
        scores = next;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let has_ref_a = in_refs[a] > 0;
        let has_ref_b = in_refs[b] > 0;
        has_ref_b
            .cmp(&has_ref_a)
            .then_with(|| {
                let sa = (scores[a] * 1_000_000.0).round() as i64;
                let sb = (scores[b] * 1_000_000.0).round() as i64;
                sb.cmp(&sa)
            })
            .then_with(|| in_refs[b].cmp(&in_refs[a]))
            .then_with(|| a.cmp(&b))
    });
    (order, in_refs)
}

fn format_compact_summary(
    doc: Option<String>,
    pub_syms: &[String],
    other_syms: &[String],
    max_symbols: usize,
) -> Option<String> {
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

    format_compact_summary(doc, &pub_syms, &other_syms, max_symbols)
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

    #[test]
    fn rank_directory_files_surfaces_most_referenced_core_modules_first() {
        let core_path = Path::new("src/z_core.rs");
        let a_leaf = Path::new("src/a_leaf.rs");
        let b_leaf = Path::new("src/b_leaf.rs");
        let c_leaf = Path::new("src/c_leaf.rs");

        let core_src = "pub struct LedgerEngine;\npub fn apply_transaction() {}\n";
        let leaf_a = "use crate::z_core::LedgerEngine;\nfn run_a() { apply_transaction(); }\n";
        let leaf_b = "use crate::z_core::LedgerEngine;\nfn run_b() {}\n";
        let leaf_c = "fn standalone() {}\n";

        // Input is alphabetical: a_leaf, b_leaf, c_leaf, z_core.
        let files = [
            (a_leaf, leaf_a),
            (b_leaf, leaf_b),
            (c_leaf, leaf_c),
            (core_path, core_src),
        ];
        let (order, refs) = rank_directory_files(&files);
        assert_eq!(order[0], 3, "most-referenced z_core.rs should rank first: {order:?}, refs={refs:?}");
        assert!(refs[3] >= 3, "expected >=3 incoming symbol references, got {}", refs[3]);
    }

    #[test]
    fn rank_directory_files_preserves_alphabetical_order_without_cross_refs() {
        let files = [
            (Path::new("src/a.rs"), "pub struct AlphaOnly;\n"),
            (Path::new("src/b.rs"), "pub struct BetaOnly;\n"),
            (Path::new("src/c.rs"), "pub struct GammaOnly;\n"),
        ];
        let (order, refs) = rank_directory_files(&files);
        assert_eq!(order, vec![0, 1, 2]);
        assert_eq!(refs, vec![0, 0, 0]);
    }

    #[test]
    fn extract_defined_identifiers_parses_c_cpp_declarations_accurately() {
        let cpp = "struct LedgerNode : public BaseNode {\n    int value;\n};\n\nint compute_score(int a, int b) {\n    return a + b;\n}\n";
        let idents = extract_defined_identifiers(Path::new("engine.cpp"), cpp);
        assert!(idents.contains(&"LedgerNode".to_string()), "got {idents:?}");
        assert!(idents.contains(&"compute_score".to_string()), "got {idents:?}");
        assert!(!idents.iter().any(|s| s.contains(')')), "got {idents:?}");
        assert!(!idents.contains(&"BaseNode".to_string()), "got {idents:?}");
    }
}
