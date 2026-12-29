//! Multi-file atomic patch parser & in-memory hunk applier for the opt-in `apply_patch` tool.
//!
//! Accepts both the structured patch format (`*** Begin Patch` / `*** Add File:` /
//! `*** Update File:` / `*** Move to:` / `*** Delete File:` / `*** End Patch`) and standard
//! unified diffs (`--- a/...` / `+++ b/...` / `@@ ... @@`).

/// One parsed file operation inside a multi-file patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchOp {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<PatchHunk>,
    },
}

/// One contiguous hunk of context/removed/added lines inside an `Update` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchHunk {
    /// Optional anchor header text after `@@` (e.g. `fn foo()`).
    pub header: Option<String>,
    /// Optional old-file starting line number from unified-diff `@@ -start,count +... @@` headers
    /// (used to anchor pure-insertion hunks instead of appending to EOF).
    pub old_start: Option<usize>,
    pub lines: Vec<HunkLine>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HunkLine {
    Context(String),
    Remove(String),
    Add(String),
}

const MAX_PATCH_BYTES: usize = 512 * 1024;
const MAX_PATCH_OPS: usize = 64;

/// Parses a structured `*** Begin Patch` document or a standard unified diff into [`PatchOp`]s.
pub fn parse_patch(raw: &str) -> Result<Vec<PatchOp>, String> {
    if raw.len() > MAX_PATCH_BYTES {
        return Err(format!(
            "Error: patch exceeds maximum size ({MAX_PATCH_BYTES} bytes)."
        ));
    }
    let normalized = raw.replace("\r\n", "\n");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return Err("Error: `patch` is empty.".into());
    }
    let first_non_empty = normalized.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let is_structured = first_non_empty.trim_end() == "*** Begin Patch"
        || first_non_empty.starts_with("*** Add File:")
        || first_non_empty.starts_with("*** Update File:")
        || first_non_empty.starts_with("*** Delete File:")
        || {
            let begin_pos = normalized.lines().position(|l| l.trim_end() == "*** Begin Patch");
            let unified_pos = normalized
                .lines()
                .position(|l| l.starts_with("--- ") || l.starts_with("diff --git "));
            match (begin_pos, unified_pos) {
                (Some(bp), Some(up)) => bp < up,
                (Some(_), None) => true,
                _ => false,
            }
        };
    let ops = if is_structured {
        parse_structured_patch(&normalized)?
    } else if normalized.lines().any(|l| l.starts_with("--- "))
        && normalized.lines().any(|l| l.starts_with("+++ "))
    {
        parse_unified_diff(&normalized)?
    } else {
        return Err(
            "Error: unrecognized patch format. Use `*** Begin Patch` (`*** Add File:` / `*** Update File:` / `*** Delete File:` / `*** End Patch`) or a standard unified diff (`--- a/...` / `+++ b/...`)."
                .into(),
        );
    };
    if ops.is_empty() {
        return Err("Error: patch contained no file operations.".into());
    }
    if ops.len() > MAX_PATCH_OPS {
        return Err(format!(
            "Error: patch touches {} files (limit is {MAX_PATCH_OPS}).",
            ops.len()
        ));
    }
    Ok(ops)
}

fn parse_structured_patch(text: &str) -> Result<Vec<PatchOp>, String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    if let Some(pos) = lines.iter().position(|l| l.trim_end() == "*** Begin Patch") {
        i = pos + 1;
    }
    let mut ops = Vec::new();
    while i < lines.len() {
        let line = lines[i];
        let trimmed_end = line.trim_end();
        if trimmed_end == "*** End Patch" {
            break;
        }
        if line.trim().is_empty() {
            i += 1;
            continue;
        }
        if let Some(path) = line.strip_prefix("*** Add File:") {
            let path = path.trim().to_string();
            if path.is_empty() {
                return Err("Error: `*** Add File:` missing file path.".into());
            }
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !is_directive(lines[i]) {
                let l = lines[i];
                if let Some(rest) = l.strip_prefix('+') {
                    body.push(rest);
                } else {
                    return Err(format!(
                        "Error: expected `+`-prefixed line in `*** Add File: {path}`, got: {l}"
                    ));
                }
                i += 1;
            }
            let mut content = body.join("\n");
            if !body.is_empty() {
                content.push('\n');
            }
            ops.push(PatchOp::Add { path, content });
        } else if let Some(path) = line.strip_prefix("*** Delete File:") {
            let path = path.trim().to_string();
            if path.is_empty() {
                return Err("Error: `*** Delete File:` missing file path.".into());
            }
            i += 1;
            ops.push(PatchOp::Delete { path });
        } else if let Some(path) = line.strip_prefix("*** Update File:") {
            let path = path.trim().to_string();
            if path.is_empty() {
                return Err("Error: `*** Update File:` missing file path.".into());
            }
            i += 1;
            let mut move_to = None;
            if i < lines.len()
                && let Some(dest) = lines[i].strip_prefix("*** Move to:")
            {
                let dest = dest.trim().to_string();
                if dest.is_empty() {
                    return Err(format!("Error: `*** Move to:` missing destination for `{path}`."));
                }
                move_to = Some(dest);
                i += 1;
            }
            let mut hunks = Vec::new();
            let mut cur_header: Option<String> = None;
            let mut cur_old_start: Option<usize> = None;
            let mut cur_lines: Vec<HunkLine> = Vec::new();
            let mut in_hunk = false;
            while i < lines.len() && !is_directive(lines[i]) {
                let l = lines[i];
                if l == "*** End of File" {
                    i += 1;
                    continue;
                }
                if let Some(rest) = l.strip_prefix("@@") {
                    if in_hunk && !cur_lines.is_empty() {
                        hunks.push(PatchHunk {
                            header: cur_header.take(),
                            old_start: cur_old_start.take(),
                            lines: std::mem::take(&mut cur_lines),
                        });
                    }
                    in_hunk = true;
                    if let Some((old_start, _, _)) = parse_unified_hunk_header(rest) {
                        cur_old_start = Some(old_start);
                        let after = rest.split_once("@@").map(|(_, t)| t.trim()).unwrap_or("");
                        cur_header = (!after.is_empty()).then(|| after.to_string());
                    } else {
                        cur_old_start = None;
                        let hdr = rest.trim().trim_end_matches("@@").trim();
                        cur_header = (!hdr.is_empty()).then(|| hdr.to_string());
                    }
                } else if let Some(rest) = l.strip_prefix(' ') {
                    in_hunk = true;
                    cur_lines.push(HunkLine::Context(rest.to_string()));
                } else if let Some(rest) = l.strip_prefix('-') {
                    in_hunk = true;
                    cur_lines.push(HunkLine::Remove(rest.to_string()));
                } else if let Some(rest) = l.strip_prefix('+') {
                    in_hunk = true;
                    cur_lines.push(HunkLine::Add(rest.to_string()));
                } else if l.is_empty() && in_hunk {
                    cur_lines.push(HunkLine::Context(String::new()));
                } else {
                    return Err(format!(
                        "Error: unexpected line inside `*** Update File: {path}` hunk: {l}"
                    ));
                }
                i += 1;
            }
            if in_hunk && !cur_lines.is_empty() {
                hunks.push(PatchHunk {
                    header: cur_header,
                    old_start: cur_old_start,
                    lines: cur_lines,
                });
            }
            if hunks.is_empty() && move_to.is_none() {
                return Err(format!(
                    "Error: `*** Update File: {path}` has no hunks and no `*** Move to:`."
                ));
            }
            ops.push(PatchOp::Update {
                path,
                move_to,
                hunks,
            });
        } else {
            return Err(format!("Error: unexpected patch directive: {}", line.trim()));
        }
    }
    Ok(ops)
}

fn is_directive(line: &str) -> bool {
    let t = line.trim_end();
    t == "*** End Patch"
        || t == "*** Begin Patch"
        || line.starts_with("*** Add File:")
        || line.starts_with("*** Update File:")
        || line.starts_with("*** Delete File:")
}

fn strip_diff_prefix(raw: &str) -> String {
    let p = raw.split('\t').next().unwrap_or(raw).trim().trim_matches('"');
    p.strip_prefix("a/")
        .or_else(|| p.strip_prefix("b/"))
        .unwrap_or(p)
        .to_string()
}

fn parse_unified_hunk_header(rest: &str) -> Option<(usize, usize, usize)> {
    let header_range = rest.split_once("@@")?.0.trim();
    let mut old_start = None;
    let mut old_count = None;
    let mut new_count = None;
    for tok in header_range.split_whitespace() {
        if let Some(old_spec) = tok.strip_prefix('-') {
            let (start_str, cnt_opt) = match old_spec.split_once(',') {
                Some((s, c)) => (s, Some(c)),
                None => (old_spec, None),
            };
            old_start = start_str.parse::<usize>().ok();
            let cnt = cnt_opt.and_then(|c| c.parse::<usize>().ok()).unwrap_or(1);
            old_count = Some(cnt);
        } else if let Some(new_spec) = tok.strip_prefix('+') {
            let cnt = new_spec
                .split_once(',')
                .and_then(|(_, c)| c.parse::<usize>().ok())
                .unwrap_or(1);
            new_count = Some(cnt);
        }
    }
    Some((old_start?, old_count?, new_count?))
}

fn parse_unified_diff(text: &str) -> Result<Vec<PatchOp>, String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    let mut ops = Vec::new();
    while i < lines.len() {
        let line = lines[i];
        if !line.starts_with("--- ") {
            i += 1;
            continue;
        }
        let old_raw = line.strip_prefix("--- ").unwrap_or("").trim();
        if i + 1 >= lines.len() || !lines[i + 1].starts_with("+++ ") {
            return Err(format!("Error: missing `+++` header after `{line}`."));
        }
        let new_raw = lines[i + 1].strip_prefix("+++ ").unwrap_or("").trim();
        i += 2;

        let old_path = strip_diff_prefix(old_raw);
        let new_path = strip_diff_prefix(new_raw);
        let is_add = old_path == "/dev/null";
        let is_del = new_path == "/dev/null";

        let mut hunks = Vec::new();
        let mut cur_lines: Vec<HunkLine> = Vec::new();
        let mut cur_header: Option<String> = None;
        let mut cur_old_start: Option<usize> = None;
        let mut in_hunk = false;
        let mut hunk_rem: Option<(usize, usize)> = None;
        while i < lines.len() {
            let l = lines[i];
            if l.starts_with("diff --git ") {
                break;
            }
            // Only treat `--- ` as the start of a new file header when we are not inside an active
            // hunk with remaining expected lines (otherwise a removed line starting with `-- `,
            // such as a SQL/Lua/Haskell comment or YAML `--- `, would prematurely break the hunk).
            let still_in_counted_hunk = hunk_rem.is_some_and(|(o, n)| o > 0 || n > 0);
            if l.starts_with("--- ")
                && !still_in_counted_hunk
                && lines.get(i + 1).is_some_and(|n| n.starts_with("+++ "))
            {
                break;
            }
            if l.starts_with("\\ No newline at end of file") {
                i += 1;
                continue;
            }
            if let Some(rest) = l.strip_prefix("@@") {
                if in_hunk && !cur_lines.is_empty() {
                    hunks.push(PatchHunk {
                        header: cur_header.take(),
                        old_start: cur_old_start.take(),
                        lines: std::mem::take(&mut cur_lines),
                    });
                }
                in_hunk = true;
                if let Some((old_start, o, n)) = parse_unified_hunk_header(rest) {
                    cur_old_start = Some(old_start);
                    hunk_rem = Some((o, n));
                } else {
                    cur_old_start = None;
                    hunk_rem = None;
                }
                let after = rest
                    .split_once("@@")
                    .map(|(_, trailing)| trailing.trim())
                    .unwrap_or("");
                cur_header = (!after.is_empty()).then(|| after.to_string());
            } else if let Some(rest) = l.strip_prefix(' ') {
                in_hunk = true;
                if let Some((o, n)) = &mut hunk_rem {
                    *o = o.saturating_sub(1);
                    *n = n.saturating_sub(1);
                }
                cur_lines.push(HunkLine::Context(rest.to_string()));
            } else if let Some(rest) = l.strip_prefix('-') {
                in_hunk = true;
                if let Some((o, _)) = &mut hunk_rem {
                    *o = o.saturating_sub(1);
                }
                cur_lines.push(HunkLine::Remove(rest.to_string()));
            } else if let Some(rest) = l.strip_prefix('+') {
                in_hunk = true;
                if let Some((_, n)) = &mut hunk_rem {
                    *n = n.saturating_sub(1);
                }
                cur_lines.push(HunkLine::Add(rest.to_string()));
            } else if l.is_empty() && in_hunk {
                if let Some((o, n)) = &mut hunk_rem {
                    if *o == 0 && *n == 0 {
                        i += 1;
                        continue;
                    }
                    *o = o.saturating_sub(1);
                    *n = n.saturating_sub(1);
                }
                cur_lines.push(HunkLine::Context(String::new()));
            } else if !in_hunk {
                // Skip git metadata lines (index, mode, etc.)
            } else {
                break;
            }
            i += 1;
        }
        if in_hunk && !cur_lines.is_empty() {
            hunks.push(PatchHunk {
                header: cur_header,
                old_start: cur_old_start,
                lines: cur_lines,
            });
        }
        if is_add {
            let mut added = Vec::new();
            for h in &hunks {
                for hl in &h.lines {
                    if let HunkLine::Add(s) = hl {
                        added.push(s.as_str());
                    }
                }
            }
            let mut content = added.join("\n");
            if !added.is_empty() {
                content.push('\n');
            }
            ops.push(PatchOp::Add {
                path: new_path,
                content,
            });
        } else if is_del {
            ops.push(PatchOp::Delete { path: old_path });
        } else {
            let move_to = (old_path != new_path).then_some(new_path);
            if hunks.is_empty() && move_to.is_none() {
                return Err(format!(
                    "unified diff update for `{old_path}` contains no hunks"
                ));
            }
            ops.push(PatchOp::Update {
                path: old_path,
                move_to,
                hunks,
            });
        }
    }
    Ok(ops)
}

/// Applies all [`PatchHunk`]s in order to `original` text in memory.
pub fn apply_hunks_to_text(
    path: &str,
    original: &str,
    hunks: &[PatchHunk],
) -> Result<String, String> {
    let had_trailing_nl = original.ends_with('\n');
    let crlf_count = original.matches("\r\n").count();
    let lf_count = original.matches('\n').count().saturating_sub(crlf_count);
    let eol = if crlf_count > lf_count { "\r\n" } else { "\n" };
    let mut lines: Vec<String> = if original.is_empty() {
        Vec::new()
    } else {
        original.lines().map(str::to_string).collect()
    };

    let mut search_from = 0usize;
    let mut line_delta: isize = 0;
    for (hidx, hunk) in hunks.iter().enumerate() {
        let old_seq: Vec<&str> = hunk
            .lines
            .iter()
            .filter_map(|l| match l {
                HunkLine::Context(s) | HunkLine::Remove(s) => Some(s.as_str()),
                HunkLine::Add(_) => None,
            })
            .collect();
        let new_seq: Vec<String> = hunk
            .lines
            .iter()
            .filter_map(|l| match l {
                HunkLine::Context(s) | HunkLine::Add(s) => Some(s.clone()),
                HunkLine::Remove(_) => None,
            })
            .collect();

        if old_seq.is_empty() {
            // Pure insertion hunk:
            // - For unified diffs (`@@ -K,0 +... @@`), `old_start == K` is the exact 0-based
            //   insertion index in the original file (`0` = BOF, `K` = after 1-based line `K`).
            // - For structured patches without line numbers, insert after header match or at EOF.
            let insert_at = if let Some(old_start) = hunk.old_start {
                (old_start as isize + line_delta).clamp(0, lines.len() as isize) as usize
            } else if let Some(hdr) = hunk.header.as_deref() {
                lines[search_from..]
                    .iter()
                    .position(|l| l.contains(hdr))
                    .map(|p| search_from + p + 1)
                    .unwrap_or(lines.len())
            } else {
                lines.len()
            };
            let new_len = new_seq.len();
            lines.splice(insert_at..insert_at, new_seq);
            line_delta += new_len as isize;
            search_from = insert_at + new_len;
            continue;
        }

        // Narrow initial search start if a `@@ <header>` anchor matches ahead.
        let hinted_start = hunk
            .header
            .as_deref()
            .and_then(|hdr| {
                lines[search_from..]
                    .iter()
                    .position(|l| l.contains(hdr))
                    .map(|p| search_from + p)
            })
            .unwrap_or(search_from);

        // For unified-diff hunks carrying `@@ -old_start,... @@`, prefer matching at or nearest
        // to the shifted 0-based `old_start` line so repeated boilerplate earlier in the file is
        // not modified by mistake.
        let pos = hunk
            .old_start
            .and_then(|old_start| {
                let target = (old_start.saturating_sub(1) as isize + line_delta)
                    .clamp(0, lines.len() as isize) as usize;
                find_subsequence_near(&lines, &old_seq, target)
            })
            .or_else(|| find_subsequence(&lines, &old_seq, hinted_start))
            .or_else(|| {
                (hinted_start != search_from)
                    .then(|| find_subsequence(&lines, &old_seq, search_from))
                    .flatten()
            })
            .or_else(|| find_subsequence(&lines, &old_seq, 0))
            .ok_or_else(|| {
                let preview = old_seq
                    .iter()
                    .take(3)
                    .copied()
                    .collect::<Vec<_>>()
                    .join(" | ");
                format!(
                    "Error: hunk #{} in `{path}` did not match file contents (expected: `{preview}`).",
                    hidx + 1
                )
            })?;

        let new_len = new_seq.len();
        lines.splice(pos..(pos + old_seq.len()), new_seq);
        line_delta += new_len as isize - old_seq.len() as isize;
        search_from = pos + new_len;
    }

    let mut out = lines.join(eol);
    if (had_trailing_nl || original.is_empty()) && !lines.is_empty() {
        out.push_str(eol);
    }
    Ok(out)
}

fn find_subsequence_near(haystack: &[String], needle: &[&str], target: usize) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    // 1. Exact match at or nearest to `target`.
    if let Some(best) = haystack
        .windows(needle.len())
        .enumerate()
        .filter(|(_, w)| w.iter().zip(needle.iter()).all(|(a, b)| a == b))
        .min_by_key(|(idx, _)| idx.abs_diff(target))
        .map(|(idx, _)| idx)
    {
        return Some(best);
    }
    // 2. Trailing-whitespace-trimmed match nearest to `target`.
    haystack
        .windows(needle.len())
        .enumerate()
        .filter(|(_, w)| {
            w.iter()
                .zip(needle.iter())
                .all(|(a, b)| a.trim_end() == b.trim_end())
        })
        .min_by_key(|(idx, _)| idx.abs_diff(target))
        .map(|(idx, _)| idx)
}

fn find_subsequence(haystack: &[String], needle: &[&str], start: usize) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() || start + needle.len() > haystack.len() {
        return None;
    }
    // 1. Exact line match
    if let Some(rel) = haystack[start..]
        .windows(needle.len())
        .position(|w| w.iter().zip(needle.iter()).all(|(a, b)| a == b))
    {
        return Some(start + rel);
    }
    // 2. Trailing-whitespace-trimmed match
    if let Some(rel) = haystack[start..]
        .windows(needle.len())
        .position(|w| {
            w.iter()
                .zip(needle.iter())
                .all(|(a, b)| a.trim_end() == b.trim_end())
        })
    {
        return Some(start + rel);
    }
    // 3. Full-trimmed line match (only when unique in remaining slice)
    let mut matches = haystack[start..]
        .windows(needle.len())
        .enumerate()
        .filter(|(_, w)| {
            w.iter()
                .zip(needle.iter())
                .all(|(a, b)| a.trim() == b.trim())
        })
        .map(|(i, _)| start + i);
    let first = matches.next()?;
    if matches.next().is_some() {
        None
    } else {
        Some(first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_structured_patch_add_update_move_delete_and_applies_hunks() {
        let patch = "\
*** Begin Patch
*** Add File: new_mod.rs
+pub fn hi() -> i32 {
+    42
+}
*** Update File: lib.rs
@@ fn main()
 fn main() {
-    old();
+    new();
 }
*** Delete File: dead.rs
*** End Patch";
        let ops = parse_patch(patch).unwrap();
        assert_eq!(ops.len(), 3);
        match &ops[0] {
            PatchOp::Add { path, content } => {
                assert_eq!(path, "new_mod.rs");
                assert!(content.contains("42"));
            }
            other => panic!("expected Add, got {other:?}"),
        }
        match &ops[1] {
            PatchOp::Update { path, hunks, .. } => {
                let updated = apply_hunks_to_text(path, "fn main() {\n    old();\n}\n", hunks).unwrap();
                assert_eq!(updated, "fn main() {\n    new();\n}\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }
        assert!(matches!(&ops[2], PatchOp::Delete { path } if path == "dead.rs"));
    }

    #[test]
    fn parses_standard_unified_diff() {
        let diff = "\
--- a/foo.txt
+++ b/foo.txt
@@ -1,3 +1,3 @@
 alpha
-beta
+BETA
 gamma
";
        let ops = parse_patch(diff).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                let res = apply_hunks_to_text(path, "alpha\nbeta\ngamma\n", hunks).unwrap();
                assert_eq!(res, "alpha\nBETA\ngamma\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }
    }

    #[test]
    fn unified_diff_handles_removed_double_dash_lines_and_preserves_crlf() {
        let diff = "\
--- a/query.sql
+++ b/query.sql
@@ -1,3 +1,3 @@
 SELECT 1;
--- old comment
+-- new comment
 SELECT 2;
";
        let ops = parse_patch(diff).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                let crlf_orig = "SELECT 1;\r\n-- old comment\r\nSELECT 2;\r\n";
                let res = apply_hunks_to_text(path, crlf_orig, hunks).unwrap();
                assert_eq!(res, "SELECT 1;\r\n-- new comment\r\nSELECT 2;\r\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }
    }

    #[test]
    fn patch_handles_begin_end_markers_in_hunks_diff_u_timestamps_and_no_trailing_nl() {
        // 1. Unified diff whose hunk text mentions `*** Begin Patch` must still parse as unified.
        let unified_with_marker = "\
--- a/doc.md
+++ b/doc.md
@@ -1,2 +1,2 @@
-old line
+Use *** Begin Patch for structured patches
 footer
";
        let ops = parse_patch(unified_with_marker).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                // Also verify missing trailing newline is preserved.
                let res = apply_hunks_to_text(path, "old line\nfooter", hunks).unwrap();
                assert_eq!(res, "Use *** Begin Patch for structured patches\nfooter");
            }
            other => panic!("expected Update, got {other:?}"),
        }

        // 2. Context line `" *** End Patch"` inside structured patch must not truncate the hunk.
        let structured_with_context = "\
*** Begin Patch
*** Update File: parser.rs
@@
 *** End Patch
-old();
+new();
*** End Patch
";
        let ops = parse_patch(structured_with_context).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                let res = apply_hunks_to_text(path, "*** End Patch\nold();\n", hunks).unwrap();
                assert_eq!(res, "*** End Patch\nnew();\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }

        // 3. `diff -u` headers with `\t<timestamp>` on `/dev/null` must classify as Add/Delete.
        let diff_u_add = "\
--- /dev/null\t1970-01-01 00:00:00 +0000
+++ b/created.txt\t2026-12-26 12:00:00 +0000
@@ -0,0 +1 @@
+hello
";
        let ops = parse_patch(diff_u_add).unwrap();
        assert!(matches!(&ops[0], PatchOp::Add { path, content } if path == "created.txt" && content == "hello\n"));
    }

    #[test]
    fn apply_patch_preserves_trailing_blank_lines_and_ignores_blank_separators_after_counted_hunks() {
        // 1. Editing a file ending with a trailing blank line must preserve that blank line.
        let patch = "\
--- a/f.txt
+++ b/f.txt
@@ -1,2 +1,2 @@
-alpha
+ALPHA
 beta

";
        let ops = parse_patch(patch).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                // Also verifies trailing blank line after completed counted hunk does not fail match.
                let res = apply_hunks_to_text(path, "alpha\nbeta\n\n", hunks).unwrap();
                assert_eq!(res, "ALPHA\nbeta\n\n");
                let res_single = apply_hunks_to_text(path, "alpha\nbeta\n", hunks).unwrap();
                assert_eq!(res_single, "ALPHA\nbeta\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }

        // 2. Multi-file unified diff with blank line separating files must parse cleanly.
        let multi = "\
--- a/one.txt
+++ b/one.txt
@@ -1,2 +1,2 @@
-old1
+new1
 keep1

--- a/two.txt
+++ b/two.txt
@@ -1,2 +1,2 @@
-old2
+new2
 keep2
";
        let ops = parse_patch(multi).unwrap();
        assert_eq!(ops.len(), 2);
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                assert_eq!(apply_hunks_to_text(path, "old1\nkeep1\n", hunks).unwrap(), "new1\nkeep1\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }
        match &ops[1] {
            PatchOp::Update { path, hunks, .. } => {
                assert_eq!(apply_hunks_to_text(path, "old2\nkeep2\n", hunks).unwrap(), "new2\nkeep2\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }
    }

    #[test]
    fn unified_diff_pure_insertion_hunks_respect_old_start_line_numbers() {
        // Zero-context unified diff (`git diff -U0`) inserting a header at BOF (`-0,0`)
        // and another line after line 2 (`-2,0`).
        let patch = "\
--- a/f.txt
+++ b/f.txt
@@ -0,0 +1,1 @@
+HEADER
@@ -2,0 +4,1 @@
+MIDDLE
";
        let ops = parse_patch(patch).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                let res = apply_hunks_to_text(path, "a\nb\nc\n", hunks).unwrap();
                assert_eq!(res, "HEADER\na\nb\nMIDDLE\nc\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }
    }

    #[test]
    fn unified_diff_non_empty_hunk_respects_old_start_when_boilerplate_repeats() {
        let original = "\
fn a() {
    let x = 1;
    return x;
}
fn b() {
    let x = 1;
    return x;
}
";
        // Targets the second block (lines 6-7), NOT the identical first block (lines 2-3).
        let patch = "\
--- a/f.rs
+++ b/f.rs
@@ -6,2 +6,2 @@
-    let x = 1;
+    let x = 2;
     return x;
";
        let ops = parse_patch(patch).unwrap();
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                let res = apply_hunks_to_text(path, original, hunks).unwrap();
                assert_eq!(
                    res,
                    "\
fn a() {
    let x = 1;
    return x;
}
fn b() {
    let x = 2;
    return x;
}
"
                );
            }
            other => panic!("expected Update, got {other:?}"),
        }
    }

    #[test]
    fn unified_diff_without_hunks_or_rename_is_rejected() {
        let hunkless = "\
--- a/f.rs
+++ b/f.rs
Binary files a/f.rs and b/f.rs differ
";
        let err = parse_patch(hunkless).expect_err("hunkless unified diff update must be rejected");
        assert!(err.to_string().contains("no hunks"), "{err}");
    }

    #[test]
    fn structured_patch_parses_unified_hunk_line_numbers_and_trailing_anchor() {
        // Pure insertion with unified `@@ -2,0 +3,1 @@` must insert after line 2, not at EOF.
        let ins_patch = "\
*** Begin Patch
*** Update File: f.txt
@@ -2,0 +3,1 @@
+INSERTED
*** End Patch
";
        let ops = parse_patch(ins_patch).unwrap();
        match &ops[0] {
            PatchOp::Update { path, hunks, .. } => {
                assert_eq!(hunks[0].old_start, Some(2));
                assert_eq!(hunks[0].header, None);
                let res = apply_hunks_to_text(path, "a\nb\nc\n", hunks).unwrap();
                assert_eq!(res, "a\nb\nINSERTED\nc\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }

        // Unified hunk with trailing context anchor preserves both `old_start` and header.
        let original = "fn a() {\n    let x = 1;\n}\nfn b() {\n    let x = 1;\n}\n";
        let repl_patch = "\
*** Begin Patch
*** Update File: f.rs
@@ -5,1 +5,1 @@ fn b()
-    let x = 1;
+    let x = 2;
*** End Patch
";
        let ops2 = parse_patch(repl_patch).unwrap();
        match &ops2[0] {
            PatchOp::Update { path, hunks, .. } => {
                assert_eq!(hunks[0].old_start, Some(5));
                assert_eq!(hunks[0].header.as_deref(), Some("fn b()"));
                let res = apply_hunks_to_text(path, original, hunks).unwrap();
                assert_eq!(res, "fn a() {\n    let x = 1;\n}\nfn b() {\n    let x = 2;\n}\n");
            }
            other => panic!("expected Update, got {other:?}"),
        }
    }
}
