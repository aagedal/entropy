//! Fast `.gitignore`-respecting workspace file indexing and fuzzy path matching for `@file` mentions.

use std::path::Path;

use ignore::WalkBuilder;

const MAX_INDEXED_FILES: usize = 5_000;

/// Walks `root` respecting `.gitignore` and returns sorted relative file paths (forward slashes).
pub fn index_workspace_files(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let walker = WalkBuilder::new(root)
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            let name = e.file_name().to_string_lossy();
            !matches!(
                name.as_ref(),
                ".git"
                    | "target"
                    | "node_modules"
                    | "DerivedData"
                    | ".build"
                    | ".venv"
                    | "venv"
                    | "__pycache__"
                    | ".next"
                    | "dist"
                    | "build"
                    | ".cache"
                    | "vendor"
            )
        })
        .build();

    for entry in walker.flatten() {
        if files.len() >= MAX_INDEXED_FILES {
            break;
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        if let Ok(rel) = entry.path().strip_prefix(root) {
            let s = rel.to_string_lossy().replace('\\', "/");
            if !s.is_empty() {
                files.push(s);
            }
        }
    }
    files.sort();
    files
}

/// Scores and returns up to `limit` paths from `files` matching `query` (prefix > filename > substring > subsequence).
pub fn match_files(files: &[String], query: &str, limit: usize) -> Vec<String> {
    if limit == 0 {
        return Vec::new();
    }
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return files.iter().take(limit).cloned().collect();
    }

    let mut scored: Vec<(u8, usize, &str)> = Vec::new();
    // Reuse a single scratch buffer across all paths to avoid thousands of per-keystroke allocations.
    let mut lower = String::with_capacity(128);
    for path in files {
        lower.clear();
        lower.push_str(path);
        lower.make_ascii_lowercase();
        let file_name = lower.rsplit('/').next().unwrap_or(&lower);
        let rank = if file_name.starts_with(&q) {
            0
        } else if lower.starts_with(&q) {
            1
        } else if file_name.contains(&q) {
            2
        } else if lower.contains(&q) {
            3
        } else if is_subsequence(&q, &lower) {
            4
        } else {
            continue;
        };
        scored.push((rank, path.len(), path.as_str()));
    }

    if scored.len() > limit {
        scored.select_nth_unstable_by_key(limit, |&(rank, len, path)| (rank, len, path));
        scored.truncate(limit);
    }
    scored.sort_unstable_by_key(|&(rank, len, path)| (rank, len, path));
    scored
        .into_iter()
        .map(|(_, _, p)| p.to_string())
        .collect()
}

fn is_subsequence(needle: &str, haystack: &str) -> bool {
    let mut h = haystack.chars();
    for nc in needle.chars() {
        if !h.any(|hc| hc == nc) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_filename_prefix_above_substring_and_subsequence() {
        let files = vec![
            "crates/entropy/src/context.rs".to_string(),
            "crates/entropy-tui/src/connect.rs".to_string(),
            "crates/entropy/src/chat.rs".to_string(),
            "README.md".to_string(),
        ];
        let m = match_files(&files, "con", 5);
        assert_eq!(m[0], "crates/entropy/src/context.rs");
        assert_eq!(m[1], "crates/entropy-tui/src/connect.rs");

        let fuzzy = match_files(&files, "etui", 5);
        assert!(fuzzy.iter().any(|p| p == "crates/entropy-tui/src/connect.rs"));
    }
}
