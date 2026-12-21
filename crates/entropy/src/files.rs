//! Fast `.gitignore`-respecting workspace file indexing and fuzzy path matching for `@file` mentions.

use std::path::Path;

use ignore::WalkBuilder;

const MAX_INDEXED_FILES: usize = 5_000;

/// Walks `root` respecting `.gitignore` and returns sorted relative file paths (forward slashes).
pub fn index_workspace_files(root: &Path) -> Vec<String> {
    index_workspace_files_with_rules(root, &crate::path_rules::PathBoundaryRules::default())
}

/// Walks `root` respecting `.gitignore` and [`crate::path_rules::PathBoundaryRules::hidden_paths`],
/// returning sorted relative file paths (forward slashes).
pub fn index_workspace_files_with_rules(
    root: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Vec<String> {
    let mut files = Vec::new();
    let hidden_rules = path_rules.clone();
    let roots = vec![root.to_path_buf()];
    let walker = WalkBuilder::new(root)
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .filter_entry(move |e| {
            if e.depth() == 0 {
                return true;
            }
            let name = e.file_name().to_string_lossy();
            if matches!(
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
            ) {
                return false;
            }
            if !hidden_rules.hidden_paths.is_empty()
                && e.file_type().is_some_and(|ft| ft.is_dir())
                && hidden_rules.is_hidden_dir(e.path(), &roots)
            {
                return false;
            }
            true
        })
        .build();

    let roots = vec![root.to_path_buf()];
    for entry in walker.flatten() {
        if files.len() >= MAX_INDEXED_FILES {
            break;
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        if !path_rules.hidden_paths.is_empty() && path_rules.is_hidden(entry.path(), &roots) {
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

    #[test]
    fn index_workspace_files_with_rules_excludes_hidden_paths() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-files-hidden-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join("secrets")).unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join(".env"), "SECRET=1\n").unwrap();
        std::fs::write(dir.join("secrets/api.key"), "k\n").unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();

        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into(), "secrets/".into()],
            vec![],
        );
        let indexed = index_workspace_files_with_rules(&dir, &rules);
        assert_eq!(indexed, vec!["src/main.rs".to_string()]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
