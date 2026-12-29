//! Special `@` context mention expansion (`@diff`, `@staged`, `@problems`, `@git:<ref>`,
//! and inline file line-range pinning `@path/to/file#start-end` / `@path/to/file#line`).
//!
//! Shared between the standalone Entropy TUI, ACP, RPC, headless mode, and host embedders
//! (such as Agent Superviser) so every frontend uses identical git-ref sanitization, hardened
//! git flags, workspace path containment, bounded reads, and LSP diagnostic formatting.

use std::collections::HashSet;
use std::io::Read as _;
use std::path::{Component, Path};
use std::time::{Duration, Instant};

use crate::lsp::LspManager;
use crate::tools::{clip, clip_inline};

const MAX_AT_MENTION_BLOCK_CHARS: usize = 10_000;
const MAX_AT_MENTION_TOTAL_CHARS: usize = 16_000;
const MAX_AT_MENTION_GIT_STDOUT_BYTES: u64 = 512 * 1024;
const MAX_AT_MENTION_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_AT_MENTION_SLICE_LINES: usize = 500;
const MAX_AT_MENTION_LINE_CHARS: usize = 1_000;
const AT_MENTION_GIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Validates a user-supplied `@git:<ref>` revision string against git option injection.
pub fn is_safe_git_ref(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= 128
        && !raw.starts_with('-')
        && !raw.contains("..")
        && raw.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'.' | b'_' | b'/' | b'~' | b'^' | b'@' | b'-')
        })
}

fn run_bounded_git_cmd(workspace_root: &Path, args: &[&str]) -> Option<String> {
    let filter_args = crate::checkpoint::collect_git_filter_override_args(workspace_root).ok()?;
    let mut cmd = std::process::Command::new("git");
    crate::git::apply_hardened_git_config(&mut cmd);
    if !filter_args.is_empty() {
        cmd.args(&filter_args);
    }
    cmd.args(args)
        .current_dir(workspace_root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    let mut child = cmd.spawn().ok()?;
    let stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || -> (Vec<u8>, bool) {
        let mut buf = Vec::new();
        let _ = stdout
            .take(MAX_AT_MENTION_GIT_STDOUT_BYTES.saturating_add(1))
            .read_to_end(&mut buf);
        let truncated = (buf.len() as u64) > MAX_AT_MENTION_GIT_STDOUT_BYTES;
        if truncated {
            buf.truncate(MAX_AT_MENTION_GIT_STDOUT_BYTES as usize);
        }
        (buf, truncated)
    });
    let deadline = Instant::now() + AT_MENTION_GIT_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    crate::tools::kill_process_group(Some(child.id()));
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(
                    Duration::from_millis(15).min(deadline.saturating_duration_since(now)),
                );
            }
            Err(_) => {
                crate::tools::kill_process_group(Some(child.id()));
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let (bytes, truncated) = reader.join().ok()?;
    if !truncated && !status.is_some_and(|st| st.success()) {
        return None;
    }
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Some("(empty)".to_string());
    }
    Some(trimmed.to_string())
}

/// Fast zero-subprocess check for whether `text` contains any special context mention
/// (`@diff`, `@staged`, `@problems`, `@git:<ref>`).
fn trim_mention_token(raw_tok: &str) -> &str {
    raw_tok
        .trim_start_matches(['(', '[', '"', '\'', '`'])
        .trim_end_matches(['.', ',', ';', ':', ')', ']', '?', '!', '"', '\'', '`'])
}

fn strip_git_mention_prefix(rest: &str) -> Option<&str> {
    let (prefix, suffix) = rest.split_once(':')?;
    if prefix.eq_ignore_ascii_case("git") {
        Some(suffix)
    } else {
        None
    }
}

/// Parses an inline file line-range pin from the text after `@`, e.g.:
/// - `src/auth.rs#20-45` -> `("src/auth.rs", 20, Some(45))`
/// - `src/auth.rs#L20-L45` -> `("src/auth.rs", 20, Some(45))`
/// - `src/auth.rs#20` -> `("src/auth.rs", 20, Some(20))`
/// - `src/auth.rs#20-` -> `("src/auth.rs", 20, None)` (from line 20 onward, bounded)
///
/// Rejects invalid/zero line numbers, inverted ranges (`end < start`), absolute paths,
/// and parent-directory traversal (`..`).
pub fn parse_file_range_mention(rest: &str) -> Option<(&str, usize, Option<usize>)> {
    let (raw_path, raw_range) = rest.rsplit_once('#')?;
    let path = raw_path.strip_prefix("./").unwrap_or(raw_path);
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') || path.contains('\0') {
        return None;
    }
    if Path::new(path).components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return None;
    }

    let parse_line_num = |s: &str| -> Option<usize> {
        let digits = s
            .strip_prefix('L')
            .or_else(|| s.strip_prefix('l'))
            .unwrap_or(s);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let n = digits.parse::<usize>().ok()?;
        (n >= 1).then_some(n)
    };

    if let Some((start_s, end_s)) = raw_range.split_once('-') {
        let start = parse_line_num(start_s)?;
        if end_s.is_empty() {
            Some((path, start, None))
        } else {
            let end = parse_line_num(end_s)?;
            if end < start {
                return None;
            }
            Some((path, start, Some(end)))
        }
    } else {
        let line = parse_line_num(raw_range)?;
        Some((path, line, Some(line)))
    }
}

fn read_bounded_file_slice(
    workspace_root: &Path,
    rel_path: &str,
    start_line: usize,
    end_line: Option<usize>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Option<(String, String)> {
    let canon_root = std::fs::canonicalize(workspace_root).ok()?;
    let joined = workspace_root.join(rel_path);

    // Check hidden rules on both the unresolved workspace path and the canonical path so
    // symlinks cannot bypass `hidden_paths`.
    let roots = [canon_root.clone(), workspace_root.to_path_buf()];
    if path_rules.is_hidden(&joined, &roots) {
        return None;
    }

    let canon_file = std::fs::canonicalize(&joined).ok()?;
    if !canon_file.starts_with(&canon_root) {
        return None;
    }
    if path_rules.is_hidden(&canon_file, &roots) {
        return None;
    }

    let file = crate::fs_util::open_regular_file_nonblocking(&canon_file, true).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_AT_MENTION_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    let truncated_file = (bytes.len() as u64) > MAX_AT_MENTION_FILE_BYTES;
    if truncated_file {
        bytes.truncate(MAX_AT_MENTION_FILE_BYTES as usize);
    }

    // Reject binary files (NUL byte in first 8 KiB).
    let probe_len = bytes.len().min(8_192);
    if bytes[..probe_len].contains(&0) {
        return None;
    }

    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();
    if total_lines == 0 {
        let label = format!("@{rel_path}#{start_line} (empty file)");
        return Some((label, "(empty file)".into()));
    }
    // When the file exceeds the read cap, `total_lines` only counts the bytes actually read.
    let of_lines = if truncated_file {
        format!("of {total_lines}+ lines; read capped at 2 MiB")
    } else {
        format!("of {total_lines} lines")
    };
    if start_line > total_lines {
        let label = format!("@{rel_path}#{start_line} ({of_lines})");
        let detail = if truncated_file {
            format!(
                "(requested start line {start_line} is beyond the first {total_lines} lines read; file truncated at 2 MiB)"
            )
        } else {
            format!("(requested start line {start_line} exceeds file length {total_lines})")
        };
        return Some((label, detail));
    }

    let requested_end = end_line.unwrap_or(total_lines).min(total_lines);
    let capped_end = requested_end.min(start_line.saturating_add(MAX_AT_MENTION_SLICE_LINES - 1));
    let mut body = String::new();
    for (idx, line) in lines[(start_line - 1)..capped_end].iter().enumerate() {
        let line_no = start_line + idx;
        if idx > 0 {
            body.push('\n');
        }
        let content = if line.len() <= MAX_AT_MENTION_LINE_CHARS {
            std::borrow::Cow::Borrowed(*line)
        } else {
            std::borrow::Cow::Owned(clip_inline(line, MAX_AT_MENTION_LINE_CHARS))
        };
        body.push_str(&format!("{line_no}: {content}"));
    }
    if capped_end < requested_end {
        body.push_str(&format!(
            "\n… [capped at {MAX_AT_MENTION_SLICE_LINES} lines; lines {}-{} omitted]",
            capped_end + 1,
            requested_end
        ));
    }

    let range_label = if start_line == capped_end {
        format!("@{rel_path}#{start_line} ({of_lines})")
    } else {
        format!("@{rel_path}#{start_line}-{capped_end} ({of_lines})")
    };
    Some((range_label, clip(&body, MAX_AT_MENTION_BLOCK_CHARS)))
}

pub fn has_special_at_mentions(text: &str) -> bool {
    if !text.contains('@') {
        return false;
    }
    for raw_tok in text.split_whitespace() {
        let tok = trim_mention_token(raw_tok);
        let Some(rest) = tok.strip_prefix('@') else {
            continue;
        };
        let lower = rest.to_ascii_lowercase();
        if matches!(lower.as_str(), "diff" | "staged" | "problems") {
            return true;
        }
        if let Some(git_ref) = strip_git_mention_prefix(rest)
            && is_safe_git_ref(git_ref)
        {
            return true;
        }
        if parse_file_range_mention(rest).is_some() {
            return true;
        }
    }
    false
}

/// Maximum number of distinct special `@` mentions expanded per prompt (bounds `git` subprocesses).
const MAX_AT_MENTIONS: usize = 8;

/// Expands special `@` context mentions (`@diff`, `@staged`, `@problems`, `@git:<ref>`, and
/// inline file line-range pins `@path#start-end` / `@path#line`) in a submitted user prompt into
/// bounded `<context source="...">` blocks. Returns `text` unchanged with zero subprocesses when
/// no special mentions are present.
pub fn expand_special_at_mentions(
    text: &str,
    workspace_root: &Path,
    lsp: Option<&LspManager>,
) -> String {
    expand_special_at_mentions_with_rules(
        text,
        workspace_root,
        lsp,
        &crate::path_rules::PathBoundaryRules::default(),
    )
}

/// Variant of [`expand_special_at_mentions`] that enforces `path_rules.hidden_paths` across
/// `@diff`, `@staged`, `@git:<ref>`, `@problems`, and `@file#start-end` slices.
pub fn expand_special_at_mentions_with_rules(
    text: &str,
    workspace_root: &Path,
    lsp: Option<&LspManager>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> String {
    expand_special_at_mentions_with_rules_and_masker(text, workspace_root, lsp, path_rules, None)
}

/// Variant of [`expand_special_at_mentions_with_rules`] that also scrubs expanded `<context>`
/// blocks through `masker` so configured provider keys and secret env values are never injected
/// unmasked into persisted transcripts or upstream requests.
pub fn expand_special_at_mentions_with_rules_and_masker(
    text: &str,
    workspace_root: &Path,
    lsp: Option<&LspManager>,
    path_rules: &crate::path_rules::PathBoundaryRules,
    masker: Option<&crate::secrets::SecretMasker>,
) -> String {
    if !has_special_at_mentions(text) {
        return text.to_string();
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut total_chars = 0usize;

    // Resolve git repo-relative prefix lazily only if a git mention is actually expanded so
    // `@file#start-end` and `@problems` incur zero git subprocesses.
    let mut ws_prefix_loaded = false;
    let mut ws_prefix: Option<String> = None;
    let mut get_ws_prefix = || -> Option<String> {
        if !ws_prefix_loaded {
            ws_prefix_loaded = true;
            if !path_rules.hidden_paths.is_empty() {
                ws_prefix = run_bounded_git_cmd(workspace_root, &["rev-parse", "--show-toplevel"])
                    .filter(|root| root != "(empty)")
                    .and_then(|root| {
                        crate::git::workspace_repo_rel_prefix(workspace_root, Path::new(&root))
                    });
            }
        }
        ws_prefix.clone()
    };

    for raw_tok in text.split_whitespace() {
        if blocks.len() >= MAX_AT_MENTIONS {
            break;
        }
        let tok = trim_mention_token(raw_tok);
        let Some(rest) = tok.strip_prefix('@') else {
            continue;
        };
        if rest.is_empty() {
            continue;
        }
        let lower = rest.to_ascii_lowercase();
        let entry: Option<(String, String)> = if lower == "diff" {
            if !seen.insert("diff".into()) {
                continue;
            }
            let prefix = get_ws_prefix();
            let body = run_bounded_git_cmd(
                workspace_root,
                &["diff", "--no-ext-diff", "--no-textconv", "--no-color"],
            )
            .map(|d| {
                let filtered = crate::git::filter_git_diff_hidden_paths_with_prefix(
                    &d,
                    path_rules,
                    prefix.as_deref(),
                );
                clip(&filtered, MAX_AT_MENTION_BLOCK_CHARS)
            })
            .unwrap_or_else(|| "(git diff unavailable)".into());
            Some(("@diff (git diff)".into(), body))
        } else if lower == "staged" {
            if !seen.insert("staged".into()) {
                continue;
            }
            let prefix = get_ws_prefix();
            let body = run_bounded_git_cmd(
                workspace_root,
                &["diff", "--cached", "--no-ext-diff", "--no-textconv", "--no-color"],
            )
            .map(|d| {
                let filtered = crate::git::filter_git_diff_hidden_paths_with_prefix(
                    &d,
                    path_rules,
                    prefix.as_deref(),
                );
                clip(&filtered, MAX_AT_MENTION_BLOCK_CHARS)
            })
            .unwrap_or_else(|| "(git diff --cached unavailable)".into());
            Some(("@staged (git diff --cached)".into(), body))
        } else if lower == "problems" {
            if !seen.insert("problems".into()) {
                continue;
            }
            let body = lsp
                .and_then(|mgr| mgr.cached_diagnostics_summary_with_rules(path_rules))
                .unwrap_or_else(|| "(no cached LSP errors/warnings)".into());
            Some((
                "@problems (LSP diagnostics)".into(),
                clip(&body, MAX_AT_MENTION_BLOCK_CHARS),
            ))
        } else if let Some(git_ref) = strip_git_mention_prefix(rest) {
            if !is_safe_git_ref(git_ref) {
                continue;
            }
            let key = format!("git:{git_ref}");
            if !seen.insert(key) {
                continue;
            }
            let prefix = get_ws_prefix();
            let commit_spec = format!("{git_ref}^{{commit}}");
            let resolved_commit = run_bounded_git_cmd(
                workspace_root,
                &["rev-parse", "--verify", "--quiet", &commit_spec],
            )
            .filter(|oid| oid != "(empty)" && oid.bytes().all(|b| b.is_ascii_hexdigit()));
            let body = resolved_commit
                .and_then(|commit_oid| {
                    run_bounded_git_cmd(
                        workspace_root,
                        &[
                            "show",
                            "--no-ext-diff",
                            "--no-textconv",
                            "--no-color",
                            "--stat=10000,10000",
                            "--patch",
                            "--first-parent",
                            "-m",
                            &commit_oid,
                            "--",
                        ],
                    )
                })
                .map(|d| {
                    let filtered = crate::git::filter_git_diff_hidden_paths_with_prefix(
                        &d,
                        path_rules,
                        prefix.as_deref(),
                    );
                    clip(&filtered, MAX_AT_MENTION_BLOCK_CHARS)
                })
                .unwrap_or_else(|| format!("(git show {git_ref} unavailable)"));
            Some((format!("@git:{git_ref}"), body))
        } else if let Some((rel_path, start, end)) = parse_file_range_mention(rest) {
            let key = format!(
                "file:{rel_path}#{start}-{}",
                end.map_or_else(|| "eof".to_string(), |e| e.to_string())
            );
            if !seen.insert(key) {
                continue;
            }
            read_bounded_file_slice(workspace_root, rel_path, start, end, path_rules)
        } else {
            None
        };

        if let Some((label, body)) = entry {
            let masked_body: std::borrow::Cow<'_, str> = match masker {
                Some(m) if !m.is_empty() => m.mask(&body),
                _ => std::borrow::Cow::Borrowed(body.as_str()),
            };
            let rem = MAX_AT_MENTION_TOTAL_CHARS.saturating_sub(total_chars);
            if rem < 128 {
                break;
            }
            let clipped = clip(&masked_body, rem);
            total_chars = total_chars.saturating_add(clipped.chars().count());
            blocks.push((label, clipped));
        }
    }

    if blocks.is_empty() {
        return text.to_string();
    }
    let mut out = text.to_string();
    for (label, body) in blocks {
        out.push_str(&format!(
            "\n\n<context source=\"{label}\">\n{body}\n</context>"
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_git_option_injection_and_expands_problems() {
        assert!(!is_safe_git_ref("--exec=id"));
        assert!(!is_safe_git_ref("HEAD..main"));
        assert!(is_safe_git_ref("HEAD~1"));
        assert!(is_safe_git_ref("main"));
        assert!(!has_special_at_mentions("Inspect @git:--exec=id"));
        assert!(has_special_at_mentions("Review @diff and @staged."));

        let dir = std::env::temp_dir();
        assert_eq!(
            expand_special_at_mentions("Inspect @git:--exec=id", &dir, None),
            "Inspect @git:--exec=id"
        );
        let expanded = expand_special_at_mentions("Fix @problems please", &dir, None);
        assert!(expanded.contains("<context source=\"@problems (LSP diagnostics)\">"));
    }

    #[test]
    fn expand_diff_filters_hidden_paths_before_clipping_large_output() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-mentions-clip-hidden-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .args(args)
                .current_dir(&dir)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        git(&["init"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "user.email", "test@example.com"]);
        std::fs::write(dir.join("a_big.txt"), "base\n").unwrap();
        std::fs::write(dir.join("z_secret.env"), "EMPTY=0\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "init"]);

        let big_body: String = (0..600).map(|i| format!("public line {i:04} padding\n")).collect();
        std::fs::write(dir.join("a_big.txt"), &big_body).unwrap();
        let secret_body: String = (0..120)
            .map(|i| format!("SECRET_TOKEN_{i:03}=super_secret_value\n"))
            .collect();
        std::fs::write(dir.join("z_secret.env"), &secret_body).unwrap();

        let rules = crate::path_rules::PathBoundaryRules::new(vec!["*.env".into()], vec![]);
        let expanded = expand_special_at_mentions_with_rules("Check @diff", &dir, None, &rules);
        assert!(
            !expanded.contains("SECRET_TOKEN_") && !expanded.contains("super_secret_value"),
            "hidden file tail leaked past clip(): {expanded}"
        );
        assert!(expanded.contains("a_big.txt"), "{expanded}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn expand_at_mentions_enforces_hidden_paths_under_mnemonic_noprefix_merge_and_blob() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-mentions-hardened-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(&dir)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };
        git(&["init", "-b", "main"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "user.email", "test@example.com"]);
        std::fs::create_dir_all(dir.join("my secrets")).unwrap();
        std::fs::write(dir.join("app.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir.join(".env"), "BASE=1\n").unwrap();
        std::fs::write(dir.join("my secrets/.env"), "SPACE_BASE=1\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "base"]);

        // Create a merge commit touching both `.env` and `app.rs`.
        git(&["checkout", "-b", "feat"]);
        std::fs::write(dir.join(".env"), "MERGE_SECRET=top_secret_feat\n").unwrap();
        std::fs::write(dir.join("app.rs"), "fn main() { println!(\"feat\"); }\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "feat"]);

        git(&["checkout", "main"]);
        std::fs::write(dir.join("other.rs"), "pub fn other() {}\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "main change"]);

        git(&["merge", "--no-ff", "feat", "-m", "merge feat"]);

        let blob_oid = git(&["rev-parse", "HEAD:.env"]);
        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into(), "my secrets/**".into()],
            vec![],
        );

        // 1. Enable diff.mnemonicPrefix=true and check `@diff`, `@staged`, `@git:HEAD`, `@git:<blob>`.
        git(&["config", "diff.mnemonicPrefix", "true"]);
        std::fs::write(dir.join(".env"), "UNSTAGED_SECRET=should_hide_1\n").unwrap();
        std::fs::write(dir.join("app.rs"), "fn main() { /* unstaged */ }\n").unwrap();
        let diff_mnem = expand_special_at_mentions_with_rules("Check @diff", &dir, None, &rules);
        assert!(
            !diff_mnem.contains("UNSTAGED_SECRET") && !diff_mnem.contains("should_hide_1"),
            "diff.mnemonicPrefix bypassed hidden_paths: {diff_mnem}"
        );
        assert!(diff_mnem.contains("app.rs"), "{diff_mnem}");

        // 2. Enable diff.noprefix=true with space in hidden path and check `@staged`.
        git(&["config", "diff.mnemonicPrefix", "false"]);
        git(&["config", "diff.noprefix", "true"]);
        std::fs::write(
            dir.join("my secrets/.env"),
            "SPACED_SECRET=should_hide_2\n",
        )
        .unwrap();
        git(&["add", "my secrets/.env", "app.rs"]);
        let staged_np = expand_special_at_mentions_with_rules("Check @staged", &dir, None, &rules);
        assert!(
            !staged_np.contains("SPACED_SECRET") && !staged_np.contains("should_hide_2"),
            "diff.noprefix bypassed hidden_paths on spaced path: {staged_np}"
        );
        assert!(staged_np.contains("app.rs"), "{staged_np}");

        // 3. `@git:HEAD` on a merge commit must still filter hidden `.env` changes.
        let show_merge =
            expand_special_at_mentions_with_rules("Inspect @git:HEAD", &dir, None, &rules);
        assert!(
            !show_merge.contains("MERGE_SECRET") && !show_merge.contains("top_secret_feat"),
            "merge commit @git:HEAD leaked hidden `.env`: {show_merge}"
        );
        assert!(show_merge.contains("app.rs"), "{show_merge}");

        // 4. `@git:<blob_oid>` must NOT dump raw blob contents of a hidden file.
        let show_blob = expand_special_at_mentions_with_rules(
            &format!("Inspect @git:{blob_oid}"),
            &dir,
            None,
            &rules,
        );
        assert!(
            !show_blob.contains("MERGE_SECRET") && !show_blob.contains("top_secret_feat"),
            "blob OID @git:<sha> leaked hidden `.env`: {show_blob}"
        );
        assert!(show_blob.contains("unavailable"), "{show_blob}");

        // 5. Deeply nested hidden paths (>80 cols) must not bypass `--stat` filtering via `.../`
        // path abbreviation when using a directory-prefix `hidden_paths` rule.
        let deep_rules = crate::path_rules::PathBoundaryRules::new(
            vec!["services/very-long-billing-service-name/production/".into()],
            vec![],
        );
        let deep_rel =
            "services/very-long-billing-service-name/production/credentials/stripe_live_key.env";
        std::fs::create_dir_all(dir.join(deep_rel).parent().unwrap()).unwrap();
        std::fs::write(dir.join(deep_rel), "STRIPE_SECRET=sk_live_hidden\n").unwrap();
        std::fs::write(dir.join("visible.txt"), "hello visible\n").unwrap();
        git(&["add", deep_rel, "visible.txt"]);
        git(&["commit", "-m", "deep hidden file"]);
        let show_deep =
            expand_special_at_mentions_with_rules("Inspect @git:HEAD", &dir, None, &deep_rules);
        assert!(
            !show_deep.contains("stripe_live_key.env") && !show_deep.contains("sk_live_hidden"),
            "deep hidden path leaked through truncated --stat in @git:HEAD:\n{show_deep}"
        );
        assert!(show_deep.contains("visible.txt"), "{show_deep}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_and_expand_file_line_range_mentions_respects_bounds_and_hidden_paths() {
        assert_eq!(
            parse_file_range_mention("src/auth.rs#20-45"),
            Some(("src/auth.rs", 20, Some(45)))
        );
        assert_eq!(
            parse_file_range_mention("./src/auth.rs#L10-L12"),
            Some(("src/auth.rs", 10, Some(12)))
        );
        assert_eq!(
            parse_file_range_mention("src/auth.rs#7"),
            Some(("src/auth.rs", 7, Some(7)))
        );
        assert_eq!(
            parse_file_range_mention("src/auth.rs#7-"),
            Some(("src/auth.rs", 7, None))
        );
        assert_eq!(parse_file_range_mention("src/auth.rs"), None);
        assert_eq!(parse_file_range_mention("src/auth.rs#0-5"), None);
        assert_eq!(parse_file_range_mention("src/auth.rs#10-5"), None);
        assert_eq!(parse_file_range_mention("../secret.rs#1-5"), None);
        assert_eq!(parse_file_range_mention("/etc/passwd#1-5"), None);

        let dir = std::env::temp_dir().join(format!(
            "entropy-mentions-file-range-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let body: String = (1..=10).map(|i| format!("line_{i} = {i};\n")).collect();
        std::fs::write(dir.join("src/auth.rs"), &body).unwrap();
        std::fs::write(dir.join(".env"), "API_KEY=top_secret\n").unwrap();
        std::fs::write(dir.join("bin.dat"), b"abc\0def\n").unwrap();

        let rules = crate::path_rules::PathBoundaryRules::new(vec![".env".into()], vec![]);

        // Plain `@src/auth.rs` without line range stays untouched.
        assert!(!has_special_at_mentions("Inspect @src/auth.rs"));
        assert_eq!(
            expand_special_at_mentions_with_rules("Inspect @src/auth.rs", &dir, None, &rules),
            "Inspect @src/auth.rs"
        );

        // `@src/auth.rs#3-5` expands exact numbered slice.
        assert!(has_special_at_mentions("Check @src/auth.rs#3-5 please"));
        let expanded = expand_special_at_mentions_with_rules(
            "Check @src/auth.rs#3-5 and @src/auth.rs#L9.",
            &dir,
            None,
            &rules,
        );
        assert!(
            expanded.contains("<context source=\"@src/auth.rs#3-5 (of 10 lines)\">"),
            "{expanded}"
        );
        assert!(expanded.contains("3: line_3 = 3;\n4: line_4 = 4;\n5: line_5 = 5;"), "{expanded}");
        assert!(!expanded.contains("2: line_2"), "{expanded}");
        assert!(!expanded.contains("6: line_6"), "{expanded}");
        assert!(
            expanded.contains("<context source=\"@src/auth.rs#9 (of 10 lines)\">\n9: line_9 = 9;\n</context>"),
            "{expanded}"
        );

        // Hidden file and binary file must NOT expand.
        let hidden = expand_special_at_mentions_with_rules(
            "Leak @.env#1-5 and @bin.dat#1-2",
            &dir,
            None,
            &rules,
        );
        assert!(!hidden.contains("top_secret"), "{hidden}");
        assert!(!hidden.contains("<context"), "{hidden}");

        // Configured secrets inside non-hidden expanded slices must be masked when a SecretMasker
        // is provided.
        std::fs::write(
            dir.join("src/cfg.rs"),
            "const KEY: &str = \"sk-supersecretvalue1234567890\";\n",
        )
        .unwrap();
        let masker = crate::secrets::SecretMasker::from_provider_env(
            &[],
            &[("OPENAI_API_KEY", "sk-supersecretvalue1234567890")],
        );
        let masked = expand_special_at_mentions_with_rules_and_masker(
            "Inspect @src/cfg.rs#1-2",
            &dir,
            None,
            &rules,
            Some(&masker),
        );
        assert!(!masked.contains("sk-supersecretvalue1234567890"), "{masked}");
        assert!(masked.contains("REDACTED:"), "{masked}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
