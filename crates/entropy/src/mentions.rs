//! Special `@` context mention expansion (`@diff`, `@staged`, `@problems`, `@git:<ref>`).
//!
//! Shared between the standalone Entropy TUI, ACP, RPC, headless mode, and host embedders
//! (such as Agent Superviser) so every frontend uses identical git-ref sanitization, hardened
//! git flags, bounded stdout reads, and LSP diagnostic formatting.

use std::collections::HashSet;
use std::io::Read as _;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::lsp::LspManager;
use crate::tools::clip;

const MAX_AT_MENTION_BLOCK_CHARS: usize = 10_000;
const MAX_AT_MENTION_TOTAL_CHARS: usize = 16_000;
const MAX_AT_MENTION_GIT_STDOUT_BYTES: u64 = 512 * 1024;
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
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(
                    Duration::from_millis(15).min(deadline.saturating_duration_since(now)),
                );
            }
            Err(_) => {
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
    }
    false
}

/// Maximum number of distinct special `@` mentions expanded per prompt (bounds `git` subprocesses).
const MAX_AT_MENTIONS: usize = 8;

/// Expands special `@` context mentions (`@diff`, `@staged`, `@problems`, `@git:<ref>`) in a
/// submitted user prompt into bounded `<context source="...">` blocks. Returns `text` unchanged
/// with zero subprocesses when no special mentions are present.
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

/// Variant of [`expand_special_at_mentions`] that strips `path_rules.hidden_paths` from `@diff`,
/// `@staged`, `@git:<ref>`, and `@problems` output.
pub fn expand_special_at_mentions_with_rules(
    text: &str,
    workspace_root: &Path,
    lsp: Option<&LspManager>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> String {
    if !has_special_at_mentions(text) {
        return text.to_string();
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut total_chars = 0usize;

    let ws_prefix = if path_rules.hidden_paths.is_empty() {
        None
    } else {
        run_bounded_git_cmd(workspace_root, &["rev-parse", "--show-toplevel"])
            .filter(|root| root != "(empty)")
            .and_then(|root| crate::git::workspace_repo_rel_prefix(workspace_root, Path::new(&root)))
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
            let body = run_bounded_git_cmd(
                workspace_root,
                &["diff", "--no-ext-diff", "--no-textconv", "--no-color"],
            )
            .map(|d| {
                let filtered = crate::git::filter_git_diff_hidden_paths_with_prefix(
                    &d,
                    path_rules,
                    ws_prefix.as_deref(),
                );
                clip(&filtered, MAX_AT_MENTION_BLOCK_CHARS)
            })
            .unwrap_or_else(|| "(git diff unavailable)".into());
            Some(("@diff (git diff)".into(), body))
        } else if lower == "staged" {
            if !seen.insert("staged".into()) {
                continue;
            }
            let body = run_bounded_git_cmd(
                workspace_root,
                &["diff", "--cached", "--no-ext-diff", "--no-textconv", "--no-color"],
            )
            .map(|d| {
                let filtered = crate::git::filter_git_diff_hidden_paths_with_prefix(
                    &d,
                    path_rules,
                    ws_prefix.as_deref(),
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
                        ws_prefix.as_deref(),
                    );
                    clip(&filtered, MAX_AT_MENTION_BLOCK_CHARS)
                })
                .unwrap_or_else(|| format!("(git show {git_ref} unavailable)"));
            Some((format!("@git:{git_ref}"), body))
        } else {
            None
        };

        if let Some((label, body)) = entry {
            let rem = MAX_AT_MENTION_TOTAL_CHARS.saturating_sub(total_chars);
            if rem < 128 {
                break;
            }
            let clipped = clip(&body, rem);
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
}
