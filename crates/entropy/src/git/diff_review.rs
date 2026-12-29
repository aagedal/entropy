use std::path::Path;
use std::time::Duration;

use anyhow::bail;
use serde_json::Value;

use crate::engine::ModelEndpoint;

use super::cmd::{run_cmd, run_user_git_cmd, status_short, status_summary, untracked_files};
use super::worktree::repo_root_for;
use super::{
    CommitResult, GH_TIMEOUT, GIT_TIMEOUT, MAX_DIFF_CHARS, PR_CHECK_TIMEOUT, PrDraft,
    PullRequestInfo, PushResult, ReviewDiff, ReviewTarget,
};

fn is_allowed_working_diff_flag(arg: &str) -> bool {
    if matches!(
        arg,
        "--staged"
            | "--cached"
            | "--stat"
            | "--numstat"
            | "--shortstat"
            | "--name-only"
            | "--name-status"
            | "--summary"
            | "--patch"
            | "-p"
            | "-w"
            | "--ignore-all-space"
            | "-b"
            | "--ignore-space-change"
            | "--ignore-blank-lines"
            | "--word-diff"
            | "--minimal"
            | "--patience"
            | "--histogram"
    ) {
        return true;
    }
    if let Some(n) = arg.strip_prefix("-U") {
        return !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(n) = arg.strip_prefix("--unified=") {
        return !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Maximum number of untracked files rendered with full unified diff hunks in [`working_diff`].
const MAX_UNTRACKED_DIFF_FILES: usize = 32;
/// Maximum byte size of a single untracked file rendered in [`working_diff`].
const MAX_UNTRACKED_FILE_BYTES: usize = 64 * 1024;
/// Maximum cumulative bytes appended for untracked file diffs in [`working_diff`].
const MAX_UNTRACKED_TOTAL_BYTES: usize = 256 * 1024;

/// Formats a single untracked regular file (or symlink) as a git-style unified diff hunk without
/// touching the git index. Enforces containment under `canon_root` and detects binary files safely.
fn format_untracked_file_diff(repo_root: &Path, canon_root: &Path, rel_path: &str) -> Option<String> {
    use std::io::Read as _;

    let rel_norm = rel_path.replace('\\', "/");
    let full = crate::fs_util::join_git_rel_path(repo_root, rel_path);
    let sym_meta = std::fs::symlink_metadata(&full).ok()?;
    if sym_meta.file_type().is_symlink() {
        let target = std::fs::read_link(&full).ok()?;
        let target_str = target.to_string_lossy();
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 120000\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +1 @@\n+{target_str}\n\\ No newline at end of file\n"
        ));
    }
    if !sym_meta.is_file() {
        return None;
    }
    let canon_file = std::fs::canonicalize(&full).ok()?;
    if !canon_file.starts_with(canon_root) {
        return None;
    }
    let file = crate::fs_util::open_regular_file_nonblocking(&full, true).ok()?;
    let file_meta = file.metadata().ok()?;
    if file_meta.len() > MAX_UNTRACKED_FILE_BYTES as u64 {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +0,0 @@\n (untracked file is {} KiB; diff omitted)\n",
            file_meta.len().div_ceil(1024)
        ));
    }
    let mut bytes = Vec::with_capacity(file_meta.len() as usize);
    file.take(MAX_UNTRACKED_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > MAX_UNTRACKED_FILE_BYTES {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +0,0 @@\n (untracked file exceeds {} KiB; diff omitted)\n",
            MAX_UNTRACKED_FILE_BYTES / 1024
        ));
    }
    if bytes.is_empty() {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n"
        ));
    }
    let probe_len = bytes.len().min(8_192);
    if bytes[..probe_len].contains(&0) {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\nBinary files /dev/null and b/{rel_norm} differ\n"
        ));
    }
    let text = match std::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => {
            return Some(format!(
                "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\nBinary files /dev/null and b/{rel_norm} differ\n"
            ));
        }
    };
    let trailing_newline = text.ends_with('\n');
    let lines: Vec<&str> = text.lines().collect();
    let mut out = format!(
        "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +1,{} @@\n",
        lines.len()
    );
    for line in lines {
        out.push('+');
        out.push_str(line);
        out.push('\n');
    }
    if !trailing_newline {
        out.push_str("\\ No newline at end of file\n");
    }
    Some(out)
}

/// Returns the working tree unified diff (`git diff HEAD`, or with custom `extra_args`),
/// plus bounded unified diffs for untracked files when no custom args are passed.
pub async fn working_diff(dir: &Path, extra_args: &[String]) -> anyhow::Result<String> {
    let mut args: Vec<&str> = vec!["diff", "--no-ext-diff", "--no-textconv", "--no-color"];
    if extra_args.is_empty() {
        args.push("HEAD");
        args.push("--");
    } else {
        let mut after_double_dash = false;
        for a in extra_args {
            let s = a.as_str();
            if after_double_dash {
                args.push(s);
                continue;
            }
            if s == "--" {
                after_double_dash = true;
                args.push(s);
                continue;
            }
            if s.starts_with('-') && !is_allowed_working_diff_flag(s) {
                bail!("refusing unsupported or unsafe git diff flag `{s}`");
            }
            args.push(s);
        }
    }
    let out = run_cmd("git", &args, dir, Duration::from_secs(15)).await?;
    let mut diff = if out.status.success() {
        String::from_utf8_lossy(&out.stdout).into_owned()
    } else if extra_args.is_empty() {
        // Fallback for repos with no commits yet: combine unstaged + staged diff.
        let fallback = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "--no-color"],
            dir,
            Duration::from_secs(15),
        )
        .await?;
        if !fallback.status.success() {
            let stderr = String::from_utf8_lossy(&fallback.stderr).trim().to_string();
            bail!("git diff failed: {stderr}");
        }
        let mut combined = String::from_utf8_lossy(&fallback.stdout).into_owned();
        if let Ok(cached) = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--no-color"],
            dir,
            Duration::from_secs(15),
        )
        .await
            && cached.status.success()
        {
            let staged = String::from_utf8_lossy(&cached.stdout);
            if !staged.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&staged);
            }
        }
        combined
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git diff failed: {stderr}");
    };

    if extra_args.is_empty()
        && let Ok(untracked) = untracked_files(dir).await
        && !untracked.is_empty()
    {
        // Resolve repository root so `/diff` invoked from a subdirectory finds every untracked
        // file across the worktree accurately (preserving trailing spaces via `repo_root_for`).
        let repo_root = repo_root_for(dir).await.unwrap_or_else(|| dir.to_path_buf());
        let untracked_owned = untracked;
        let (untracked_chunks, omitted) = tokio::task::spawn_blocking(move || {
            let Ok(canon_root) = std::fs::canonicalize(&repo_root) else {
                return (Vec::new(), Vec::new());
            };
            let mut appended_bytes = 0usize;
            let mut chunks: Vec<String> = Vec::new();
            let mut omitted: Vec<String> = Vec::new();
            for (idx, rel) in untracked_owned.into_iter().enumerate() {
                if idx >= MAX_UNTRACKED_DIFF_FILES || appended_bytes >= MAX_UNTRACKED_TOTAL_BYTES {
                    omitted.push(rel);
                    continue;
                }
                if let Some(chunk) = format_untracked_file_diff(&repo_root, &canon_root, &rel) {
                    if appended_bytes > 0 && appended_bytes + chunk.len() > MAX_UNTRACKED_TOTAL_BYTES {
                        omitted.push(rel);
                        continue;
                    }
                    appended_bytes += chunk.len();
                    chunks.push(chunk);
                }
            }
            (chunks, omitted)
        })
        .await
        .unwrap_or_default();
        for chunk in untracked_chunks {
            if !diff.is_empty() && !diff.ends_with('\n') {
                diff.push('\n');
            }
            diff.push_str(&chunk);
        }
        if !omitted.is_empty() {
            if !diff.is_empty() && !diff.ends_with('\n') {
                diff.push('\n');
            }
            diff.push_str("\nAdditional untracked files (diff budget reached):\n");
            for rel in omitted {
                diff.push_str(&format!("  {rel}\n"));
            }
        }
    }
    Ok(diff)
}

async fn is_valid_git_ref(dir: &Path, candidate: &str) -> bool {
    if candidate.is_empty() || candidate.starts_with('-') {
        return false;
    }
    run_cmd(
        "git",
        &["rev-parse", "--verify", "--quiet", candidate],
        dir,
        Duration::from_secs(5),
    )
    .await
    .is_ok_and(|o| o.status.success())
}

/// Returns the POSIX-normalized relative prefix (with trailing `/`, e.g. `"sub/"`) when `dir` is a
/// strict subdirectory of its Git repository root, or `None` when `dir` is at the repo root.
pub(crate) fn workspace_repo_rel_prefix(dir: &Path, repo_root: &Path) -> Option<String> {
    let dir_canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let root_canon = std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let rel = dir_canon.strip_prefix(&root_canon).ok()?;
    let posix = rel.to_string_lossy().replace('\\', "/");
    let trimmed = posix.trim_matches('/');
    if trimmed.is_empty() {
        None
    } else {
        Some(format!("{trimmed}/"))
    }
}

pub(crate) fn is_hidden_git_rel_path(
    rel: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> bool {
    let cleaned = rel.trim().replace('\\', "/");
    let cleaned = cleaned.trim_start_matches("./");
    if cleaned.is_empty() {
        return false;
    }
    if rules
        .hidden_paths
        .iter()
        .any(|r| crate::path_rules::path_matches_rule(cleaned, r))
    {
        return true;
    }
    if let Some(prefix) = ws_prefix
        && let Some(sub_rel) = cleaned.strip_prefix(prefix)
        && !sub_rel.is_empty()
        && rules
            .hidden_paths
            .iter()
            .any(|r| crate::path_rules::path_matches_rule(sub_rel, r))
    {
        return true;
    }
    false
}

/// Extracts candidate repo-relative path(s) from a `git diff --stat` file line (the slice before
/// ` | `), handling quoted paths and rename forms (`a => b`, `dir/{old => new}/tail`).
fn extract_stat_line_paths(lhs: &str) -> Vec<String> {
    let trimmed = lhs.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    // Expand `prefix/{old => new}/suffix` rename syntax.
    if let (Some(open), Some(close)) = (trimmed.find('{'), trimmed.rfind('}'))
        && open < close
        && let Some((old_mid, new_mid)) = trimmed[open + 1..close].split_once(" => ")
    {
        let pre = &trimmed[..open];
        let suf = &trimmed[close + 1..];
        let mut out = Vec::new();
        for mid in [old_mid, new_mid] {
            let combined = format!("{pre}{mid}{suf}");
            let normalized = combined.replace("//", "/");
            let unescaped = crate::subagent::unescape_git_diff_path(normalized.trim());
            if !unescaped.is_empty() {
                out.push(unescaped);
            }
        }
        return out;
    }
    if let Some((left, right)) = trimmed.split_once(" => ") {
        return [left, right]
            .into_iter()
            .map(|p| crate::subagent::unescape_git_diff_path(p.trim()))
            .filter(|p| !p.is_empty())
            .collect();
    }
    let unescaped = crate::subagent::unescape_git_diff_path(trimmed);
    if unescaped.is_empty() {
        Vec::new()
    } else {
        vec![unescaped]
    }
}

/// Returns `true` for a `--stat` summary line (` 3 files changed, 5 insertions(+), 1 deletion(-)`).
/// Commit-message lines in `git show` output are indented by four spaces, so a line indented by
/// more than one space is never treated as a summary.
fn is_git_stat_summary_line(line: &str) -> bool {
    let body = line.trim_end_matches(['\n', '\r']);
    let rest = body.strip_prefix(' ').unwrap_or(body);
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    let after = &rest[digits..];
    let tail = after
        .strip_prefix(" files changed")
        .or_else(|| after.strip_prefix(" file changed"));
    tail.is_some_and(|t| t.is_empty() || t.starts_with(", "))
}

/// Strips file lines matching `rules.hidden_paths` from `git diff --stat` / `git show --stat`
/// output (and omits the aggregate summary line when any hidden file was suppressed so hidden
/// file counts and churn are not leaked).
pub(crate) fn filter_git_stat_hidden_paths(
    stat: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> String {
    if rules.hidden_paths.is_empty() || stat.is_empty() {
        return stat.to_string();
    }
    let mut kept = Vec::new();
    let mut suppressed = 0usize;
    for line in stat.split_inclusive('\n') {
        if let Some((lhs, _rhs)) = line.split_once(" | ") {
            let paths = extract_stat_line_paths(lhs);
            if paths
                .iter()
                .any(|p| is_hidden_git_rel_path(p, rules, ws_prefix))
            {
                suppressed += 1;
                continue;
            }
        }
        kept.push(line);
    }
    if suppressed == 0 {
        return stat.to_string();
    }
    // Drop `N files changed, ...` summary lines because their totals include hidden files. The
    // summary is not always the last line: `git show --stat --patch` follows it with a blank line,
    // and joined multi-block stats (unborn HEAD) carry one summary per block.
    kept.retain(|l| !is_git_stat_summary_line(l));
    let mut out = kept.concat();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&format!(
        "[omitted {suppressed} stat entry/entries matching hidden_paths]\n"
    ));
    out
}

/// Strips any `diff --git a/<p1> b/<p2>` sections (and any leading `--stat` lines, as in
/// `git show --stat --patch`) targeting paths matched by `rules.hidden_paths`.
#[cfg(test)]
pub(crate) fn filter_git_diff_hidden_paths(
    diff: &str,
    rules: &crate::path_rules::PathBoundaryRules,
) -> String {
    filter_git_diff_hidden_paths_with_prefix(diff, rules, None)
}

/// Like [`filter_git_diff_hidden_paths`], also matching workspace-relative `rules.hidden_paths`
/// when Entropy was opened inside a subdirectory (`ws_prefix`, e.g. `Some("sub/")`) of a Git repo.
pub(crate) fn filter_git_diff_hidden_paths_with_prefix(
    diff: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> String {
    let (mut out, suppressed) = filter_git_diff_hidden_paths_for_patch(diff, rules, ws_prefix);
    if suppressed > 0 && !out.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!(
            "[omitted {suppressed} diff section(s) matching hidden_paths]\n"
        ));
    }
    out
}

/// Filters hidden `diff --git` sections without appending a human-readable omission footer,
/// returning `(filtered_patch, suppressed_sections)` so saved patch files remain strictly valid
/// input for `git apply`.
pub(crate) fn filter_git_diff_hidden_paths_for_patch(
    diff: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> (String, usize) {
    if rules.hidden_paths.is_empty() || diff.is_empty() {
        return (diff.to_string(), 0);
    }
    let mut out = String::with_capacity(diff.len());
    let mut preamble = String::new();
    let mut seen_diff = false;
    let mut skipping = false;
    let mut suppressed = 0usize;

    // Buffer each `diff --git` section's header until hunks begin (`@@ ` / `GIT binary patch`),
    // the next `diff --` header, or EOF. Prefer unambiguous `---`/`+++`/`rename from`/`rename to`/
    // `copy from`/`copy to` paths so renames containing `" b/"` cannot mis-split and leak hidden
    // files; fall back to `parse_diff_git_header` when no explicit header path lines are present.
    let mut in_git_header = false;
    let mut header_buf = String::new();
    let mut pending_diff_git: Option<String> = None;
    let mut header_had_explicit = false;
    let mut header_hidden = false;
    let mut header_seen = std::collections::HashSet::new();
    let mut header_paths = Vec::new();

    let check_explicit_path = |raw: &str, strip_ab: bool| -> bool {
        let stripped = raw.trim_end_matches(['\r', '\n']);
        // `---`/`+++` append a tab when the filename contains trailing spaces; `rename`/`copy`
        // lines write the raw filename without a tab delimiter. Never `.trim()` because Git does
        // not C-quote filenames with leading/trailing spaces.
        let path_part = if strip_ab {
            stripped.split('\t').next().unwrap_or("")
        } else {
            stripped
        };
        let unescaped = crate::subagent::unescape_git_diff_path(path_part);
        let path = if strip_ab {
            unescaped
                .strip_prefix("b/")
                .or_else(|| unescaped.strip_prefix("a/"))
                .unwrap_or(&unescaped)
        } else {
            unescaped.as_str()
        };
        !path.is_empty() && path != "/dev/null" && is_hidden_git_rel_path(path, rules, ws_prefix)
    };

    let flush_git_header = |in_git_header: &mut bool,
                            header_buf: &mut String,
                            pending_diff_git: &mut Option<String>,
                            header_had_explicit: &mut bool,
                            header_hidden: &mut bool,
                            header_seen: &mut std::collections::HashSet<String>,
                            header_paths: &mut Vec<String>,
                            skipping: &mut bool,
                            suppressed: &mut usize,
                            out: &mut String| {
        if !*in_git_header {
            return;
        }
        *in_git_header = false;
        let mut is_hidden = *header_hidden;
        if let Some(rest) = pending_diff_git.take()
            && !is_hidden
            && !*header_had_explicit
        {
            header_seen.clear();
            header_paths.clear();
            crate::subagent::parse_diff_git_header(&rest, header_seen, header_paths);
            is_hidden = header_paths
                .iter()
                .any(|p| is_hidden_git_rel_path(p, rules, ws_prefix));
        }
        *header_had_explicit = false;
        *header_hidden = false;
        if is_hidden {
            *skipping = true;
            *suppressed += 1;
            header_buf.clear();
        } else {
            *skipping = false;
            out.push_str(header_buf);
            header_buf.clear();
        }
    };

    let is_commit_boundary_line = |line: &str| -> bool {
        let Some(rest) = line.strip_prefix("commit ") else {
            return false;
        };
        let rest = rest.trim_end_matches(['\r', '\n']);
        let sha = rest
            .split(|c: char| c.is_ascii_whitespace() || c == '(')
            .next()
            .unwrap_or("");
        sha.len() >= 7 && sha.bytes().all(|b| b.is_ascii_hexdigit())
    };

    for line in diff.split_inclusive('\n') {
        if seen_diff && is_commit_boundary_line(line) {
            flush_git_header(
                &mut in_git_header,
                &mut header_buf,
                &mut pending_diff_git,
                &mut header_had_explicit,
                &mut header_hidden,
                &mut header_seen,
                &mut header_paths,
                &mut skipping,
                &mut suppressed,
                &mut out,
            );
            seen_diff = false;
            skipping = false;
            preamble.push_str(line);
            continue;
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_git_header(
                &mut in_git_header,
                &mut header_buf,
                &mut pending_diff_git,
                &mut header_had_explicit,
                &mut header_hidden,
                &mut header_seen,
                &mut header_paths,
                &mut skipping,
                &mut suppressed,
                &mut out,
            );
            if !seen_diff {
                seen_diff = true;
                if !preamble.is_empty() {
                    out.push_str(&filter_git_stat_hidden_paths(&preamble, rules, ws_prefix));
                    preamble.clear();
                }
            }
            in_git_header = true;
            header_buf.clear();
            header_buf.push_str(line);
            pending_diff_git = Some(rest.to_string());
            header_had_explicit = false;
            header_hidden = false;
            continue;
        } else if let Some(rest) = line
            .strip_prefix("diff --cc ")
            .or_else(|| line.strip_prefix("diff --combined "))
        {
            flush_git_header(
                &mut in_git_header,
                &mut header_buf,
                &mut pending_diff_git,
                &mut header_had_explicit,
                &mut header_hidden,
                &mut header_seen,
                &mut header_paths,
                &mut skipping,
                &mut suppressed,
                &mut out,
            );
            if !seen_diff {
                seen_diff = true;
                if !preamble.is_empty() {
                    out.push_str(&filter_git_stat_hidden_paths(&preamble, rules, ws_prefix));
                    preamble.clear();
                }
            }
            let path = crate::subagent::unescape_git_diff_path(
                rest.trim_end_matches(['\r', '\n']),
            );
            let hidden = !path.is_empty() && is_hidden_git_rel_path(&path, rules, ws_prefix);
            skipping = hidden;
            if skipping {
                suppressed += 1;
                continue;
            }
        } else if in_git_header {
            let trimmed_line = line.trim_end_matches(['\r', '\n']);
            if trimmed_line.starts_with("@@ ") || trimmed_line == "GIT binary patch" {
                flush_git_header(
                    &mut in_git_header,
                    &mut header_buf,
                    &mut pending_diff_git,
                    &mut header_had_explicit,
                    &mut header_hidden,
                    &mut header_seen,
                    &mut header_paths,
                    &mut skipping,
                    &mut suppressed,
                    &mut out,
                );
                if !skipping {
                    out.push_str(line);
                }
                continue;
            }
            if let Some(raw) = line
                .strip_prefix("+++ ")
                .or_else(|| line.strip_prefix("--- "))
            {
                header_had_explicit = true;
                if check_explicit_path(raw, true) {
                    header_hidden = true;
                }
            } else if let Some(raw) = line
                .strip_prefix("rename from ")
                .or_else(|| line.strip_prefix("rename to "))
                .or_else(|| line.strip_prefix("copy from "))
                .or_else(|| line.strip_prefix("copy to "))
            {
                header_had_explicit = true;
                if check_explicit_path(raw, false) {
                    header_hidden = true;
                }
            }
            header_buf.push_str(line);
            continue;
        }
        if !seen_diff {
            preamble.push_str(line);
        } else if !skipping {
            out.push_str(line);
        }
    }
    flush_git_header(
        &mut in_git_header,
        &mut header_buf,
        &mut pending_diff_git,
        &mut header_had_explicit,
        &mut header_hidden,
        &mut header_seen,
        &mut header_paths,
        &mut skipping,
        &mut suppressed,
        &mut out,
    );
    if !seen_diff && !preamble.is_empty() {
        out.push_str(&filter_git_stat_hidden_paths(&preamble, rules, ws_prefix));
    }
    (out, suppressed)
}

/// Parses `/review` arguments (`[staged|base] [focus]`) and collects the matching diff, `--stat`,
/// and untracked files.
pub async fn collect_review_diff(
    dir: &Path,
    raw_args: &str,
) -> anyhow::Result<(ReviewDiff, Option<String>)> {
    collect_review_diff_with_rules(dir, raw_args, &crate::path_rules::PathBoundaryRules::default())
        .await
}

/// Variant of [`collect_review_diff`] that filters out files matching `path_rules.hidden_paths`
/// from diffs and untracked file listings.
pub async fn collect_review_diff_with_rules(
    dir: &Path,
    raw_args: &str,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> anyhow::Result<(ReviewDiff, Option<String>)> {
    let trimmed = raw_args.trim();
    let (target, focus) = if trimmed.is_empty() {
        (ReviewTarget::Uncommitted, None)
    } else if let Some(rest) = trimmed
        .strip_prefix("--staged")
        .or_else(|| trimmed.strip_prefix("staged"))
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        let f = rest.trim();
        (ReviewTarget::Staged, (!f.is_empty()).then(|| f.to_string()))
    } else if let Some(rest) = trimmed
        .strip_prefix("--base")
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        let mut parts = rest.trim().splitn(2, char::is_whitespace);
        let base = parts.next().unwrap_or("").trim();
        if base.is_empty() {
            bail!("Pass a git ref after `--base` (e.g. `/review --base main`).");
        }
        if base.starts_with('-') || !is_valid_git_ref(dir, base).await {
            bail!("Invalid git ref `{base}` for `--base`.");
        }
        let f = parts.next().map(str::trim).filter(|s| !s.is_empty());
        (ReviewTarget::Base(base.to_string()), f.map(str::to_string))
    } else if let Some(rest) = trimmed
        .strip_prefix("--focus")
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        let f = rest.trim();
        (
            ReviewTarget::Uncommitted,
            (!f.is_empty()).then(|| f.to_string()),
        )
    } else {
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let first = parts.next().unwrap_or("").trim();
        let rest = parts.next().map(str::trim).filter(|s| !s.is_empty());
        if is_valid_git_ref(dir, first).await {
            (
                ReviewTarget::Base(first.to_string()),
                rest.map(str::to_string),
            )
        } else {
            (ReviewTarget::Uncommitted, Some(trimmed.to_string()))
        }
    };

    let (label, stat, diff, untracked) = match target {
        ReviewTarget::Uncommitted => {
            let diff_out = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", "--"], dir, Duration::from_secs(15)).await?;
            let (stat, diff) = if diff_out.status.success() {
                let st = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", "--no-color", "HEAD", "--"], dir, Duration::from_secs(10))
                    .await
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .unwrap_or_default();
                (st, String::from_utf8_lossy(&diff_out.stdout).into_owned())
            } else {
                // Repo with no commits yet: combine unstaged + staged diff.
                let fb = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--"], dir, Duration::from_secs(15)).await?;
                if !fb.status.success() {
                    let stderr = String::from_utf8_lossy(&fb.stderr).trim().to_string();
                    bail!("git diff failed: {stderr}");
                }
                let fb_cached = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--no-color", "--"], dir, Duration::from_secs(15)).await?;
                let mut combined_diff = String::from_utf8_lossy(&fb.stdout).into_owned();
                if fb_cached.status.success() {
                    let staged = String::from_utf8_lossy(&fb_cached.stdout);
                    if !staged.is_empty() {
                        if !combined_diff.is_empty() && !combined_diff.ends_with('\n') {
                            combined_diff.push('\n');
                        }
                        combined_diff.push_str(&staged);
                    }
                }
                let mut stat_parts = Vec::new();
                for args in [
                    &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", "--no-color", "--"][..],
                    &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--stat=10000,10000", "--no-color", "--"][..],
                ] {
                    if let Ok(o) = run_cmd("git", args, dir, Duration::from_secs(10)).await
                        && o.status.success()
                    {
                        let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                        if !s.is_empty() {
                            stat_parts.push(s);
                        }
                    }
                }
                (stat_parts.join("\n"), combined_diff)
            };
            let untracked = untracked_files(dir).await.unwrap_or_default();
            if diff.trim().is_empty() && untracked.is_empty() {
                bail!("No uncommitted changes to review (working tree is clean). Try `/review HEAD~1` or `/review main`.");
            }
            ("uncommitted changes".to_string(), stat, diff, untracked)
        }
        ReviewTarget::Staged => {
            let diff_out = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--no-color", "--"], dir, Duration::from_secs(15)).await?;
            if !diff_out.status.success() {
                let stderr = String::from_utf8_lossy(&diff_out.stderr).trim().to_string();
                bail!("git diff --cached failed: {stderr}");
            }
            let diff = String::from_utf8_lossy(&diff_out.stdout).into_owned();
            if diff.trim().is_empty() {
                bail!("No staged changes to review. Stage files first or run `/review` for all uncommitted changes.");
            }
            let stat = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--stat=10000,10000", "--no-color", "--"], dir, Duration::from_secs(10))
                .await
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            ("staged changes".to_string(), stat, diff, Vec::new())
        }
        ReviewTarget::Base(base) => {
            let range = format!("{base}...HEAD");
            let diff_out = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", &range, "--"], dir, Duration::from_secs(15)).await?;
            let (used_range, diff) = if diff_out.status.success() {
                (range, String::from_utf8_lossy(&diff_out.stdout).into_owned())
            } else {
                let fb = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", &base, "--"], dir, Duration::from_secs(15)).await?;
                if !fb.status.success() {
                    let stderr = String::from_utf8_lossy(&fb.stderr).trim().to_string();
                    bail!("git diff `{base}` failed: {stderr}");
                }
                (base.clone(), String::from_utf8_lossy(&fb.stdout).into_owned())
            };
            if diff.trim().is_empty() {
                bail!("No changes to review for `{used_range}`.");
            }
            let stat = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", "--no-color", &used_range, "--"], dir, Duration::from_secs(10))
                .await
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            (used_range, stat, diff, Vec::new())
        }
    };

    let (stat, diff, untracked) = if path_rules.hidden_paths.is_empty() {
        (stat, diff, untracked)
    } else {
        let ws_prefix = repo_root_for(dir)
            .await
            .and_then(|repo_root| workspace_repo_rel_prefix(dir, &repo_root));
        let filtered_stat = filter_git_stat_hidden_paths(&stat, path_rules, ws_prefix.as_deref())
            .trim()
            .to_string();
        let filtered_diff =
            filter_git_diff_hidden_paths_with_prefix(&diff, path_rules, ws_prefix.as_deref());
        let filtered_untracked: Vec<String> = untracked
            .into_iter()
            .filter(|rel| !is_hidden_git_rel_path(rel, path_rules, ws_prefix.as_deref()))
            .collect();
        if filtered_diff.trim().is_empty() && filtered_untracked.is_empty() {
            bail!("No non-hidden changes to review (all changes matched `[permissions].hidden_paths`).");
        }
        (filtered_stat, filtered_diff, filtered_untracked)
    };

    Ok((
        ReviewDiff {
            label,
            stat,
            diff,
            untracked,
        },
        focus,
    ))
}

/// Stages all changes (when `stage_all` is true) and commits with `message`.
pub async fn commit(root: &Path, message: &str, stage_all: bool) -> anyhow::Result<CommitResult> {
    let message = message.trim();
    if message.is_empty() {
        bail!("Commit message cannot be empty.");
    }
    if stage_all {
        let add = run_user_git_cmd(&["add", "-A"], root, GIT_TIMEOUT).await?;
        if !add.status.success() {
            let err = String::from_utf8_lossy(&add.stderr).trim().to_string();
            bail!("git add failed: {err}");
        }
    }
    let out = run_user_git_cmd(&["commit", "-m", message], root, GIT_TIMEOUT).await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        bail!("git commit failed: {detail}");
    }
    let hash = run_cmd("git", &["rev-parse", "--short", "HEAD"], root, Duration::from_secs(5))
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let summary = message.lines().next().unwrap_or(message).to_string();
    Ok(CommitResult { hash, summary })
}

/// Pushes the current branch, automatically setting upstream (`-u origin HEAD`) when none is configured.
pub async fn push(root: &Path) -> anyhow::Result<PushResult> {
    let st = status_summary(root)
        .await
        .ok_or_else(|| anyhow::anyhow!("This folder is not a Git repository."))?;
    if st.detached {
        bail!("Cannot push from a detached HEAD. Switch to a branch first.");
    }

    if let Some(upstream) = &st.upstream {
        let out = run_user_git_cmd(&["push"], root, GIT_TIMEOUT).await?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("git push failed: {stderr}");
        }
        let remote = upstream.split('/').next().unwrap_or("origin").to_string();
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
        .trim()
        .to_string();
        return Ok(PushResult {
            branch: st.branch,
            remote,
            set_upstream: false,
            output: combined,
        });
    }

    let remote_out = run_cmd("git", &["remote"], root, Duration::from_secs(5)).await?;
    let remotes: Vec<String> = String::from_utf8_lossy(&remote_out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if remotes.is_empty() {
        bail!("No Git remote is configured for this repository.");
    }
    let remote = if remotes.iter().any(|r| r == "origin") {
        "origin".to_string()
    } else {
        remotes[0].clone()
    };
    if remote.starts_with('-') {
        bail!("Refusing unsafe Git remote name `{remote}`.");
    }
    let out = run_user_git_cmd(&["push", "-u", "--", &remote, "HEAD"], root, GIT_TIMEOUT).await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git push failed: {stderr}");
    }
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
    .trim()
    .to_string();
    Ok(PushResult {
        branch: st.branch,
        remote,
        set_upstream: true,
        output: combined,
    })
}

/// Checks GitHub for an existing pull request on the current branch via `gh pr view`.
pub async fn current_pr(root: &Path) -> Option<PullRequestInfo> {
    let out = run_cmd(
        "gh",
        &["pr", "view", "--json", "number,title,url,state"],
        root,
        PR_CHECK_TIMEOUT,
    )
    .await
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let v: Value = serde_json::from_slice(&out.stdout).ok()?;
    let number = v["number"].as_u64()?;
    let url = v["url"].as_str()?.to_string();
    let title = v["title"].as_str().unwrap_or("").to_string();
    let state = v["state"].as_str().unwrap_or("OPEN").to_string();
    Some(PullRequestInfo {
        number,
        title,
        url,
        state,
    })
}

/// Pushes the branch if needed and creates a GitHub pull request via `gh pr create`.
pub async fn create_pr(
    root: &Path,
    title: &str,
    body: &str,
    draft: bool,
) -> anyhow::Result<PullRequestInfo> {
    let title = title.trim();
    if title.is_empty() {
        bail!("Pull request title cannot be empty.");
    }
    let st = status_summary(root)
        .await
        .ok_or_else(|| anyhow::anyhow!("This folder is not a Git repository."))?;
    if st.detached {
        bail!("Cannot open a pull request from a detached HEAD.");
    }
    if st.upstream.is_none() || st.ahead > 0 {
        push(root).await?;
    }

    let mut args = vec!["pr", "create", "--title", title, "--body", body.trim()];
    if draft {
        args.push("--draft");
    }
    let out = run_cmd("gh", &args, root, GH_TIMEOUT).await.map_err(|err| {
        if err
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
        {
            anyhow::anyhow!(
                "GitHub CLI (`gh`) was not found on your PATH. Install it with `brew install gh` and run `gh auth login`."
            )
        } else {
            err
        }
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("gh pr create failed: {stderr}");
    }
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let url = stdout
        .lines()
        .rev()
        .find(|line| line.trim().starts_with("https://"))
        .map(|l| l.trim().to_string())
        .unwrap_or_default();
    if let Some(pr) = current_pr(root).await {
        return Ok(pr);
    }
    let number = parse_pr_number(&url).unwrap_or(0);
    Ok(PullRequestInfo {
        number,
        title: title.to_string(),
        url,
        state: if draft { "DRAFT" } else { "OPEN" }.into(),
    })
}

/// Returns `true` when the Git index currently has staged changes ready to commit.
pub async fn has_staged_changes(root: &Path) -> bool {
    run_cmd(
        "git",
        &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--quiet"],
        root,
        Duration::from_secs(5),
    )
        .await
        .ok()
        .is_some_and(|out| out.status.code() == Some(1))
}

/// Uses `endpoint` (tool-free, non-thinking) to draft a concise imperative Git commit subject line
/// from the working tree diff.
pub async fn generate_commit_message(
    endpoint: &ModelEndpoint,
    root: &Path,
) -> anyhow::Result<String> {
    generate_commit_message_for_scope(endpoint, root, false).await
}

/// Uses `endpoint` (tool-free, non-thinking) to draft a concise imperative Git commit subject line
/// from either the staged index diff (`staged_only = true`) or the full working tree diff.
pub async fn generate_commit_message_for_scope(
    endpoint: &ModelEndpoint,
    root: &Path,
    staged_only: bool,
) -> anyhow::Result<String> {
    generate_commit_message_for_scope_with_rules(
        endpoint,
        root,
        staged_only,
        &crate::path_rules::PathBoundaryRules::default(),
        None,
    )
    .await
}

/// Like [`generate_commit_message_for_scope`], stripping `path_rules.hidden_paths` and applying
/// optional [`crate::secrets::SecretMasker`] before sending any diff context to `endpoint`.
pub async fn generate_commit_message_for_scope_with_rules(
    endpoint: &ModelEndpoint,
    root: &Path,
    staged_only: bool,
    path_rules: &crate::path_rules::PathBoundaryRules,
    masker: Option<&crate::secrets::SecretMasker>,
) -> anyhow::Result<String> {
    let summary = working_diff_summary_with_rules(
        root,
        MAX_DIFF_CHARS,
        staged_only,
        path_rules,
        masker,
    )
    .await?;
    let system = "Write a single concise Git commit message subject line (max 72 characters, imperative mood, no trailing period, no quotes, no markdown fences) describing these changes. Return only the commit message line.";
    let raw = complete_short(endpoint, system, &summary, 96).await?;
    let cleaned = clean_single_line(&raw);
    if cleaned.is_empty() {
        bail!("The model returned an empty commit message.");
    }
    Ok(cleaned)
}

/// Drafts a PR title and bullet-point summary from branch commits and diff stat (using `endpoint`
/// when available, otherwise falling back deterministically to the commit log).
pub async fn generate_pr_draft(endpoint: Option<&ModelEndpoint>, root: &Path) -> PrDraft {
    generate_pr_draft_with_rules(
        endpoint,
        root,
        &crate::path_rules::PathBoundaryRules::default(),
        None,
    )
    .await
}

/// Like [`generate_pr_draft`], stripping `path_rules.hidden_paths` and applying optional
/// [`crate::secrets::SecretMasker`] before sending branch metadata to `endpoint`.
pub async fn generate_pr_draft_with_rules(
    endpoint: Option<&ModelEndpoint>,
    root: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    masker: Option<&crate::secrets::SecretMasker>,
) -> PrDraft {
    let (commits, raw_stat) = branch_summary(root).await;
    let ws_prefix = if path_rules.hidden_paths.is_empty() {
        None
    } else {
        repo_root_for(root)
            .await
            .and_then(|rr| workspace_repo_rel_prefix(root, &rr))
    };
    let stat = if path_rules.hidden_paths.is_empty() {
        raw_stat
    } else {
        filter_git_stat_hidden_paths(&raw_stat, path_rules, ws_prefix.as_deref())
    };
    let fallback_title = commits
        .first()
        .cloned()
        .unwrap_or_else(|| "Update project".to_string());
    let fallback_body = if commits.len() > 1 {
        commits
            .iter()
            .map(|c| format!("- {c}"))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        String::new()
    };

    let Some(endpoint) = endpoint else {
        return PrDraft {
            title: fallback_title,
            body: fallback_body,
        };
    };

    let raw_prompt = format!(
        "Commits on this branch:\n{}\n\nDiff stat:\n{}",
        if commits.is_empty() {
            "(no commits listed)".into()
        } else {
            commits.join("\n")
        },
        truncate_chars(&stat, 3_000)
    );
    let prompt = match masker {
        Some(m) => m.mask(&raw_prompt).into_owned(),
        None => raw_prompt,
    };
    let system = "Draft a GitHub pull request title and concise bullet-point summary from these commits and diff stat. Respond in exactly this format:\nTITLE: <concise title under 72 chars>\nBODY:\n- <bullet 1>\n- <bullet 2>";
    let Ok(raw) = complete_short(endpoint, system, &prompt, 260).await else {
        return PrDraft {
            title: fallback_title,
            body: fallback_body,
        };
    };
    parse_pr_draft(&raw, &fallback_title, &fallback_body)
}

fn filter_status_lines_hidden_paths(
    lines: &str,
    path_rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> String {
    if path_rules.hidden_paths.is_empty() {
        return lines.to_string();
    }
    let kept: Vec<&str> = lines
        .lines()
        .filter(|line| {
            let raw = line.trim_end_matches('\r');
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return false;
            }
            // Handles both `git status --short` (`XY path` / `XY old -> new`, preserving leading
            // space on unstaged lines like `" M path"`) and `git diff --name-status` (`M\tpath` /
            // `R100\told\tnew`).
            let paths_part = if let Some((_, rest)) = trimmed.split_once('\t') {
                rest
            } else if raw.len() > 3 && raw.as_bytes()[2] == b' ' {
                raw[3..].trim()
            } else {
                trimmed.split_once(' ').map_or(trimmed, |(_, r)| r.trim())
            };
            !paths_part
                .split('\t')
                .flat_map(|seg| seg.split(" -> "))
                .any(|p| {
                    let clean = crate::subagent::unescape_git_diff_path(p.trim());
                    is_hidden_git_rel_path(&clean, path_rules, ws_prefix)
                })
        })
        .collect();
    if kept.is_empty() {
        "(hidden paths omitted)".to_string()
    } else {
        kept.join("\n")
    }
}

pub(super) async fn working_diff_summary_with_rules(
    root: &Path,
    max_chars: usize,
    staged_only: bool,
    path_rules: &crate::path_rules::PathBoundaryRules,
    masker: Option<&crate::secrets::SecretMasker>,
) -> anyhow::Result<String> {
    let (short_txt, diff) = if staged_only {
        let staged_names = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--name-status", "--"],
            root,
            Duration::from_secs(10),
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
        if staged_names.is_empty() {
            bail!("There are no staged changes to commit.");
        }
        let diff = run_cmd(
            "git",
            &["diff", "--cached", "--no-ext-diff", "--no-textconv", "--"],
            root,
            Duration::from_secs(10),
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_default();
        (staged_names, diff)
    } else {
        let short_lines = status_short(root).await?;
        if short_lines.is_empty() {
            bail!("There are no uncommitted changes to commit.");
        }
        let short_txt = short_lines.join("\n");
        let head_out = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
            root,
            Duration::from_secs(10),
        )
        .await
        .ok();
        let diff = if let Some(o) = head_out.filter(|o| o.status.success()) {
            let s = String::from_utf8_lossy(&o.stdout).into_owned();
            if s.trim().is_empty() {
                String::new()
            } else {
                s
            }
        } else {
            // Fallback for unborn HEAD (repos with no commits yet): combine unstaged + staged diff.
            let mut combined = run_cmd(
                "git",
                &["diff", "--no-ext-diff", "--no-textconv", "--"],
                root,
                Duration::from_secs(10),
            )
            .await
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
            if let Ok(cached) = run_cmd(
                "git",
                &["diff", "--cached", "--no-ext-diff", "--no-textconv", "--"],
                root,
                Duration::from_secs(10),
            )
            .await
                && cached.status.success()
            {
                let staged = String::from_utf8_lossy(&cached.stdout);
                if !staged.trim().is_empty() {
                    if !combined.is_empty() && !combined.ends_with('\n') {
                        combined.push('\n');
                    }
                    combined.push_str(&staged);
                }
            }
            if combined.trim().is_empty() {
                String::new()
            } else {
                combined
            }
        };
        (short_txt, diff)
    };
    let ws_prefix = if path_rules.hidden_paths.is_empty() {
        None
    } else {
        repo_root_for(root)
            .await
            .and_then(|rr| workspace_repo_rel_prefix(root, &rr))
    };
    let filtered_short =
        filter_status_lines_hidden_paths(&short_txt, path_rules, ws_prefix.as_deref());
    let filtered_diff = if path_rules.hidden_paths.is_empty() || diff.is_empty() {
        diff
    } else {
        filter_git_diff_hidden_paths_with_prefix(&diff, path_rules, ws_prefix.as_deref())
    };
    let combined = if filtered_diff.trim().is_empty() {
        format!("Changed files:\n{filtered_short}")
    } else {
        format!("Changed files:\n{filtered_short}\n\nDiff:\n{filtered_diff}")
    };
    let masked = match masker {
        Some(m) => m.mask(&combined).into_owned(),
        None => combined,
    };
    Ok(truncate_chars(&masked, max_chars))
}

async fn branch_summary(root: &Path) -> (Vec<String>, String) {
    let base = default_base_ref(root).await;
    let range = base
        .as_deref()
        .map(|b| format!("{b}..HEAD"))
        .unwrap_or_else(|| "HEAD~10..HEAD".into());
    let log_out = run_cmd("git", &["log", "--format=%s", "-n", "15", &range, "--"], root, Duration::from_secs(5))
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let commits: Vec<String> = if log_out.trim().is_empty() {
        run_cmd("git", &["log", "--format=%s", "-n", "5"], root, Duration::from_secs(5))
            .await
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    } else {
        log_out
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    };
    let stat = if let Some(b) = base {
        run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", &format!("{b}...HEAD"), "--"], root, Duration::from_secs(5))
            .await
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    } else {
        String::new()
    };
    (commits, stat)
}

async fn default_base_ref(root: &Path) -> Option<String> {
    if let Ok(out) = run_cmd(
        "git",
        &["symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"],
        root,
        Duration::from_secs(3),
    )
    .await
        && out.status.success()
    {
        let r = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !r.is_empty() && !r.starts_with('-') {
            return Some(r);
        }
    }
    for candidate in ["origin/main", "origin/master", "main", "master"] {
        if run_cmd("git", &["rev-parse", "--verify", "--quiet", candidate], root, Duration::from_secs(3))
            .await
            .is_ok_and(|o| o.status.success())
        {
            return Some(candidate.into());
        }
    }
    None
}

async fn complete_short(
    endpoint: &ModelEndpoint,
    system: &str,
    user: &str,
    max_tokens: u32,
) -> anyhow::Result<String> {
    let client = crate::wire::short_http_client_for_endpoint(endpoint);
    crate::wire::complete_text(&client, endpoint, system, user, max_tokens, Some(0.2)).await
}

pub fn parse_pr_draft(raw: &str, fallback_title: &str, fallback_body: &str) -> PrDraft {
    let mut title = String::new();
    let mut body_lines: Vec<String> = Vec::new();
    let mut in_body = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            continue;
        }
        if !in_body
            && let Some(rest) = trimmed
                .strip_prefix("TITLE:")
                .or_else(|| trimmed.strip_prefix("Title:"))
        {
            title = clean_single_line(rest);
        } else if let Some(rest) = trimmed
            .strip_prefix("BODY:")
            .or_else(|| trimmed.strip_prefix("Body:"))
        {
            in_body = true;
            if !rest.trim().is_empty() {
                body_lines.push(rest.trim().to_string());
            }
        } else if in_body {
            body_lines.push(line.trim_end().to_string());
        }
    }

    let title = if title.is_empty() {
        fallback_title.to_string()
    } else {
        title
    };
    let body = body_lines.join("\n").trim().to_string();
    let body = if body.is_empty() {
        fallback_body.to_string()
    } else {
        body
    };
    PrDraft { title, body }
}

fn parse_pr_number(url: &str) -> Option<u64> {
    url.trim_end_matches('/').rsplit('/').next()?.parse().ok()
}

fn clean_single_line(raw: &str) -> String {
    let line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("```"))
        .unwrap_or("")
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .trim_end_matches('.')
        .trim();
    line.chars().take(72).collect()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("\n… (truncated)");
    out
}
