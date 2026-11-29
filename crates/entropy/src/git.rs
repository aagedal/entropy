//! Git and GitHub CLI (`gh`) operations for Entropy: status, commit, push, PR drafting, and PR creation.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::process::Command;

use crate::engine::ModelEndpoint;

const GIT_TIMEOUT: Duration = Duration::from_secs(60);
const GH_TIMEOUT: Duration = Duration::from_secs(30);
const PR_CHECK_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_DIFF_CHARS: usize = 6_000;

/// Compact Git status summary displayed in UI headers and status views.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitSummary {
    pub branch: String,
    pub detached: bool,
    pub upstream: Option<String>,
    pub dirty: usize,
    pub ahead: usize,
    pub behind: usize,
}

impl GitSummary {
    pub fn badge(&self) -> String {
        let mut out = self.branch.clone();
        if self.dirty > 0 {
            out.push_str(&format!(" *{}", self.dirty));
        }
        if self.ahead > 0 {
            out.push_str(&format!(" ↑{}", self.ahead));
        }
        if self.behind > 0 {
            out.push_str(&format!(" ↓{}", self.behind));
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitResult {
    pub hash: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushResult {
    pub branch: String,
    pub remote: String,
    pub set_upstream: bool,
    pub output: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PullRequestInfo {
    pub number: u64,
    pub title: String,
    pub url: String,
    pub state: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrDraft {
    pub title: String,
    pub body: String,
}

async fn run_cmd(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
) -> anyhow::Result<std::process::Output> {
    let child = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("starting `{program}`"))?;
    tokio::time::timeout(timeout, child.wait_with_output())
        .await
        .with_context(|| format!("`{program} {}` timed out", args.join(" ")))?
        .with_context(|| format!("waiting for `{program}`"))
}

/// Fast synchronous Git summary probe (handy from blocking background threads).
pub fn probe_summary(dir: &Path) -> Option<GitSummary> {
    let output = std::process::Command::new("git")
        .args(["status", "--porcelain=v2", "--branch"])
        .current_dir(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_porcelain_v2(&String::from_utf8_lossy(&output.stdout))
}

/// Async Git status summary.
pub async fn status_summary(dir: &Path) -> Option<GitSummary> {
    let out = run_cmd(
        "git",
        &["status", "--porcelain=v2", "--branch"],
        dir,
        Duration::from_secs(10),
    )
    .await
    .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_porcelain_v2(&String::from_utf8_lossy(&out.stdout))
}

/// Returns `git status --short` lines (empty when working tree is clean).
pub async fn status_short(dir: &Path) -> anyhow::Result<Vec<String>> {
    let out = run_cmd("git", &["status", "--short"], dir, Duration::from_secs(5)).await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git status failed: {stderr}");
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect())
}

/// Returns the working tree unified diff (`git diff HEAD`, or with custom `extra_args`),
/// plus a list of untracked files when no custom args are passed.
pub async fn working_diff(dir: &Path, extra_args: &[String]) -> anyhow::Result<String> {
    let mut args: Vec<&str> = vec!["diff", "--no-color"];
    if extra_args.is_empty() {
        args.push("HEAD");
    } else {
        for a in extra_args {
            args.push(a.as_str());
        }
    }
    let out = run_cmd("git", &args, dir, Duration::from_secs(15)).await?;
    let mut diff = if out.status.success() {
        String::from_utf8_lossy(&out.stdout).into_owned()
    } else {
        // Fallback for repos with no commits yet (`git diff` without HEAD).
        let fallback = run_cmd("git", &["diff", "--no-color"], dir, Duration::from_secs(15)).await?;
        if !fallback.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("git diff failed: {stderr}");
        }
        String::from_utf8_lossy(&fallback.stdout).into_owned()
    };

    if extra_args.is_empty()
        && let Ok(short) = status_short(dir).await
    {
        let untracked: Vec<&String> = short.iter().filter(|l| l.starts_with("?? ")).collect();
        if !untracked.is_empty() {
            if !diff.is_empty() && !diff.ends_with('\n') {
                diff.push('\n');
            }
            diff.push_str("\nUntracked files:\n");
            for f in untracked {
                diff.push_str(&format!("  {}\n", f.trim_start_matches("?? ")));
            }
        }
    }
    Ok(diff)
}

/// Stages all changes (when `stage_all` is true) and commits with `message`.
pub async fn commit(root: &Path, message: &str, stage_all: bool) -> anyhow::Result<CommitResult> {
    let message = message.trim();
    if message.is_empty() {
        bail!("Commit message cannot be empty.");
    }
    if stage_all {
        let add = run_cmd("git", &["add", "-A"], root, GIT_TIMEOUT).await?;
        if !add.status.success() {
            let err = String::from_utf8_lossy(&add.stderr).trim().to_string();
            bail!("git add failed: {err}");
        }
    }
    let out = run_cmd("git", &["commit", "-m", message], root, GIT_TIMEOUT).await?;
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
        let out = run_cmd("git", &["push"], root, GIT_TIMEOUT).await?;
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
    let out = run_cmd("git", &["push", "-u", &remote, "HEAD"], root, GIT_TIMEOUT).await?;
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
    let out = run_cmd("gh", &args, root, GH_TIMEOUT).await.map_err(|_| {
        anyhow::anyhow!(
            "GitHub CLI (`gh`) was not found on your PATH. Install it with `brew install gh` and run `gh auth login`."
        )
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

/// Uses `endpoint` (tool-free, non-thinking) to draft a concise imperative Git commit subject line
/// from the working tree diff.
pub async fn generate_commit_message(
    endpoint: &ModelEndpoint,
    root: &Path,
) -> anyhow::Result<String> {
    let summary = working_diff_summary(root, MAX_DIFF_CHARS).await?;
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
    let (commits, stat) = branch_summary(root).await;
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

    let prompt = format!(
        "Commits on this branch:\n{}\n\nDiff stat:\n{}",
        if commits.is_empty() {
            "(no commits listed)".into()
        } else {
            commits.join("\n")
        },
        truncate_chars(&stat, 3_000)
    );
    let system = "Draft a GitHub pull request title and concise bullet-point summary from these commits and diff stat. Respond in exactly this format:\nTITLE: <concise title under 72 chars>\nBODY:\n- <bullet 1>\n- <bullet 2>";
    let Ok(raw) = complete_short(endpoint, system, &prompt, 260).await else {
        return PrDraft {
            title: fallback_title,
            body: fallback_body,
        };
    };
    parse_pr_draft(&raw, &fallback_title, &fallback_body)
}

async fn working_diff_summary(root: &Path, max_chars: usize) -> anyhow::Result<String> {
    let short_lines = status_short(root).await?;
    if short_lines.is_empty() {
        bail!("There are no uncommitted changes to commit.");
    }
    let short_txt = short_lines.join("\n");
    let diff = run_cmd("git", &["diff", "HEAD"], root, Duration::from_secs(10))
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_default();
    let combined = if diff.is_empty() {
        format!("Changed files:\n{short_txt}")
    } else {
        format!("Changed files:\n{short_txt}\n\nDiff:\n{diff}")
    };
    Ok(truncate_chars(&combined, max_chars))
}

async fn branch_summary(root: &Path) -> (Vec<String>, String) {
    let base = default_base_ref(root).await;
    let range = base
        .as_deref()
        .map(|b| format!("{b}..HEAD"))
        .unwrap_or_else(|| "HEAD~10..HEAD".into());
    let log_out = run_cmd("git", &["log", "--format=%s", "-n", "15", &range], root, Duration::from_secs(5))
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
        run_cmd("git", &["diff", "--stat", &format!("{b}...HEAD")], root, Duration::from_secs(5))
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
        if !r.is_empty() {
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
    let body = json!({
        "model": endpoint.model,
        "messages": [
            { "role": "system", "content": system },
            { "role": "user", "content": user }
        ],
        "stream": false,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "chat_template_kwargs": { "enable_thinking": false }
    });
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()?;
    let mut req = client.post(&endpoint.completions_url).json(&body);
    if !endpoint.api_key.trim().is_empty() {
        req = req.bearer_auth(&endpoint.api_key);
    }
    let response = req.send().await?;
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        bail!("Model returned {status}: {text}");
    }
    let payload: Value = response.json().await?;
    Ok(payload["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string())
}

pub fn parse_porcelain_v2(raw: &str) -> Option<GitSummary> {
    let mut branch = String::new();
    let mut oid = String::new();
    let mut upstream = None;
    let mut dirty = 0usize;
    let mut ahead = 0usize;
    let mut behind = 0usize;

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("# branch.head ") {
            branch = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("# branch.oid ") {
            oid = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("# branch.upstream ") {
            let up = rest.trim();
            if !up.is_empty() {
                upstream = Some(up.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("# branch.ab ") {
            for tok in rest.split_whitespace() {
                if let Some(n) = tok.strip_prefix('+') {
                    ahead = n.parse().unwrap_or(0);
                } else if let Some(n) = tok.strip_prefix('-') {
                    behind = n.parse().unwrap_or(0);
                }
            }
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            dirty += 1;
        }
    }

    if branch.is_empty() {
        return None;
    }
    let detached = branch == "(detached)";
    if detached {
        let short: String = oid.chars().take(7).collect();
        branch = if short.is_empty() {
            "detached".into()
        } else {
            format!("@{short}")
        };
    }

    Some(GitSummary {
        branch,
        detached,
        upstream,
        dirty,
        ahead,
        behind,
    })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_porcelain_v2_and_pr_draft() {
        let raw = "# branch.oid abcdef123456\n# branch.head feat/tui\n# branch.upstream origin/feat/tui\n# branch.ab +2 -1\n1 .M N... 100644 100644 100644 a b src/main.rs\n? new.rs\n";
        let g = parse_porcelain_v2(raw).unwrap();
        assert_eq!(g.branch, "feat/tui");
        assert!(!g.detached);
        assert_eq!(g.upstream.as_deref(), Some("origin/feat/tui"));
        assert_eq!(g.dirty, 2);
        assert_eq!(g.badge(), "feat/tui *2 ↑2 ↓1");

        let draft = parse_pr_draft("TITLE: Add slash git commands.\nBODY:\n- Add /commit\n- Add /push", "fb", "");
        assert_eq!(draft.title, "Add slash git commands");
        assert!(draft.body.contains("- Add /commit"));
    }

    #[tokio::test]
    async fn commits_cleanly_on_temp_repo() {
        let dir = std::env::temp_dir().join(format!("entropy-git-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5)).await.unwrap();
        std::fs::write(dir.join("hello.txt"), "hello\n").unwrap();

        let res = commit(&dir, "Initial commit", true).await.unwrap();
        assert!(!res.hash.is_empty());
        assert_eq!(res.summary, "Initial commit");

        let summary = status_summary(&dir).await.unwrap();
        assert_eq!(summary.dirty, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
