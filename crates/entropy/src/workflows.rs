//! Focused agent-turn prompts and helpers behind workflow slash commands shared by the TUI and
//! editor protocols: `/init` (starter `AGENTS.md`), `/commit split` (split uncommitted changes
//! into logical commits), and `/rename` (session title sanitizing and suggestion).
//!
//! None of this is part of the base system prompt: each prompt is sent only as a user turn when
//! the command runs, so it costs zero tokens otherwise.

use std::path::Path;

use serde_json::Value;

use crate::chat::{Chat, user_message_title_source};
use crate::engine::ModelEndpoint;
use crate::git::WorkingTreeSnapshot;

/// Instruction file names Entropy loads automatically (see `prompt::INSTRUCTION_FILES`).
const INSTRUCTION_FILES: &[&str] = &["AGENTS.md", "CLAUDE.md"];

/// Maximum characters kept for a session title.
pub const MAX_CHAT_TITLE_CHARS: usize = 80;

/// Lists the instruction files (`AGENTS.md`, `CLAUDE.md`) already present in `root`.
pub fn existing_instruction_files(root: &Path) -> Vec<&'static str> {
    INSTRUCTION_FILES
        .iter()
        .copied()
        .filter(|name| root.join(name).is_file())
        .collect()
}

/// Builds the user-turn prompt for `/init`: explore the workspace and write (or improve) a
/// concise `AGENTS.md` that passes Entropy's `/doctor` instruction checks.
pub fn init_agents_md_prompt(existing: &[&str], focus: Option<&str>) -> String {
    let has_agents = existing.contains(&"AGENTS.md");
    let has_claude = existing.contains(&"CLAUDE.md");
    let target = match (has_agents, has_claude) {
        (true, true) => {
            "Improve the existing `AGENTS.md` in the workspace root. `CLAUDE.md` is also loaded on every step, so move or drop anything duplicated between the two rather than repeating it. Edit in place: keep accurate project-specific guidance and the author's intent, fix stale facts, and remove generic or redundant lines. Do not overwrite the files from scratch."
        }
        (true, false) => {
            "Improve the existing `AGENTS.md` in the workspace root. Edit in place: keep accurate project-specific guidance and the author's intent, fix stale facts, add missing essentials, and remove generic or redundant lines. Do not overwrite the file from scratch."
        }
        (false, true) => {
            "This workspace already has a `CLAUDE.md`, which Entropy loads just like `AGENTS.md`. Improve `CLAUDE.md` in place instead of creating a duplicate `AGENTS.md` (both would be loaded on every step). Keep accurate project-specific guidance and the author's intent, fix stale facts, add missing essentials, and remove generic or redundant lines."
        }
        (false, false) => "Create a new `AGENTS.md` in the workspace root.",
    };
    let mut out = String::from(
        "Set up agent instructions for this repository. Coding agents read this file on every step, so it must be short, specific, and verified.\n\n",
    );
    out.push_str(target);
    out.push_str(
        "\n\n## Explore first\n\
         Inspect only what you need: manifests and task runners (e.g. `Cargo.toml`, `package.json` scripts, `pyproject.toml`, `go.mod`, `Makefile`, `justfile`), CI workflows (`.github/workflows/`), `README`/`CONTRIBUTING`, the top-level layout, lint/format configs, and other agent rule files (`.cursorrules`, `.cursor/rules/`, `.github/copilot-instructions.md`) worth folding in. Skim `git log --oneline -15` for commit message conventions.\n\n\
         ## What to write\n\
         - One-line project summary.\n\
         - Exact build, test (including a single test), lint, and format commands, copied from the manifests/CI, not guessed.\n\
         - Layout: the few key directories and what lives there, one short line each.\n\
         - Conventions that differ from language defaults (style, error handling, naming, commit/PR format) and real gotchas.\n\n\
         ## Keep it lean\n\
         - Aim for under ~60 lines; every line is paid for on every step. Prefer pointing to a file over copying its contents.\n\
         - Only facts you verified in this repository. Skip generic advice (\"write clean code\", \"add tests\") and anything an agent can discover in seconds.\n\
         - Neutral, plain bullets. Avoid emphatic or ALL-CAPS directives (IMPORTANT, CRITICAL, NEVER, MUST NOT, ALWAYS); Entropy's `/doctor` flags them because they bloat prompts and hurt adherence.\n\
         - Leave out prose bans on reading secrets or editing tests/CI. Those belong in deterministic config (`[permissions] hidden_paths` / `write_protected_paths` in `.entropy/config.toml`); mention them in your final reply if relevant instead of writing them into the file.\n\n\
         ## Finish\n\
         Write the file, then reply with a short summary of what you added or changed and suggest running `/doctor` to audit it.",
    );
    if let Some(focus) = focus.map(str::trim).filter(|f| !f.is_empty()) {
        out.push_str("\n\n## User focus\n");
        out.push_str(focus);
    }
    out
}

/// Builds the user-turn prompt for `/commit split`, embedding the pre-split snapshot so the agent
/// knows the result will be verified against it.
pub fn commit_split_prompt(snapshot: &WorkingTreeSnapshot, focus: Option<&str>) -> String {
    let base = match &snapshot.head {
        Some(head) => format!("on top of HEAD `{}`", &head[..head.len().min(12)]),
        None => "on an unborn branch (this will be the first commit)".to_string(),
    };
    let range = match &snapshot.head {
        Some(head) => format!("git log --oneline {}..HEAD", &head[..head.len().min(12)]),
        None => "git log --oneline".to_string(),
    };
    let left = &snapshot.left_untracked;
    let finish = if left.is_empty() {
        "Finish when `git status --short` is empty".to_string()
    } else {
        "Finish when `git status --short` lists only the files under \"Leave untracked\" (as `??`)"
            .to_string()
    };
    let mut out = format!(
        "Split the current uncommitted changes in this Git repository into a series of small, logical commits.\n\n\
         Entropy saved a snapshot of the working tree (tracked files and untracked files, except those listed under \"Leave untracked\") as commit `{snap}` {base}. When you finish, HEAD's tree is compared with that snapshot, so every other current change must end up committed exactly as it is now.\n\n\
         ## Steps\n\
         1. Inspect: `git status --short`, `git diff HEAD --stat`, `git diff HEAD`, and read the untracked files that are not under \"Leave untracked\". Check `git log --oneline -10` for the repository's commit message style.\n\
         2. Plan: group changes into one commit per logical change (feature, fix, refactor, tests, docs, formatting). Order them so each commit makes sense on its own. State the plan briefly before committing.\n\
         3. Commit each group non-interactively:\n\
         \x20  - Whole files: `git add -- <paths>` then `git commit -m \"<subject>\"` (add `-m \"<body>\"` when useful).\n\
         \x20  - Part of a file: write a patch containing only the wanted hunks (start from `git diff -- <path>` and remove the other hunks) and stage it with `git apply --cached <patch-file>`; confirm with `git diff --cached` before committing. Put patch files outside the repository (e.g. under the system temp dir) so they are not committed.\n\
         \x20  - Changes that are already staged go into the next commit; check `git diff --cached` before each commit.\n\
         \x20  - Interactive commands (`git add -p`, `git add -i`, `git commit` without `-m`, editors) are unavailable here.\n\
         4. Only stage and commit. Leave file contents exactly as they are, and avoid `git stash`, `git reset`, `git checkout -- <path>`, `git restore`, `--amend`, and rebasing, so no work can be lost. If a commit hook fails or modifies files, stop and report it.\n\
         5. If some changes do not split cleanly, commit them together in a final commit rather than leaving them uncommitted. If another untracked file looks like a secret, credentials, or generated junk, leave it uncommitted and say so instead (verification will report it as uncommitted).\n\
         6. {finish}, then list the commits you created (`{range}`) and any files you left untracked.",
        snap = &snapshot.commit[..snapshot.commit.len().min(12)],
    );
    if !left.is_empty() {
        use crate::git::LeftUntrackedReason;
        out.push_str(
            "\n\n## Leave untracked\n\
             These files are not in the snapshot. Do not read, stage, commit, edit, or delete them; leave them untracked and mention them in your final summary.",
        );
        if left
            .iter()
            .any(|f| f.reason == LeftUntrackedReason::RemovedFromIndex)
        {
            out.push_str(
                " Files marked \"removed from the index\" were already staged for removal with `git rm --cached`; commit that removal (do not `git add` them again).",
            );
        }
        const MAX_LISTED: usize = 50;
        for f in left.iter().take(MAX_LISTED) {
            out.push_str(&format!("\n- `{}` ({})", f.path, f.reason.label()));
        }
        if left.len() > MAX_LISTED {
            out.push_str(&format!("\n- … and {} more", left.len() - MAX_LISTED));
        }
    }
    if let Some(focus) = focus.map(str::trim).filter(|f| !f.is_empty()) {
        out.push_str("\n\n## User guidance\n");
        out.push_str(focus);
    }
    out
}

/// Normalizes a user- or model-provided session title: collapses whitespace and control
/// characters onto one line, strips surrounding quotes/backticks/markdown heading markers and a
/// trailing period, and caps the length at [`MAX_CHAT_TITLE_CHARS`]. Returns `None` when nothing
/// usable remains.
pub fn sanitize_chat_title(raw: &str) -> Option<String> {
    let first = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("```"))?;
    let mut line = first
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    for prefix in ["Title:", "title:", "TITLE:"] {
        if let Some(rest) = line.strip_prefix(prefix) {
            line = rest.trim().to_string();
        }
    }
    let trimmed = line
        .trim_start_matches('#')
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '*' | '“' | '”'))
        .trim()
        .trim_end_matches('.')
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    let count = trimmed.chars().count();
    if count <= MAX_CHAT_TITLE_CHARS {
        return Some(trimmed.to_string());
    }
    let cut: String = trimmed.chars().take(MAX_CHAT_TITLE_CHARS - 1).collect();
    let cut = cut
        .rsplit_once(' ')
        .map_or(cut.as_str(), |(start, _)| start)
        .trim_end();
    Some(format!("{cut}…"))
}

fn message_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn clip(text: &str, max: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        flat
    } else {
        format!("{}…", flat.chars().take(max).collect::<String>())
    }
}

/// Builds a compact digest of `chat` (first and latest user requests plus the latest assistant
/// reply) for title suggestion, capped at roughly `max_chars`.
pub fn chat_title_digest(chat: &Chat, max_chars: usize) -> String {
    let users: Vec<String> = chat
        .messages
        .iter()
        .filter(|m| m["role"] == "user")
        .filter_map(|m| user_message_title_source(&m["content"]))
        .filter(|s| !s.trim().is_empty())
        .collect();
    let last_assistant = chat
        .messages
        .iter()
        .rev()
        .filter(|m| m["role"] == "assistant")
        .map(|m| message_text(&m["content"]))
        .find(|s| !s.trim().is_empty());
    let budget = max_chars.max(200);
    let mut out = String::new();
    if !chat.title.is_empty() && chat.title != "New chat" {
        out.push_str(&format!("Current title: {}\n", clip(&chat.title, 100)));
    }
    if let Some(first) = users.first() {
        out.push_str(&format!("First request: {}\n", clip(first, budget / 2)));
    }
    let tail: Vec<&String> = users.iter().skip(1).rev().take(2).collect();
    for u in tail.into_iter().rev() {
        out.push_str(&format!("Later request: {}\n", clip(u, budget / 6)));
    }
    if let Some(a) = last_assistant {
        out.push_str(&format!("Latest reply: {}\n", clip(&a, budget / 6)));
    }
    out
}

/// Asks `endpoint` (tool-free, short completion) for a concise session title from a
/// [`chat_title_digest`]. The caller is responsible for masking secrets in `digest`.
///
/// Also returns an estimate of the request's token usage (the text API reports none) so callers
/// can charge it against the session spending cap.
pub async fn suggest_chat_title(
    endpoint: &ModelEndpoint,
    digest: &str,
) -> anyhow::Result<(String, crate::TokenUsage)> {
    let system = "Write a short, specific title (3-7 words, max 60 characters) for this coding session. Use sentence case, no quotes, no trailing period, no markdown. Return only the title.";
    let client = crate::wire::short_http_client_for_endpoint(endpoint);
    let raw = crate::wire::complete_text(&client, endpoint, system, digest, 48, Some(0.2)).await?;
    let usage = crate::TokenUsage::estimate_text(system, digest, &raw);
    let title =
        sanitize_chat_title(&raw).ok_or_else(|| anyhow::anyhow!("The model returned an empty title."))?;
    Ok((title, usage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn init_prompt_adapts_to_existing_files_and_focus() {
        let fresh = init_agents_md_prompt(&[], None);
        assert!(fresh.contains("Create a new `AGENTS.md`"));
        assert!(fresh.contains("/doctor"));
        assert!(!fresh.contains("User focus"));

        let agents = init_agents_md_prompt(&["AGENTS.md"], Some("  testing workflow "));
        assert!(agents.contains("Improve the existing `AGENTS.md`"));
        assert!(agents.contains("Do not overwrite"));
        assert!(agents.ends_with("## User focus\ntesting workflow"));

        let claude = init_agents_md_prompt(&["CLAUDE.md"], None);
        assert!(claude.contains("Improve `CLAUDE.md` in place"));

        let both = init_agents_md_prompt(&["AGENTS.md", "CLAUDE.md"], None);
        assert!(both.contains("duplicated between the two"));
    }

    #[test]
    fn existing_instruction_files_detects_root_files() {
        let dir = std::env::temp_dir().join(format!("entropy-workflows-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(existing_instruction_files(&dir).is_empty());
        std::fs::write(dir.join("CLAUDE.md"), "x").unwrap();
        assert_eq!(existing_instruction_files(&dir), vec!["CLAUDE.md"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn commit_split_prompt_embeds_snapshot_and_guidance() {
        let snap = WorkingTreeSnapshot {
            head: Some("0123456789abcdef0123".into()),
            tree: "t".repeat(40),
            commit: "fedcba9876543210fedc".into(),
            left_untracked: Vec::new(),
        };
        let p = commit_split_prompt(&snap, Some("keep docs separate"));
        assert!(p.contains("`fedcba987654`"));
        assert!(p.contains("HEAD `0123456789ab`"));
        assert!(p.contains("git apply --cached"));
        assert!(p.contains("git log --oneline 0123456789ab..HEAD"));
        assert!(p.ends_with("## User guidance\nkeep docs separate"));

        assert!(p.contains("`git status --short` is empty"));
        assert!(!p.contains("## Leave untracked\n"));

        let unborn = WorkingTreeSnapshot { head: None, ..snap.clone() };
        assert!(commit_split_prompt(&unborn, None).contains("unborn branch"));

        let with_left = WorkingTreeSnapshot {
            left_untracked: vec![
                crate::git::LeftUntrackedFile {
                    path: ".env".into(),
                    reason: crate::git::LeftUntrackedReason::LikelySecret,
                    len: 3,
                    modified_ns: None,
                },
                crate::git::LeftUntrackedFile {
                    path: "old.txt".into(),
                    reason: crate::git::LeftUntrackedReason::RemovedFromIndex,
                    len: 3,
                    modified_ns: None,
                },
            ],
            ..snap
        };
        let p = commit_split_prompt(&with_left, None);
        assert!(p.contains("## Leave untracked\n"), "{p}");
        assert!(p.contains("- `.env` (likely secret)"), "{p}");
        assert!(p.contains("commit that removal"), "{p}");
        assert!(p.contains("lists only the files under"), "{p}");
    }

    #[test]
    fn sanitizes_titles() {
        assert_eq!(
            sanitize_chat_title("  \"Fix   parser\tbug.\" "),
            Some("Fix parser bug".into())
        );
        assert_eq!(
            sanitize_chat_title("Title: `Refactor auth`\nextra"),
            Some("Refactor auth".into())
        );
        assert_eq!(
            sanitize_chat_title("## Heading title"),
            Some("Heading title".into())
        );
        assert_eq!(sanitize_chat_title("a\u{7}b"), Some("a b".into()));
        assert_eq!(sanitize_chat_title("   \n ``` "), None);
        assert_eq!(sanitize_chat_title("\"\""), None);
        let long = "word ".repeat(40);
        let t = sanitize_chat_title(&long).unwrap();
        assert!(t.chars().count() <= MAX_CHAT_TITLE_CHARS, "{t}");
        assert!(t.ends_with('…'));
    }

    #[test]
    fn digest_summarizes_first_and_recent_turns() {
        let mut chat = Chat::new("p");
        chat.messages
            .push(json!({"role": "user", "content": "Add OAuth login"}));
        chat.messages
            .push(json!({"role": "assistant", "content": "Done, added login."}));
        chat.messages
            .push(json!({"role": "user", "content": "Now add tests"}));
        let d = chat_title_digest(&chat, 1000);
        assert!(d.contains("First request: Add OAuth login"), "{d}");
        assert!(d.contains("Later request: Now add tests"), "{d}");
        assert!(d.contains("Latest reply: Done, added login."), "{d}");
        assert!(!d.contains("Current title"), "{d}");
    }
}
