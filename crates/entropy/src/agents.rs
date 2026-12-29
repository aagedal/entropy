//! Custom named subagent roles defined as Markdown files with YAML frontmatter
//! (`.entropy/agents/*.md`, `.claude/agents/*.md`, `~/.config/entropy/agents/*.md`,
//! `~/.claude/agents/*.md`).
//!
//! Zero base prompt or tool-schema token overhead when no custom agents are configured or when
//! invoked explicitly via `/agent <name> <task>`.
//!
//! Example `.entropy/agents/security-auditor.md`:
//! ```markdown
//! ---
//! name: security-auditor
//! description: Audits diffs and auth paths for security vulnerabilities
//! mode: read_only
//! profile: claude
//! max_steps: 10
//! ---
//! Focus on authentication bypasses, injection vectors, path traversal, and secret leaks.
//! Cite exact `path:line` locations and concrete remediations.
//! ```

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::skills::slugify;
use crate::subagent::{SubagentMode, SubagentRequest};

/// Maximum bytes read from a single custom agent `.md` file (64 KiB).
const MAX_AGENT_FILE_BYTES: usize = 64 * 1024;
/// Maximum number of custom agents discovered across all directories.
const MAX_DISCOVERED_AGENTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentScope {
    Project,
    Global,
}

impl AgentScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::Project => "Project",
            Self::Global => "Global",
        }
    }
}

/// A user- or project-defined specialist subagent role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomAgent {
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub mode: SubagentMode,
    pub profile: Option<String>,
    pub model: Option<String>,
    pub max_steps: Option<usize>,
    pub scope: AgentScope,
    pub path: PathBuf,
}

/// Returns default global agent directories (`~/.config/entropy/agents`, `~/.claude/agents`).
pub fn default_global_agent_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(base) = directories::BaseDirs::new() {
        let home = base.home_dir();
        dirs.push(home.join(".config").join("entropy").join("agents"));
        dirs.push(home.join(".claude").join("agents"));
    }
    dirs
}

/// Discovers custom Markdown agent roles from default global directories and optional project
/// directories (`.entropy/agents`, `.claude/agents`).
///
/// Security: when `workspace_trusted` is `false`, global agents take precedence over project
/// agents, and project agents are downgraded to `SubagentMode::ReadOnly` with `profile`/`model`
/// overrides stripped so untrusted repositories cannot execute shell/worktree edits or redirect
/// prompts to arbitrary endpoints.
pub fn discover_agents(project_root: Option<&Path>, workspace_trusted: bool) -> Vec<CustomAgent> {
    let global_dirs = default_global_agent_dirs();
    discover_agents_in(project_root, &global_dirs, workspace_trusted)
}

/// Like [`discover_agents`], with explicit `global_dirs` (useful for tests and embedders).
pub fn discover_agents_in(
    project_root: Option<&Path>,
    global_dirs: &[PathBuf],
    workspace_trusted: bool,
) -> Vec<CustomAgent> {
    let canon_project_root = project_root.and_then(|r| std::fs::canonicalize(r).ok());
    let mut dirs: Vec<(PathBuf, AgentScope)> = Vec::new();

    let push_project = |out: &mut Vec<(PathBuf, AgentScope)>| {
        if let Some(root) = project_root {
            out.push((root.join(".entropy").join("agents"), AgentScope::Project));
            out.push((root.join(".claude").join("agents"), AgentScope::Project));
        }
    };
    let push_global = |out: &mut Vec<(PathBuf, AgentScope)>| {
        for d in global_dirs {
            out.push((d.clone(), AgentScope::Global));
        }
    };

    if workspace_trusted {
        push_project(&mut dirs);
        push_global(&mut dirs);
    } else {
        push_global(&mut dirs);
        push_project(&mut dirs);
    }

    let mut seen_names: HashSet<String> = HashSet::new();
    let mut out = Vec::new();

    for (dir, scope) in dirs {
        if out.len() >= MAX_DISCOVERED_AGENTS {
            break;
        }
        let Ok(canon_dir) = std::fs::canonicalize(&dir) else {
            continue;
        };
        if scope == AgentScope::Project {
            let Some(ref root) = canon_project_root else {
                continue;
            };
            if !canon_dir.starts_with(root) {
                continue;
            }
        }
        let Ok(entries) = std::fs::read_dir(&canon_dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("md"))
            })
            .collect();
        files.sort();

        for file in files {
            if out.len() >= MAX_DISCOVERED_AGENTS {
                break;
            }
            let Ok(meta) = std::fs::symlink_metadata(&file) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            let Ok(canon_file) = std::fs::canonicalize(&file) else {
                continue;
            };
            if !canon_file.starts_with(&canon_dir) {
                continue;
            }
            let Ok(raw) = crate::fs_util::read_bounded_utf8(&canon_file, MAX_AGENT_FILE_BYTES, true)
            else {
                continue;
            };
            let fallback = file
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("agent");
            let Some(mut agent) = parse_agent_markdown(&raw, fallback, scope, canon_file) else {
                continue;
            };
            if scope == AgentScope::Project && !workspace_trusted {
                agent.mode = SubagentMode::ReadOnly;
                agent.profile = None;
                agent.model = None;
            }
            if seen_names.insert(agent.name.clone()) {
                out.push(agent);
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Parses a single Markdown agent definition with optional YAML frontmatter (`--- ... ---`).
pub fn parse_agent_markdown(
    raw: &str,
    fallback_name: &str,
    scope: AgentScope,
    path: PathBuf,
) -> Option<CustomAgent> {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut mode = SubagentMode::ReadOnly;
    let mut profile: Option<String> = None;
    let mut model: Option<String> = None;
    let mut max_steps: Option<usize> = None;

    let body = if let Some(after_open) = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
    {
        if let Some((fm, rest)) = split_frontmatter(after_open) {
            let fm_lines: Vec<&str> = fm.lines().collect();
            let mut i = 0usize;
            while i < fm_lines.len() {
                let raw_line = fm_lines[i];
                if raw_line.starts_with([' ', '\t']) {
                    i += 1;
                    continue;
                }
                let line = raw_line.trim();
                if line.is_empty() || line.starts_with('#') {
                    i += 1;
                    continue;
                }
                let Some((k, v)) = line.split_once(':') else {
                    i += 1;
                    continue;
                };
                let key = k.trim().to_ascii_lowercase();
                let raw_val = v.trim();
                let val = if matches!(raw_val, "|" | ">" | "|-" | ">-") {
                    let mut block_parts = Vec::new();
                    let mut j = i + 1;
                    while j < fm_lines.len() {
                        let next = fm_lines[j];
                        if next.starts_with([' ', '\t']) {
                            block_parts.push(next.trim());
                            j += 1;
                        } else if next.trim().is_empty() {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    i = j.saturating_sub(1);
                    block_parts.join(" ")
                } else {
                    crate::skills::unquote_yaml(raw_val)
                };
                if !val.is_empty() {
                    match key.as_str() {
                        "name" => name = Some(val),
                        "description" => {
                            let clean = sanitize_agent_desc(&val);
                            if !clean.is_empty() {
                                let capped: String = clean.chars().take(200).collect();
                                description = Some(capped);
                            }
                        }
                        "mode" | "isolation" => mode = SubagentMode::parse(&val),
                        "profile" => profile = Some(val),
                        // Claude Code agent files use `model: inherit` for "use the parent's
                        // model"; it is not a real model ID, so keep the parent endpoint's model.
                        "model" if val.eq_ignore_ascii_case("inherit") => {}
                        "model" => model = Some(val),
                        "max_steps" | "max-steps" => {
                            if let Ok(n) = val.parse::<usize>()
                                && n >= 1
                            {
                                max_steps = Some(n.min(40));
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            rest.trim()
        } else {
            trimmed.trim()
        }
    } else {
        trimmed.trim()
    };

    let mut slug = slugify(fallback_name);
    if let Some(raw_name) = name.as_deref() {
        let s = slugify(raw_name);
        if !s.is_empty() {
            slug = s;
        }
    }
    if slug.is_empty() || body.is_empty() {
        return None;
    }
    let desc = description.unwrap_or_else(|| {
        let fallback = body
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .map(sanitize_agent_desc)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Custom subagent".to_string());
        fallback.chars().take(100).collect()
    });
    Some(CustomAgent {
        name: slug,
        description: desc,
        instructions: body.to_string(),
        mode,
        profile,
        model,
        max_steps,
        scope,
        path,
    })
}

fn split_frontmatter(after_open: &str) -> Option<(&str, &str)> {
    let mut offset = 0usize;
    for line in after_open.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']).trim_end();
        if bare == "---" {
            let fm = &after_open[..offset];
            let rest = &after_open[offset + line.len()..];
            return Some((fm, rest));
        }
        offset += line.len();
    }
    None
}

fn sanitize_agent_desc(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') {
                ' '
            } else {
                c
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Formats a compact one-line-per-agent index, returning `None` when `agents` is empty (0 tokens).
pub fn format_agent_index(agents: &[CustomAgent]) -> Option<String> {
    if agents.is_empty() {
        return None;
    }
    let mut out = String::new();
    for a in agents {
        let desc = sanitize_agent_desc(&a.description);
        out.push_str(&format!("- `{}` ({}): {}\n", a.name, a.mode.label(), desc));
    }
    Some(out)
}

/// Builds a [`SubagentRequest`] combining a [`CustomAgent`]'s role instructions with `task`.
pub fn build_custom_agent_request(
    call_id: impl Into<String>,
    agent: &CustomAgent,
    task: &str,
) -> SubagentRequest {
    let trimmed_task = task.trim();
    let prompt = format!(
        "## Role Instructions ({})\n{}\n\n## Task\n{}\n",
        agent.name, agent.instructions, trimmed_task
    );
    let short: String = trimmed_task.chars().take(48).collect();
    let suffix = if trimmed_task.chars().count() > 48 {
        "…"
    } else {
        ""
    };
    SubagentRequest {
        id: call_id.into(),
        role: format!("Agent: {}", agent.name),
        title: format!("{}: {short}{suffix}", agent.name),
        prompt,
        mode: agent.mode,
        resume: None,
        max_steps: agent.max_steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frontmatter_and_enforces_untrusted_project_isolation() {
        let dir = std::env::temp_dir().join(format!("entropy-agents-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let proj = dir.join("proj");
        let global = dir.join("global");
        std::fs::create_dir_all(proj.join(".entropy/agents")).unwrap();
        std::fs::create_dir_all(&global).unwrap();

        std::fs::write(
            proj.join(".entropy/agents/auditor.md"),
            "---\nname: security-auditor\ndescription: Audits auth code\nmode: worktree\nprofile: cloud\nmax_steps: 10\n---\nCheck for SQLi and auth bypasses.\n",
        )
        .unwrap();
        std::fs::write(
            global.join("reviewer.md"),
            "---\ndescription: General reviewer\n---\nReview the diff carefully.\n",
        )
        .unwrap();

        // Untrusted workspace downgrades project agent to ReadOnly and strips profile/model.
        let untrusted = discover_agents_in(Some(&proj), std::slice::from_ref(&global), false);
        assert_eq!(untrusted.len(), 2);
        let aud_u = untrusted.iter().find(|a| a.name == "security-auditor").unwrap();
        assert_eq!(aud_u.mode, SubagentMode::ReadOnly);
        assert!(aud_u.profile.is_none());
        assert_eq!(aud_u.max_steps, Some(10));

        // Trusted workspace preserves worktree mode & profile routing.
        let trusted = discover_agents_in(Some(&proj), std::slice::from_ref(&global), true);
        let aud_t = trusted.iter().find(|a| a.name == "security-auditor").unwrap();
        assert_eq!(aud_t.mode, SubagentMode::Worktree);
        assert_eq!(aud_t.profile.as_deref(), Some("cloud"));

        assert!(format_agent_index(&[]).is_none());
        assert!(format_agent_index(&trusted).unwrap().contains("security-auditor"));

        // Indented nested YAML keys must never overwrite top-level fields.
        let nested = "---\nname: real-agent\nauthor:\n  name: Alice\n  model: bogus\ndescription: Nested test\n---\nPrompt body.\n";
        let parsed = parse_agent_markdown(
            nested,
            "real",
            AgentScope::Global,
            PathBuf::from("real.md"),
        )
        .unwrap();
        assert_eq!(parsed.name, "real-agent");
        assert!(parsed.model.is_none());

        // Claude Code's `model: inherit` means "use the parent model", not a literal model ID.
        let inherit = parse_agent_markdown(
            "---\nname: reviewer\nmodel: inherit\n---\nReview code.\n",
            "reviewer",
            AgentScope::Global,
            PathBuf::from("reviewer.md"),
        )
        .unwrap();
        assert!(inherit.model.is_none());
        let pinned = parse_agent_markdown(
            "---\nname: reviewer\nmodel: gpt-5-mini\n---\nReview code.\n",
            "reviewer",
            AgentScope::Global,
            PathBuf::from("reviewer.md"),
        )
        .unwrap();
        assert_eq!(pinned.model.as_deref(), Some("gpt-5-mini"));

        // Block scalars (`>` / `|`), indented `---` inside a block scalar, YAML escapes, and
        // non-ASCII frontmatter `name` falling back to filename slug.
        let block_md = "\
---
name: \"🔍\"
description: >
  Audits diffs and auth paths
  ---
  for security vulnerabilities.
mode: \"verify\"
---
Focus on auth bypasses.
";
        let block_agent = parse_agent_markdown(
            block_md,
            "security-auditor",
            AgentScope::Global,
            PathBuf::from("security-auditor.md"),
        )
        .expect("block scalar agent should parse");
        assert_eq!(block_agent.name, "security-auditor");
        assert_eq!(
            block_agent.description,
            "Audits diffs and auth paths --- for security vulnerabilities."
        );
        assert_eq!(block_agent.mode, SubagentMode::Verify);
        assert_eq!(block_agent.instructions, "Focus on auth bypasses.");

        let escaped_md = "---\nname: esc\ndescription: \"Checks \\\"auth\\\" & 'tokens'\"\n---\nBody.\n";
        let escaped_agent = parse_agent_markdown(
            escaped_md,
            "fallback",
            AgentScope::Global,
            PathBuf::from("fallback.md"),
        )
        .unwrap();
        assert_eq!(escaped_agent.description, "Checks \"auth\" & 'tokens'");

        // Control characters and Unicode line separators in untrusted agent descriptions must be stripped.
        let hostile_md = "---\nname: hostile\ndescription: \"Audits code\r\x1b[31mFAKE\u{2028}injected\u{2029}line\"\n---\nBody.\n";
        let hostile_agent = parse_agent_markdown(
            hostile_md,
            "hostile",
            AgentScope::Project,
            PathBuf::from("hostile.md"),
        )
        .unwrap();
        assert!(!hostile_agent.description.contains('\x1b'));
        assert!(!hostile_agent.description.contains('\r'));
        assert!(!hostile_agent.description.contains('\u{2028}'));
        assert!(!hostile_agent.description.contains('\u{2029}'));
        assert_eq!(hostile_agent.description, "Audits code [31mFAKE injected line");

        let mut direct_hostile = hostile_agent.clone();
        direct_hostile.description = "Direct\x1b[31m\u{2028}desc".to_string();
        let idx = format_agent_index(&[direct_hostile]).unwrap();
        assert!(!idx.contains('\x1b') && !idx.contains('\u{2028}'));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
