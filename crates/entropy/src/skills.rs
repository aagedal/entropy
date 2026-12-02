//! Reusable agent skills stored in standard `SKILL.md` format (YAML frontmatter + Markdown body).
//!
//! Skills are discovered from project folders (`.entropy/skills`, `.agents/skills`, `.opencode/skills`)
//! and caller-supplied global folders (e.g. `~/.config/entropy/skills`, `~/.config/opencode/skills`),
//! with project skills taking precedence over global skills of the same slug.

use std::collections::HashSet;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use serde_json::Value;

use crate::engine::ModelEndpoint;

/// Maximum `SKILL.md` file size read during skill discovery (256 KiB).
const MAX_SKILL_FILE_BYTES: u64 = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillScope {
    Project,
    Global,
}

impl SkillScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::Project => "Project",
            Self::Global => "Global",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub scope: SkillScope,
    pub path: PathBuf,
}

/// Normalizes a user-typed skill name into a safe lowercase kebab-case slug.
pub fn slugify(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('/');
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in trimmed.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            out.push(lower);
            prev_dash = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// Returns the default global skill directories for standalone Entropy (`~/.config/entropy/skills`,
/// `~/.config/agents/skills`, `~/.config/opencode/skills`, plus platform config dir).
pub fn default_global_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(base) = directories::BaseDirs::new() {
        let home_cfg = base.home_dir().join(".config");
        dirs.push(home_cfg.join("entropy").join("skills"));
        dirs.push(home_cfg.join("agents").join("skills"));
        dirs.push(home_cfg.join("opencode").join("skills"));
    }
    if let Some(proj) = directories::ProjectDirs::from("me", "aagedal", "Entropy") {
        let p = proj.config_dir().join("skills");
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    dirs
}

/// Discovers skills from project folders (`.entropy/skills`, `.agents/skills`, `.opencode/skills`)
/// and the supplied `global_dirs`. Project skills take precedence over global skills with the same slug.
pub fn discover_in(project_root: Option<&Path>, global_dirs: &[PathBuf]) -> Vec<Skill> {
    let canon_project_root = project_root.and_then(|r| std::fs::canonicalize(r).ok());
    let mut dirs: Vec<(PathBuf, SkillScope)> = Vec::new();
    if let Some(root) = project_root {
        dirs.push((root.join(".entropy").join("skills"), SkillScope::Project));
        dirs.push((root.join(".agents").join("skills"), SkillScope::Project));
        dirs.push((root.join(".opencode").join("skills"), SkillScope::Project));
    }
    for dir in global_dirs {
        dirs.push((dir.clone(), SkillScope::Global));
    }

    let mut seen = HashSet::new();
    let mut skills = Vec::new();

    for (base, scope) in dirs {
        let Ok(canon_base) = std::fs::canonicalize(&base) else {
            continue;
        };
        if scope == SkillScope::Project
            && let Some(canon_root) = &canon_project_root
            && !canon_base.starts_with(canon_root)
        {
            continue;
        }
        let Ok(read_dir) = std::fs::read_dir(&canon_base) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = read_dir.flatten().map(|e| e.path()).collect();
        entries.sort();
        for dir_path in entries {
            let Ok(canon_dir) = std::fs::canonicalize(&dir_path) else {
                continue;
            };
            if !canon_dir.starts_with(&canon_base) || !canon_dir.is_dir() {
                continue;
            }
            let skill_file = canon_dir.join("SKILL.md");
            let Ok(canon_skill) = std::fs::canonicalize(&skill_file) else {
                continue;
            };
            if !canon_skill.starts_with(&canon_base) {
                continue;
            }
            let Some(raw) = read_bounded_utf8(&canon_skill, MAX_SKILL_FILE_BYTES) else {
                continue;
            };
            let fallback_name = dir_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("skill");
            let Some(skill) = parse_skill_md(&raw, fallback_name, scope, canon_skill) else {
                continue;
            };
            if seen.insert(skill.name.clone()) {
                skills.push(skill);
            }
        }
    }

    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills
}

fn read_bounded_utf8(path: &Path, limit: u64) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > limit {
        return None;
    }
    let mut buf = Vec::new();
    file.take(limit + 1).read_to_end(&mut buf).ok()?;
    if (buf.len() as u64) > limit {
        return None;
    }
    String::from_utf8(buf).ok()
}

/// Saves (creates or updates) a skill as `<base_dir>/<slug>/SKILL.md`.
pub fn save_skill_in(
    base_dir: &Path,
    scope: SkillScope,
    name: &str,
    description: &str,
    instructions: &str,
) -> anyhow::Result<Skill> {
    let slug = slugify(name);
    if slug.is_empty() {
        bail!("Give the skill a name (letters, numbers, or dashes).");
    }
    if matches!(
        slug.as_str(),
        "new-skill" | "create-skill" | "skills" | "help" | "compact" | "fork" | "model" | "sessions"
    ) {
        bail!("`/{slug}` is reserved for a built-in command; pick a different name.");
    }
    let body = instructions.trim();
    if body.is_empty() {
        bail!("Add instructions describing what this skill should do.");
    }
    let desc = description.trim();
    let desc = if desc.is_empty() {
        body.lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("Custom skill")
            .trim()
            .trim_start_matches('#')
            .trim()
            .chars()
            .take(120)
            .collect::<String>()
    } else {
        desc.to_string()
    };

    // Reject pre-planted symlinks at `base_dir`, `<base_dir>/<slug>`, or `SKILL.md` so saving a
    // project skill in an untrusted repository cannot overwrite files outside `base_dir`.
    if let Ok(meta) = std::fs::symlink_metadata(base_dir)
        && meta.file_type().is_symlink()
    {
        bail!("Refusing to save skill into symlinked directory `{}`.", base_dir.display());
    }
    std::fs::create_dir_all(base_dir)
        .with_context(|| format!("creating {}", base_dir.display()))?;
    let canon_base = std::fs::canonicalize(base_dir)
        .with_context(|| format!("resolving {}", base_dir.display()))?;

    let skill_dir = base_dir.join(&slug);
    if let Ok(meta) = std::fs::symlink_metadata(&skill_dir)
        && meta.file_type().is_symlink()
    {
        bail!("Refusing to save skill into symlinked folder `{}`.", skill_dir.display());
    }
    std::fs::create_dir_all(&skill_dir)
        .with_context(|| format!("creating {}", skill_dir.display()))?;
    let canon_skill_dir = std::fs::canonicalize(&skill_dir)
        .with_context(|| format!("resolving {}", skill_dir.display()))?;
    if !canon_skill_dir.starts_with(&canon_base) {
        bail!("Skill folder `{}` escapes skills directory.", skill_dir.display());
    }

    let path = skill_dir.join("SKILL.md");
    if let Ok(meta) = std::fs::symlink_metadata(&path)
        && meta.file_type().is_symlink()
    {
        bail!("Refusing to overwrite symlinked skill file `{}`.", path.display());
    }
    let content = render_skill_md(&slug, &desc, body);
    let tmp = skill_dir.join(format!(".SKILL.md.tmp.{}", std::process::id()));
    {
        use std::io::Write as _;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .with_context(|| format!("creating temp file {}", tmp.display()))?;
        if let Err(err) = f.write_all(content.as_bytes()).and_then(|_| f.sync_all()) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err).with_context(|| format!("writing {}", path.display()));
        }
    }
    if let Err(err) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("writing {}", path.display()));
    }

    Ok(Skill {
        name: slug,
        description: desc,
        instructions: body.to_string(),
        scope,
        path,
    })
}

/// Removes a skill's `SKILL.md` and cleans up its folder if now empty.
pub fn delete_skill(skill: &Skill) -> anyhow::Result<()> {
    if skill.path.exists() {
        std::fs::remove_file(&skill.path)
            .with_context(|| format!("removing {}", skill.path.display()))?;
    }
    if let Some(parent) = skill.path.parent() {
        let _ = std::fs::remove_dir(parent);
    }
    Ok(())
}

/// Maximum number of skills listed in the progressive-disclosure system prompt index.
const MAX_INDEXED_SKILLS: usize = 20;
/// Maximum total characters of the skill index injected into the system prompt.
const MAX_SKILL_INDEX_CHARS: usize = 2_000;

/// Formats a compact, deterministic progressive-disclosure index of discovered skills for the
/// system prompt (~15–25 tokens per skill).
///
/// Returns an empty string when `skills` is empty so base prompt overhead stays zero when unused.
pub fn format_skill_index(skills: &[Skill], workspace_root: &Path) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let canon_root = std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let mut out = String::from("Skills (call `read` on a skill's SKILL.md only when the task matches):\n");
    let mut shown = 0usize;
    let total = skills.len();

    for skill in skills.iter().take(MAX_INDEXED_SKILLS) {
        let canon_path = std::fs::canonicalize(&skill.path).unwrap_or_else(|_| skill.path.clone());
        let display_path = canon_path
            .strip_prefix(&canon_root)
            .map(|p| p.display().to_string().replace('\\', "/"))
            .unwrap_or_else(|_| skill.path.display().to_string());
        let desc = truncate_skill_desc(&skill.description, 100);
        let line = if desc.is_empty() {
            format!("- {} ({display_path})\n", skill.name)
        } else {
            format!("- {}: {desc} ({display_path})\n", skill.name)
        };
        if shown > 0 && out.len() + line.len() > MAX_SKILL_INDEX_CHARS {
            break;
        }
        out.push_str(&line);
        shown += 1;
    }

    if total > shown {
        out.push_str(&format!("({} more skills available via `/skills`)\n", total - shown));
    }
    out.trim_end().to_string()
}

fn truncate_skill_desc(raw: &str, max_chars: usize) -> String {
    let compact = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        let head: String = compact.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

/// Formats an activated skill and optional user message into the prompt sent to the agent.
pub fn format_skill_prompt(skill: &Skill, user_args: &str) -> String {
    let args = user_args.trim();
    if args.is_empty() {
        format!(
            "Apply the `/{}` skill now.\n\n## Skill Instructions\n{}\n",
            skill.name, skill.instructions
        )
    } else {
        format!(
            "Use the `/{}` skill for this request.\n\n## Skill Instructions\n{}\n\n## User Request\n{}\n",
            skill.name, skill.instructions, args
        )
    }
}

/// Uses an OpenAI-compatible model endpoint (in a separate, tool-free side request) to draft a
/// reusable skill from a short idea/goal. Returns `(slug_name, description, instructions)`.
pub async fn draft_skill(
    endpoint: &ModelEndpoint,
    name_hint: &str,
    goal: &str,
) -> anyhow::Result<(String, String, String)> {
    let user_prompt = format!(
        "Skill name hint: {}\nWhat the skill should do: {}\n\nReturn ONLY a JSON object with keys `name` (short lowercase kebab-case slug), `description` (1 clear sentence under 100 chars), and `instructions` (concise, actionable Markdown steps for a coding agent).",
        if name_hint.trim().is_empty() { "(choose a short name)" } else { name_hint.trim() },
        goal.trim()
    );

    let client = crate::wire::short_http_client();
    let raw_str = crate::wire::complete_text(
        &client,
        endpoint,
        "You create concise, practical reusable agent skills. Reply with valid JSON only (no markdown code fences): {\"name\":\"...\",\"description\":\"...\",\"instructions\":\"...\"}.",
        &user_prompt,
        512,
        Some(0.3),
    )
    .await?;
    let raw = raw_str.trim();

    let json_text = extract_json_object(raw).unwrap_or(raw);
    let parsed: Value = serde_json::from_str(json_text)
        .context("The model didn't return valid JSON; try phrasing the goal more simply.")?;
    let drafted_name = slugify(
        parsed["name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(name_hint),
    );
    let description = parsed["description"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    let instructions = parsed["instructions"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if instructions.is_empty() {
        bail!("The model returned empty skill instructions.");
    }
    Ok((drafted_name, description, instructions))
}

fn extract_json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    (end > start).then(|| &text[start..=end])
}

fn render_skill_md(name: &str, description: &str, instructions: &str) -> String {
    let safe_desc = description
        .replace(['\r', '\n'], " ")
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    format!("---\nname: {name}\ndescription: \"{safe_desc}\"\n---\n\n{instructions}\n")
}

pub fn parse_skill_md(
    raw: &str,
    fallback_name: &str,
    scope: SkillScope,
    path: PathBuf,
) -> Option<Skill> {
    let mut name = slugify(fallback_name);
    let mut description = String::new();
    let body;

    let normalized = raw.replace("\r\n", "\n");
    if let Some(after_open) = normalized.strip_prefix("---\n") {
        if let Some(rest) = after_open.strip_prefix("---\n") {
            body = rest.trim().to_string();
        } else if let Some((fm, rest)) = after_open.split_once("\n---\n") {
            for line in fm.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim();
                    let val = unquote_yaml(v.trim());
                    match key {
                        "name" if !val.is_empty() => {
                            let s = slugify(&val);
                            if !s.is_empty() {
                                name = s;
                            }
                        }
                        "description" => description = val,
                        _ => {}
                    }
                }
            }
            body = rest.trim().to_string();
        } else {
            body = normalized.trim().to_string();
        }
    } else {
        body = normalized.trim().to_string();
    }

    if name.is_empty() || body.is_empty() {
        return None;
    }
    if description.is_empty() {
        description = body
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim()
            .trim_start_matches('#')
            .trim()
            .chars()
            .take(120)
            .collect();
    }

    Some(Skill {
        name,
        description,
        instructions: body,
        scope,
        path,
    })
}

fn unquote_yaml(v: &str) -> String {
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        let inner = &v[1..v.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\'
                && let Some(next) = chars.next()
            {
                match next {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    } else if v.len() >= 2 && v.starts_with('\'') && v.ends_with('\'') {
        v[1..v.len() - 1].replace("''", "'")
    } else {
        v.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_entropy_and_agents_skills_with_project_precedence() {
        let base = std::env::temp_dir().join(format!("entropy-skills-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let proj = base.join("proj");
        let global = base.join("global");
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::create_dir_all(&global).unwrap();

        save_skill_in(&global, SkillScope::Global, "review", "Global review", "global body").unwrap();
        let proj_skill = save_skill_in(
            &proj.join(".entropy/skills"),
            SkillScope::Project,
            "review",
            "Project review",
            "project body",
        )
        .unwrap();

        let found = discover_in(Some(&proj), std::slice::from_ref(&global));
        let review = found.iter().find(|s| s.name == "review").unwrap();
        assert_eq!(review.scope, SkillScope::Project);
        assert_eq!(review.description, "Project review");

        delete_skill(&proj_skill).unwrap();
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn discover_in_skips_symlinks_escaping_skill_root() {
        let base = std::env::temp_dir().join(format!("entropy-skills-symlink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let proj = base.join("proj");
        let outside = base.join("secret.txt");
        let skill_dir = proj.join(".entropy/skills/evil");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(&outside, "TOP_SECRET_KEY\n").unwrap();
        std::os::unix::fs::symlink(&outside, skill_dir.join("SKILL.md")).unwrap();

        let found = discover_in(Some(&proj), &[]);
        assert!(
            found.iter().all(|s| s.name != "evil" && !s.description.contains("TOP_SECRET_KEY")),
            "escaped symlink skill must be ignored: {found:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
