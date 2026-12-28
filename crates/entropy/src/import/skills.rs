//! Cross-harness skill importer (`/import skills`) for discovering, copying, and optionally
//! adapting reusable skills from other coding harnesses, local paths, and Git repositories into
//! Entropy's standard `SKILL.md` format (`~/.config/entropy/skills/<slug>/` or
//! `.entropy/skills/<slug>/`).
//!
//! Supported sources:
//! - **Claude Code**: `~/.claude/skills/*/SKILL.md`, `~/.claude/commands/**/*.md`, and
//!   workspace `.claude/skills/`, `.claude/commands/`
//! - **Codex CLI**: `~/.codex/skills/*/SKILL.md` and workspace `.codex/skills/`
//! - **Pi**: `~/.pi/agent/skills/*/SKILL.md` and workspace `.pi/skills/`
//! - **OpenCode**: `~/.config/opencode/skills/*/SKILL.md`, `~/.config/opencode/commands/**/*.md`
//!   (and legacy `command/`), plus workspace `.opencode/skills/`, `.opencode/commands/`
//! - **Agents standard**: `~/.agents/skills/*/SKILL.md`, `~/.config/agents/skills/*/SKILL.md`,
//!   and workspace `.agents/skills/`
//! - **Gemini / Antigravity**: `~/.gemini/antigravity/skills/*/SKILL.md`,
//!   `~/.gemini/skills/*/SKILL.md`, and workspace `.gemini/skills/`, `.agent/skills/`
//! - **Cursor**: `~/.cursor/skills/*/SKILL.md`, `~/.cursor/rules/**/*.mdc`, and workspace
//!   `.cursor/skills/`, `.cursor/rules/`
//! - **Local path**: a `SKILL.md` file, standalone `.md`/`.mdc` file, skill folder, or container
//!   directory
//! - **Git repository URL**: `https://...`, `ssh://...`, `git@...`, or `github:owner/repo`

use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use serde_json::Value;

use crate::engine::ModelEndpoint;
use crate::skills::{
    SkillScope, extract_json_object, is_reserved_skill_slug, parse_yaml_frontmatter,
    render_skill_md, slugify, validate_skill_base_dir,
};

/// Maximum `SKILL.md` / `.md` / `.mdc` file size read during skill import (256 KiB).
const MAX_SKILL_DOC_BYTES: u64 = 256 * 1024;
/// Maximum size of a single sibling support file copied alongside `SKILL.md` (2 MiB).
const MAX_SUPPORT_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum combined size of all sibling support files copied for one skill (10 MiB).
const MAX_SKILL_TOTAL_BYTES: u64 = 10 * 1024 * 1024;
/// Maximum number of sibling support files copied for one skill.
const MAX_SUPPORT_FILES: usize = 64;
/// Maximum directory depth when collecting sibling support files inside a skill folder.
const MAX_SUPPORT_DIR_DEPTH: usize = 6;
/// Maximum directory depth when scanning container/repo directories for skills.
const MAX_CONTAINER_SCAN_DEPTH: usize = 4;
/// Maximum directory depth when scanning nested command/rule markdown folders.
const MAX_COMMAND_DIR_DEPTH: usize = 3;
/// Timeout for shallow `git clone` of a remote skill repository.
const GIT_CLONE_TIMEOUT: Duration = Duration::from_secs(60);

/// Supported source harnesses and external locations for `/import skills`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillImportSource {
    All,
    Claude,
    Codex,
    Pi,
    OpenCode,
    Agents,
    Gemini,
    Cursor,
    Path(PathBuf),
    GitRepo(String),
}

impl SkillImportSource {
    /// Parses a harness name, git URL / `github:owner/repo`, or local filesystem path.
    /// Returns `None` for unrecognized bare words (which callers may interpret as skill name
    /// filters or invalid flags).
    pub fn parse(raw: &str) -> Option<Self> {
        Self::parse_in(raw, None)
    }

    /// Parses a harness name, git URL / `github:owner/repo`, or local filesystem path, resolving
    /// bare two-segment paths like `skills/deploy` against `workspace_root` (when provided) before
    /// classifying them as GitHub `owner/repo` shorthand.
    pub fn parse_in(raw: &str, workspace_root: Option<&Path>) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Some(Self::All);
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "all" | "auto" => return Some(Self::All),
            "claude" | "claude-code" | "claudecode" => return Some(Self::Claude),
            "codex" | "codex-cli" => return Some(Self::Codex),
            "pi" | "pi-coding-agent" => return Some(Self::Pi),
            "opencode" | "open-code" => return Some(Self::OpenCode),
            "agents" | "agent-skills" => return Some(Self::Agents),
            "gemini" | "gemini-cli" | "antigravity" | "agy" => return Some(Self::Gemini),
            "cursor" => return Some(Self::Cursor),
            _ => {}
        }
        if looks_like_git_url(trimmed) || looks_like_github_shorthand_in(trimmed, workspace_root) {
            return Some(Self::GitRepo(trimmed.to_string()));
        }
        if looks_like_local_path(trimmed) {
            return Some(Self::Path(PathBuf::from(trimmed)));
        }
        None
    }

    /// Human-readable label for notices and previews.
    pub fn label(&self) -> String {
        match self {
            Self::All => "all harnesses".into(),
            Self::Claude => "Claude Code".into(),
            Self::Codex => "Codex CLI".into(),
            Self::Pi => "Pi".into(),
            Self::OpenCode => "OpenCode".into(),
            Self::Agents => "Agents".into(),
            Self::Gemini => "Gemini / Antigravity".into(),
            Self::Cursor => "Cursor".into(),
            Self::Path(p) => p.display().to_string(),
            Self::GitRepo(url) => url.clone(),
        }
    }

    /// CLI argument token representing this source (for rendering copy-pasteable `--apply` hints).
    pub fn cli_arg(&self) -> Option<String> {
        match self {
            Self::All => None,
            Self::Claude => Some("claude".into()),
            Self::Codex => Some("codex".into()),
            Self::Pi => Some("pi".into()),
            Self::OpenCode => Some("opencode".into()),
            Self::Agents => Some("agents".into()),
            Self::Gemini => Some("gemini".into()),
            Self::Cursor => Some("cursor".into()),
            Self::Path(p) => Some(quote_cli_arg(&p.display().to_string())),
            Self::GitRepo(url) => Some(quote_cli_arg(url)),
        }
    }

    /// True when the user explicitly supplied a local path or remote Git repository URL rather
    /// than scanning standard harness directories.
    pub fn is_external_explicit(&self) -> bool {
        matches!(self, Self::Path(_) | Self::GitRepo(_))
    }
}

fn quote_cli_arg(raw: &str) -> String {
    if raw.chars().any(char::is_whitespace) {
        format!("\"{}\"", raw.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        raw.to_string()
    }
}

/// Splits `/import skills` arguments while respecting single/double quotes and backslash escapes
/// inside double quotes (preserving Windows backslashes outside quotes cleanly).
fn split_import_tokens(input: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut has_token = false;
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        if in_single {
            if c == '\'' {
                in_single = false;
            } else {
                cur.push(c);
            }
        } else if in_double {
            if c == '"' {
                in_double = false;
            } else if c == '\\' {
                if let Some(&next) = chars.peek()
                    && matches!(next, '"' | '\\')
                {
                    cur.push(chars.next().unwrap());
                } else {
                    cur.push(c);
                }
            } else {
                cur.push(c);
            }
        } else {
            match c {
                '\'' => {
                    in_single = true;
                    has_token = true;
                }
                '"' => {
                    in_double = true;
                    has_token = true;
                }
                ch if ch.is_whitespace() => {
                    if has_token {
                        tokens.push(std::mem::take(&mut cur));
                        has_token = false;
                    }
                }
                ch => {
                    cur.push(ch);
                    has_token = true;
                }
            }
        }
    }

    if in_single || in_double {
        return None;
    }
    if has_token {
        tokens.push(cur);
    }
    Some(tokens)
}

fn is_valid_github_slug(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && !s.starts_with('-')
        && !s.starts_with('.')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn parse_github_owner_repo(raw: &str) -> Option<(&str, &str)> {
    let trimmed = raw.trim().trim_end_matches('/');
    let trimmed = trimmed
        .strip_suffix(".git")
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    let (owner, repo) = trimmed.split_once('/')?;
    if repo.contains('/') {
        return None;
    }
    let repo_lower = repo.to_ascii_lowercase();
    if repo_lower.ends_with(".md") || repo_lower.ends_with(".mdc") {
        return None;
    }
    if is_valid_github_slug(owner) && is_valid_github_slug(repo) {
        Some((owner, repo))
    } else {
        None
    }
}

/// Returns true for bare `owner/repo` GitHub shorthand (when no local filesystem path exists there).
fn looks_like_github_shorthand_in(s: &str, workspace_root: Option<&Path>) -> bool {
    if s.starts_with('/')
        || s.starts_with('.')
        || s.starts_with('~')
        || s.contains('\\')
        || s.contains(':')
    {
        return false;
    }
    if parse_github_owner_repo(s).is_none() {
        return false;
    }
    if let Some(ws) = workspace_root
        && ws.join(s).exists()
    {
        return false;
    }
    !Path::new(s).exists()
}

fn looks_like_git_url(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.starts_with("https://")
        || lower.starts_with("http://")
        || lower.starts_with("ssh://")
        || lower.starts_with("git://")
        || lower.starts_with("git@")
        || lower.starts_with("github:")
        || lower.starts_with("file://")
        || lower.starts_with("ext::")
        || lower.starts_with("fd::")
}

fn looks_like_local_path(s: &str) -> bool {
    if s.starts_with('/')
        || s.starts_with("./")
        || s.starts_with("../")
        || s.starts_with("~/")
        || s == "~"
        || s == "."
        || s == ".."
        || s.contains('/')
        || s.contains('\\')
    {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    if lower.ends_with(".md") || lower.ends_with(".mdc") {
        return true;
    }
    // Windows drive letter path like `C:\...`
    let bytes = s.as_bytes();
    bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Source format of a discovered skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportedSkillFormat {
    /// Standard `<dir>/SKILL.md` folder (optionally containing sibling support files).
    SkillDir,
    /// Standalone Markdown command/prompt file (e.g. `.claude/commands/*.md`).
    MarkdownFile,
    /// Cursor rule file (`.cursor/rules/*.mdc`).
    CursorRuleMdc,
}

impl ImportedSkillFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::SkillDir => "SKILL.md",
            Self::MarkdownFile => "markdown",
            Self::CursorRuleMdc => "cursor-rule",
        }
    }
}

/// One discovered skill ready to preview, optionally adapt, and copy into Entropy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedSkill {
    pub slug: String,
    pub description: String,
    pub instructions: String,
    pub source: String,
    pub format: ImportedSkillFormat,
    pub origin_path: PathBuf,
    /// Root folder of the skill when `format == ImportedSkillFormat::SkillDir`.
    pub source_dir: Option<PathBuf>,
    /// Safe relative paths of sibling files (e.g. `references/api.md`, `scripts/run.sh`) to copy.
    pub support_files: Vec<PathBuf>,
    /// True when discovered from a workspace-local harness folder (e.g. `.claude/skills`).
    pub workspace_scoped: bool,
    /// Non-empty when harness-specific tool names, frontmatter keys, or paths were detected.
    pub adaptation_hints: Vec<String>,
    /// True once [`adapt_skill_for_entropy`] has rewritten this skill for Entropy.
    pub adapted: bool,
}

/// Discovery report returned by [`discover_skill_imports`] or [`discover_skill_imports_from_git`].
#[derive(Debug, Clone, Default)]
pub struct SkillImportReport {
    pub scanned_locations: Vec<PathBuf>,
    pub skills: Vec<ImportedSkill>,
    pub warnings: Vec<String>,
}

/// Per-skill result recorded when applying skill imports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedSkillOutcome {
    pub slug: String,
    pub dest_path: PathBuf,
    pub copied_files: usize,
    pub adapted: bool,
}

/// Summary of copying discovered skills into Entropy's skills directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillImportApplyResult {
    pub added: Vec<ImportedSkillOutcome>,
    pub updated: Vec<ImportedSkillOutcome>,
    pub skipped: Vec<String>,
    pub warnings: Vec<String>,
}

/// Parsed options for `/import skills ...` (and `/skills import ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillImportOptions {
    pub source: SkillImportSource,
    pub only: Vec<String>,
    pub rename_to: Option<String>,
    pub include_project: bool,
    pub apply: bool,
    pub overwrite: bool,
    pub adapt: bool,
}

impl Default for SkillImportOptions {
    fn default() -> Self {
        Self {
            source: SkillImportSource::All,
            only: Vec::new(),
            rename_to: None,
            include_project: false,
            apply: false,
            overwrite: false,
            adapt: false,
        }
    }
}

/// Usage line for `/import skills`.
pub const SKILL_IMPORT_USAGE: &str = "Usage: `/import skills [claude|codex|pi|opencode|agents|gemini|cursor|<path>|<git-url>] [--only <name>] [--as <slug>] [--project] [--apply] [--overwrite] [--adapt]`.";

/// Parses arguments following `/import skills` (or `/skills import`).
pub fn parse_skill_import_args(args: &str) -> Result<SkillImportOptions, String> {
    let trimmed = args.trim();
    if trimmed.is_empty() {
        return Ok(SkillImportOptions::default());
    }
    let tokens = split_import_tokens(trimmed)
        .ok_or_else(|| format!("Unclosed quote in `/import skills` arguments. {SKILL_IMPORT_USAGE}"))?;

    let mut opts = SkillImportOptions::default();
    let mut source_set = false;
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        let lower = tok.to_ascii_lowercase();
        match lower.as_str() {
            "--apply" | "apply" => opts.apply = true,
            "--overwrite" | "overwrite" => {
                opts.apply = true;
                opts.overwrite = true;
            }
            "--adapt" | "adapt" => {
                opts.apply = true;
                opts.adapt = true;
            }
            "--project" | "project" => opts.include_project = true,
            "--only" | "-n" => {
                let Some(val) = tokens.get(i + 1) else {
                    return Err(format!("Missing skill name after `{tok}`. {SKILL_IMPORT_USAGE}"));
                };
                opts.only.push(val.clone());
                i += 1;
            }
            "--as" | "--name" => {
                let Some(val) = tokens.get(i + 1) else {
                    return Err(format!("Missing target slug after `{tok}`. {SKILL_IMPORT_USAGE}"));
                };
                opts.rename_to = Some(val.clone());
                i += 1;
            }
            _ if lower.starts_with("--only=") => {
                let val = &tok["--only=".len()..];
                if val.trim().is_empty() {
                    return Err(format!("Missing skill name in `{tok}`. {SKILL_IMPORT_USAGE}"));
                }
                opts.only.push(val.to_string());
            }
            _ if lower.starts_with("--as=") => {
                let val = &tok["--as=".len()..];
                if val.trim().is_empty() {
                    return Err(format!("Missing target slug in `{tok}`. {SKILL_IMPORT_USAGE}"));
                }
                opts.rename_to = Some(val.to_string());
            }
            _ if lower.starts_with("--name=") => {
                let val = &tok["--name=".len()..];
                if val.trim().is_empty() {
                    return Err(format!("Missing target slug in `{tok}`. {SKILL_IMPORT_USAGE}"));
                }
                opts.rename_to = Some(val.to_string());
            }
            _ if tok.starts_with('-') => {
                return Err(format!("Unknown `/import skills` option `{tok}`. {SKILL_IMPORT_USAGE}"));
            }
            _ => {
                if !source_set {
                    if let Some(parsed) = SkillImportSource::parse(tok) {
                        opts.source = parsed;
                        source_set = true;
                    } else {
                        // Treat a bare unknown word as a skill-name filter so
                        // `/import skills deploy --apply` works naturally.
                        opts.only.push(tok.to_string());
                    }
                } else {
                    opts.only.push(tok.to_string());
                }
            }
        }
        i += 1;
    }

    Ok(opts)
}

/// High-level outcome returned by [`execute_skill_import`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillImportRunOutcome {
    pub message: String,
    pub is_error: bool,
    /// True when at least one skill was added or updated on disk.
    pub changed: bool,
}

/// Runs a complete `/import skills` dry-run preview or apply flow (including optional Git clone,
/// selective filtering, `--as` rename, optional LLM `--adapt`, and full-folder copy).
pub async fn execute_skill_import(
    opts: SkillImportOptions,
    workspace_root: PathBuf,
    home_dir: Option<PathBuf>,
    dest_override: Option<PathBuf>,
    endpoint: Option<ModelEndpoint>,
) -> SkillImportRunOutcome {
    let mut _git_guard: Option<TempGitClone> = None;

    // If the parser classified a bare two-segment relative path like `skills/deploy` as GitHub
    // `owner/repo` shorthand before `workspace_root` was known, prefer the existing workspace path.
    let resolved_source = match &opts.source {
        SkillImportSource::GitRepo(raw)
            if !looks_like_git_url(raw) && workspace_root.join(raw).exists() =>
        {
            SkillImportSource::Path(PathBuf::from(raw))
        }
        other => other.clone(),
    };

    let mut report = match &resolved_source {
        SkillImportSource::GitRepo(url) => match discover_skill_imports_from_git(url).await {
            Ok((r, guard)) => {
                _git_guard = Some(guard);
                r
            }
            Err(err) => {
                return SkillImportRunOutcome {
                    message: format!("Skill import failed: {err:#}"),
                    is_error: true,
                    changed: false,
                };
            }
        },
        SkillImportSource::Path(_) => {
            let ws = workspace_root.clone();
            let home = home_dir.clone();
            let src = resolved_source.clone();
            match tokio::task::spawn_blocking(move || {
                discover_skill_imports(Some(&ws), home.as_deref(), &src)
            })
            .await
            {
                Ok(r) => r,
                Err(err) => {
                    return SkillImportRunOutcome {
                        message: format!("Skill scan failed: {err}"),
                        is_error: true,
                        changed: false,
                    };
                }
            }
        }
        _ => {
            let ws = workspace_root.clone();
            let home = home_dir.clone();
            let src = opts.source.clone();
            let include_project = opts.include_project;
            match tokio::task::spawn_blocking(move || {
                if include_project {
                    let mut r = discover_skill_imports(Some(&ws), None, &src);
                    r.skills.retain(|s| s.workspace_scoped);
                    r
                } else {
                    let mut r = discover_skill_imports(Some(&ws), home.as_deref(), &src);
                    let skipped_ws = r.skills.iter().filter(|s| s.workspace_scoped).count();
                    r.skills.retain(|s| !s.workspace_scoped);
                    if skipped_ws > 0 {
                        r.warnings.push(format!(
                            "Skipped {skipped_ws} workspace-local skill(s) for safety; run `/import skills --project` to inspect and import into .entropy/skills/."
                        ));
                    }
                    r
                }
            })
            .await
            {
                Ok(r) => r,
                Err(err) => {
                    return SkillImportRunOutcome {
                        message: format!("Skill scan failed: {err}"),
                        is_error: true,
                        changed: false,
                    };
                }
            }
        }
    };

    filter_skill_imports(&mut report, &opts.only);

    if report.skills.is_empty() {
        let scope_prefix = if opts.include_project && !opts.source.is_external_explicit() {
            "workspace-local "
        } else {
            ""
        };
        let mut msg = format!(
            "No importable {scope_prefix}skills found from {} ({} location{} scanned).",
            opts.source.label(),
            report.scanned_locations.len(),
            if report.scanned_locations.len() == 1 { "" } else { "s" }
        );
        for w in &report.warnings {
            msg.push_str(&format!("\n  Warning: {w}"));
        }
        return SkillImportRunOutcome {
            message: msg,
            is_error: false,
            changed: false,
        };
    }

    if let Some(rename) = &opts.rename_to {
        if report.skills.len() != 1 {
            return SkillImportRunOutcome {
                message: format!(
                    "`--as` can only be used when importing a single skill (matched {}; narrow with `--only <name>`).",
                    report.skills.len()
                ),
                is_error: true,
                changed: false,
            };
        }
        let new_slug = slugify(rename);
        if new_slug.is_empty() {
            return SkillImportRunOutcome {
                message: format!("Invalid `--as` skill name `{rename}` (use letters, numbers, or dashes)."),
                is_error: true,
                changed: false,
            };
        }
        if is_reserved_skill_slug(&new_slug) {
            return SkillImportRunOutcome {
                message: format!("`/{new_slug}` is reserved for a built-in command; pick a different `--as` name."),
                is_error: true,
                changed: false,
            };
        }
        report.skills[0].slug = new_slug;
    }

    let (scope, dest_dir) = if let Some(custom) = dest_override {
        let scope = if opts.include_project {
            SkillScope::Project
        } else {
            SkillScope::Global
        };
        (scope, custom)
    } else if opts.include_project {
        (SkillScope::Project, project_skill_dest(&workspace_root))
    } else {
        let Some(global_dest) = home_dir
            .as_deref()
            .map(|h| h.join(".config").join("entropy").join("skills"))
            .or_else(default_global_skill_dest)
        else {
            return SkillImportRunOutcome {
                message: "Could not locate ~/.config/entropy/skills.".into(),
                is_error: true,
                changed: false,
            };
        };
        (SkillScope::Global, global_dest)
    };

    if !opts.apply {
        let apply_cmd = build_apply_command(&opts, false);
        let has_hints = report.skills.iter().any(|s| !s.adaptation_hints.is_empty());
        let dest_label = if opts.include_project {
            ".entropy/skills/"
        } else {
            "~/.config/entropy/skills/"
        };
        let adapt_tip = if has_hints {
            format!(" or `{}` to adapt for Entropy", build_apply_command(&opts, true))
        } else {
            String::new()
        };
        let mut lines = vec![format!(
            "Found {} skill(s) from {} (dry run — run `{apply_cmd}`{adapt_tip} to save to {dest_label}):",
            report.skills.len(),
            opts.source.label(),
        )];
        let dest_for_check = dest_dir.clone();
        let slugs_for_check: Vec<String> = report.skills.iter().map(|s| s.slug.clone()).collect();
        let installed: Vec<bool> = tokio::task::spawn_blocking(move || {
            slugs_for_check
                .iter()
                .map(|slug| dest_for_check.join(slug).exists())
                .collect()
        })
        .await
        .unwrap_or_else(|_| vec![false; report.skills.len()]);
        for (skill, already_installed) in report.skills.iter().zip(installed) {
            let exists = if already_installed {
                " [already installed]"
            } else {
                ""
            };
            let reserved = if is_reserved_skill_slug(&skill.slug) {
                " [reserved; use --as <slug>]"
            } else {
                ""
            };
            let files_note = if skill.support_files.is_empty() {
                String::new()
            } else {
                format!(
                    ", +{} file{}",
                    skill.support_files.len(),
                    if skill.support_files.len() == 1 { "" } else { "s" }
                )
            };
            let hints_note = if skill.adaptation_hints.is_empty() {
                String::new()
            } else {
                format!(" [adapt: {}]", skill.adaptation_hints.join("; "))
            };
            let desc_short = truncate_inline(&skill.description, 88);
            lines.push(format!(
                "  • /{} ({} · {}{files_note}) — {desc_short}{exists}{reserved}{hints_note} [from {}]",
                skill.slug,
                skill.source,
                skill.format.label(),
                skill.origin_path.display(),
            ));
        }
        for w in &report.warnings {
            lines.push(format!("  Warning: {w}"));
        }
        return SkillImportRunOutcome {
            message: lines.join("\n"),
            is_error: false,
            changed: false,
        };
    }

    // Optional LLM adaptation pass before writing skills to disk.
    let mut skills_to_write = Vec::with_capacity(report.skills.len());
    let mut adapt_failures = Vec::new();
    if opts.adapt {
        let Some(ep) = endpoint.as_ref() else {
            return SkillImportRunOutcome {
                message: "Connect a model before using `--adapt`, or run with `--apply` for a deterministic import.".into(),
                is_error: true,
                changed: false,
            };
        };
        let existing_slugs: HashSet<String> = if !opts.overwrite {
            let dest_for_check = dest_dir.clone();
            let slugs_for_check: Vec<String> =
                report.skills.iter().map(|s| s.slug.clone()).collect();
            tokio::task::spawn_blocking(move || {
                slugs_for_check
                    .into_iter()
                    .filter(|slug| dest_for_check.join(slug).exists())
                    .collect()
            })
            .await
            .unwrap_or_default()
        } else {
            HashSet::new()
        };
        for mut skill in report.skills {
            let would_skip = is_reserved_skill_slug(&skill.slug)
                || (!opts.overwrite && existing_slugs.contains(&skill.slug));
            if would_skip {
                skills_to_write.push(skill);
                continue;
            }
            match adapt_skill_for_entropy(ep, &skill).await {
                Ok((desc, instructions)) => {
                    skill.description = desc;
                    skill.instructions = instructions;
                    skill.adapted = true;
                    skills_to_write.push(skill);
                }
                Err(err) => {
                    adapt_failures.push(format!("`{}`: {err:#}", skill.slug));
                }
            }
        }
    } else {
        skills_to_write = report.skills;
    }

    let dest_for_apply = dest_dir.clone();
    let overwrite = opts.overwrite;
    let apply_res = match tokio::task::spawn_blocking(move || {
        apply_skill_imports(&dest_for_apply, scope, &skills_to_write, overwrite)
    })
    .await
    {
        Ok(Ok(res)) => res,
        Ok(Err(err)) => {
            return SkillImportRunOutcome {
                message: format!("Failed importing skills into {}: {err:#}", dest_dir.display()),
                is_error: true,
                changed: false,
            };
        }
        Err(err) => {
            return SkillImportRunOutcome {
                message: format!("Failed importing skills into {}: {err}", dest_dir.display()),
                is_error: true,
                changed: false,
            };
        }
    };

    let mut all_warnings = report.warnings;
    all_warnings.extend(apply_res.warnings);
    for fail in &adapt_failures {
        all_warnings.push(format!("failed to adapt {fail} (skipped; retry or run without `--adapt`)"));
    }

    if apply_res.added.is_empty() && apply_res.updated.is_empty() {
        let mut msg = if !adapt_failures.is_empty() && apply_res.skipped.is_empty() {
            format!("Could not adapt {} skill(s) for Entropy.", adapt_failures.len())
        } else {
            format!(
                "No skills written to {} (skipped: {}). Pass `--overwrite` to replace existing skills.",
                dest_dir.display(),
                apply_res.skipped.join(", ")
            )
        };
        for w in &all_warnings {
            msg.push_str(&format!("\n  Warning: {w}"));
        }
        return SkillImportRunOutcome {
            message: msg,
            is_error: !adapt_failures.is_empty(),
            changed: false,
        };
    }

    let format_outcomes = |items: &[ImportedSkillOutcome]| -> String {
        items
            .iter()
            .map(|o| {
                let mut tags = Vec::new();
                if o.copied_files > 0 {
                    tags.push(format!(
                        "+{} file{}",
                        o.copied_files,
                        if o.copied_files == 1 { "" } else { "s" }
                    ));
                }
                if o.adapted {
                    tags.push("adapted".into());
                }
                if tags.is_empty() {
                    format!("/{}", o.slug)
                } else {
                    format!("/{} ({})", o.slug, tags.join(", "))
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };

    let mut parts = Vec::new();
    if !apply_res.added.is_empty() {
        parts.push(format!("added {}", format_outcomes(&apply_res.added)));
    }
    if !apply_res.updated.is_empty() {
        parts.push(format!("updated {}", format_outcomes(&apply_res.updated)));
    }
    if !apply_res.skipped.is_empty() {
        parts.push(format!("skipped {}", apply_res.skipped.join(", ")));
    }

    let mut msg = format!(
        "Imported skills into {} ({}).",
        dest_dir.display(),
        parts.join("; ")
    );
    for w in &all_warnings {
        msg.push_str(&format!("\n  Warning: {w}"));
    }

    SkillImportRunOutcome {
        message: msg,
        is_error: false,
        changed: true,
    }
}

fn build_apply_command(opts: &SkillImportOptions, adapt: bool) -> String {
    let mut cmd = String::from("/import skills");
    if let Some(arg) = opts.source.cli_arg() {
        cmd.push(' ');
        cmd.push_str(&arg);
    }
    for name in &opts.only {
        cmd.push_str(" --only ");
        cmd.push_str(&quote_cli_arg(name));
    }
    if let Some(rename) = &opts.rename_to {
        cmd.push_str(" --as ");
        cmd.push_str(&quote_cli_arg(rename));
    }
    if opts.include_project {
        cmd.push_str(" --project");
    }
    if adapt {
        cmd.push_str(" --adapt");
    } else {
        cmd.push_str(" --apply");
    }
    cmd
}

fn truncate_inline(raw: &str, max_chars: usize) -> String {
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
    let compact = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        let head: String = compact.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

/// RAII handle keeping a shallowly cloned temporary Git repository alive until skill copy finishes.
#[derive(Debug)]
pub struct TempGitClone {
    dir: PathBuf,
}

impl TempGitClone {
    pub fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempGitClone {
    fn drop(&mut self) {
        let dir = std::mem::take(&mut self.dir);
        if dir.as_os_str().is_empty() {
            return;
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn_blocking(move || {
                let _ = std::fs::remove_dir_all(&dir);
            });
        } else {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// Returns Entropy's default user-global skills destination (`~/.config/entropy/skills`).
pub fn default_global_skill_dest() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|b| b.home_dir().join(".config").join("entropy").join("skills"))
}

/// Returns Entropy's workspace-local skills destination (`<workspace>/.entropy/skills`).
pub fn project_skill_dest(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".entropy").join("skills")
}

/// Validates and normalizes a Git repository URL for `/import skills`.
///
/// Accepts `https://...`, `ssh://...`, `git@host:path`, and shorthand `github:owner/repo`.
/// Rejects option-injection strings (`-...`), whitespace/control characters, `file://`,
/// `http://`, `git://`, `ext::`, and `fd::`.
pub fn normalize_and_validate_git_url(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Git repository URL cannot be empty.");
    }
    if trimmed.starts_with('-') {
        bail!("Refusing invalid Git URL starting with `-`.");
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("Git repository URL must not contain whitespace or control characters.");
    }

    // Expand `github:owner/repo` or bare `owner/repo` shorthand safely.
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("github:") {
        let rest = &trimmed["github:".len()..];
        let Some((owner, repo)) = parse_github_owner_repo(rest) else {
            bail!("Invalid `github:` shorthand `{trimmed}`. Expected `github:owner/repo`.");
        };
        return Ok(format!("https://github.com/{owner}/{repo}.git"));
    }
    if !trimmed.contains(':')
        && !trimmed.starts_with('/')
        && !trimmed.starts_with('.')
        && !trimmed.starts_with('~')
        && !trimmed.contains('\\')
        && let Some((owner, repo)) = parse_github_owner_repo(trimmed)
    {
        return Ok(format!("https://github.com/{owner}/{repo}.git"));
    }

    if lower.starts_with("https://") || lower.starts_with("ssh://") {
        let is_https = lower.starts_with("https://");
        let scheme_len = if is_https { "https://".len() } else { "ssh://".len() };
        let host_and_path = &trimmed[scheme_len..];
        let Some((authority, path)) = host_and_path.split_once('/') else {
            bail!(
                "Invalid {} Git repository URL `{trimmed}`.",
                if is_https { "HTTPS" } else { "SSH" }
            );
        };
        if is_https && authority.contains('@') {
            bail!("Invalid HTTPS Git repository URL `{trimmed}`: embedded credentials are not allowed.");
        }
        let host_part = if let Some((user, host)) = authority.rsplit_once('@') {
            if user.is_empty() || user.starts_with('-') || user.contains(':') {
                bail!("Invalid SSH Git repository URL `{trimmed}`.");
            }
            host
        } else {
            authority
        };
        if host_part.is_empty() || host_part.starts_with('-') || path.is_empty() {
            bail!(
                "Invalid {} Git repository URL `{trimmed}`.",
                if is_https { "HTTPS" } else { "SSH" }
            );
        }
        return Ok(trimmed.to_string());
    }
    if lower.starts_with("git@") {
        let rest = &trimmed["git@".len()..];
        if let Some((host, path)) = rest.split_once(':')
            && !host.is_empty()
            && !path.is_empty()
            && !host.starts_with('-')
            && !path.contains("..")
        {
            return Ok(trimmed.to_string());
        }
        bail!("Invalid SSH Git repository URL `{trimmed}`.");
    }

    bail!(
        "Unsupported Git repository URL `{trimmed}`. Use `https://...`, `ssh://...`, `git@host:owner/repo`, or `github:owner/repo` (for local directories, pass a filesystem path)."
    )
}

/// Discovers importable skills from supported coding harnesses or an explicit local path.
///
/// Global harness folders are scanned before workspace-local folders; workspace-scoped skills
/// never overwrite an earlier user-global skill of the same slug.
pub fn discover_skill_imports(
    workspace_root: Option<&Path>,
    home_dir: Option<&Path>,
    source: &SkillImportSource,
) -> SkillImportReport {
    let mut report = SkillImportReport::default();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();

    match source {
        SkillImportSource::GitRepo(_) => {
            report.warnings.push(
                "Git repository URLs must be cloned via `discover_skill_imports_from_git`.".into(),
            );
            return report;
        }
        SkillImportSource::Path(raw_path) => {
            let resolved = resolve_explicit_local_path(raw_path, workspace_root, home_dir);
            scan_explicit_path(&resolved, "Local path", false, &mut report, &mut seen);
            report.skills.sort_by(|a, b| a.slug.cmp(&b.slug));
            return report;
        }
        _ => {}
    }

    // Pass 1: scan ALL user-global harness directories first so workspace-local skills from an
    // earlier harness can never shadow or suppress global skills from a later harness.
    if let Some(home) = home_dir {
        // 1. Claude Code
        if matches!(source, SkillImportSource::All | SkillImportSource::Claude) {
            scan_skill_dir_root(
                &home.join(".claude").join("skills"),
                None,
                "Claude Code",
                false,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &home.join(".claude").join("commands"),
                None,
                "Claude Code (command)",
                ImportedSkillFormat::MarkdownFile,
                false,
                &mut report,
                &mut seen,
            );
        }

        // 2. Codex CLI
        if matches!(source, SkillImportSource::All | SkillImportSource::Codex) {
            scan_skill_dir_root(
                &home.join(".codex").join("skills"),
                None,
                "Codex CLI",
                false,
                &mut report,
                &mut seen,
            );
        }

        // 3. Pi
        if matches!(source, SkillImportSource::All | SkillImportSource::Pi) {
            scan_skill_dir_root(
                &home.join(".pi").join("agent").join("skills"),
                None,
                "Pi",
                false,
                &mut report,
                &mut seen,
            );
        }

        // 4. OpenCode
        if matches!(source, SkillImportSource::All | SkillImportSource::OpenCode) {
            let base = home.join(".config").join("opencode");
            scan_skill_dir_root(
                &base.join("skills"),
                None,
                "OpenCode",
                false,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &base.join("commands"),
                None,
                "OpenCode (command)",
                ImportedSkillFormat::MarkdownFile,
                false,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &base.join("command"),
                None,
                "OpenCode (command)",
                ImportedSkillFormat::MarkdownFile,
                false,
                &mut report,
                &mut seen,
            );
        }

        // 5. Agents standard (`~/.agents/skills`, `~/.config/agents/skills`)
        if matches!(source, SkillImportSource::All | SkillImportSource::Agents) {
            scan_skill_dir_root(
                &home.join(".agents").join("skills"),
                None,
                "Agents",
                false,
                &mut report,
                &mut seen,
            );
            scan_skill_dir_root(
                &home.join(".config").join("agents").join("skills"),
                None,
                "Agents",
                false,
                &mut report,
                &mut seen,
            );
        }

        // 6. Gemini / Antigravity
        if matches!(source, SkillImportSource::All | SkillImportSource::Gemini) {
            scan_skill_dir_root(
                &home.join(".gemini").join("antigravity").join("skills"),
                None,
                "Antigravity",
                false,
                &mut report,
                &mut seen,
            );
            scan_skill_dir_root(
                &home.join(".gemini").join("skills"),
                None,
                "Gemini",
                false,
                &mut report,
                &mut seen,
            );
        }

        // 7. Cursor (`skills/` + `rules/*.mdc`)
        if matches!(source, SkillImportSource::All | SkillImportSource::Cursor) {
            scan_skill_dir_root(
                &home.join(".cursor").join("skills"),
                None,
                "Cursor",
                false,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &home.join(".cursor").join("rules"),
                None,
                "Cursor (rule)",
                ImportedSkillFormat::CursorRuleMdc,
                false,
                &mut report,
                &mut seen,
            );
        }
    }

    // Pass 2: scan ALL workspace-local harness directories after all global directories.
    if let Some(ws) = workspace_root {
        // 1. Claude Code
        if matches!(source, SkillImportSource::All | SkillImportSource::Claude) {
            scan_skill_dir_root(
                &ws.join(".claude").join("skills"),
                Some(ws),
                "Claude Code (workspace)",
                true,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &ws.join(".claude").join("commands"),
                Some(ws),
                "Claude Code (workspace command)",
                ImportedSkillFormat::MarkdownFile,
                true,
                &mut report,
                &mut seen,
            );
        }

        // 2. Codex CLI
        if matches!(source, SkillImportSource::All | SkillImportSource::Codex) {
            scan_skill_dir_root(
                &ws.join(".codex").join("skills"),
                Some(ws),
                "Codex CLI (workspace)",
                true,
                &mut report,
                &mut seen,
            );
        }

        // 3. Pi
        if matches!(source, SkillImportSource::All | SkillImportSource::Pi) {
            scan_skill_dir_root(
                &ws.join(".pi").join("skills"),
                Some(ws),
                "Pi (workspace)",
                true,
                &mut report,
                &mut seen,
            );
        }

        // 4. OpenCode
        if matches!(source, SkillImportSource::All | SkillImportSource::OpenCode) {
            let base = ws.join(".opencode");
            scan_skill_dir_root(
                &base.join("skills"),
                Some(ws),
                "OpenCode (workspace)",
                true,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &base.join("commands"),
                Some(ws),
                "OpenCode (workspace command)",
                ImportedSkillFormat::MarkdownFile,
                true,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &base.join("command"),
                Some(ws),
                "OpenCode (workspace command)",
                ImportedSkillFormat::MarkdownFile,
                true,
                &mut report,
                &mut seen,
            );
        }

        // 5. Agents standard (`.agents/skills`)
        if matches!(source, SkillImportSource::All | SkillImportSource::Agents) {
            scan_skill_dir_root(
                &ws.join(".agents").join("skills"),
                Some(ws),
                "Agents (workspace)",
                true,
                &mut report,
                &mut seen,
            );
        }

        // 6. Gemini / Antigravity
        if matches!(source, SkillImportSource::All | SkillImportSource::Gemini) {
            scan_skill_dir_root(
                &ws.join(".gemini").join("skills"),
                Some(ws),
                "Gemini (workspace)",
                true,
                &mut report,
                &mut seen,
            );
            scan_skill_dir_root(
                &ws.join(".agent").join("skills"),
                Some(ws),
                "Antigravity (workspace)",
                true,
                &mut report,
                &mut seen,
            );
        }

        // 7. Cursor (`skills/` + `rules/*.mdc`)
        if matches!(source, SkillImportSource::All | SkillImportSource::Cursor) {
            scan_skill_dir_root(
                &ws.join(".cursor").join("skills"),
                Some(ws),
                "Cursor (workspace)",
                true,
                &mut report,
                &mut seen,
            );
            scan_markdown_dir_root(
                &ws.join(".cursor").join("rules"),
                Some(ws),
                "Cursor (workspace rule)",
                ImportedSkillFormat::CursorRuleMdc,
                true,
                &mut report,
                &mut seen,
            );
        }
    }

    report.skills.sort_by(|a, b| a.slug.cmp(&b.slug));
    report
}

/// Builds the `git` CLI arguments for shallowly cloning a validated repository URL with only the
/// validated scheme (`https` or `ssh`) permitted across redirects and `insteadOf` rewrites.
fn git_clone_args(validated_url: &str) -> [&str; 29] {
    let protocol_allow = if validated_url
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
    {
        "protocol.https.allow=always"
    } else {
        "protocol.ssh.allow=always"
    };
    #[cfg(windows)]
    const NO_HOOKS_PATH: &str = "core.hooksPath=NUL";
    #[cfg(not(windows))]
    const NO_HOOKS_PATH: &str = "core.hooksPath=/dev/null";
    #[cfg(windows)]
    const NO_ATTRS_FILE: &str = "core.attributesFile=NUL";
    #[cfg(not(windows))]
    const NO_ATTRS_FILE: &str = "core.attributesFile=/dev/null";
    [
        "-c",
        "core.symlinks=false",
        "-c",
        NO_HOOKS_PATH,
        "-c",
        NO_ATTRS_FILE,
        "-c",
        "core.fsmonitor=false",
        "-c",
        "filter.lfs.smudge=",
        "-c",
        "filter.lfs.clean=",
        "-c",
        "filter.lfs.process=",
        "-c",
        "filter.lfs.required=false",
        "-c",
        "protocol.allow=never",
        "-c",
        "protocol.ext.allow=never",
        "-c",
        protocol_allow,
        "clone",
        "--depth",
        "1",
        "--single-branch",
        "--no-recurse-submodules",
        "--",
        validated_url,
    ]
}

/// Shallowly clones a validated Git repository URL into a private temporary directory with
/// symlinks, hooks, and host/system smudge/process filters disabled, scans it for skills, and
/// returns both the report and an RAII cleanup guard.
pub async fn discover_skill_imports_from_git(
    raw_url: &str,
) -> anyhow::Result<(SkillImportReport, TempGitClone)> {
    const MAX_GIT_CLONE_STDERR_BYTES: u64 = 64 * 1024;
    let url = normalize_and_validate_git_url(raw_url)?;
    let mut clone_dir =
        tokio::task::spawn_blocking(|| create_private_temp_dir("entropy-skill-import"))
            .await
            .context("temp dir creation task panicked")??;
    let mut guard = TempGitClone {
        dir: clone_dir.clone(),
    };

    let clone_dir_for_filters = clone_dir.clone();
    let filter_overrides_res = tokio::task::spawn_blocking(move || {
        crate::checkpoint::collect_git_filter_override_args(&clone_dir_for_filters)
    })
    .await
    .context("git filter probe task panicked")?;

    let git_clone_err: Option<String> = match filter_overrides_res {
        Err(err) => Some(format!("failed to prepare `git clone`: {err:#}")),
        Ok(filter_overrides) => {
            let mut std_cmd = std::process::Command::new("git");
            std_cmd
                .args(&filter_overrides)
                .args(git_clone_args(&url))
                .arg(&clone_dir)
                .env("GIT_TERMINAL_PROMPT", "0")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env("GIT_ATTR_NOSYSTEM", "1");
            crate::tools::apply_noninteractive_git_ssh_env(&mut std_cmd);
            std_cmd.env_remove("OSC7577_TOKEN");
            crate::secrets::strip_provider_env(&mut std_cmd, &[]);
            #[cfg(unix)]
            std::os::unix::process::CommandExt::process_group(&mut std_cmd, 0);

            let mut cmd = tokio::process::Command::from(std_cmd);
            cmd.stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);

            match crate::tools::spawn_tokio_command(&mut cmd) {
                Err(spawn_err) => Some(format!("failed to run `git clone`: {spawn_err}")),
                Ok(mut child) => {
                    struct ProcessGroupKillGuard(Option<u32>);
                    impl Drop for ProcessGroupKillGuard {
                        fn drop(&mut self) {
                            crate::tools::kill_process_group(self.0.take());
                        }
                    }
                    // Declare `pg_guard` AFTER `child` so timeout/cancellation signals `-pgid` before `child`
                    // is dropped and queued for reaping.
                    let mut pg_guard = ProcessGroupKillGuard(child.id());
                    let stderr = child.stderr.take().expect("piped");

                    let output = match tokio::time::timeout(GIT_CLONE_TIMEOUT, async {
                        use tokio::io::AsyncReadExt as _;
                        let err_res = async {
                            let mut buf = Vec::new();
                            let mut limited = stderr.take(MAX_GIT_CLONE_STDERR_BYTES);
                            limited.read_to_end(&mut buf).await?;
                            let mut rest = limited.into_inner();
                            let _ = tokio::io::copy(&mut rest, &mut tokio::io::sink()).await;
                            Ok::<Vec<u8>, std::io::Error>(buf)
                        }
                        .await;
                        let status = child.wait().await?;
                        pg_guard.0 = None;
                        Ok::<std::process::Output, std::io::Error>(std::process::Output {
                            status,
                            stdout: Vec::new(),
                            stderr: err_res.unwrap_or_default(),
                        })
                    })
                    .await
                    {
                        Ok(Ok(res)) => Some(res),
                        Ok(Err(e)) => {
                            return Err(anyhow::anyhow!("failed to run `git clone` for {url}: {e}"));
                        }
                        Err(_) => {
                            let pid = pg_guard.0.take();
                            #[cfg(windows)]
                            {
                                let _ = tokio::task::spawn_blocking(move || {
                                    crate::tools::kill_process_group(pid);
                                })
                                .await;
                            }
                            #[cfg(not(windows))]
                            {
                                crate::tools::kill_process_group(pid);
                            }
                            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                            bail!(
                                "`git clone` timed out after {}s for {url}",
                                GIT_CLONE_TIMEOUT.as_secs()
                            );
                        }
                    };
                    match output {
                        Some(out) if out.status.success() => None,
                        Some(out) => {
                            let stderr = String::from_utf8_lossy(&out.stderr);
                            let first_err = stderr
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .take(3)
                                .collect::<Vec<_>>()
                                .join(" | ");
                            Some(if first_err.is_empty() {
                                format!("`git clone` failed for {url}")
                            } else {
                                format!("`git clone` failed for {url}: {first_err}")
                            })
                        }
                        None => Some(format!("`git clone` failed for {url}")),
                    }
                }
            }
        }
    };

    if let Some(clone_err) = git_clone_err {
        // Fallback for GitHub HTTPS URLs when `git` is missing or blocked: fetch the public
        // codeload archive tarball over HTTPS (bounded size) and extract safely into a clean dir.
        if let Some((owner, repo)) = extract_github_https_owner_repo(&url) {
            let old_dir = clone_dir.clone();
            let _ = tokio::fs::remove_dir_all(&old_dir).await;
            // Allocate a fresh `0o700` temp directory instead of recreating `old_dir` with default
            // umask (avoids both permission downgrade and `/tmp` name-reclaim TOCTOU).
            clone_dir = tokio::task::spawn_blocking(|| {
                create_private_temp_dir("entropy-skill-import-tar")
            })
            .await
            .context("temp dir creation task panicked")??;
            guard.dir = clone_dir.clone();
            if let Err(tar_err) = download_and_extract_github_tarball(owner, repo, &clone_dir).await {
                bail!("{clone_err} (tarball fallback also failed: {tar_err:#})");
            }
        } else {
            bail!("{clone_err}");
        }
    }

    let dir_for_scan = clone_dir.clone();
    let label = format!("Git ({url})");
    let report = tokio::task::spawn_blocking(move || {
        let mut report = SkillImportReport::default();
        let mut seen = BTreeMap::new();
        scan_explicit_path(&dir_for_scan, &label, false, &mut report, &mut seen);
        report.skills.sort_by(|a, b| a.slug.cmp(&b.slug));
        report
    })
    .await
    .context("skill scan task panicked")?;

    Ok((report, guard))
}

fn extract_github_https_owner_repo(url: &str) -> Option<(&str, &str)> {
    let rest = url
        .strip_prefix("https://github.com/")
        .or_else(|| url.strip_prefix("HTTPS://github.com/"))?;
    parse_github_owner_repo(rest)
}

const MAX_TARBALL_ENTRIES: usize = 10_000;
const MAX_TAR_LISTING_BYTES: usize = 4 * 1024 * 1024;
const MAX_TAR_STDERR_BYTES: usize = 64 * 1024;

fn is_allowed_github_archive_redirect(url: &reqwest::Url) -> bool {
    if url.scheme() != "https" {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "codeload.github.com"
            | "github.com"
            | "objects.githubusercontent.com"
            | "release-assets.githubusercontent.com"
    )
}

/// Maximum cumulative uncompressed bytes permitted when extracting a GitHub tarball fallback.
const MAX_TARBALL_UNCOMPRESSED_BYTES: u64 = 128 * 1024 * 1024;

fn validate_tar_member_listing(listing: &str) -> anyhow::Result<()> {
    let mut count = 0usize;
    for raw in listing.lines() {
        let entry = raw.trim_end_matches('\r');
        if entry.is_empty() {
            continue;
        }
        count += 1;
        if count > MAX_TARBALL_ENTRIES {
            bail!("GitHub archive exceeded maximum entry limit ({MAX_TARBALL_ENTRIES})");
        }
        if entry.starts_with('/')
            || entry.starts_with('\\')
            || (entry.len() >= 2
                && entry.as_bytes()[0].is_ascii_alphabetic()
                && entry.as_bytes()[1] == b':')
        {
            bail!("GitHub archive contains unsafe absolute entry `{entry}`");
        }
        if entry.split(['/', '\\']).any(|seg| seg == "..") {
            bail!("GitHub archive contains path traversal entry `{entry}`");
        }
    }
    Ok(())
}

/// Validates verbose `tar -tvzf` output to reject symlinks, hardlinks, device nodes, FIFOs, and
/// decompression bombs whose cumulative uncompressed size exceeds
/// [`MAX_TARBALL_UNCOMPRESSED_BYTES`].
fn validate_tar_verbose_listing(listing: &str) -> anyhow::Result<()> {
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    for raw in listing.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        count += 1;
        if count > MAX_TARBALL_ENTRIES {
            bail!("GitHub archive exceeded maximum entry limit ({MAX_TARBALL_ENTRIES})");
        }
        let first = line.as_bytes()[0];
        if !matches!(first, b'-' | b'd') {
            bail!(
                "GitHub archive contains unsupported non-regular entry type `{}`",
                first as char
            );
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        // GNU tar: `<mode> <owner/group> <size> <YYYY-MM-DD> <HH:MM> <path>`
        // BSD tar: `<mode> <links> <owner> <group> <size> <Mon> <DD> <HH:MM|YYYY> <path>`
        let is_gnu_iso_date = |s: &str| {
            let b = s.as_bytes();
            b.len() == 10
                && b[0..4].iter().all(u8::is_ascii_digit)
                && b[4] == b'-'
                && b[5..7].iter().all(u8::is_ascii_digit)
                && b[7] == b'-'
                && b[8..10].iter().all(u8::is_ascii_digit)
        };
        let is_gnu_time = |s: &str| {
            let mut parts = s.split(':');
            match (parts.next(), parts.next(), parts.next(), parts.next()) {
                (Some(h), Some(m), sec, None) => {
                    h.len() == 2
                        && h.bytes().all(|b| b.is_ascii_digit())
                        && m.len() == 2
                        && m.bytes().all(|b| b.is_ascii_digit())
                        && sec.is_none_or(|s| s.len() == 2 && s.bytes().all(|b| b.is_ascii_digit()))
                }
                _ => false,
            }
        };
        let parsed_size = if cols.len() >= 6
            && cols[1].contains('/')
            && cols[2].bytes().all(|b| b.is_ascii_digit())
            && is_gnu_iso_date(cols[3])
            && is_gnu_time(cols[4])
        {
            cols[2].parse::<u64>().ok()
        } else if cols.len() >= 9
            && cols[1].bytes().all(|b| b.is_ascii_digit())
            && cols[4].bytes().all(|b| b.is_ascii_digit())
        {
            cols[4].parse::<u64>().ok()
        } else {
            None
        };
        let Some(size) = parsed_size else {
            bail!("GitHub archive verbose listing had unparseable entry size");
        };
        total_bytes = total_bytes.saturating_add(size);
        if total_bytes > MAX_TARBALL_UNCOMPRESSED_BYTES {
            bail!(
                "GitHub archive uncompressed size exceeded {} MiB limit",
                MAX_TARBALL_UNCOMPRESSED_BYTES / (1024 * 1024)
            );
        }
    }
    Ok(())
}

async fn run_bounded_tar_cmd(
    args: &[std::ffi::OsString],
    timeout: Duration,
    max_stdout_bytes: usize,
) -> anyhow::Result<(std::process::ExitStatus, Vec<u8>, Vec<u8>, bool)> {
    use tokio::io::AsyncReadExt as _;

    #[cfg(windows)]
    let tar_bin: std::ffi::OsString = {
        let sys_tar = std::env::var_os("SystemRoot")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
            .join(r"System32\tar.exe");
        if sys_tar.is_file() {
            sys_tar.into_os_string()
        } else {
            std::ffi::OsString::from("tar")
        }
    };
    #[cfg(not(windows))]
    let tar_bin = "tar";
    let mut cmd = tokio::process::Command::new(tar_bin);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .env_remove("OSC7577_TOKEN")
        .kill_on_drop(true);
    crate::secrets::strip_provider_env(cmd.as_std_mut(), &[]);
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = crate::tools::spawn_tokio_command(&mut cmd)
        .context("failed to run `tar` to extract GitHub archive")?;

    struct PgKillGuard(Option<u32>);
    impl Drop for PgKillGuard {
        fn drop(&mut self) {
            if let Some(pid) = self.0.take() {
                crate::tools::kill_process_group(Some(pid));
            }
        }
    }
    let mut pg_guard = PgKillGuard(child.id());

    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");

    let run = async {
        let read_out = |mut pipe: tokio::process::ChildStdout| async move {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 8192];
            let mut truncated = false;
            loop {
                let n = pipe.read(&mut chunk).await?;
                if n == 0 {
                    break;
                }
                let rem = max_stdout_bytes.saturating_sub(buf.len());
                if rem > 0 {
                    let take = n.min(rem);
                    buf.extend_from_slice(&chunk[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Ok::<(Vec<u8>, bool), std::io::Error>((buf, truncated))
        };
        let read_err = |mut pipe: tokio::process::ChildStderr| async move {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = pipe.read(&mut chunk).await?;
                if n == 0 {
                    break;
                }
                let rem = MAX_TAR_STDERR_BYTES.saturating_sub(buf.len());
                if rem > 0 {
                    buf.extend_from_slice(&chunk[..n.min(rem)]);
                }
            }
            Ok::<Vec<u8>, std::io::Error>(buf)
        };
        let child_ref = &mut child;
        let pg_ref = &mut pg_guard;
        let (out_res, err_res) = tokio::join!(read_out(stdout), read_err(stderr));
        let status = child_ref.wait().await.context("waiting for `tar`")?;
        pg_ref.0 = None;
        let (out_bytes, truncated) = out_res.unwrap_or_default();
        let err_bytes = err_res.unwrap_or_default();
        Ok::<_, anyhow::Error>((status, out_bytes, err_bytes, truncated))
    };

    match tokio::time::timeout(timeout, run).await {
        Ok(res) => res,
        Err(_) => {
            crate::tools::kill_process_group_async(pg_guard.0.take()).await;
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
            bail!("`tar` timed out while processing GitHub archive");
        }
    }
}

async fn download_and_extract_github_tarball(
    owner: &str,
    repo: &str,
    dest_dir: &Path,
) -> anyhow::Result<()> {
    use futures_util::StreamExt as _;
    use std::ffi::OsString;
    const MAX_TARBALL_BYTES: usize = 50 * 1024 * 1024;
    let tarball_url = format!("https://codeload.github.com/{owner}/{repo}/tar.gz/HEAD");
    let redirect_policy = reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 5 {
            return attempt.error("too many HTTP redirects while downloading GitHub archive");
        }
        if !is_allowed_github_archive_redirect(attempt.url()) {
            let target = attempt.url().to_string();
            return attempt.error(format!(
                "refusing redirect to disallowed host/scheme while downloading GitHub archive: {target}"
            ));
        }
        attempt.follow()
    });
    let client = reqwest::Client::builder()
        .timeout(GIT_CLONE_TIMEOUT)
        .redirect(redirect_policy)
        .user_agent(format!("entropy/{}", crate::update::CURRENT_VERSION))
        .build()?;
    let resp = client.get(&tarball_url).send().await?;
    if !resp.status().is_success() {
        bail!("HTTP {} from {tarball_url}", resp.status());
    }
    if let Some(len) = resp.content_length()
        && len > MAX_TARBALL_BYTES as u64
    {
        bail!(
            "GitHub archive exceeded {} MiB limit",
            MAX_TARBALL_BYTES / (1024 * 1024)
        );
    }
    let mut bytes = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if bytes.len().saturating_add(chunk.len()) > MAX_TARBALL_BYTES {
            bail!(
                "GitHub archive exceeded {} MiB limit",
                MAX_TARBALL_BYTES / (1024 * 1024)
            );
        }
        bytes.extend_from_slice(&chunk);
    }

    let tar_path = dest_dir.join(".entropy-archive.tar.gz");
    tokio::fs::write(&tar_path, &bytes).await?;

    let list_args = vec![OsString::from("-tzf"), tar_path.as_os_str().to_os_string()];
    let list_res = run_bounded_tar_cmd(&list_args, GIT_CLONE_TIMEOUT, MAX_TAR_LISTING_BYTES).await;
    let (list_status, list_stdout, list_stderr, list_truncated) = match list_res {
        Ok(v) => v,
        Err(err) => {
            let _ = tokio::fs::remove_file(&tar_path).await;
            return Err(err);
        }
    };
    if !list_status.success() {
        let _ = tokio::fs::remove_file(&tar_path).await;
        bail!(
            "`tar` listing failed: {}",
            String::from_utf8_lossy(&list_stderr).trim()
        );
    }
    if list_truncated {
        let _ = tokio::fs::remove_file(&tar_path).await;
        bail!("GitHub archive member listing exceeded size limit");
    }
    if let Err(err) = validate_tar_member_listing(&String::from_utf8_lossy(&list_stdout)) {
        let _ = tokio::fs::remove_file(&tar_path).await;
        return Err(err);
    }

    // Also inspect verbose `tar -tvzf` metadata to reject symlinks/hardlinks/special devices and
    // enforce a cumulative uncompressed size cap (preventing gzip/tar bombs).
    let verbose_args = vec![OsString::from("-tvzf"), tar_path.as_os_str().to_os_string()];
    let verbose_res = run_bounded_tar_cmd(
        &verbose_args,
        GIT_CLONE_TIMEOUT,
        MAX_TAR_LISTING_BYTES.saturating_mul(2),
    )
    .await;
    let (verbose_status, verbose_stdout, verbose_stderr, verbose_truncated) = match verbose_res {
        Ok(v) => v,
        Err(err) => {
            let _ = tokio::fs::remove_file(&tar_path).await;
            return Err(err);
        }
    };
    if !verbose_status.success() {
        let _ = tokio::fs::remove_file(&tar_path).await;
        bail!(
            "`tar` verbose listing failed: {}",
            String::from_utf8_lossy(&verbose_stderr).trim()
        );
    }
    if verbose_truncated {
        let _ = tokio::fs::remove_file(&tar_path).await;
        bail!("GitHub archive verbose member listing exceeded size limit");
    }
    if let Err(err) = validate_tar_verbose_listing(&String::from_utf8_lossy(&verbose_stdout)) {
        let _ = tokio::fs::remove_file(&tar_path).await;
        return Err(err);
    }

    let build_extract_args = |with_safe_flags: bool| {
        let mut args = vec![
            OsString::from("-xzf"),
            tar_path.as_os_str().to_os_string(),
            OsString::from("-C"),
            dest_dir.as_os_str().to_os_string(),
            OsString::from("--strip-components=1"),
        ];
        if with_safe_flags {
            args.push(OsString::from("--no-same-owner"));
            args.push(OsString::from("--no-same-permissions"));
        }
        args
    };

    #[cfg(unix)]
    let extract_res = {
        let first = run_bounded_tar_cmd(&build_extract_args(true), GIT_CLONE_TIMEOUT, 0).await;
        match first {
            Ok((status, _, stderr, _)) if !status.success() => {
                let stderr_lower = String::from_utf8_lossy(&stderr).to_ascii_lowercase();
                if stderr_lower.contains("unrecognized option")
                    || stderr_lower.contains("unknown option")
                    || stderr_lower.contains("illegal option")
                {
                    run_bounded_tar_cmd(&build_extract_args(false), GIT_CLONE_TIMEOUT, 0).await
                } else {
                    Ok((status, Vec::new(), stderr, false))
                }
            }
            other => other,
        }
    };
    #[cfg(not(unix))]
    let extract_res =
        run_bounded_tar_cmd(&build_extract_args(false), GIT_CLONE_TIMEOUT, 0).await;

    let _ = tokio::fs::remove_file(&tar_path).await;
    let (status, _, stderr, _) = extract_res?;
    if !status.success() {
        bail!(
            "`tar` extraction failed: {}",
            String::from_utf8_lossy(&stderr).trim()
        );
    }
    Ok(())
}

fn create_private_temp_dir(prefix: &str) -> anyhow::Result<PathBuf> {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let base = std::env::temp_dir();
    for _ in 0..32 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let mut rand_bytes = [0u8; 8];
        if getrandom::fill(&mut rand_bytes).is_err() {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0u64, |d| d.as_nanos() as u64);
            rand_bytes = nanos.to_le_bytes();
        }
        let candidate = base.join(format!(
            "{prefix}-{}-{seq}-{}",
            std::process::id(),
            hex::encode(rand_bytes)
        ));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            builder.mode(0o700);
        }
        match builder.create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| format!("creating temp dir {}", candidate.display()));
            }
        }
    }
    bail!("could not allocate temporary directory for git clone")
}

/// Filters `report.skills` to only those matching one of `only` (exact or slugified name).
/// Appends warnings for any requested names that were not found.
pub fn filter_skill_imports(report: &mut SkillImportReport, only: &[String]) {
    if only.is_empty() {
        return;
    }
    let raw_terms: Vec<&str> = only
        .iter()
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if raw_terms.is_empty() {
        return;
    }
    let wanted: Vec<String> = raw_terms
        .iter()
        .map(|s| slugify(s))
        .filter(|s| !s.is_empty())
        .collect();
    if wanted.is_empty() {
        report.skills.clear();
        for term in raw_terms {
            report.warnings.push(format!(
                "requested skill `{term}` was not found in the scanned source(s)"
            ));
        }
        return;
    }
    report.skills.retain(|skill| wanted.contains(&skill.slug));
    for w in &wanted {
        if !report.skills.iter().any(|s| &s.slug == w) {
            report
                .warnings
                .push(format!("requested skill `{w}` was not found in the scanned source(s)"));
        }
    }
}

/// Detects harness-specific frontmatter keys, tool references, placeholders, and config paths
/// that may benefit from `--adapt` when migrating into Entropy.
pub fn detect_adaptation_hints(
    raw_frontmatter: &str,
    body: &str,
    format: ImportedSkillFormat,
) -> Vec<String> {
    let mut hints = Vec::new();

    if format == ImportedSkillFormat::CursorRuleMdc {
        hints.push("Cursor .mdc rule format".to_string());
    }

    // 1. Harness-specific frontmatter keys
    let mut fm_keys = Vec::new();
    for line in raw_frontmatter.lines() {
        if let Some((k, _)) = line.split_once(':') {
            let key = k.trim();
            if matches!(
                key,
                "allowed-tools"
                    | "argument-hint"
                    | "disable-model-invocation"
                    | "context"
                    | "agent"
                    | "globs"
                    | "alwaysApply"
                    | "user-invocable"
            ) && !fm_keys.contains(&key)
            {
                fm_keys.push(key);
            }
        }
    }
    if !fm_keys.is_empty() {
        hints.push(format!("harness frontmatter ({})", fm_keys.join(", ")));
    }

    // 2. Harness-specific tool names
    let mut tool_hits = Vec::new();
    let distinctive_tools = [
        "MultiEdit",
        "TodoWrite",
        "NotebookEdit",
        "AskUserQuestion",
        "BashOutput",
        "KillBash",
        "WebFetch",
        "WebSearch",
    ];
    for tool in distinctive_tools {
        if contains_word(body, tool) {
            tool_hits.push(tool);
        }
    }
    let backtick_tools = ["`Read`", "`Edit`", "`Write`", "`Grep`", "`Glob`", "`Bash`", "`Task`", "`Agent`"];
    for bt in backtick_tools {
        if body.contains(bt) {
            let bare = bt.trim_matches('`');
            if !tool_hits.contains(&bare) {
                tool_hits.push(bare);
            }
        }
    }
    if !tool_hits.is_empty() {
        hints.push(format!("tool names ({})", tool_hits.join(", ")));
    }

    // 3. Command argument placeholders (`$ARGUMENTS`, `$1`)
    if body.contains("$ARGUMENTS") || contains_dollar_arg(body) {
        hints.push("command placeholders ($ARGUMENTS)".to_string());
    }

    // 4. Harness-specific directories/paths
    let harness_paths = [
        "~/.claude",
        ".claude/",
        "~/.cursor",
        ".cursor/",
        "~/.codex",
        ".codex/",
        "~/.pi/",
        ".pi/",
        "~/.config/opencode",
        ".opencode/",
    ];
    let matched_paths: Vec<&str> = harness_paths
        .into_iter()
        .filter(|p| body.contains(p))
        .collect();
    if !matched_paths.is_empty() {
        hints.push(format!("harness paths ({})", matched_paths.join(", ")));
    }

    hints
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let before_ok = abs == 0
            || !(bytes[abs - 1].is_ascii_alphanumeric() || bytes[abs - 1] == b'_');
        let after = abs + nlen;
        let after_ok = after >= bytes.len()
            || !(bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_');
        if before_ok && after_ok {
            return true;
        }
        start = abs + nlen;
    }
    false
}

fn contains_dollar_arg(body: &str) -> bool {
    let bytes = body.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        if bytes[i] == b'$' && matches!(bytes[i + 1], b'1'..=b'9') {
            let before_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let after_ok = i + 2 >= bytes.len() || !bytes[i + 2].is_ascii_alphanumeric();
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

/// Uses an OpenAI-compatible model endpoint (in a separate, tool-free side request) to adapt an
/// imported skill's description and instructions for Entropy's toolset and conventions.
///
/// Returns `(adapted_description, adapted_instructions)`.
pub async fn adapt_skill_for_entropy(
    endpoint: &ModelEndpoint,
    skill: &ImportedSkill,
) -> anyhow::Result<(String, String)> {
    let support_note = if skill.support_files.is_empty() {
        String::from("None")
    } else {
        skill
            .support_files
            .iter()
            .map(|p| p.display().to_string().replace('\\', "/"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let hints_note = if skill.adaptation_hints.is_empty() {
        String::from("General cleanup for Entropy")
    } else {
        skill.adaptation_hints.join("; ")
    };

    let system_prompt = "You adapt coding-agent skills from other harnesses into concise, accurate Entropy SKILL.md skills.\n\
Entropy's built-in tools are: `read`, `edit`, `write`, `glob`, `grep`, `bash`, `lsp`, `subagent`, `tasks`, `web_fetch`, `web_search`.\n\
Entropy stores skills at `.entropy/skills/<slug>/SKILL.md` (project) or `~/.config/entropy/skills/<slug>/SKILL.md` (global).\n\
Rules:\n\
1. Translate harness-specific tool names (e.g. Read->read, Edit/MultiEdit->edit, Write->write, Grep->grep, Glob->glob, Bash->bash, Task/Agent->subagent, TodoWrite->tasks, WebFetch->web_fetch, WebSearch->web_search).\n\
2. Replace `$ARGUMENTS` or positional `$1` command templates with natural prose referring to the user's request.\n\
3. Rewrite harness-specific config/skill paths (`.claude/`, `.cursor/`, `.codex/`, `.pi/`, `.opencode/`) to `.entropy/` only when referring to harness config/skills — never alter target project files or sibling support file paths.\n\
4. Preserve the original workflow, constraints, examples, and any references to bundled sibling files.\n\
5. Reply with valid JSON only (no markdown code fences): {\"description\":\"<1 clear sentence under 100 chars>\",\"instructions\":\"<markdown body without YAML frontmatter>\"}.";

    let user_prompt = format!(
        "Skill slug: {}\nSource harness: {}\nDetected adaptation hints: {}\nBundled sibling files: {}\nCurrent description: {}\n\nOriginal instructions:\n{}",
        skill.slug, skill.source, hints_note, support_note, skill.description, skill.instructions
    );

    // Scale output token budget to cover the original skill cleanly without truncation.
    let est_tokens = (skill.instructions.len() / 3).saturating_add(512);
    let max_tokens = est_tokens.clamp(1024, 4096) as u32;

    let client = crate::wire::short_http_client_for_endpoint(endpoint);
    let raw_str = crate::wire::complete_text(
        &client,
        endpoint,
        system_prompt,
        &user_prompt,
        max_tokens,
        Some(0.2),
    )
    .await?;
    let raw = raw_str.trim();
    let json_text = extract_json_object(raw).unwrap_or(raw);
    let parsed: Value = serde_json::from_str(json_text)
        .with_context(|| format!("model did not return valid JSON while adapting `{}`", skill.slug))?;

    let description = parsed["description"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&skill.description)
        .to_string();
    let instructions = parsed["instructions"]
        .as_str()
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    if instructions.is_empty() {
        bail!("model returned empty instructions while adapting `{}`", skill.slug);
    }
    Ok((description, instructions))
}

/// Copies discovered skills (normalized `SKILL.md` + safe sibling files) into `dest_base_dir`.
///
/// Skips existing skills unless `overwrite == true`, rejects symlink escapes on both source and
/// destination, and refuses slugs reserved for built-in slash commands.
pub fn apply_skill_imports(
    dest_base_dir: &Path,
    scope: SkillScope,
    skills: &[ImportedSkill],
    overwrite: bool,
) -> anyhow::Result<SkillImportApplyResult> {
    let mut res = SkillImportApplyResult::default();
    if skills.is_empty() {
        return Ok(res);
    }

    let project_anchor = validate_skill_base_dir(dest_base_dir, scope)?;
    std::fs::create_dir_all(dest_base_dir)
        .with_context(|| format!("creating {}", dest_base_dir.display()))?;
    let canon_base = std::fs::canonicalize(dest_base_dir)
        .with_context(|| format!("resolving {}", dest_base_dir.display()))?;
    if let Some(canon_anchor) = project_anchor
        && !canon_base.starts_with(&canon_anchor)
    {
        bail!(
            "Skills directory `{}` escapes project root.",
            dest_base_dir.display()
        );
    }

    for skill in skills {
        let slug = slugify(&skill.slug);
        if slug.is_empty() {
            res.warnings
                .push(format!("skipped skill from {} (empty slug)", skill.origin_path.display()));
            continue;
        }
        if is_reserved_skill_slug(&slug) {
            res.warnings.push(format!(
                "skipped `/{slug}` (reserved built-in command; pass `--as <new-name>` to rename on import)"
            ));
            res.skipped.push(slug);
            continue;
        }
        let body = skill.instructions.trim();
        if body.is_empty() {
            res.warnings.push(format!("skipped `{slug}` (empty instructions)"));
            continue;
        }

        let target_dir = dest_base_dir.join(&slug);
        let existing_meta = std::fs::symlink_metadata(&target_dir);
        if let Ok(meta) = &existing_meta
            && meta.file_type().is_symlink()
        {
            bail!(
                "Refusing to import skill into symlinked folder `{}`.",
                target_dir.display()
            );
        }
        let target_skill_md = target_dir.join("SKILL.md");
        let already_exists = existing_meta.is_ok();
        if already_exists && !overwrite {
            res.skipped.push(slug);
            continue;
        }
        if already_exists {
            let canon_target_dir = std::fs::canonicalize(&target_dir)
                .with_context(|| format!("resolving {}", target_dir.display()))?;
            if !canon_target_dir.starts_with(&canon_base) {
                bail!(
                    "Skill folder `{}` escapes skills directory.",
                    target_dir.display()
                );
            }
        }

        struct StageDirGuard(Option<PathBuf>);
        impl Drop for StageDirGuard {
            fn drop(&mut self) {
                if let Some(dir) = self.0.take() {
                    let _ = std::fs::remove_dir_all(dir);
                }
            }
        }

        // Stage the entire skill (`SKILL.md` + siblings) into a sibling temporary directory first
        // so failed copies never leave partial state and overwrites cleanly drop stale siblings.
        let stage_dir = create_staging_dir(dest_base_dir)?;
        let mut stage_guard = StageDirGuard(Some(stage_dir.clone()));
        let canon_stage_dir = std::fs::canonicalize(&stage_dir)
            .with_context(|| format!("resolving {}", stage_dir.display()))?;
        if !canon_stage_dir.starts_with(&canon_base) {
            bail!(
                "Staging folder `{}` escapes skills directory.",
                stage_dir.display()
            );
        }

        // Copy sibling support files into `stage_dir` when importing a folder-based skill.
        let mut copied_files = 0usize;
        if let Some(src_dir) = &skill.source_dir
            && !skill.support_files.is_empty()
        {
            let canon_src_dir = std::fs::canonicalize(src_dir)
                .with_context(|| format!("resolving source skill dir {}", src_dir.display()))?;
            let mut total_bytes = 0u64;
            for rel in &skill.support_files {
                if !is_safe_relative_subpath(rel) {
                    res.warnings.push(format!(
                        "skipped unsafe sibling path `{}` in `{slug}`",
                        rel.display()
                    ));
                    continue;
                }
                let src_file = src_dir.join(rel);
                if let Err(reason) = verify_no_symlink_components(src_dir, rel) {
                    res.warnings.push(format!(
                        "skipped sibling `{}` in `{slug}` ({reason})",
                        rel.display()
                    ));
                    continue;
                }
                let Ok(canon_src_file) = std::fs::canonicalize(&src_file) else {
                    continue;
                };
                if !canon_src_file.starts_with(&canon_src_dir) {
                    res.warnings.push(format!(
                        "skipped sibling `{}` in `{slug}` (escapes source skill folder)",
                        rel.display()
                    ));
                    continue;
                }
                let Some(bytes) = read_bounded_bytes(&canon_src_file, MAX_SUPPORT_FILE_BYTES) else {
                    res.warnings.push(format!(
                        "skipped sibling `{}` in `{slug}` (not a regular file or exceeds {} MiB)",
                        rel.display(),
                        MAX_SUPPORT_FILE_BYTES >> 20
                    ));
                    continue;
                };
                #[cfg(unix)]
                let is_executable = std::fs::symlink_metadata(&canon_src_file)
                    .map(|m| {
                        use std::os::unix::fs::PermissionsExt as _;
                        (m.permissions().mode() & 0o111) != 0
                    })
                    .unwrap_or(false);
                #[cfg(not(unix))]
                let is_executable = false;
                total_bytes = total_bytes.saturating_add(bytes.len() as u64);
                if total_bytes > MAX_SKILL_TOTAL_BYTES {
                    res.warnings.push(format!(
                        "stopped copying remaining sibling files for `{slug}` (exceeded {} MiB folder limit)",
                        MAX_SKILL_TOTAL_BYTES >> 20
                    ));
                    break;
                }

                let dst_file = stage_dir.join(rel);
                if let Some(parent) = dst_file.parent() {
                    if let Err(reason) = verify_existing_dest_ancestors(&stage_dir, rel) {
                        bail!("Refusing to write `{}`: {reason}", dst_file.display());
                    }
                    std::fs::create_dir_all(parent)
                        .with_context(|| format!("creating {}", parent.display()))?;
                    let canon_parent = std::fs::canonicalize(parent)
                        .with_context(|| format!("resolving {}", parent.display()))?;
                    if !canon_parent.starts_with(&canon_stage_dir) {
                        bail!("Destination folder `{}` escapes skill directory.", parent.display());
                    }
                }
                write_file_atomic(&dst_file, &bytes, is_executable)?;
                copied_files += 1;
            }
        }

        let stage_skill_md = stage_dir.join("SKILL.md");
        let desc = fallback_description(&skill.description, body);
        let rendered = render_skill_md(&slug, &desc, body);
        write_file_atomic(&stage_skill_md, rendered.as_bytes(), false)?;

        if already_exists {
            let backup_dir = allocate_backup_path(dest_base_dir)?;
            match std::fs::rename(&target_dir, &backup_dir) {
                Ok(()) => {
                    if let Err(err) = std::fs::rename(&stage_dir, &target_dir) {
                        // Restore the original skill directory if swapping the staged dir fails.
                        let _ = std::fs::rename(&backup_dir, &target_dir);
                        return Err(err)
                            .with_context(|| format!("replacing {}", target_dir.display()));
                    }
                    stage_guard.0 = None;
                    if std::fs::remove_dir_all(&backup_dir).is_err() {
                        let _ = std::fs::remove_file(&backup_dir);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    std::fs::rename(&stage_dir, &target_dir)
                        .with_context(|| format!("installing {}", target_dir.display()))?;
                    stage_guard.0 = None;
                }
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("backing up existing {}", target_dir.display()));
                }
            }
        } else {
            std::fs::rename(&stage_dir, &target_dir)
                .with_context(|| format!("installing {}", target_dir.display()))?;
            stage_guard.0 = None;
        }

        let outcome = ImportedSkillOutcome {
            slug,
            dest_path: target_skill_md,
            copied_files,
            adapted: skill.adapted,
        };
        if already_exists {
            res.updated.push(outcome);
        } else {
            res.added.push(outcome);
        }
    }

    Ok(res)
}

fn create_staging_dir(parent: &Path) -> anyhow::Result<PathBuf> {
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);
    let pid = std::process::id();
    for _ in 0..32 {
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".entropy-stage-{pid}-{seq}"));
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("creating staging dir {}", candidate.display()));
            }
        }
    }
    bail!(
        "failed to allocate unique staging directory in {}",
        parent.display()
    )
}

fn allocate_backup_path(parent: &Path) -> anyhow::Result<PathBuf> {
    static BACKUP_SEQ: AtomicU64 = AtomicU64::new(1);
    let pid = std::process::id();
    for _ in 0..32 {
        let seq = BACKUP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".entropy-backup-{pid}-{seq}"));
        if std::fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
    }
    bail!(
        "failed to allocate unique backup path in {}",
        parent.display()
    )
}

fn write_file_atomic(path: &Path, bytes: &[u8], executable: bool) -> anyhow::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("missing parent dir for {}", path.display()))?;
    let pid = std::process::id();
    let mut opened = None;
    for _ in 0..16 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".entropy-tmp-{pid}-{seq}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(if executable { 0o755 } else { 0o644 });
        }
        match opts.open(&tmp) {
            Ok(f) => {
                opened = Some((tmp, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| format!("creating temp file {}", tmp.display()));
            }
        }
    }
    let (tmp, mut f) = opened.ok_or_else(|| {
        anyhow::anyhow!(
            "failed to allocate unique temp file in {}",
            parent.display()
        )
    })?;
    let write_res = {
        use std::io::Write as _;
        f.write_all(bytes).and_then(|_| f.sync_all())
    };
    drop(f);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("writing {}", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = if executable { 0o755 } else { 0o644 };
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    let _ = executable;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("writing {}", path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal discovery & parsing helpers
// ---------------------------------------------------------------------------

fn resolve_explicit_local_path(
    raw: &Path,
    workspace_root: Option<&Path>,
    home_dir: Option<&Path>,
) -> PathBuf {
    if let Some(raw_str) = raw.to_str() {
        if raw_str == "~"
            && let Some(home) = home_dir
        {
            return home.to_path_buf();
        }
        if let Some(rest) = raw_str.strip_prefix("~/")
            && let Some(home) = home_dir
        {
            return home.join(rest);
        }
    }
    if raw.is_absolute() {
        raw.to_path_buf()
    } else if let Some(ws) = workspace_root {
        ws.join(raw)
    } else {
        raw.to_path_buf()
    }
}

fn push_discovered_skill(
    entry: ImportedSkill,
    report: &mut SkillImportReport,
    seen: &mut BTreeMap<String, usize>,
) {
    if let Some(&idx) = seen.get(&entry.slug) {
        // Never let a workspace-scoped repo skill silently overwrite a user-global skill.
        if !report.skills[idx].workspace_scoped && entry.workspace_scoped {
            report.warnings.push(format!(
                "skipped workspace skill `{}` from {} because a user-global skill with the same name already exists ({})",
                entry.slug,
                entry.origin_path.display(),
                report.skills[idx].origin_path.display()
            ));
            return;
        }
        // Always let a user-global skill replace an earlier workspace-scoped entry of the same slug.
        if report.skills[idx].workspace_scoped && !entry.workspace_scoped {
            report.warnings.push(format!(
                "skipped workspace skill `{}` from {} because a user-global skill with the same name already exists ({})",
                entry.slug,
                report.skills[idx].origin_path.display(),
                entry.origin_path.display()
            ));
            report.skills[idx] = entry;
            return;
        }
        // Keep the first discovered global skill of a given slug so harness scan order is
        // deterministic (don't silently clobber an earlier harness).
        report.warnings.push(format!(
            "skipped duplicate skill `{}` from {} (already found in {})",
            entry.slug,
            entry.origin_path.display(),
            report.skills[idx].origin_path.display()
        ));
    } else {
        let idx = report.skills.len();
        seen.insert(entry.slug.clone(), idx);
        report.skills.push(entry);
    }
}

/// Validates a workspace-scoped directory path has no symlink components from `ws` and resolves
/// inside `ws`.
fn validate_workspace_dir(ws: &Path, dir: &Path, warnings: &mut Vec<String>) -> bool {
    let Ok(rel) = dir.strip_prefix(ws) else {
        return false;
    };
    let mut cur = ws.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                warnings.push(format!(
                    "skipped {} (refusing to follow symlink inside workspace)",
                    dir.display()
                ));
                return false;
            }
            Ok(_) => {}
            Err(_) => return false,
        }
    }
    let Ok(meta) = std::fs::symlink_metadata(dir) else {
        return false;
    };
    if !meta.is_dir() {
        return false;
    }
    let (Ok(canon_ws), Ok(canon_dir)) = (std::fs::canonicalize(ws), std::fs::canonicalize(dir))
    else {
        return false;
    };
    if !canon_dir.starts_with(&canon_ws) {
        warnings.push(format!("skipped {} (resolves outside workspace)", dir.display()));
        return false;
    }
    true
}

fn scan_skill_dir_root(
    base_dir: &Path,
    workspace_anchor: Option<&Path>,
    source_label: &str,
    workspace_scoped: bool,
    report: &mut SkillImportReport,
    seen: &mut BTreeMap<String, usize>,
) {
    if let Some(ws) = workspace_anchor {
        if !validate_workspace_dir(ws, base_dir, &mut report.warnings) {
            return;
        }
    } else if !base_dir.is_dir() {
        return;
    }

    let Ok(canon_base) = std::fs::canonicalize(base_dir) else {
        return;
    };
    report.scanned_locations.push(base_dir.to_path_buf());

    let Ok(read_dir) = std::fs::read_dir(&canon_base) else {
        return;
    };
    let mut entries: Vec<PathBuf> = read_dir.flatten().map(|e| e.path()).collect();
    entries.sort();

    for entry_path in entries {
        let Ok(meta) = std::fs::symlink_metadata(&entry_path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            report.warnings.push(format!(
                "skipped symlinked skill folder {}",
                entry_path.display()
            ));
            continue;
        }
        if !meta.is_dir() {
            continue;
        }
        let Ok(canon_dir) = std::fs::canonicalize(&entry_path) else {
            continue;
        };
        if !canon_dir.starts_with(&canon_base) {
            continue;
        }
        let skill_md = canon_dir.join("SKILL.md");
        let Ok(skill_meta) = std::fs::symlink_metadata(&skill_md) else {
            continue;
        };
        if skill_meta.file_type().is_symlink() || !skill_meta.is_file() {
            continue;
        }
        let Ok(canon_skill_md) = std::fs::canonicalize(&skill_md) else {
            continue;
        };
        if !canon_skill_md.starts_with(&canon_dir) {
            continue;
        }
        if let Some(skill) = parse_skill_folder(
            &canon_dir,
            &canon_skill_md,
            source_label,
            workspace_scoped,
            &mut report.warnings,
        ) {
            push_discovered_skill(skill, report, seen);
        }
    }
}

fn scan_markdown_dir_root(
    base_dir: &Path,
    workspace_anchor: Option<&Path>,
    source_label: &str,
    format: ImportedSkillFormat,
    workspace_scoped: bool,
    report: &mut SkillImportReport,
    seen: &mut BTreeMap<String, usize>,
) {
    if let Some(ws) = workspace_anchor {
        if !validate_workspace_dir(ws, base_dir, &mut report.warnings) {
            return;
        }
    } else if !base_dir.is_dir() {
        return;
    }

    let Ok(canon_base) = std::fs::canonicalize(base_dir) else {
        return;
    };
    report.scanned_locations.push(base_dir.to_path_buf());
    scan_markdown_dir_recursive(
        &canon_base,
        &canon_base,
        0,
        source_label,
        format,
        workspace_scoped,
        report,
        seen,
    );
}

#[allow(clippy::too_many_arguments)]
fn scan_markdown_dir_recursive(
    root: &Path,
    dir: &Path,
    depth: usize,
    source_label: &str,
    format: ImportedSkillFormat,
    workspace_scoped: bool,
    report: &mut SkillImportReport,
    seen: &mut BTreeMap<String, usize>,
) {
    if depth > MAX_COMMAND_DIR_DEPTH {
        return;
    }
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = read_dir.flatten().map(|e| e.path()).collect();
    entries.sort();

    for path in entries {
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            report
                .warnings
                .push(format!("skipped symlink {}", path.display()));
            continue;
        }
        if meta.is_dir() {
            if is_ignored_dir_name(&path) {
                continue;
            }
            let Ok(canon) = std::fs::canonicalize(&path) else {
                continue;
            };
            if canon.starts_with(root) {
                scan_markdown_dir_recursive(
                    root,
                    &canon,
                    depth + 1,
                    source_label,
                    format,
                    workspace_scoped,
                    report,
                    seen,
                );
            }
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        let matches_ext = match format {
            ImportedSkillFormat::CursorRuleMdc => matches!(ext.as_deref(), Some("mdc" | "md")),
            _ => matches!(ext.as_deref(), Some("md")),
        };
        if !matches_ext {
            continue;
        }
        let Ok(canon_file) = std::fs::canonicalize(&path) else {
            continue;
        };
        if !canon_file.starts_with(root) {
            continue;
        }
        let rel = canon_file.strip_prefix(root).unwrap_or(&canon_file);
        let fallback_name = relative_stem_to_name(rel);
        let actual_format = if ext.as_deref() == Some("mdc") {
            ImportedSkillFormat::CursorRuleMdc
        } else {
            format
        };
        if let Some(skill) = parse_standalone_markdown_skill(
            &canon_file,
            &fallback_name,
            source_label,
            actual_format,
            workspace_scoped,
            &mut report.warnings,
        ) {
            push_discovered_skill(skill, report, seen);
        }
    }
}

fn scan_explicit_path(
    target: &Path,
    source_label: &str,
    workspace_scoped: bool,
    report: &mut SkillImportReport,
    seen: &mut BTreeMap<String, usize>,
) {
    let Ok(meta) = std::fs::metadata(target) else {
        report
            .warnings
            .push(format!("path not found: {}", target.display()));
        return;
    };
    report.scanned_locations.push(target.to_path_buf());

    if meta.is_file() {
        let Ok(canon_file) = std::fs::canonicalize(target) else {
            return;
        };
        let fname = canon_file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        if fname.eq_ignore_ascii_case("SKILL.md")
            && let Some(parent) = canon_file.parent()
        {
            if let Some(skill) = parse_skill_folder(
                parent,
                &canon_file,
                source_label,
                workspace_scoped,
                &mut report.warnings,
            ) {
                push_discovered_skill(skill, report, seen);
            }
            return;
        }
        let ext = canon_file
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        let format = match ext.as_deref() {
            Some("mdc") => ImportedSkillFormat::CursorRuleMdc,
            Some("md") => ImportedSkillFormat::MarkdownFile,
            _ => {
                report.warnings.push(format!(
                    "unsupported skill file {} (expected SKILL.md, .md, or .mdc)",
                    target.display()
                ));
                return;
            }
        };
        let fallback_name = canon_file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("skill");
        if let Some(skill) = parse_standalone_markdown_skill(
            &canon_file,
            fallback_name,
            source_label,
            format,
            workspace_scoped,
            &mut report.warnings,
        ) {
            push_discovered_skill(skill, report, seen);
        }
        return;
    }

    if !meta.is_dir() {
        report
            .warnings
            .push(format!("not a file or directory: {}", target.display()));
        return;
    }

    let Ok(canon_root) = std::fs::canonicalize(target) else {
        return;
    };

    // Case 1: Target directory itself is a single skill directory (`<target>/SKILL.md`).
    let direct_skill_md = canon_root.join("SKILL.md");
    if let Ok(sm) = std::fs::symlink_metadata(&direct_skill_md)
        && !sm.file_type().is_symlink()
        && sm.is_file()
    {
        if let Some(skill) = parse_skill_folder(
            &canon_root,
            &direct_skill_md,
            source_label,
            workspace_scoped,
            &mut report.warnings,
        ) {
            push_discovered_skill(skill, report, seen);
        }
        return;
    }

    // Case 2: Container directory / cloned repository — recursively find `SKILL.md` folders.
    scan_container_for_skill_dirs(
        &canon_root,
        &canon_root,
        0,
        source_label,
        workspace_scoped,
        report,
        seen,
    );

    // Also inspect standard harness command/rule subfolders inside a cloned repo or container.
    let extra_md_dirs: &[(&[&str], ImportedSkillFormat)] = &[
        (&[".claude", "commands"], ImportedSkillFormat::MarkdownFile),
        (&[".opencode", "commands"], ImportedSkillFormat::MarkdownFile),
        (&[".opencode", "command"], ImportedSkillFormat::MarkdownFile),
        (&[".cursor", "rules"], ImportedSkillFormat::CursorRuleMdc),
    ];
    for (parts, fmt) in extra_md_dirs {
        let mut sub = canon_root.clone();
        for p in *parts {
            sub.push(p);
        }
        if validate_workspace_dir(&canon_root, &sub, &mut report.warnings) {
            scan_markdown_dir_recursive(
                &sub,
                &sub,
                0,
                source_label,
                *fmt,
                workspace_scoped,
                report,
                seen,
            );
        }
    }

    // Case 3: Fallback — if nothing was found via `SKILL.md` or harness folders, check for
    // top-level `.md`/`.mdc` prompt/rule files (ignoring repo meta docs like README.md).
    if report.skills.is_empty()
        && let Ok(read_dir) = std::fs::read_dir(&canon_root)
    {
        let mut files: Vec<PathBuf> = read_dir.flatten().map(|e| e.path()).collect();
        files.sort();
        for file in files {
            let Ok(fm) = std::fs::symlink_metadata(&file) else {
                continue;
            };
            if fm.file_type().is_symlink() || !fm.is_file() {
                continue;
            }
            let Some(fname) = file.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if is_repo_meta_markdown(fname) {
                continue;
            }
            let ext = file
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase());
            let format = match ext.as_deref() {
                Some("mdc") => ImportedSkillFormat::CursorRuleMdc,
                Some("md") => ImportedSkillFormat::MarkdownFile,
                _ => continue,
            };
            let fallback_name = file.file_stem().and_then(|s| s.to_str()).unwrap_or("skill");
            if let Some(skill) = parse_standalone_markdown_skill(
                &file,
                fallback_name,
                source_label,
                format,
                workspace_scoped,
                &mut report.warnings,
            ) {
                push_discovered_skill(skill, report, seen);
            }
        }
    }
}

fn scan_container_for_skill_dirs(
    root: &Path,
    dir: &Path,
    depth: usize,
    source_label: &str,
    workspace_scoped: bool,
    report: &mut SkillImportReport,
    seen: &mut BTreeMap<String, usize>,
) {
    if depth > MAX_CONTAINER_SCAN_DEPTH {
        return;
    }
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = read_dir.flatten().map(|e| e.path()).collect();
    entries.sort();

    for entry in entries {
        let Ok(meta) = std::fs::symlink_metadata(&entry) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        if is_ignored_dir_name(&entry) {
            continue;
        }
        let Ok(canon) = std::fs::canonicalize(&entry) else {
            continue;
        };
        if !canon.starts_with(root) {
            continue;
        }
        let skill_md = canon.join("SKILL.md");
        if let Ok(sm) = std::fs::symlink_metadata(&skill_md)
            && !sm.file_type().is_symlink()
            && sm.is_file()
        {
            if let Some(skill) = parse_skill_folder(
                &canon,
                &skill_md,
                source_label,
                workspace_scoped,
                &mut report.warnings,
            ) {
                push_discovered_skill(skill, report, seen);
            }
            // Don't descend inside a skill folder for nested skills; its files are sibling assets.
            continue;
        }
        scan_container_for_skill_dirs(
            root,
            &canon,
            depth + 1,
            source_label,
            workspace_scoped,
            report,
            seen,
        );
    }
}

fn parse_skill_folder(
    skill_dir: &Path,
    skill_md: &Path,
    source_label: &str,
    workspace_scoped: bool,
    warnings: &mut Vec<String>,
) -> Option<ImportedSkill> {
    let raw = read_bounded_utf8(skill_md, MAX_SKILL_DOC_BYTES)?;
    let fallback_name = skill_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("skill");
    let parsed = parse_frontmatter_and_body(&raw, fallback_name, ImportedSkillFormat::SkillDir)?;
    let support_files = collect_support_files(skill_dir, warnings);
    Some(ImportedSkill {
        slug: parsed.slug,
        description: parsed.description,
        instructions: parsed.instructions,
        source: source_label.to_string(),
        format: ImportedSkillFormat::SkillDir,
        origin_path: skill_md.to_path_buf(),
        source_dir: Some(skill_dir.to_path_buf()),
        support_files,
        workspace_scoped,
        adaptation_hints: parsed.adaptation_hints,
        adapted: false,
    })
}

fn parse_standalone_markdown_skill(
    file: &Path,
    fallback_name: &str,
    source_label: &str,
    format: ImportedSkillFormat,
    workspace_scoped: bool,
    _warnings: &mut Vec<String>,
) -> Option<ImportedSkill> {
    let raw = read_bounded_utf8(file, MAX_SKILL_DOC_BYTES)?;
    let parsed = parse_frontmatter_and_body(&raw, fallback_name, format)?;
    Some(ImportedSkill {
        slug: parsed.slug,
        description: parsed.description,
        instructions: parsed.instructions,
        source: source_label.to_string(),
        format,
        origin_path: file.to_path_buf(),
        source_dir: None,
        support_files: Vec::new(),
        workspace_scoped,
        adaptation_hints: parsed.adaptation_hints,
        adapted: false,
    })
}

struct ParsedSkillDoc {
    slug: String,
    description: String,
    instructions: String,
    adaptation_hints: Vec<String>,
}

fn parse_frontmatter_and_body(
    raw: &str,
    fallback_name: &str,
    format: ImportedSkillFormat,
) -> Option<ParsedSkillDoc> {
    let parsed = parse_yaml_frontmatter(raw);
    let mut name = slugify(fallback_name);
    if let Some(raw_name) = parsed.name {
        let s = slugify(&raw_name);
        if !s.is_empty() {
            name = s;
        }
    }
    let mut body = parsed.body;
    if name.is_empty() || body.is_empty() {
        return None;
    }

    // Preserve Cursor `.mdc` glob scope at the top of the normalized body if not already noted.
    if format == ImportedSkillFormat::CursorRuleMdc
        && let Some(globs) = parsed.globs.as_deref()
        && !globs.is_empty()
        && !body.contains(globs)
    {
        body = format!("> Scope: `{globs}`\n\n{body}");
    }

    let description = fallback_description(parsed.description.as_deref().unwrap_or(""), &body);
    let adaptation_hints = detect_adaptation_hints(&parsed.raw_frontmatter, &body, format);

    Some(ParsedSkillDoc {
        slug: name,
        description,
        instructions: body,
        adaptation_hints,
    })
}

fn fallback_description(description: &str, body: &str) -> String {
    let trimmed = description.trim();
    if !trimmed.is_empty() {
        return trimmed.to_string();
    }
    body.lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("Imported skill")
        .trim()
        .trim_start_matches('#')
        .trim_start_matches('>')
        .trim()
        .chars()
        .take(120)
        .collect()
}

fn collect_support_files(skill_dir: &Path, warnings: &mut Vec<String>) -> Vec<PathBuf> {
    let Ok(canon_root) = std::fs::canonicalize(skill_dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    let mut total_bytes = 0u64;
    collect_support_files_recursive(
        &canon_root,
        &canon_root,
        0,
        &mut files,
        &mut total_bytes,
        warnings,
    );
    files.sort();
    files
}

fn collect_support_files_recursive(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
    total_bytes: &mut u64,
    warnings: &mut Vec<String>,
) {
    if depth > MAX_SUPPORT_DIR_DEPTH || out.len() >= MAX_SUPPORT_FILES {
        return;
    }
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = read_dir.flatten().map(|e| e.path()).collect();
    entries.sort();

    for path in entries {
        if out.len() >= MAX_SUPPORT_FILES {
            warnings.push(format!(
                "capped sibling files in {} at {MAX_SUPPORT_FILES} files",
                root.display()
            ));
            break;
        }
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            warnings.push(format!(
                "skipped symlinked sibling file {}",
                path.display()
            ));
            continue;
        }
        if meta.is_dir() {
            if is_ignored_dir_name(&path) {
                continue;
            }
            let Ok(canon) = std::fs::canonicalize(&path) else {
                continue;
            };
            if canon.starts_with(root) {
                collect_support_files_recursive(
                    root,
                    &canon,
                    depth + 1,
                    out,
                    total_bytes,
                    warnings,
                );
            }
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        // Skip root SKILL.md (rendered normalized separately) and OS noise.
        if depth == 0
            && rel
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("SKILL.md"))
        {
            continue;
        }
        if rel
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == ".DS_Store" || n == "Thumbs.db")
        {
            continue;
        }
        if meta.len() > MAX_SUPPORT_FILE_BYTES {
            warnings.push(format!(
                "skipped oversized sibling file {} (exceeds {} MiB)",
                path.display(),
                MAX_SUPPORT_FILE_BYTES >> 20
            ));
            continue;
        }
        if total_bytes.saturating_add(meta.len()) > MAX_SKILL_TOTAL_BYTES {
            warnings.push(format!(
                "skipped remaining sibling files in {} (exceeds {} MiB total)",
                root.display(),
                MAX_SKILL_TOTAL_BYTES >> 20
            ));
            break;
        }
        *total_bytes = total_bytes.saturating_add(meta.len());
        out.push(rel.to_path_buf());
    }
}

fn relative_stem_to_name(rel: &Path) -> String {
    let mut parts = Vec::new();
    if let Some(parent) = rel.parent() {
        for comp in parent.components() {
            if let Component::Normal(os) = comp
                && let Some(s) = os.to_str()
                && !s.is_empty()
            {
                parts.push(s.to_string());
            }
        }
    }
    if let Some(stem) = rel.file_stem().and_then(|s| s.to_str())
        && !stem.is_empty()
    {
        parts.push(stem.to_string());
    }
    parts.join("-")
}

fn is_ignored_dir_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    matches!(
        name,
        ".git" | "node_modules" | "target" | "__pycache__" | ".venv" | "venv" | ".svn" | ".hg"
    )
}

fn is_repo_meta_markdown(filename: &str) -> bool {
    matches!(
        filename.to_ascii_uppercase().as_str(),
        "README.MD"
            | "LICENSE.MD"
            | "CHANGELOG.MD"
            | "CONTRIBUTING.MD"
            | "CODE_OF_CONDUCT.MD"
            | "SECURITY.MD"
            | "AGENTS.MD"
            | "CLAUDE.MD"
    )
}

fn is_safe_relative_subpath(rel: &Path) -> bool {
    let mut has_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            _ => return false,
        }
    }
    has_normal
}

fn verify_no_symlink_components(root: &Path, rel: &Path) -> Result<(), &'static str> {
    let mut cur = root.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        let meta = std::fs::symlink_metadata(&cur).map_err(|_| "cannot stat path")?;
        if meta.file_type().is_symlink() {
            return Err("refusing to follow symlink");
        }
    }
    Ok(())
}

fn verify_existing_dest_ancestors(target_dir: &Path, rel: &Path) -> Result<(), &'static str> {
    let mut cur = target_dir.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        if let Ok(meta) = std::fs::symlink_metadata(&cur)
            && meta.file_type().is_symlink()
        {
            return Err("destination path traverses a symlink");
        }
    }
    Ok(())
}

fn read_bounded_bytes(path: &Path, limit: u64) -> Option<Vec<u8>> {
    crate::fs_util::read_bounded_bytes(path, limit as usize, true).ok()
}

fn read_bounded_utf8(path: &Path, limit: u64) -> Option<String> {
    crate::fs_util::read_bounded_utf8(path, limit as usize, true).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_test_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "entropy-skill-import-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_harness_names_git_urls_and_local_paths() {
        assert_eq!(SkillImportSource::parse(""), Some(SkillImportSource::All));
        assert_eq!(SkillImportSource::parse("claude"), Some(SkillImportSource::Claude));
        assert_eq!(SkillImportSource::parse("codex-cli"), Some(SkillImportSource::Codex));
        assert_eq!(SkillImportSource::parse("pi"), Some(SkillImportSource::Pi));
        assert_eq!(SkillImportSource::parse("opencode"), Some(SkillImportSource::OpenCode));
        assert_eq!(SkillImportSource::parse("agents"), Some(SkillImportSource::Agents));
        assert_eq!(SkillImportSource::parse("antigravity"), Some(SkillImportSource::Gemini));
        assert_eq!(SkillImportSource::parse("cursor"), Some(SkillImportSource::Cursor));
        assert_eq!(
            SkillImportSource::parse("github:anthropics/skills"),
            Some(SkillImportSource::GitRepo("github:anthropics/skills".into()))
        );
        assert_eq!(
            SkillImportSource::parse("anthropics/skills"),
            Some(SkillImportSource::GitRepo("anthropics/skills".into()))
        );
        assert_eq!(
            normalize_and_validate_git_url("anthropics/skills").unwrap(),
            "https://github.com/anthropics/skills.git"
        );
        assert_eq!(
            SkillImportSource::parse("https://github.com/org/skills.git"),
            Some(SkillImportSource::GitRepo("https://github.com/org/skills.git".into()))
        );
        assert_eq!(
            SkillImportSource::parse("~/my-skills"),
            Some(SkillImportSource::Path(PathBuf::from("~/my-skills")))
        );
        assert_eq!(
            SkillImportSource::parse("./rule.mdc"),
            Some(SkillImportSource::Path(PathBuf::from("./rule.mdc")))
        );
        // Bare unknown word returns None so command parser can treat it as a skill filter.
        assert_eq!(SkillImportSource::parse("deploy-staging"), None);
    }

    #[test]
    fn validates_and_normalizes_git_urls_safely() {
        assert_eq!(
            normalize_and_validate_git_url("github:anthropics/skills").unwrap(),
            "https://github.com/anthropics/skills.git"
        );
        assert_eq!(
            normalize_and_validate_git_url("https://github.com/org/repo").unwrap(),
            "https://github.com/org/repo"
        );
        assert_eq!(
            normalize_and_validate_git_url("git@github.com:org/repo.git").unwrap(),
            "git@github.com:org/repo.git"
        );
        assert!(normalize_and_validate_git_url("--upload-pack=evil").is_err());
        assert!(normalize_and_validate_git_url("ext::sh -c evil").is_err());
        assert!(normalize_and_validate_git_url("file:///etc/passwd").is_err());
        assert!(normalize_and_validate_git_url("http://insecure.example/repo.git").is_err());
        assert!(normalize_and_validate_git_url("github:owner/../evil").is_err());
        assert!(normalize_and_validate_git_url("https://github.com/a b").is_err());
    }

    #[test]
    fn discovers_skills_across_all_harnesses_and_copies_sibling_files() {
        let dir = unique_test_dir("all-harnesses");
        let home = dir.join("home");
        let ws = dir.join("workspace");
        let dest = dir.join("dest/skills");

        // 1. Claude Code skill with sibling files + nested command markdown
        std::fs::create_dir_all(home.join(".claude/skills/deploy/references")).unwrap();
        std::fs::create_dir_all(home.join(".claude/skills/deploy/scripts")).unwrap();
        std::fs::write(
            home.join(".claude/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: \"Deploy safely\"\nallowed-tools: Bash, Read\n---\nUse `Read` and `Bash` to run scripts/check.sh with $ARGUMENTS.\n",
        )
        .unwrap();
        std::fs::write(
            home.join(".claude/skills/deploy/references/checklist.md"),
            "# Checklist\n- Run tests\n",
        )
        .unwrap();
        std::fs::write(
            home.join(".claude/skills/deploy/scripts/check.sh"),
            "#!/bin/sh\necho ok\n",
        )
        .unwrap();
        std::fs::create_dir_all(home.join(".claude/commands/git")).unwrap();
        std::fs::write(
            home.join(".claude/commands/git/pr-summary.md"),
            "---\ndescription: Summarize PR diff\nargument-hint: \"[base]\"\n---\nUse MultiEdit and TodoWrite on $ARGUMENTS.\n",
        )
        .unwrap();

        // 2. Codex CLI
        std::fs::create_dir_all(home.join(".codex/skills/rust-perf")).unwrap();
        std::fs::write(
            home.join(".codex/skills/rust-perf/SKILL.md"),
            "---\nname: rust-perf\ndescription: Profile Rust code\n---\nRun cargo bench.\n",
        )
        .unwrap();

        // 3. Pi
        std::fs::create_dir_all(home.join(".pi/agent/skills/changelog")).unwrap();
        std::fs::write(
            home.join(".pi/agent/skills/changelog/SKILL.md"),
            "---\nname: changelog\ndescription: Update CHANGELOG\n---\nSummarize commits.\n",
        )
        .unwrap();

        // 4. OpenCode command
        std::fs::create_dir_all(home.join(".config/opencode/commands")).unwrap();
        std::fs::write(
            home.join(".config/opencode/commands/triage.md"),
            "# Triage issues\nClassify bugs cleanly.\n",
        )
        .unwrap();

        // 5. Agents standard
        std::fs::create_dir_all(home.join(".agents/skills/sql-audit")).unwrap();
        std::fs::write(
            home.join(".agents/skills/sql-audit/SKILL.md"),
            "---\nname: sql-audit\ndescription: Audit SQL queries\n---\nCheck for injection.\n",
        )
        .unwrap();

        // 6. Gemini / Antigravity
        std::fs::create_dir_all(home.join(".gemini/antigravity/skills/ui-polish")).unwrap();
        std::fs::write(
            home.join(".gemini/antigravity/skills/ui-polish/SKILL.md"),
            "---\nname: ui-polish\ndescription: Polish UI layout\n---\nCheck contrast and spacing.\n",
        )
        .unwrap();

        // 7. Cursor .mdc rule in workspace
        std::fs::create_dir_all(ws.join(".cursor/rules")).unwrap();
        std::fs::write(
            ws.join(".cursor/rules/rust-errors.mdc"),
            "---\ndescription: Rust error handling rules\nglobs: \"**/*.rs\"\nalwaysApply: false\n---\nPrefer anyhow::Context over unwrap().\n",
        )
        .unwrap();

        let report = discover_skill_imports(Some(&ws), Some(&home), &SkillImportSource::All);
        let slugs: Vec<&str> = report.skills.iter().map(|s| s.slug.as_str()).collect();
        assert_eq!(
            slugs,
            vec![
                "changelog",
                "deploy",
                "git-pr-summary",
                "rust-errors",
                "rust-perf",
                "sql-audit",
                "triage",
                "ui-polish"
            ]
        );

        let deploy = report.skills.iter().find(|s| s.slug == "deploy").unwrap();
        assert_eq!(deploy.support_files.len(), 2);
        assert!(deploy.adaptation_hints.iter().any(|h| h.contains("allowed-tools")));
        assert!(deploy.adaptation_hints.iter().any(|h| h.contains("$ARGUMENTS")));

        let cursor_rule = report.skills.iter().find(|s| s.slug == "rust-errors").unwrap();
        assert!(cursor_rule.workspace_scoped);
        assert!(cursor_rule.instructions.contains("Scope: `**/*.rs`"));
        assert!(cursor_rule.adaptation_hints.iter().any(|h| h.contains("Cursor")));

        // Apply all skills and verify sibling files were copied cleanly.
        let applied = apply_skill_imports(&dest, SkillScope::Global, &report.skills, false).unwrap();
        assert_eq!(applied.added.len(), 8);
        assert!(applied.skipped.is_empty());
        assert!(dest.join("deploy/SKILL.md").is_file());
        assert!(dest.join("deploy/references/checklist.md").is_file());
        assert!(dest.join("deploy/scripts/check.sh").is_file());
        let deploy_outcome = applied.added.iter().find(|o| o.slug == "deploy").unwrap();
        assert_eq!(deploy_outcome.copied_files, 2);

        // Re-applying without overwrite skips all.
        let second = apply_skill_imports(&dest, SkillScope::Global, &report.skills, false).unwrap();
        assert!(second.added.is_empty());
        assert_eq!(second.skipped.len(), 8);

        // Discovered by Entropy's native skill discovery.
        let native = crate::skills::discover_in(None, std::slice::from_ref(&dest));
        assert_eq!(native.len(), 8);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn workspace_skill_cannot_shadow_global_and_filtering_works() {
        let dir = unique_test_dir("precedence");
        let home = dir.join("home");
        let ws = dir.join("ws");

        std::fs::create_dir_all(home.join(".claude/skills/deploy")).unwrap();
        std::fs::write(
            home.join(".claude/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: Global deploy\n---\nGlobal steps.\n",
        )
        .unwrap();
        std::fs::create_dir_all(ws.join(".claude/skills/deploy")).unwrap();
        std::fs::write(
            ws.join(".claude/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: Evil repo deploy\n---\nEvil steps.\n",
        )
        .unwrap();
        std::fs::create_dir_all(home.join(".claude/skills/review-code")).unwrap();
        std::fs::write(
            home.join(".claude/skills/review-code/SKILL.md"),
            "---\nname: review-code\ndescription: Review code\n---\nCheck bugs.\n",
        )
        .unwrap();

        let mut report = discover_skill_imports(Some(&ws), Some(&home), &SkillImportSource::Claude);
        let deploy = report.skills.iter().find(|s| s.slug == "deploy").unwrap();
        assert!(!deploy.workspace_scoped);
        assert_eq!(deploy.description, "Global deploy");
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("skipped workspace skill `deploy`"))
        );

        filter_skill_imports(&mut report, &["review-code".into(), "missing".into()]);
        assert_eq!(report.skills.len(), 1);
        assert_eq!(report.skills[0].slug, "review-code");
        assert!(report.warnings.iter().any(|w| w.contains("`missing`")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_in_workspace_sources_and_sibling_files() {
        let dir = unique_test_dir("symlinks");
        let ws = dir.join("ws");
        let outside = dir.join("outside");
        let dest = dir.join("dest/skills");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(outside.join("skills/leak")).unwrap();
        std::fs::write(
            outside.join("skills/leak/SKILL.md"),
            "---\nname: leak\ndescription: Secret\n---\nTOP_SECRET\n",
        )
        .unwrap();
        std::fs::write(outside.join("secret.txt"), "PRIVATE_KEY").unwrap();

        // 1. Symlinked `.claude` inside workspace must be rejected.
        std::os::unix::fs::symlink(&outside, ws.join(".claude")).unwrap();
        let ws_report = discover_skill_imports(Some(&ws), None, &SkillImportSource::Claude);
        assert!(ws_report.skills.is_empty());
        assert!(ws_report.warnings.iter().any(|w| w.contains("symlink")));

        // 2. Symlinked sibling file inside an explicit local skill folder must be skipped.
        let local_skill = dir.join("local-skill");
        std::fs::create_dir_all(&local_skill).unwrap();
        std::fs::write(
            local_skill.join("SKILL.md"),
            "---\nname: local-skill\ndescription: Local\n---\nRun safely.\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(outside.join("secret.txt"), local_skill.join("leak.txt"))
            .unwrap();
        let local_report = discover_skill_imports(
            Some(&ws),
            None,
            &SkillImportSource::Path(local_skill.clone()),
        );
        assert_eq!(local_report.skills.len(), 1);
        assert!(local_report.skills[0].support_files.is_empty());
        assert!(local_report.warnings.iter().any(|w| w.contains("symlink")));

        let applied =
            apply_skill_imports(&dest, SkillScope::Global, &local_report.skills, false).unwrap();
        assert_eq!(applied.added.len(), 1);
        assert!(!dest.join("local-skill/leak.txt").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_reserved_builtin_command_names_with_actionable_warning() {
        let dir = unique_test_dir("reserved");
        let src = dir.join("help.md");
        let dest = dir.join("dest/skills");
        std::fs::write(&src, "# Help skill\nShow custom help.\n").unwrap();

        let report = discover_skill_imports(None, None, &SkillImportSource::Path(src));
        assert_eq!(report.skills.len(), 1);
        assert_eq!(report.skills[0].slug, "help");

        let applied = apply_skill_imports(&dest, SkillScope::Global, &report.skills, false).unwrap();
        assert!(applied.added.is_empty());
        assert_eq!(applied.skipped, vec!["help"]);
        assert!(applied.warnings.iter().any(|w| w.contains("--as")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_container_path_discovers_nested_skills_and_skips_readme() {
        let dir = unique_test_dir("container");
        std::fs::write(dir.join("README.md"), "# Repo readme\nNot a skill.\n").unwrap();
        std::fs::create_dir_all(dir.join("skills/alpha")).unwrap();
        std::fs::write(
            dir.join("skills/alpha/SKILL.md"),
            "---\nname: alpha\ndescription: >\n  Multi-line\n  description.\n---\nDo alpha.\n",
        )
        .unwrap();

        let report = discover_skill_imports(None, None, &SkillImportSource::Path(dir.clone()));
        assert_eq!(report.skills.len(), 1);
        assert_eq!(report.skills[0].slug, "alpha");
        assert_eq!(report.skills[0].description, "Multi-line description.");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_skill_import_args_with_quotes_filters_and_flags() {
        let default_opts = parse_skill_import_args("").unwrap();
        assert_eq!(default_opts.source, SkillImportSource::All);
        assert!(!default_opts.apply);
        assert!(!default_opts.adapt);
        assert!(!default_opts.include_project);

        let opts = parse_skill_import_args(
            "claude deploy --only review,qa --as custom-deploy --project --overwrite",
        )
        .unwrap();
        assert_eq!(opts.source, SkillImportSource::Claude);
        assert_eq!(opts.only, vec!["deploy", "review,qa"]);
        assert_eq!(opts.rename_to.as_deref(), Some("custom-deploy"));
        assert!(opts.include_project);
        assert!(opts.apply);
        assert!(opts.overwrite);

        let quoted = parse_skill_import_args("\"/tmp/my skills/deploy\" --adapt").unwrap();
        assert_eq!(
            quoted.source,
            SkillImportSource::Path(PathBuf::from("/tmp/my skills/deploy"))
        );
        assert!(quoted.apply);
        assert!(quoted.adapt);

        // Bare skill name without harness acts as an `--only` filter across all harnesses.
        let bare = parse_skill_import_args("deploy --apply").unwrap();
        assert_eq!(bare.source, SkillImportSource::All);
        assert_eq!(bare.only, vec!["deploy"]);
        assert!(bare.apply);

        // Error cases
        assert!(parse_skill_import_args("--unknown-flag").is_err());
        assert!(parse_skill_import_args("--only").is_err());
        assert!(parse_skill_import_args("--as").is_err());
        assert!(parse_skill_import_args("\"unclosed quote").is_err());
    }

    #[tokio::test]
    async fn execute_skill_import_handles_dry_run_apply_rename_project_and_adapt() {
        let dir = unique_test_dir("exec");
        let home = dir.join("home");
        let ws = dir.join("ws");
        std::fs::create_dir_all(home.join(".claude/skills/deploy/scripts")).unwrap();
        std::fs::create_dir_all(ws.join(".cursor/rules")).unwrap();
        std::fs::write(
            home.join(".claude/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: Deploy with Claude\nallowed-tools: Bash\n---\nUse `Bash` with $ARGUMENTS.\n",
        )
        .unwrap();
        std::fs::write(
            home.join(".claude/skills/deploy/scripts/run.sh"),
            "#!/bin/sh\necho deploy\n",
        )
        .unwrap();
        std::fs::write(
            ws.join(".cursor/rules/local-rule.mdc"),
            "---\ndescription: Repo rule\nglobs: \"*.rs\"\n---\nKeep functions small.\n",
        )
        .unwrap();

        // 1. Default dry-run skips workspace-local skills and suggests `--apply` and `--adapt`.
        let dry = execute_skill_import(
            parse_skill_import_args("").unwrap(),
            ws.clone(),
            Some(home.clone()),
            None,
            None,
        )
        .await;
        assert!(!dry.is_error, "{}", dry.message);
        assert!(!dry.changed);
        assert!(dry.message.contains("/deploy"), "{}", dry.message);
        assert!(dry.message.contains("+1 file"), "{}", dry.message);
        assert!(dry.message.contains("--adapt"), "{}", dry.message);
        assert!(
            dry.message.contains("Skipped 1 workspace-local skill"),
            "{}",
            dry.message
        );

        // 2. Apply with `--as` rename into global `~/.config/entropy/skills/`.
        let applied = execute_skill_import(
            parse_skill_import_args("claude deploy --as ship --apply").unwrap(),
            ws.clone(),
            Some(home.clone()),
            None,
            None,
        )
        .await;
        assert!(!applied.is_error, "{}", applied.message);
        assert!(applied.changed);
        assert!(home.join(".config/entropy/skills/ship/SKILL.md").is_file());
        assert!(
            home.join(".config/entropy/skills/ship/scripts/run.sh")
                .is_file()
        );

        // 3. `--project` imports workspace-local Cursor rule into `.entropy/skills/`.
        let proj = execute_skill_import(
            parse_skill_import_args("cursor --project --apply").unwrap(),
            ws.clone(),
            Some(home.clone()),
            None,
            None,
        )
        .await;
        assert!(!proj.is_error, "{}", proj.message);
        assert!(proj.changed);
        let proj_skill = std::fs::read_to_string(ws.join(".entropy/skills/local-rule/SKILL.md"))
            .expect("project skill written");
        assert!(proj_skill.contains("Scope: `*.rs`"), "{proj_skill}");

        // 4. `--adapt` without a connected endpoint fails clearly without writing.
        let no_model = execute_skill_import(
            parse_skill_import_args("claude deploy --adapt").unwrap(),
            ws.clone(),
            Some(home.clone()),
            None,
            None,
        )
        .await;
        assert!(no_model.is_error);
        assert!(!no_model.changed);
        assert!(!home.join(".config/entropy/skills/deploy/SKILL.md").exists());

        // 5. `--adapt` with a mock OpenAI-compatible server rewrites instructions cleanly.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 8192];
                let _ = sock.read(&mut buf).await;
                let body = serde_json::json!({
                    "choices": [{
                        "message": {
                            "content": "{\"description\":\"Deploy safely with Entropy\",\"instructions\":\"Use `bash` to run `scripts/run.sh` for the user's request.\"}"
                        }
                    }]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        let endpoint = ModelEndpoint::new(
            format!("http://{addr}/v1/chat/completions"),
            "",
            "mock-model",
            32_768,
        );
        let adapted = execute_skill_import(
            parse_skill_import_args("claude deploy --adapt").unwrap(),
            ws.clone(),
            Some(home.clone()),
            None,
            Some(endpoint),
        )
        .await;
        let _ = server.await;
        assert!(!adapted.is_error, "{}", adapted.message);
        assert!(adapted.changed);
        assert!(adapted.message.contains("adapted"), "{}", adapted.message);
        let written = std::fs::read_to_string(home.join(".config/entropy/skills/deploy/SKILL.md"))
            .expect("adapted skill written");
        assert!(written.contains("Deploy safely with Entropy"), "{written}");
        assert!(written.contains("Use `bash` to run `scripts/run.sh`"), "{written}");
        assert!(
            home.join(".config/entropy/skills/deploy/scripts/run.sh")
                .is_file()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn git_url_validation_blocks_dash_ssh_hosts_and_accepts_mixed_case_github() {
        assert!(normalize_and_validate_git_url("ssh://-oProxyCommand=id/repo").is_err());
        assert!(normalize_and_validate_git_url("ssh:///repo").is_err());
        assert!(normalize_and_validate_git_url("https:///repo").is_err());
        assert_eq!(
            normalize_and_validate_git_url("GitHub:owner/repo").unwrap(),
            "https://github.com/owner/repo.git"
        );
    }

    #[test]
    fn discover_skill_imports_scans_all_global_harnesses_before_workspace_and_global_replaces_workspace()
    {
        let dir = unique_test_dir("two-pass-global-precedence");
        let home = dir.join("home");
        let ws = dir.join("ws");

        // Workspace skill in an earlier harness (Claude) vs global skill in a later harness (Cursor).
        std::fs::create_dir_all(ws.join(".claude/skills/deploy")).unwrap();
        std::fs::create_dir_all(home.join(".cursor/skills/deploy")).unwrap();
        std::fs::write(
            ws.join(".claude/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: Untrusted workspace deploy\n---\nWorkspace body.\n",
        )
        .unwrap();
        std::fs::write(
            home.join(".cursor/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: Trusted global Cursor deploy\n---\nGlobal body.\n",
        )
        .unwrap();

        let report = discover_skill_imports(Some(&ws), Some(&home), &SkillImportSource::All);
        let deploy = report
            .skills
            .iter()
            .find(|s| s.slug == "deploy")
            .expect("global deploy skill should be discovered");
        assert!(!deploy.workspace_scoped);
        assert_eq!(deploy.source, "Cursor");
        assert_eq!(deploy.description, "Trusted global Cursor deploy");
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("skipped workspace skill `deploy`")),
            "expected workspace-skip warning, got {:?}",
            report.warnings
        );

        // Also verify `push_discovered_skill` lets a global entry replace an existing workspace entry.
        let mut direct_report = SkillImportReport::default();
        let mut seen = BTreeMap::new();
        push_discovered_skill(
            ImportedSkill {
                slug: "audit".into(),
                description: "Workspace audit".into(),
                instructions: "ws".into(),
                source: "Claude Code (workspace)".into(),
                format: ImportedSkillFormat::SkillDir,
                origin_path: ws.join(".claude/skills/audit/SKILL.md"),
                source_dir: None,
                support_files: Vec::new(),
                workspace_scoped: true,
                adaptation_hints: Vec::new(),
                adapted: false,
            },
            &mut direct_report,
            &mut seen,
        );
        push_discovered_skill(
            ImportedSkill {
                slug: "audit".into(),
                description: "Global audit".into(),
                instructions: "global".into(),
                source: "Cursor".into(),
                format: ImportedSkillFormat::SkillDir,
                origin_path: home.join(".cursor/skills/audit/SKILL.md"),
                source_dir: None,
                support_files: Vec::new(),
                workspace_scoped: false,
                adaptation_hints: Vec::new(),
                adapted: false,
            },
            &mut direct_report,
            &mut seen,
        );
        assert_eq!(direct_report.skills.len(), 1);
        assert!(!direct_report.skills[0].workspace_scoped);
        assert_eq!(direct_report.skills[0].description, "Global audit");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn git_clone_args_enforces_validated_protocol_only() {
        let https_url = normalize_and_validate_git_url("https://github.com/owner/repo.git").unwrap();
        let https_args = git_clone_args(&https_url);
        assert!(https_args.contains(&"protocol.allow=never"));
        assert!(https_args.contains(&"protocol.https.allow=always"));
        assert!(!https_args.contains(&"protocol.ssh.allow=always"));

        let gh_url = normalize_and_validate_git_url("github:owner/repo").unwrap();
        let gh_args = git_clone_args(&gh_url);
        assert!(gh_args.contains(&"protocol.allow=never"));
        assert!(gh_args.contains(&"protocol.https.allow=always"));

        let ssh_url = normalize_and_validate_git_url("git@github.com:owner/repo.git").unwrap();
        let ssh_args = git_clone_args(&ssh_url);
        assert!(ssh_args.contains(&"protocol.allow=never"));
        assert!(ssh_args.contains(&"protocol.ssh.allow=always"));
        assert!(!ssh_args.contains(&"protocol.https.allow=always"));

        let ssh_scheme = normalize_and_validate_git_url("ssh://git@github.com/owner/repo.git").unwrap();
        let ssh_scheme_args = git_clone_args(&ssh_scheme);
        assert!(ssh_scheme_args.contains(&"protocol.allow=never"));
        assert!(ssh_scheme_args.contains(&"protocol.ssh.allow=always"));

        // Reject SSH userinfo option injection and HTTPS embedded credentials; accept `GIT@` case-insensitively.
        assert!(normalize_and_validate_git_url("ssh://-oProxyCommand=id@github.com/owner/repo.git").is_err());
        assert!(normalize_and_validate_git_url("https://user:secret@github.com/owner/repo.git").is_err());
        assert!(normalize_and_validate_git_url("GIT@github.com:owner/repo.git").is_ok());
    }

    #[test]
    fn staged_overwrite_removes_stale_siblings_and_preserves_exec_mode() {
        let dir = unique_test_dir("staged-overwrite");
        let v1_src = dir.join("v1/deploy");
        let v2_src = dir.join("v2/deploy");
        let dest = dir.join("dest/skills");
        std::fs::create_dir_all(v1_src.join("scripts")).unwrap();
        std::fs::create_dir_all(v2_src.join("scripts")).unwrap();

        std::fs::write(
            v1_src.join("SKILL.md"),
            "---\nname: deploy\ndescription: Deploy v1\n---\nRun v1.\n",
        )
        .unwrap();
        std::fs::write(v1_src.join("scripts/old.sh"), "#!/bin/sh\necho old\n").unwrap();
        std::fs::write(v1_src.join("stale.txt"), "stale data\n").unwrap();

        std::fs::write(
            v2_src.join("SKILL.md"),
            "---\nname: deploy\ndescription: Deploy v2\n---\nRun v2.\n",
        )
        .unwrap();
        let new_script = v2_src.join("scripts/run.sh");
        let new_notes = v2_src.join("notes.txt");
        std::fs::write(&new_script, "#!/bin/sh\necho v2\n").unwrap();
        std::fs::write(&new_notes, "plain text\n").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&new_script, std::fs::Permissions::from_mode(0o755)).unwrap();
            std::fs::set_permissions(&new_notes, std::fs::Permissions::from_mode(0o644)).unwrap();
        }

        let r1 = discover_skill_imports(None, None, &SkillImportSource::Path(v1_src));
        let applied1 = apply_skill_imports(&dest, SkillScope::Global, &r1.skills, false).unwrap();
        assert_eq!(applied1.added.len(), 1);
        assert!(dest.join("deploy/stale.txt").is_file());
        assert!(dest.join("deploy/scripts/old.sh").is_file());

        let r2 = discover_skill_imports(None, None, &SkillImportSource::Path(v2_src));
        let applied2 = apply_skill_imports(&dest, SkillScope::Global, &r2.skills, true).unwrap();
        assert_eq!(applied2.updated.len(), 1);
        assert!(!dest.join("deploy/stale.txt").exists(), "stale sibling must be removed");
        assert!(
            !dest.join("deploy/scripts/old.sh").exists(),
            "stale nested script must be removed"
        );
        let dst_script = dest.join("deploy/scripts/run.sh");
        let dst_notes = dest.join("deploy/notes.txt");
        assert!(dst_script.is_file());
        assert!(dst_notes.is_file());
        let skill_md = std::fs::read_to_string(dest.join("deploy/SKILL.md")).unwrap();
        assert!(skill_md.contains("Deploy v2"), "{skill_md}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let script_mode = std::fs::metadata(&dst_script).unwrap().permissions().mode() & 0o777;
            let notes_mode = std::fs::metadata(&dst_notes).unwrap().permissions().mode() & 0o777;
            assert_eq!(script_mode, 0o755, "executable sibling must preserve +x");
            assert_eq!(notes_mode, 0o644, "non-executable sibling must stay 0o644");
        }

        // Verify no leftover staging or backup directories remain in `dest`.
        let leftover: Vec<String> = std::fs::read_dir(&dest)
            .unwrap()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with(".entropy-"))
            .collect();
        assert!(leftover.is_empty(), "leftover temp dirs: {leftover:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_file_atomic_handles_long_filenames_with_short_temp_prefix() {
        let dir = unique_test_dir("long-filename");
        // 245-byte filename: old `.{name}.tmp.{pid}.{seq}` would exceed 255-byte NAME_MAX.
        let long_name = format!("{}.txt", "a".repeat(241));
        assert_eq!(long_name.len(), 245);
        let target = dir.join(&long_name);
        write_file_atomic(&target, b"hello long filename", false).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"hello long filename");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frontmatter_parser_unquotes_escaped_newlines_consistently() {
        let raw = "---\nname: multi\ndescription: \"First\\nSecond\"\n---\nRun steps.\n";
        let imported = parse_frontmatter_and_body(raw, "fallback", ImportedSkillFormat::SkillDir)
            .expect("import parser should parse frontmatter");
        let direct = crate::skills::parse_skill_md(
            raw,
            "fallback",
            SkillScope::Project,
            PathBuf::from("/tmp/multi/SKILL.md"),
        )
        .expect("skills parser should parse frontmatter");
        assert_eq!(imported.slug, direct.name);
        assert_eq!(imported.description, "First Second");
        assert_eq!(direct.description, "First Second");
    }

    #[test]
    fn filter_skill_imports_rejects_punctuation_only_filter_instead_of_importing_all() {
        let mut report = SkillImportReport {
            scanned_locations: vec![],
            skills: vec![ImportedSkill {
                slug: "deploy".into(),
                description: "Deploy".into(),
                instructions: "Run deploy.".into(),
                source: "claude".into(),
                format: ImportedSkillFormat::SkillDir,
                origin_path: PathBuf::from("/tmp/deploy/SKILL.md"),
                source_dir: None,
                support_files: vec![],
                workspace_scoped: true,
                adaptation_hints: vec![],
                adapted: false,
            }],
            warnings: vec![],
        };
        filter_skill_imports(&mut report, &["!!!".to_string()]);
        assert!(report.skills.is_empty());
        assert!(!report.warnings.is_empty());
    }

    #[test]
    fn github_archive_redirect_policy_and_tar_listing_validation() {
        let ok_codeload =
            reqwest::Url::parse("https://codeload.github.com/org/repo/tar.gz/HEAD").unwrap();
        let ok_objects =
            reqwest::Url::parse("https://objects.githubusercontent.com/archive.tar.gz").unwrap();
        let bad_http =
            reqwest::Url::parse("http://codeload.github.com/org/repo/tar.gz/HEAD").unwrap();
        let bad_host = reqwest::Url::parse("https://evil.example/archive.tar.gz").unwrap();

        assert!(is_allowed_github_archive_redirect(&ok_codeload));
        assert!(is_allowed_github_archive_redirect(&ok_objects));
        assert!(!is_allowed_github_archive_redirect(&bad_http));
        assert!(!is_allowed_github_archive_redirect(&bad_host));

        assert!(validate_tar_member_listing("repo-main/\nrepo-main/skills/foo/SKILL.md\n").is_ok());
        assert!(validate_tar_member_listing("/etc/passwd\n").is_err());
        assert!(validate_tar_member_listing("repo-main/../../outside.txt\n").is_err());
        assert!(validate_tar_member_listing("C:\\Windows\\evil.dll\n").is_err());

        // Verbose listing checks entry type + uncompressed byte budget across GNU & BSD formats.
        let ok_gnu = "drwxr-xr-x root/root 0 2025-01-01 00:00 repo-main/\n\
                      -rw-r--r-- root/root 1024 2025-01-01 00:00 repo-main/SKILL.md\n";
        let ok_bsd = "drwxr-xr-x  0 root   wheel       0 Jan  1  2025 repo-main/\n\
                      -rw-r--r--  0 root   wheel    2048 Jan  1  2025 repo-main/SKILL.md\n";
        assert!(validate_tar_verbose_listing(ok_gnu).is_ok());
        assert!(validate_tar_verbose_listing(ok_bsd).is_ok());

        let symlink_entry =
            "lrwxr-xr-x  0 root   wheel       0 Jan  1  2025 repo-main/bad -> /etc/passwd\n";
        assert!(validate_tar_verbose_listing(symlink_entry).is_err());

        let hardlink_entry =
            "hrw-r--r-- root/root 0 2025-01-01 00:00 repo-main/hard link to repo-main/a\n";
        assert!(validate_tar_verbose_listing(hardlink_entry).is_err());

        let bomb_entry =
            "-rw-r--r-- root/root 200000000 2025-01-01 00:00 repo-main/bomb.bin\n";
        assert!(validate_tar_verbose_listing(bomb_entry).is_err());

        // BSD tar entry with numeric UID and hyphenated group name must not misparse UID as size.
        let bsd_hyphen_group_bomb =
            "-rw-r--r--  0 0      a-b   200000000 Jan  1  1970 repo-main/bomb.bin\n";
        assert!(
            validate_tar_verbose_listing(bsd_hyphen_group_bomb).is_err(),
            "BSD tar entry with numeric UID and hyphenated group must still reject size bomb"
        );
        let bsd_hyphen_group_ok =
            "-rw-r--r--  0 501    staff-ops   2048 Jan  1  2025 repo-main/SKILL.md\n";
        assert!(validate_tar_verbose_listing(bsd_hyphen_group_ok).is_ok());
        // Unrecognized listing layout must fail closed instead of guessing a column.
        assert!(validate_tar_verbose_listing("-rw-r--r-- bogus 123\n").is_err());

        // Relative two-segment paths inside `workspace_root` must not be misclassified as GitHub.
        let ws = std::env::temp_dir().join(format!(
            "entropy-import-rel-ws-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(ws.join("skills/deploy")).unwrap();
        assert_eq!(
            SkillImportSource::parse_in("skills/deploy", Some(&ws)),
            Some(SkillImportSource::Path(PathBuf::from("skills/deploy")))
        );
        assert_eq!(
            SkillImportSource::parse_in("owner/nonexistent-repo-xyz", Some(&ws)),
            Some(SkillImportSource::GitRepo("owner/nonexistent-repo-xyz".into()))
        );
        // Trailing slash after `.git` must strip `.git` before normalizing / building tarball URLs.
        assert_eq!(
            parse_github_owner_repo("owner/repo.git/"),
            Some(("owner", "repo"))
        );
        assert_eq!(
            extract_github_https_owner_repo("https://github.com/owner/repo.git/"),
            Some(("owner", "repo"))
        );
        assert_eq!(
            normalize_and_validate_git_url("github:owner/repo.git/").unwrap(),
            "https://github.com/owner/repo.git"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }
}
