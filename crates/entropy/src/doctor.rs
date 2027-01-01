//! Deterministic `/doctor` prompt, memory, and workspace-safety auditor.
//!
//! Inspects `AGENTS.md`, `CLAUDE.md`, `.entropy/SYSTEM.md`, global/project `MEMORY.md`,
//! `.env*` exposure, path boundaries, and verification gates against the active model's context
//! window — helping keep base prompt overhead crisp and migrating prompt bans into deterministic
//! harness rules. When connected to a local inference server it also reports runtime context,
//! chat-template tool support, and vision from already-probed server metadata (never a new request).

use std::collections::HashSet;
use std::path::Path;

use serde::Serialize;

use crate::config::{EntropyConfig, WorkspaceTrustStatus};
use crate::hooks::{detect_post_edit_check, resolve_post_edit_check_with_trust};
use crate::models::{ModelInfo, is_local_url};
use crate::prompt::{MAX_MEMORY_CHARS, load_global_memory, parse_memory_notes};
use crate::wire::LocalModelCapabilities;

/// Severity level for a single `/doctor` finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditSeverity {
    Warn,
    Tip,
    Good,
}

impl AuditSeverity {
    pub fn icon(self) -> &'static str {
        match self {
            Self::Warn => "⚠",
            Self::Tip => "💡",
            Self::Good => "✓",
        }
    }
}

/// One actionable finding reported by `/doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AuditFinding {
    pub severity: AuditSeverity,
    pub category: &'static str,
    pub title: String,
    pub detail: String,
    pub suggestion: Option<String>,
}

/// Token & character summary of one prompt/memory source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AuditSourceSummary {
    pub label: String,
    pub approx_tokens: u64,
    pub chars: usize,
}

/// Complete `/doctor` audit report for a workspace.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub project_name: String,
    pub context_window: u64,
    pub total_instruction_tokens: u64,
    pub sources: Vec<AuditSourceSummary>,
    pub findings: Vec<AuditFinding>,
}

impl DoctorReport {
    pub fn warn_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == AuditSeverity::Warn)
            .count()
    }

    pub fn tip_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == AuditSeverity::Tip)
            .count()
    }

    /// Formats the report as concise Markdown suitable for terminal or desktop display.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let pct = if self.context_window > 0 {
            (self.total_instruction_tokens as f64 / self.context_window as f64) * 100.0
        } else {
            0.0
        };
        out.push_str(&format!(
            "### `/doctor` Prompt & Setup Audit — {}\n",
            self.project_name
        ));
        out.push_str(&format!(
            "Instruction & memory overhead: ~{} tokens ({:.1}% of {}k context) · {} warning(s), {} tip(s)\n",
            self.total_instruction_tokens,
            pct,
            self.context_window / 1024,
            self.warn_count(),
            self.tip_count(),
        ));
        if !self.sources.is_empty() {
            let breakdown: Vec<String> = self
                .sources
                .iter()
                .map(|s| format!("`{}` (~{} tok)", s.label, s.approx_tokens))
                .collect();
            out.push_str(&format!("Sources: {}\n", breakdown.join(" · ")));
        }
        out.push('\n');
        for f in &self.findings {
            out.push_str(&format!(
                "- {} [{}] {} — {}",
                f.severity.icon(),
                f.category,
                f.title,
                f.detail
            ));
            if let Some(ref sug) = f.suggestion {
                out.push_str(&format!(" Action: {sug}"));
            }
            out.push('\n');
        }
        out.trim_end().to_string()
    }
}

impl DoctorReport {
    /// Appends the local-server section built from `snapshot` (no-op for `None`).
    pub fn with_local_server(mut self, snapshot: Option<&LocalServerSnapshot>) -> Self {
        if let Some(snap) = snapshot {
            self.findings.extend(local_server_findings(snap));
        }
        self
    }
}

/// What Entropy already knows about the active local inference server, gathered from the
/// connection's model list and the `/props` / `/api/show` capability caches.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalServerSnapshot {
    pub base_url: String,
    pub model: String,
    pub reachable: bool,
    /// Why the server couldn't be reached (connection error or startup warning), if known.
    pub unreachable_reason: Option<String>,
    /// Model ids the server listed; empty when unknown.
    pub served_models: Vec<String>,
    /// Active per-slot / loaded context window for `model`.
    pub runtime_context: Option<u64>,
    /// Context length the model was trained for (`n_ctx_train`, `<arch>.context_length`).
    pub trained_context: Option<u64>,
    pub capabilities: Option<LocalModelCapabilities>,
}

/// Builds a [`LocalServerSnapshot`] from cached probe data for a local `base_url`; returns `None`
/// for remote endpoints. Never performs network I/O, so it is safe offline and on the UI thread.
pub fn local_server_snapshot(
    base_url: &str,
    model: &str,
    reachable: bool,
    unreachable_reason: Option<&str>,
    models: &[ModelInfo],
) -> Option<LocalServerSnapshot> {
    if base_url.trim().is_empty() || !is_local_url(base_url) {
        return None;
    }
    let info = models.iter().find(|m| same_model_id(&m.id, model));
    let runtime_context = info
        .and_then(|m| m.context_window)
        .or_else(|| crate::wire::cached_local_server_n_ctx(base_url));
    let trained_context = info.and_then(|m| m.max_context_window);
    Some(LocalServerSnapshot {
        base_url: base_url.to_string(),
        model: model.to_string(),
        reachable,
        unreachable_reason: unreachable_reason
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        served_models: models.iter().map(|m| m.id.clone()).collect(),
        runtime_context,
        trained_context,
        capabilities: (!model.is_empty())
            .then(|| crate::wire::cached_local_model_capabilities(base_url, model))
            .flatten(),
    })
}

/// Ollama lists `name:latest`; configs often say just `name`.
fn same_model_id(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.trim().trim_end_matches(":latest").to_ascii_lowercase();
    !b.trim().is_empty() && norm(a) == norm(b)
}

fn format_ctx(n: u64) -> String {
    if n >= 1024 && n.is_multiple_of(1024) {
        format!("{}k", n / 1024)
    } else {
        n.to_string()
    }
}

/// Runtime context below this is too small for typical agent turns (system prompt + tools + code).
const SMALL_RUNTIME_CONTEXT: u64 = 16_384;

/// Deterministic `Server` findings for a local inference server snapshot.
pub fn local_server_findings(snap: &LocalServerSnapshot) -> Vec<AuditFinding> {
    let mut findings = Vec::new();
    let server = crate::wire::redact_url_for_dump(&snap.base_url);
    if !snap.reachable {
        findings.push(AuditFinding {
            severity: AuditSeverity::Warn,
            category: "Server",
            title: format!("Local server at {server} is unreachable"),
            detail: snap
                .unreachable_reason
                .clone()
                .unwrap_or_else(|| "No response to the model list request.".into()),
            suggestion: Some(
                "Start the server (e.g. `llama-server`, `ollama serve`, LM Studio) or fix `base_url`."
                    .into(),
            ),
        });
        return findings;
    }
    if snap.model.trim().is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Warn,
            category: "Server",
            title: format!("No model loaded on {server}"),
            detail: "The server answered but listed no model to use.".into(),
            suggestion: Some("Load a model on the server, then pick it with `/model`.".into()),
        });
        return findings;
    }
    if !snap.served_models.is_empty()
        && !snap
            .served_models
            .iter()
            .any(|id| same_model_id(id, &snap.model))
    {
        findings.push(AuditFinding {
            severity: AuditSeverity::Warn,
            category: "Server",
            title: format!("Model `{}` isn't served by {server}", snap.model),
            detail: format!(
                "The server lists: {}.",
                crate::tools::clip(&snap.served_models.join(", "), 300)
            ),
            suggestion: Some("Pick a listed model with `/model` or load it on the server.".into()),
        });
    }

    let mut problems = 0usize;
    if let (Some(rt), Some(trained)) = (snap.runtime_context, snap.trained_context)
        && rt < trained
        && (rt.saturating_mul(4) <= trained || rt < SMALL_RUNTIME_CONTEXT)
    {
        problems += 1;
        findings.push(AuditFinding {
            severity: if rt < SMALL_RUNTIME_CONTEXT {
                AuditSeverity::Warn
            } else {
                AuditSeverity::Tip
            },
            category: "Server",
            title: format!(
                "Server context {} is far below the model's trained {}",
                format_ctx(rt),
                format_ctx(trained)
            ),
            detail: format!(
                "`{}` runs with only {} tokens of context, so Entropy compacts early and long files or tool results get cut.",
                snap.model, rt
            ),
            suggestion: Some(
                "Raise it (llama-server `-c`/`--ctx-size`, Ollama `num_ctx` or `OLLAMA_CONTEXT_LENGTH`, LM Studio context length) as far as memory allows."
                    .into(),
            ),
        });
    }
    let caps = snap.capabilities.unwrap_or_default();
    if caps.tools == Some(false) {
        problems += 1;
        findings.push(AuditFinding {
            severity: AuditSeverity::Warn,
            category: "Server",
            title: format!("Chat template for `{}` has no native tool calling", snap.model),
            detail: "Entropy falls back to recovering tool calls written as text, which small models often get wrong.".into(),
            suggestion: Some(
                "Start llama-server with `--jinja` (or a tool-capable template), or pick an Ollama model tagged `tools`."
                    .into(),
            ),
        });
    }
    if caps.vision == Some(false) {
        problems += 1;
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Server",
            title: format!("Vision is off for `{}`", snap.model),
            detail: "Pasted images and screenshots are dropped before sending; the model only sees text.".into(),
            suggestion: Some(
                "Load the model's multimodal projector (llama-server `--mmproj`) or use a vision model if you need images."
                    .into(),
            ),
        });
    }
    if problems == 0 {
        let mut facts = Vec::new();
        if let Some(rt) = snap.runtime_context {
            facts.push(format!("{} context", format_ctx(rt)));
        }
        if caps.tools == Some(true) {
            facts.push("native tool calls".into());
        }
        if caps.vision == Some(true) {
            facts.push("vision".into());
        }
        let detail = if facts.is_empty() {
            "The server answered; it didn't report context or capability details.".into()
        } else {
            format!("Reported: {}.", facts.join(" · "))
        };
        findings.push(AuditFinding {
            severity: AuditSeverity::Good,
            category: "Server",
            title: format!("`{}` on {server} looks ready", snap.model),
            detail,
            suggestion: None,
        });
    }
    findings
}

/// Groups skill description lints into at most two `Skills` tips (vague, overlapping).
fn skill_description_findings(lints: &[crate::skills::SkillDescriptionLint]) -> Vec<AuditFinding> {
    use crate::skills::SkillDescriptionIssue as Issue;
    let mut vague = Vec::new();
    let mut overlaps = Vec::new();
    for lint in lints {
        match &lint.issue {
            Issue::Missing => vague.push(format!("/{} (no description)", lint.name)),
            Issue::TooShort { content_words } => {
                vague.push(format!("/{} ({content_words} meaningful words)", lint.name));
            }
            Issue::Generic { generic_pct } => {
                vague.push(format!("/{} ({generic_pct}% generic words)", lint.name));
            }
            Issue::Overlaps { other, shared_pct } => {
                overlaps.push(format!("/{} ↔ /{other} ({shared_pct}% shared)", lint.name));
            }
        }
    }
    let mut findings = Vec::new();
    if !vague.is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Skills",
            title: format!("{} skill description(s) too vague to route on", vague.len()),
            detail: format!(
                "The model picks skills from their descriptions: {}.",
                vague.join(", ")
            ),
            suggestion: Some(
                "Say what the skill does and when to use it, with concrete nouns (tools, file types, commands)."
                    .into(),
            ),
        });
    }
    if !overlaps.is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Skills",
            title: format!(
                "{} pair(s) of skills with overlapping descriptions",
                overlaps.len()
            ),
            detail: format!(
                "Near-duplicate descriptions make the model pick one at random: {}.",
                overlaps.join(", ")
            ),
            suggestion: Some(
                "Merge the skills, or reword each description around what sets it apart.".into(),
            ),
        });
    }
    findings
}

fn approx_tokens(text: &str) -> u64 {
    (text.chars().count() as u64).div_ceil(4)
}

fn count_emphatic_prompt_lines(text: &str) -> usize {
    const MARKERS: &[&str] = &[
        "IMPORTANT",
        "CRITICAL",
        "MUST NOT",
        "DO NOT",
        "NEVER ",
        "ALWAYS ",
        "STRICTLY ",
        "FORBIDDEN",
        "MANDATORY",
    ];
    text.lines()
        .filter(|line| {
            let t = line.trim();
            if t.len() < 8 || t.starts_with("```") {
                return false;
            }
            if MARKERS.iter().any(|m| t.contains(m)) {
                return true;
            }
            let caps_words = t
                .split_whitespace()
                .filter(|w| {
                    let clean = w.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                    clean.len() >= 4
                        && clean.chars().all(|c| c.is_ascii_uppercase())
                        && !matches!(
                            clean,
                            "HTTP" | "HTTPS" | "JSON" | "YAML" | "TOML" | "HTML" | "CSS" | "SQL"
                                | "UTF" | "UUID" | "PATH" | "HOME" | "HEAD" | "TODO" | "FIXME"
                                | "NOTE" | "README" | "CLAUDE" | "AGENTS" | "MEMORY" | "CODEOWNERS"
                        )
                })
                .count();
            caps_words >= 3
        })
        .count()
}

fn contains_prohibition_phrase(lower: &str) -> bool {
    const PHRASES: &[&str] = &[
        "never ",
        "do not ",
        "don't ",
        "must not ",
        "forbidden",
        "not allowed",
        "never touch",
        "don't touch",
        "do not touch",
        "do not edit",
        "don't edit",
        "do not modify",
        "don't modify",
        "never modify",
    ];
    PHRASES.iter().any(|p| lower.contains(p))
}

fn discover_root_env_files(root: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == ".env"
            || (name.starts_with(".env.")
                && !matches!(
                    name.as_str(),
                    ".env.example" | ".env.sample" | ".env.template"
                ))
        {
            found.push(name);
        }
    }
    found.sort();
    found
}

/// Runs a deterministic `/doctor` audit against `workspace_root` and `config`.
pub fn audit_workspace(
    project_name: impl Into<String>,
    workspace_root: &Path,
    context_window: u64,
    config: &EntropyConfig,
    trust: &WorkspaceTrustStatus,
) -> DoctorReport {
    let project_name = project_name.into();
    let context_window = context_window.max(8_192);
    let mut sources = Vec::new();
    let mut instruction_texts: Vec<(String, String)> = Vec::new();

    let workspace_trusted = matches!(trust, WorkspaceTrustStatus::Trusted { .. });
    let path_rules = config.permissions.path_boundary_rules();
    let ws_roots = [workspace_root.to_path_buf()];
    let hidden_filter = (!path_rules.hidden_paths.is_empty()).then_some((&path_rules, ws_roots.as_slice()));

    // Mirror `prompt::build_breakdown` precedence:
    // 1. If trusted `.entropy/SYSTEM.md` (or `.pi/SYSTEM.md`) exists, it overrides the entire
    //    system prompt and skips `AGENTS.md`, `APPEND_SYSTEM.md`, and `MEMORY.md`.
    // 2. Always use symlink-safe containment (`read_contained_no_symlink_file`) and respect
    //    `hidden_paths` + `MAX_INSTRUCTIONS` (8,000 chars) clipping so token counts match reality.
    let mut has_system_override = false;
    if workspace_trusted {
        for rel in [".entropy/SYSTEM.md", ".pi/SYSTEM.md"] {
            let p = workspace_root.join(rel);
            if let Some(raw) = crate::prompt::read_contained_no_symlink_file(
                workspace_root,
                &p,
                hidden_filter,
            ) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    let clipped = crate::tools::clip(trimmed, 16_000);
                    sources.push(AuditSourceSummary {
                        label: rel.to_string(),
                        approx_tokens: approx_tokens(&clipped),
                        chars: clipped.chars().count(),
                    });
                    instruction_texts.push((rel.to_string(), trimmed.to_string()));
                    has_system_override = true;
                    break;
                }
            }
        }
    }

    let mut global_mem: Option<String> = None;
    let mut project_mem: Option<String> = None;

    if !has_system_override {
        for (label, clipped, trimmed) in
            crate::prompt::collect_project_instruction_files(workspace_root, &path_rules)
        {
            sources.push(AuditSourceSummary {
                label: label.clone(),
                approx_tokens: approx_tokens(&clipped),
                chars: clipped.chars().count(),
            });
            instruction_texts.push((label, trimmed));
        }
        if workspace_trusted {
            for rel in [".entropy/APPEND_SYSTEM.md", ".pi/APPEND_SYSTEM.md"] {
                let p = workspace_root.join(rel);
                if let Some(raw) = crate::prompt::read_contained_no_symlink_file(
                    workspace_root,
                    &p,
                    hidden_filter,
                ) {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty() {
                        let clipped = crate::tools::clip(trimmed, 8_000);
                        sources.push(AuditSourceSummary {
                            label: rel.to_string(),
                            approx_tokens: approx_tokens(&clipped),
                            chars: clipped.chars().count(),
                        });
                        instruction_texts.push((rel.to_string(), trimmed.to_string()));
                        break;
                    }
                }
            }
        }

        global_mem = load_global_memory();
        if let Some(ref mem) = global_mem {
            sources.push(AuditSourceSummary {
                label: "~/.config/entropy/MEMORY.md".into(),
                approx_tokens: approx_tokens(mem),
                chars: mem.chars().count(),
            });
        }
        project_mem =
            crate::prompt::load_project_memory_with_rules(workspace_root, &path_rules, &ws_roots);
        if let Some(ref mem) = project_mem {
            sources.push(AuditSourceSummary {
                label: ".entropy/MEMORY.md".into(),
                approx_tokens: approx_tokens(mem),
                chars: mem.chars().count(),
            });
        }
    }

    let total_instruction_tokens: u64 = sources.iter().map(|s| s.approx_tokens).sum();
    let mut findings = Vec::new();

    // 1. Prompt overhead vs context window.
    let pct = (total_instruction_tokens as f64 / context_window as f64) * 100.0;
    if pct >= 15.0 || total_instruction_tokens >= 6_000 {
        findings.push(AuditFinding {
            severity: AuditSeverity::Warn,
            category: "Context",
            title: "Heavy instruction & memory overhead".into(),
            detail: format!(
                "Loaded instructions/memory use ~{total_instruction_tokens} tokens ({pct:.1}% of {}k context) on every step.",
                context_window / 1024
            ),
            suggestion: Some(
                "Trim verbose prose in AGENTS.md/CLAUDE.md and move infrequent workflows into on-demand SKILL.md skills."
                    .into(),
            ),
        });
    } else if total_instruction_tokens > 0 {
        findings.push(AuditFinding {
            severity: AuditSeverity::Good,
            category: "Context",
            title: "Lean instruction overhead".into(),
            detail: format!(
                "~{total_instruction_tokens} tokens ({pct:.1}% of {}k context) leaves ample room for code and tool results.",
                context_window / 1024
            ),
            suggestion: None,
        });
    }

    // 2. Emphatic / ALL-CAPS prompt bloat & prompt prohibitions migratable to deterministic rules.
    let path_rules = config.permissions.path_boundary_rules();
    let mut total_emphatic = 0usize;
    let mut env_prompt_bans = false;
    let mut test_prompt_bans = false;
    for (_, text) in &instruction_texts {
        total_emphatic += count_emphatic_prompt_lines(text);
        for line in text.lines() {
            let lower = line.to_ascii_lowercase();
            if contains_prohibition_phrase(&lower) {
                if lower.contains(".env") || lower.contains("secret") {
                    env_prompt_bans = true;
                }
                if lower.contains("tests/") || lower.contains("workflow") || lower.contains("lockfile") {
                    test_prompt_bans = true;
                }
            }
        }
    }
    if total_emphatic >= 5 {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Prompt",
            title: format!("{total_emphatic} emphatic/ALL-CAPS directive lines"),
            detail: "Repeated shouting rules (`IMPORTANT`, `NEVER`, `MUST NOT`) bloat prompts and degrade instruction adherence on smaller local models.".into(),
            suggestion: Some("Replace repeated prompt bans with deterministic `[permissions]` rules or concise neutral bullets.".into()),
        });
    }
    if env_prompt_bans && path_rules.hidden_paths.is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Boundaries",
            title: "Prompt mentions hiding `.env`/secrets without deterministic `hidden_paths`".into(),
            detail: "Prompt rules are advisory; `[permissions] hidden_paths` blocks `read`, `glob`, `grep`, and sandboxed shells deterministically.".into(),
            suggestion: Some("Add `hidden_paths = [\".env\", \".env.*\", \"secrets/\"]` under `[permissions]`.".into()),
        });
    }
    if test_prompt_bans && path_rules.write_protected_paths.is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Boundaries",
            title: "Prompt restricts editing tests/CI without deterministic `write_protected_paths`".into(),
            detail: "Read-only path boundaries prevent edits deterministically without spending prompt tokens.".into(),
            suggestion: Some("Add `write_protected_paths = [\"tests/\", \".github/workflows/\"]` under `[permissions]`.".into()),
        });
    }

    // 3. Unprotected `.env*` files on disk.
    let env_files = discover_root_env_files(workspace_root);
    let roots = vec![workspace_root.to_path_buf()];
    let unprotected_env: Vec<String> = env_files
        .into_iter()
        .filter(|name| !path_rules.is_hidden(&workspace_root.join(name), &roots))
        .collect();
    if !unprotected_env.is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Warn,
            category: "Secrets",
            title: format!("Unprotected env file(s) in workspace: {}", unprotected_env.join(", ")),
            detail: "Workspace `.env*` files are readable by `read`/`grep`/`bash` unless hidden via `[permissions].hidden_paths`.".into(),
            suggestion: Some("Set `hidden_paths = [\".env\", \".env.*\"]` under `[permissions]` in config.toml.".into()),
        });
    } else if !path_rules.hidden_paths.is_empty()
        && config
            .sandbox
            .as_deref()
            .and_then(crate::sandbox::SandboxMode::parse)
            .unwrap_or(crate::sandbox::SandboxMode::Off)
            == crate::sandbox::SandboxMode::Off
    {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Boundaries",
            title: "`hidden_paths` configured without OS shell sandboxing".into(),
            detail: "`read`/`glob`/`grep`/`lsp` block hidden paths deterministically, but unsandboxed `bash` commands can still access them if approved.".into(),
            suggestion: Some("Enable `sandbox = \"workspace\"` (or `--sandbox workspace`) to enforce path boundaries inside `bash`.".into()),
        });
    }

    // 4. Memory budget & duplicate check (both project and global memory).
    for (mem_opt, label, cap, edit_hint) in [
        (
            &project_mem,
            "Project memory (`.entropy/MEMORY.md`)",
            MAX_MEMORY_CHARS,
            "Trim or deduplicate `.entropy/MEMORY.md` with `/memory edit`.",
        ),
        (
            &global_mem,
            "Global memory (`~/.config/entropy/MEMORY.md`)",
            crate::prompt::MAX_GLOBAL_MEMORY_CHARS,
            "Trim or deduplicate `~/.config/entropy/MEMORY.md`.",
        ),
    ] {
        if let Some(mem) = mem_opt {
            let chars = mem.chars().count();
            if chars >= (cap * 85) / 100 {
                findings.push(AuditFinding {
                    severity: AuditSeverity::Tip,
                    category: "Memory",
                    title: format!("{label} near cap ({chars}/{cap} chars)"),
                    detail: "Older or verbose bullets may prevent new `/learn` lessons from fitting.".into(),
                    suggestion: Some(edit_hint.into()),
                });
            }
            let notes = parse_memory_notes(mem);
            let mut seen = HashSet::new();
            let dupes = notes
                .iter()
                .filter(|n| !seen.insert(n.to_ascii_lowercase()))
                .count();
            if dupes > 0 {
                findings.push(AuditFinding {
                    severity: AuditSeverity::Tip,
                    category: "Memory",
                    title: format!("{dupes} duplicate bullet(s) in {label}"),
                    detail: "Duplicate memory bullets waste prompt tokens on every step.".into(),
                    suggestion: Some(edit_hint.into()),
                });
            }
        }
    }

    // 4b. Project skill staleness audit (14d stale / 30d archivable).
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let skill_usage = crate::skills::SkillUsageStore::load_default();
    let project_skills = crate::skills::discover_in_with_trust(
        Some(workspace_root),
        &[],
        workspace_trusted,
    );
    let mut stale_names: Vec<String> = Vec::new();
    let mut archivable_names: Vec<String> = Vec::new();
    for s in &project_skills {
        let mtime = std::fs::metadata(&s.path)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        match skill_usage.classify_staleness(&s.name, mtime, now_secs) {
            crate::skills::SkillStaleness::Archivable { days_unused } => {
                archivable_names.push(format!("/{} ({days_unused}d)", s.name));
            }
            crate::skills::SkillStaleness::Stale { days_unused } => {
                stale_names.push(format!("/{} ({days_unused}d)", s.name));
            }
            crate::skills::SkillStaleness::Fresh => {}
        }
    }
    if !archivable_names.is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Skills",
            title: format!("{} skill(s) unused for 30+ days", archivable_names.len()),
            detail: format!("Candidates to archive or remove: {}", archivable_names.join(", ")),
            suggestion: Some("Review with `/skills` and remove obsolete skills from `.entropy/skills/`.".into()),
        });
    }
    if !stale_names.is_empty() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Tip,
            category: "Skills",
            title: format!("{} skill(s) unused for 14+ days", stale_names.len()),
            detail: format!("Stale skills: {}", stale_names.join(", ")),
            suggestion: Some("Check `/skills` to keep project skills focused and current.".into()),
        });
    }

    // 4c. Skill description lint (rule-based): vague or overlapping descriptions misroute skills.
    let lint_skills = crate::skills::discover_in_with_trust(
        Some(workspace_root),
        &crate::skills::default_global_dirs(),
        workspace_trusted,
    );
    findings.extend(skill_description_findings(
        &crate::skills::lint_skill_descriptions(&lint_skills),
    ));

    // 5. Verification / Stop gate & workspace trust.
    let has_stop_hook = resolve_post_edit_check_with_trust(
        config.done_check.as_deref(),
        workspace_root,
        workspace_trusted,
    )
    .is_some()
        || config
            .hooks
            .iter()
            .any(|h| h.enabled && h.event == crate::hooks::HookEvent::Stop);
    if !has_stop_hook
        && let Some(detected) = detect_post_edit_check(workspace_root)
    {
        if config
            .done_check
            .as_deref()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("auto"))
            && !workspace_trusted
        {
            findings.push(AuditFinding {
                severity: AuditSeverity::Tip,
                category: "Verification",
                title: "`done_check = \"auto\"` is paused until workspace is trusted".into(),
                detail: format!(
                    "Detected project verifier `{detected}`, but auto-detected Stop checks are skipped on untrusted workspaces."
                ),
                suggestion: Some(
                    "Run `/trust` (or pass `--trust-workspace`) to enable auto-detected Stop verification."
                        .into(),
                ),
            });
        } else {
            findings.push(AuditFinding {
                severity: AuditSeverity::Tip,
                category: "Verification",
                title: "No blocking Stop verification gate configured".into(),
                detail: format!("Detected project verifier `{detected}`."),
                suggestion: Some(
                    "Set `done_check = \"auto\"` (or a test command) in config.toml so failing checks loop back before finishing."
                        .into(),
                ),
            });
        }
    }
    if trust.is_untrusted() {
        findings.push(AuditFinding {
            severity: AuditSeverity::Warn,
            category: "Trust",
            title: "Project `.entropy/config.toml` has untrusted sensitive settings".into(),
            detail: "Security-sensitive project settings (permissions, hooks, MCP, LSP, prompts) are currently ignored.".into(),
            suggestion: Some("Review `.entropy/config.toml` and run `/trust` to approve.".into()),
        });
    }

    DoctorReport {
        project_name,
        context_window,
        total_instruction_tokens,
        sources,
        findings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_flags_unprotected_env_emphatic_prompt_and_duplicate_memory() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-doctor-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join(".entropy")).unwrap();
        std::fs::write(dir.join(".env"), "SECRET=123\n").unwrap();
        std::fs::write(
            dir.join("AGENTS.md"),
            "IMPORTANT: NEVER touch .env!\nCRITICAL: DO NOT modify tests/!\nMUST NOT break CI!\nALWAYS check!\nSTRICTLY follow!\n",
        )
        .unwrap();
        std::fs::write(
            dir.join(".entropy/MEMORY.md"),
            "# Project Memory\n\n- Use cargo test\n- use cargo test\n",
        )
        .unwrap();

        let report = audit_workspace(
            "demo",
            &dir,
            32_768,
            &EntropyConfig::default(),
            &WorkspaceTrustStatus::NoProjectConfig,
        );
        let md = report.to_markdown();
        assert!(md.contains("Unprotected env file"), "{md}");
        assert!(md.contains("emphatic/ALL-CAPS"), "{md}");
        assert!(md.contains("duplicate bullet"), "{md}");
        assert!(md.contains("hidden_paths"), "{md}");

        // Adding `.env` to `hidden_paths` clears the unprotected env warning.
        let mut cfg = EntropyConfig::default();
        cfg.permissions.hidden_paths = vec![".env".into()];
        let clean = audit_workspace(
            "demo",
            &dir,
            32_768,
            &cfg,
            &WorkspaceTrustStatus::NoProjectConfig,
        );
        assert!(!clean.to_markdown().contains("Unprotected env file"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn doctor_ignores_symlinked_instruction_files() {
        let base = std::env::temp_dir().join(format!(
            "entropy-doctor-symlink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ws = base.join("ws");
        let outside = base.join("outside.txt");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(
            &outside,
            "IMPORTANT: NEVER\nCRITICAL: DO NOT\nMUST NOT\nALWAYS\nSTRICTLY\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside, ws.join("AGENTS.md")).unwrap();

        let report = audit_workspace(
            "demo",
            &ws,
            32_768,
            &EntropyConfig::default(),
            &WorkspaceTrustStatus::NoProjectConfig,
        );
        let md = report.to_markdown();
        assert!(
            !md.contains("emphatic/ALL-CAPS"),
            "symlinked AGENTS.md should not be followed: {md}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn audit_workspace_includes_enclosing_git_root_agents_md() {
        let base = std::env::temp_dir().join(format!(
            "entropy-doctor-monorepo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pkg = base.join("packages").join("web");
        std::fs::create_dir_all(base.join(".git")).unwrap();
        std::fs::create_dir_all(&pkg).unwrap();
        std::fs::write(
            base.join("AGENTS.md"),
            "Run `cargo test` from the workspace root before finishing.\n",
        )
        .unwrap();

        let report = audit_workspace(
            "web",
            &pkg,
            32_768,
            &EntropyConfig::default(),
            &WorkspaceTrustStatus::NoProjectConfig,
        );
        assert!(
            report
                .sources
                .iter()
                .any(|s| s.label.contains("repo root: AGENTS.md")),
            "expected repo-root AGENTS.md in doctor sources: {:?}",
            report.sources
        );
        assert!(report.total_instruction_tokens > 0);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn audit_workspace_notes_paused_auto_done_check_on_untrusted_workspace() {
        let base = std::env::temp_dir().join(format!(
            "entropy-doctor-auto-done-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();

        let cfg = EntropyConfig {
            done_check: Some("auto".into()),
            ..Default::default()
        };
        let report = audit_workspace(
            "demo",
            &base,
            32_768,
            &cfg,
            &WorkspaceTrustStatus::NoProjectConfig,
        );
        let verif = report
            .findings
            .iter()
            .find(|f| f.category == "Verification")
            .expect("expected Verification finding");
        assert!(
            verif.title.contains("paused until workspace is trusted"),
            "expected paused-until-trusted tip, got: {verif:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    fn snapshot() -> LocalServerSnapshot {
        LocalServerSnapshot {
            base_url: "http://127.0.0.1:8080/v1".into(),
            model: "qwen3-coder".into(),
            reachable: true,
            served_models: vec!["qwen3-coder".into()],
            ..Default::default()
        }
    }

    #[test]
    fn local_server_findings_flag_small_context_missing_tools_and_vision() {
        let snap = LocalServerSnapshot {
            runtime_context: Some(8_192),
            trained_context: Some(262_144),
            capabilities: Some(LocalModelCapabilities {
                tools: Some(false),
                vision: Some(false),
                ..Default::default()
            }),
            ..snapshot()
        };
        let findings = local_server_findings(&snap);
        let titles: Vec<&str> = findings.iter().map(|f| f.title.as_str()).collect();
        assert!(
            titles
                .iter()
                .any(|t| t.contains("8k is far below the model's trained 256k")),
            "{titles:?}"
        );
        assert!(
            titles.iter().any(|t| t.contains("no native tool calling")),
            "{titles:?}"
        );
        assert!(
            titles.iter().any(|t| t.contains("Vision is off")),
            "{titles:?}"
        );
        assert!(findings.iter().all(|f| f.category == "Server"));
        assert_eq!(
            findings
                .iter()
                .find(|f| f.title.contains("far below"))
                .unwrap()
                .severity,
            AuditSeverity::Warn
        );

        // 64k of 256k is a tip, not a warning; unknown capabilities aren't flagged.
        let roomy = LocalServerSnapshot {
            runtime_context: Some(65_536),
            trained_context: Some(262_144),
            ..snapshot()
        };
        let findings = local_server_findings(&roomy);
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert_eq!(findings[0].severity, AuditSeverity::Tip);
    }

    #[test]
    fn local_server_findings_report_ready_unreachable_and_unlisted_model() {
        let ready = LocalServerSnapshot {
            runtime_context: Some(131_072),
            trained_context: Some(131_072),
            capabilities: Some(LocalModelCapabilities {
                tools: Some(true),
                vision: Some(true),
                ..Default::default()
            }),
            ..snapshot()
        };
        let findings = local_server_findings(&ready);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].severity, AuditSeverity::Good);
        assert!(
            findings[0]
                .detail
                .contains("128k context · native tool calls · vision"),
            "{:?}",
            findings[0]
        );

        let offline = LocalServerSnapshot {
            reachable: false,
            unreachable_reason: Some("couldn't reach http://127.0.0.1:8080/v1/models".into()),
            ..snapshot()
        };
        let findings = local_server_findings(&offline);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].severity, AuditSeverity::Warn);
        assert!(findings[0].title.contains("unreachable"));

        let unlisted = LocalServerSnapshot {
            model: "llama3".into(),
            served_models: vec!["qwen3:latest".into()],
            ..snapshot()
        };
        assert!(
            local_server_findings(&unlisted)
                .iter()
                .any(|f| f.title.contains("isn't served"))
        );
        let latest = LocalServerSnapshot {
            model: "qwen3".into(),
            served_models: vec!["qwen3:latest".into()],
            ..snapshot()
        };
        assert!(
            !local_server_findings(&latest)
                .iter()
                .any(|f| f.title.contains("isn't served"))
        );
    }

    #[test]
    fn local_server_snapshot_skips_remote_and_reads_model_list_offline() {
        assert!(
            local_server_snapshot("https://api.openai.com/v1", "gpt", true, None, &[]).is_none()
        );
        assert!(local_server_snapshot("", "m", false, None, &[]).is_none());

        let mut info = ModelInfo::new("qwen3:latest", Some(4_096));
        info.max_context_window = Some(40_960);
        let snap = local_server_snapshot(
            "http://127.0.0.1:18933/v1",
            "qwen3",
            true,
            Some("  "),
            &[info],
        )
        .unwrap();
        assert_eq!(snap.runtime_context, Some(4_096));
        assert_eq!(snap.trained_context, Some(40_960));
        assert_eq!(snap.unreachable_reason, None);

        let report = DoctorReport {
            project_name: "demo".into(),
            context_window: 32_768,
            total_instruction_tokens: 0,
            sources: Vec::new(),
            findings: Vec::new(),
        }
        .with_local_server(Some(&snap));
        assert!(
            report.to_markdown().contains("[Server] Server context 4k"),
            "{}",
            report.to_markdown()
        );
    }

    #[test]
    fn audit_workspace_lints_vague_and_overlapping_project_skill_descriptions() {
        let base = std::env::temp_dir().join(format!(
            "entropy-doctor-skill-lint-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let skills_dir = base.join(".entropy/skills");
        std::fs::create_dir_all(&skills_dir).unwrap();
        for (name, desc) in [
            ("zz-lint-vague", "Helps with code tasks and other things"),
            (
                "zz-lint-notes",
                "Draft release notes from merged pull requests grouped by crate",
            ),
            (
                "zz-lint-changes",
                "Draft release notes from merged pull requests grouped by crate and owner",
            ),
        ] {
            crate::skills::save_skill_in(
                &skills_dir,
                crate::skills::SkillScope::Project,
                name,
                desc,
                "body",
            )
            .unwrap();
        }
        let report = audit_workspace(
            "demo",
            &base,
            32_768,
            &EntropyConfig::default(),
            &WorkspaceTrustStatus::NoProjectConfig,
        );
        let md = report.to_markdown();
        assert!(md.contains("/zz-lint-vague ("), "{md}");
        assert!(md.contains("too vague to route on"), "{md}");
        assert!(
            md.contains("/zz-lint-changes ↔ /zz-lint-notes")
                || md.contains("/zz-lint-notes ↔ /zz-lint-changes"),
            "{md}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
