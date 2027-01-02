//! Lean system prompt builder tuned for local models (~250 tokens base).
//!
//! Supports project instruction files (`AGENTS.md`, `CLAUDE.md`) and Entropy/Pi-style project
//! prompt overrides (`.entropy/SYSTEM.md` or `.pi/SYSTEM.md` to replace, `APPEND_SYSTEM.md` to append).

use std::path::{Path, PathBuf};

use crate::skills::{Skill, format_skill_index};
use crate::tools::{WorkspaceFolder, clip};

/// Maximum characters of project instruction files injected into the system prompt.
const MAX_INSTRUCTIONS: usize = 8_000;
/// Maximum characters of a single lazily-loaded subdirectory `AGENTS.md` / `CLAUDE.md` file.
const MAX_SUBDIR_INSTRUCTIONS: usize = 3_000;
/// Relative path of the compact persistent project memory file.
pub const PROJECT_MEMORY_FILE: &str = ".entropy/MEMORY.md";
/// Hard character cap for `.entropy/MEMORY.md` injected into the system prompt (~750 tokens)
/// so persistent project memory stays crisp on 16k–64k local context windows.
pub const MAX_MEMORY_CHARS: usize = 3_000;
/// Hard character cap for global user memory (`~/.config/entropy/MEMORY.md`, 0 tokens when absent).
pub const MAX_GLOBAL_MEMORY_CHARS: usize = 1_500;
/// Files a project can leave instructions for agents in; first found wins.
const INSTRUCTION_FILES: &[&str] = &["AGENTS.md", "CLAUDE.md"];
/// Optional full-prompt override locations (first found replaces default base prompt).
const SYSTEM_OVERRIDE_FILES: &[&str] = &[".entropy/SYSTEM.md", ".pi/SYSTEM.md"];
/// Optional prompt-append locations (first found appends to the prompt).
const SYSTEM_APPEND_FILES: &[&str] = &[".entropy/APPEND_SYSTEM.md", ".pi/APPEND_SYSTEM.md"];

/// Maximum bytes read from project instruction / prompt override / memory files.
const MAX_PROJECT_PROMPT_FILE_BYTES: usize = 256 * 1024;

/// Safely reads a regular file strictly inside `allowed_root` without following any symlink
/// along the relative path from `allowed_root` to `target` (blocking symlink exfiltration,
/// `hidden_paths` bypasses via workspace-local symlinks, and FIFO/OOM reads).
pub(crate) fn read_contained_no_symlink_file(
    allowed_root: &Path,
    target: &Path,
    path_rules: Option<(&crate::path_rules::PathBoundaryRules, &[PathBuf])>,
) -> Option<String> {
    use std::io::Read as _;
    use std::path::Component;

    let canon_root = std::fs::canonicalize(allowed_root).ok()?;
    let effective_roots: Option<Vec<PathBuf>> = path_rules.map(|(_, roots)| {
        let mut out = roots.to_vec();
        if !out.contains(&canon_root) {
            out.push(canon_root.clone());
        }
        out
    });
    let rel = target
        .strip_prefix(allowed_root)
        .or_else(|_| target.strip_prefix(&canon_root))
        .ok()?;
    let mut cur = canon_root.clone();
    let mut saw_normal = false;
    let components: Vec<Component<'_>> = rel.components().collect();
    for (idx, comp) in components.iter().enumerate() {
        match comp {
            Component::CurDir => continue,
            Component::Normal(part) => {
                saw_normal = true;
                cur.push(part);
                if let (Some((rules, _)), Some(roots)) = (path_rules, effective_roots.as_deref())
                    && rules.is_hidden(&cur, roots)
                {
                    return None;
                }
                let meta = std::fs::symlink_metadata(&cur).ok()?;
                if meta.file_type().is_symlink() {
                    return None;
                }
                let is_last = idx + 1 == components.len();
                if is_last {
                    if !meta.is_file() {
                        return None;
                    }
                } else if !meta.is_dir() {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if !saw_normal {
        return None;
    }
    let canon_target = std::fs::canonicalize(&cur).ok()?;
    if !canon_target.starts_with(&canon_root) {
        return None;
    }
    if let (Some((rules, _)), Some(roots)) = (path_rules, effective_roots.as_deref())
        && rules.is_hidden(&canon_target, roots)
    {
        return None;
    }
    let file = crate::fs_util::open_regular_file_nonblocking(&cur, true).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_PROJECT_PROMPT_FILE_BYTES as u64)
        .read_to_end(&mut buf)
        .ok()?;
    match String::from_utf8(buf) {
        Ok(s) => Some(s),
        Err(err) if err.utf8_error().error_len().is_none() => {
            let valid = err.utf8_error().valid_up_to();
            let mut bytes = err.into_bytes();
            bytes.truncate(valid);
            String::from_utf8(bytes).ok()
        }
        Err(_) => None,
    }
}

/// Safely reads a regular file only if every component under `allowed_root` is non-symlink and
/// its canonical path stays strictly inside `allowed_root` (blocking symlink exfiltration &
/// FIFO/OOM reads).
fn read_contained_file(allowed_root: &Path, target: &Path) -> Option<String> {
    read_contained_no_symlink_file(allowed_root, target, None)
}

/// Safely reads a relative project file only if it is a regular file whose canonical path stays
/// strictly inside `workspace_root` (blocking symlink exfiltration & FIFO/OOM reads).
fn read_contained_project_file(workspace_root: &Path, rel: &str) -> Option<String> {
    read_contained_file(workspace_root, &workspace_root.join(rel))
}

/// Walks upward from `start` to find the nearest enclosing Git repository root (directory
/// containing `.git`). Returns `None` if `start` is not inside a Git repository.
fn find_enclosing_git_root(start: &Path) -> Option<PathBuf> {
    let mut cur = std::fs::canonicalize(start).ok()?;
    loop {
        if cur.join(".git").exists() {
            return Some(cur);
        }
        if !cur.pop() {
            return None;
        }
    }
}

/// Computes the canonicalized top-down directory chain strictly between `workspace_root`
/// (excluded) and `target_path` (inclusive).
pub(crate) fn collect_subdirectory_instruction_chain(
    workspace_root: &Path,
    target_path: &Path,
) -> Option<(PathBuf, PathBuf, Vec<PathBuf>)> {
    let canon_root = std::fs::canonicalize(workspace_root).ok()?;
    let canon_target = std::fs::canonicalize(target_path).ok()?;
    if !canon_target.starts_with(&canon_root) || canon_target == canon_root {
        return None;
    }
    let leaf_dir = if canon_target.is_dir() {
        canon_target.as_path()
    } else {
        canon_target.parent()?
    };
    if leaf_dir == canon_root {
        return None;
    }

    // Build top-down directory chain strictly inside `canon_root` down to `leaf_dir`.
    let mut chain = Vec::new();
    let mut cur = leaf_dir;
    while cur != canon_root && cur.starts_with(&canon_root) {
        chain.push(cur.to_path_buf());
        match cur.parent() {
            Some(p) => cur = p,
            None => break,
        }
    }
    chain.reverse();
    Some((canon_root, canon_target, chain))
}

/// Reads instruction files (`AGENTS.md` / `CLAUDE.md` / ...) in `dirs` without holding any lock.
/// Refuses symlinked instruction files (`O_NOFOLLOW`) and skips any path matched by `hidden_paths`
/// so an OS-sandboxed symlink (`ln -s .env sub/AGENTS.md`) or hidden instruction file can never be
/// leaked via lazy subdirectory instruction loading.
pub(crate) fn read_subdirectory_instructions_in_dirs(
    canon_root: &Path,
    canon_target: &Path,
    dirs: &[PathBuf],
    path_rules: Option<(&crate::path_rules::PathBoundaryRules, &[PathBuf])>,
) -> Option<String> {
    use std::io::Read as _;

    if dirs.is_empty() {
        return None;
    }
    let mut sections = Vec::new();
    let mut seen_files = std::collections::HashSet::new();
    for dir in dirs {
        for name in INSTRUCTION_FILES {
            let candidate = dir.join(name);
            if let Some((rules, roots)) = path_rules
                && rules.is_hidden(&candidate, roots)
            {
                continue;
            }
            // Refuse symlinked instruction files before canonicalizing or opening so a sandboxed
            // `ln -s .env sub/AGENTS.md` can never redirect host-side instruction reads.
            let Ok(sym_meta) = std::fs::symlink_metadata(&candidate) else {
                continue;
            };
            if sym_meta.file_type().is_symlink() || !sym_meta.is_file() {
                continue;
            }
            let Ok(canon_cand) = std::fs::canonicalize(&candidate) else {
                continue;
            };
            // Keep each subdirectory's instruction file contained within that directory so a
            // symlink cannot escape upward/sideways (or duplicate the workspace root `AGENTS.md`).
            if !canon_cand.starts_with(dir) {
                continue;
            }
            if let Some((rules, roots)) = path_rules
                && rules.is_hidden(&canon_cand, roots)
            {
                continue;
            }
            // If the model is directly reading/editing this instruction file itself, don't
            // duplicate its body as an appended note.
            if canon_cand == canon_target {
                break;
            }
            if !seen_files.insert(canon_cand.clone()) {
                break;
            }
            let Ok(file) = crate::fs_util::open_regular_file_nonblocking(&candidate, true) else {
                continue;
            };
            let mut buf = Vec::new();
            if file
                .take(MAX_PROJECT_PROMPT_FILE_BYTES as u64)
                .read_to_end(&mut buf)
                .is_err()
            {
                continue;
            }
            let raw = match String::from_utf8(buf) {
                Ok(s) => s,
                Err(err) if err.utf8_error().error_len().is_none() => {
                    let valid = err.utf8_error().valid_up_to();
                    let mut bytes = err.into_bytes();
                    bytes.truncate(valid);
                    match String::from_utf8(bytes) {
                        Ok(s) => s,
                        Err(_) => continue,
                    }
                }
                Err(_) => continue,
            };
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let rel = canon_cand
                    .strip_prefix(canon_root)
                    .unwrap_or(&canon_cand)
                    .to_string_lossy()
                    .replace('\\', "/");
                sections.push(format!(
                    "[Directory instructions ({rel}):]\n{}",
                    clip(trimmed, MAX_SUBDIR_INSTRUCTIONS)
                ));
                break;
            }
        }
    }
    if sections.is_empty() {
        None
    } else {
        Some(format!("\n\n{}", sections.join("\n\n")))
    }
}

/// Lazily discovers any `AGENTS.md` / `CLAUDE.md` files in subdirectories strictly between
/// `workspace_root` (excluded, since root instructions are already in the system prompt) and
/// `target_path` (inclusive), recording visited directories in `loaded_dirs` so each directory is
/// inspected at most once per session.
pub fn load_subdirectory_instructions(
    workspace_root: &Path,
    target_path: &Path,
    loaded_dirs: &mut std::collections::HashSet<PathBuf>,
) -> Option<String> {
    let (canon_root, canon_target, chain) =
        collect_subdirectory_instruction_chain(workspace_root, target_path)?;
    let unseen: Vec<PathBuf> = chain
        .into_iter()
        .filter(|dir| loaded_dirs.insert(dir.clone()))
        .collect();
    read_subdirectory_instructions_in_dirs(&canon_root, &canon_target, &unseen, None)
}

/// Verifies `.entropy` and `.entropy/MEMORY.md` are not symlinks escaping `workspace_root` before
/// mutating or deleting project memory.
fn validate_memory_write_path(workspace_root: &Path) -> anyhow::Result<PathBuf> {
    let canon_root = std::fs::canonicalize(workspace_root)
        .map_err(|e| anyhow::anyhow!("cannot resolve workspace root: {e}"))?;
    let entropy_dir = workspace_root.join(".entropy");
    if let Ok(meta) = std::fs::symlink_metadata(&entropy_dir) {
        if meta.file_type().is_symlink() {
            anyhow::bail!("refusing to write project memory through symlinked `.entropy` directory");
        }
        let canon_dir = std::fs::canonicalize(&entropy_dir)?;
        if !canon_dir.starts_with(&canon_root) {
            anyhow::bail!("`.entropy` resolves outside workspace root");
        }
    }
    let path = project_memory_path(workspace_root);
    if let Ok(meta) = std::fs::symlink_metadata(&path) {
        if meta.file_type().is_symlink() {
            anyhow::bail!("refusing to modify symlinked `{PROJECT_MEMORY_FILE}`");
        }
        let canon_path = std::fs::canonicalize(&path)?;
        if !canon_path.starts_with(&canon_root) {
            anyhow::bail!("`{PROJECT_MEMORY_FILE}` resolves outside workspace root");
        }
    }
    Ok(path)
}

/// Returns the canonical path to a project's `.entropy/MEMORY.md` file.
pub fn project_memory_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join(PROJECT_MEMORY_FILE)
}

/// Returns the path to global user memory (`~/.config/entropy/MEMORY.md`).
pub fn global_memory_path() -> Option<PathBuf> {
    directories::BaseDirs::new()
        .map(|b| b.home_dir().join(".config").join("entropy").join("MEMORY.md"))
}

/// Loads and caps global user memory (`~/.config/entropy/MEMORY.md`) when present (`None` adds 0 tokens).
pub fn load_global_memory() -> Option<String> {
    let path = global_memory_path()?;
    let parent = path.parent()?;
    let raw = read_contained_file(parent, &path)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(clip(trimmed, MAX_GLOBAL_MEMORY_CHARS))
}

/// Loads and caps `.entropy/MEMORY.md` when present and non-empty (`None` adds 0 tokens).
pub fn load_project_memory(workspace_root: &Path) -> Option<String> {
    let raw = read_contained_project_file(workspace_root, PROJECT_MEMORY_FILE)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(clip(trimmed, MAX_MEMORY_CHARS))
}

/// Loads `.entropy/MEMORY.md` without length clipping while respecting configured `hidden_paths`
/// and symlink containment (used by the `memory` tool so 1-based note indices match `remove`).
pub(crate) fn load_project_memory_unclipped_with_rules(
    workspace_root: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    roots: &[PathBuf],
) -> Option<String> {
    let rules = (!path_rules.hidden_paths.is_empty()).then_some((path_rules, roots));
    let raw = read_contained_no_symlink_file(
        workspace_root,
        &workspace_root.join(PROJECT_MEMORY_FILE),
        rules,
    )?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_string())
}

/// Loads and caps `.entropy/MEMORY.md` while also respecting configured `hidden_paths`.
pub(crate) fn load_project_memory_with_rules(
    workspace_root: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    roots: &[PathBuf],
) -> Option<String> {
    let raw = read_contained_no_symlink_file(
        workspace_root,
        &workspace_root.join(PROJECT_MEMORY_FILE),
        Some((path_rules, roots)),
    )?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(clip(trimmed, MAX_MEMORY_CHARS))
}

/// Parses individual bullet notes from a `MEMORY.md` document (skipping blank lines and headings).
pub fn parse_memory_notes(raw: &str) -> Vec<String> {
    raw.lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty() && !line.starts_with('#') && !matches!(*line, "-" | "*" | "•")
        })
        .map(normalize_memory_bullet)
        .filter(|line| !line.is_empty())
        .collect()
}

fn format_memory_notes(header: &str, notes: &[String]) -> String {
    if notes.is_empty() {
        return String::new();
    }
    let mut out = format!("# {header}\n\n");
    for note in notes {
        let cleaned = normalize_memory_bullet(note);
        if !cleaned.is_empty() {
            out.push_str("- ");
            out.push_str(&cleaned);
            out.push('\n');
        }
    }
    out
}

/// Updates the bullet note at `index` in `.entropy/MEMORY.md` with deduplication and cap enforcement.
pub fn update_project_memory_note_at(
    workspace_root: &Path,
    index: usize,
    updated: &str,
) -> anyhow::Result<bool> {
    let cleaned = normalize_memory_bullet(updated);
    anyhow::ensure!(!cleaned.is_empty(), "memory note cannot be empty");
    let path = validate_memory_write_path(workspace_root)?;
    let mut notes = parse_memory_notes(&read_existing_project_memory_for_write(&path)?);
    if index >= notes.len() {
        return Ok(false);
    }
    let needle = cleaned.to_ascii_lowercase();
    if notes
        .iter()
        .enumerate()
        .any(|(i, n)| i != index && n.to_ascii_lowercase() == needle)
    {
        anyhow::bail!("an identical memory note already exists");
    }
    notes[index] = cleaned;
    let formatted = format_memory_notes("Project Memory", &notes);
    let chars = formatted.chars().count();
    anyhow::ensure!(
        chars <= MAX_MEMORY_CHARS,
        "memory budget exceeded ({chars}/{MAX_MEMORY_CHARS} chars)"
    );
    atomic_write_project_memory(&path, &formatted)?;
    Ok(true)
}

/// Removes the bullet note at `index` from `.entropy/MEMORY.md` (deleting the file if empty).
pub fn remove_project_memory_note_at(
    workspace_root: &Path,
    index: usize,
) -> anyhow::Result<bool> {
    let path = validate_memory_write_path(workspace_root)?;
    let mut notes = parse_memory_notes(&read_existing_project_memory_for_write(&path)?);
    if index >= notes.len() {
        return Ok(false);
    }
    notes.remove(index);
    if notes.is_empty() {
        let _ = clear_project_memory(workspace_root)?;
    } else {
        let formatted = format_memory_notes("Project Memory", &notes);
        atomic_write_project_memory(&path, &formatted)?;
    }
    Ok(true)
}

/// Replaces `.entropy/MEMORY.md` with raw Markdown content (clearing it if blank) within [`MAX_MEMORY_CHARS`].
pub fn save_raw_project_memory(workspace_root: &Path, content: &str) -> anyhow::Result<PathBuf> {
    let path = validate_memory_write_path(workspace_root)?;
    let trimmed = content.trim();
    if trimmed.is_empty() {
        let _ = clear_project_memory(workspace_root)?;
        return Ok(path);
    }
    let chars = trimmed.chars().count();
    anyhow::ensure!(
        chars <= MAX_MEMORY_CHARS,
        "memory is {chars} chars (limit is {MAX_MEMORY_CHARS} chars)"
    );
    let mut normalized = trimmed.to_string();
    normalized.push('\n');
    atomic_write_project_memory(&path, &normalized)?;
    Ok(path)
}

fn normalize_memory_bullet(raw: &str) -> String {
    let raw = raw.trim();
    let stripped = raw
        .strip_prefix("- ")
        .or_else(|| raw.strip_prefix("* "))
        .or_else(|| raw.strip_prefix("• "))
        .unwrap_or(raw);
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Reads an existing `.entropy/MEMORY.md` in full before mutating it.
///
/// Returns `Ok(String::new())` ONLY when the file does not yet exist (`ErrorKind::NotFound`).
/// Any I/O, permission, non-regular-file/symlink, UTF-8, or size-cap error is returned as `Err`
/// so callers never silently wipe or truncate existing project memory.
fn read_existing_project_memory_for_write(path: &Path) -> anyhow::Result<String> {
    match crate::fs_util::read_bounded_utf8(path, MAX_PROJECT_PROMPT_FILE_BYTES, true) {
        Ok(content) => Ok(content),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(err) => Err(anyhow::anyhow!(
            "cannot safely read existing `{PROJECT_MEMORY_FILE}` before updating: {err}"
        )),
    }
}

fn atomic_write_project_memory(path: &Path, content: &str) -> anyhow::Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};
    static MEMORY_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let pid = std::process::id();
    let mut opened = None;
    for _ in 0..16 {
        let seq = MEMORY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("md.tmp.{pid}.{seq}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(libc::O_NOFOLLOW);
        }
        match opts.open(&tmp) {
            Ok(f) => {
                opened = Some((tmp, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    let (tmp, mut file) = opened.ok_or_else(|| {
        anyhow::anyhow!("failed to allocate temporary file for `{PROJECT_MEMORY_FILE}`")
    })?;

    let write_res: std::io::Result<()> = (|| {
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

/// Appends a single bullet note to `.entropy/MEMORY.md` (creating `.entropy/` if needed and
/// skipping case-insensitive duplicates). Returns `(path, added)`.
pub fn append_project_memory(workspace_root: &Path, note: &str) -> anyhow::Result<(PathBuf, bool)> {
    let cleaned = normalize_memory_bullet(note);
    anyhow::ensure!(!cleaned.is_empty(), "memory note cannot be empty");
    let path = validate_memory_write_path(workspace_root)?;
    let existing = read_existing_project_memory_for_write(&path)?;
    let bullet = format!("- {cleaned}");
    let cleaned_lower = cleaned.to_ascii_lowercase();
    let is_duplicate = existing
        .lines()
        .any(|line| normalize_memory_bullet(line).to_ascii_lowercase() == cleaned_lower);
    if is_duplicate {
        return Ok((path, false));
    }
    let mut updated = existing;
    if updated.trim().is_empty() {
        updated = format!("# Project Memory\n\n{bullet}\n");
    } else {
        if !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push_str(&bullet);
        updated.push('\n');
    }
    anyhow::ensure!(
        updated.chars().count() <= MAX_MEMORY_CHARS,
        "project memory budget exceeded ({MAX_MEMORY_CHARS} chars); edit or remove older notes before adding more"
    );
    atomic_write_project_memory(&path, &updated)?;
    Ok((path, true))
}

/// Returns the existing `.entropy/MEMORY.md` bullet that `note` would supersede (same subject
/// with a changed value, or an explicit update cue), if there is exactly one confident match.
/// See [`crate::memory_supersede::find_superseded_line`].
pub fn project_memory_replacement(
    workspace_root: &Path,
    note: &str,
) -> anyhow::Result<Option<crate::memory_supersede::MemoryReplacement>> {
    let path = validate_memory_write_path(workspace_root)?;
    let existing = read_existing_project_memory_for_write(&path)?;
    Ok(crate::memory_supersede::find_superseded_line(&existing, note))
}

/// Replaces 1-based `line` of `.entropy/MEMORY.md` with the bullet `- note`, in place.
///
/// Refuses (without writing) when that line no longer holds the bullet `expected_old`, so a
/// replacement approved against an older view of the file never clobbers a different note.
pub fn replace_project_memory_line(
    workspace_root: &Path,
    line: usize,
    expected_old: &str,
    note: &str,
) -> anyhow::Result<PathBuf> {
    let cleaned = normalize_memory_bullet(note);
    anyhow::ensure!(!cleaned.is_empty(), "memory note cannot be empty");
    let path = validate_memory_write_path(workspace_root)?;
    let existing = read_existing_project_memory_for_write(&path)?;
    let mut segments: Vec<&str> = existing.split_inclusive('\n').collect();
    let current = line
        .checked_sub(1)
        .and_then(|i| segments.get(i))
        .map(|seg| seg.trim_end_matches(['\n', '\r']))
        .filter(|seg| {
            let t = seg.trim_start();
            (t.starts_with("- ") || t.starts_with("* ") || t.starts_with("• "))
                && normalize_memory_bullet(seg) == normalize_memory_bullet(expected_old)
        });
    anyhow::ensure!(
        current.is_some(),
        "`{PROJECT_MEMORY_FILE}` changed: line {line} no longer reads \"{expected_old}\""
    );
    let needle = cleaned.to_ascii_lowercase();
    if segments.iter().enumerate().any(|(i, seg)| {
        i != line - 1 && normalize_memory_bullet(seg).to_ascii_lowercase() == needle
    }) {
        anyhow::bail!("an identical memory note already exists");
    }
    let eol = &segments[line - 1][segments[line - 1].trim_end_matches(['\n', '\r']).len()..];
    let replacement = format!("- {cleaned}{eol}");
    segments[line - 1] = &replacement;
    let updated = segments.concat();
    anyhow::ensure!(
        updated.chars().count() <= MAX_MEMORY_CHARS,
        "project memory budget exceeded ({MAX_MEMORY_CHARS} chars); edit or remove older notes before adding more"
    );
    atomic_write_project_memory(&path, &updated)?;
    Ok(path)
}

/// Removes `.entropy/MEMORY.md` if present. Returns `true` when a file was deleted.
pub fn clear_project_memory(workspace_root: &Path) -> anyhow::Result<bool> {
    let path = validate_memory_write_path(workspace_root)?;
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Summary of a `/learn` memory curation pass into `.entropy/MEMORY.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearnMemoryResult {
    pub path: PathBuf,
    pub added: Vec<String>,
    pub skipped_duplicates: usize,
    pub skipped_over_cap: usize,
    /// Learned bullets that would supersede an existing `MEMORY.md` line (see
    /// [`crate::memory_supersede`]). They are *not* written; callers stage them for explicit
    /// review (e.g. [`crate::PendingReviewQueue::push_memory_update`]).
    pub superseding: Vec<(String, crate::memory_supersede::MemoryReplacement)>,
    /// Estimated token usage of the distillation request, for spending-cap accounting.
    pub usage: Option<crate::engine::TokenUsage>,
}

/// Parses raw model output from `/learn` into up to 5 concise, single-line memory bullets.
pub fn parse_learned_memory_bullets(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("```")
            || trimmed.starts_with('#')
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("(none)")
            || trimmed.eq_ignore_ascii_case("- none")
        {
            continue;
        }
        let body = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("• "))
            .or_else(|| {
                // Strip numbered list prefix like "1. " or "2) ".
                let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
                if digits > 0 {
                    let rest = &trimmed[digits..];
                    rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") "))
                } else {
                    None
                }
            })
            .unwrap_or(trimmed);
        let cleaned: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.len() < 8
            || cleaned.eq_ignore_ascii_case("none")
            || cleaned.to_ascii_lowercase().starts_with("no durable")
            || cleaned.to_ascii_lowercase().starts_with("nothing new")
        {
            continue;
        }
        let clipped = if cleaned.len() > 220 {
            let mut end = 220;
            while end > 0 && !cleaned.is_char_boundary(end) {
                end -= 1;
            }
            format!("{}…", cleaned[..end].trim_end())
        } else {
            cleaned
        };
        if !out
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(&clipped))
        {
            out.push(clipped);
            if out.len() >= 5 {
                break;
            }
        }
    }
    out
}

/// Appends non-duplicate bullets to `.entropy/MEMORY.md` while strictly respecting [`MAX_MEMORY_CHARS`].
///
/// Batches the entire update into a single read and at most one atomic write + `sync_all` + rename.
pub fn append_project_memory_bullets_capped(
    workspace_root: &Path,
    bullets: &[String],
) -> anyhow::Result<LearnMemoryResult> {
    let path = validate_memory_write_path(workspace_root)?;
    let mut added = Vec::new();
    let mut skipped_duplicates = 0usize;
    let mut skipped_over_cap = 0usize;

    if bullets.is_empty() {
        return Ok(LearnMemoryResult {
            path,
            added,
            skipped_duplicates,
            skipped_over_cap,
            superseding: Vec::new(),
            usage: None,
        });
    }

    let mut updated = read_existing_project_memory_for_write(&path)?;
    let mut seen: std::collections::HashSet<String> = updated
        .lines()
        .map(|line| normalize_memory_bullet(line).to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut existing_len = updated.trim().chars().count();

    for raw in bullets {
        let cleaned = normalize_memory_bullet(raw);
        if cleaned.is_empty() {
            continue;
        }
        let cleaned_lower = cleaned.to_ascii_lowercase();
        if seen.contains(&cleaned_lower) {
            skipped_duplicates += 1;
            continue;
        }
        // Estimate the length after appending `- <note>\n` (plus `# Project Memory\n\n` if new).
        let overhead = if existing_len == 0 { 22 } else { 4 };
        if existing_len + overhead + cleaned.chars().count() > MAX_MEMORY_CHARS {
            skipped_over_cap += 1;
            continue;
        }
        let bullet = format!("- {cleaned}");
        if updated.trim().is_empty() {
            updated = format!("# Project Memory\n\n{bullet}\n");
        } else {
            if !updated.ends_with('\n') {
                updated.push('\n');
            }
            updated.push_str(&bullet);
            updated.push('\n');
        }
        existing_len = updated.trim().chars().count();
        seen.insert(cleaned_lower);
        added.push(cleaned);
    }

    if !added.is_empty() {
        atomic_write_project_memory(&path, &updated)?;
    }

    Ok(LearnMemoryResult {
        path,
        added,
        skipped_duplicates,
        skipped_over_cap,
        superseding: Vec::new(),
        usage: None,
    })
}

/// Like [`append_project_memory_bullets_capped`], but bullets that would supersede an existing
/// `.entropy/MEMORY.md` line are held back in [`LearnMemoryResult::superseding`] instead of
/// being appended, so the caller can offer them as "replace line N" for explicit approval.
pub fn save_learned_memory_bullets(
    workspace_root: &Path,
    bullets: &[String],
) -> anyhow::Result<LearnMemoryResult> {
    let path = validate_memory_write_path(workspace_root)?;
    let existing = read_existing_project_memory_for_write(&path)?;
    let mut superseding = Vec::new();
    let mut plain = Vec::new();
    for raw in bullets {
        let cleaned = normalize_memory_bullet(raw);
        if cleaned.is_empty() {
            continue;
        }
        match crate::memory_supersede::find_superseded_line(&existing, &cleaned) {
            Some(r) => superseding.push((cleaned, r)),
            None => plain.push(cleaned),
        }
    }
    let mut res = append_project_memory_bullets_capped(workspace_root, &plain)?;
    res.superseding = superseding;
    Ok(res)
}

/// Distills durable, project-specific lessons from the current conversation into `.entropy/MEMORY.md`
/// within [`MAX_MEMORY_CHARS`]. Lessons that update an existing bullet are returned in
/// [`LearnMemoryResult::superseding`] rather than written (see [`save_learned_memory_bullets`]).
pub async fn distill_project_memory(
    endpoint: &crate::engine::ModelEndpoint,
    chat: &crate::chat::Chat,
    workspace_root: &Path,
    focus: Option<&str>,
) -> anyhow::Result<LearnMemoryResult> {
    distill_project_memory_with_masker(endpoint, chat, workspace_root, focus, None).await
}

/// Like [`distill_project_memory`], using an optional caller-provided
/// [`crate::secrets::SecretMasker`] (falling back to provider env vars + endpoint API key /
/// custom auth headers when `None`) to scrub secrets from outbound prompts and persisted notes.
pub async fn distill_project_memory_with_masker(
    endpoint: &crate::engine::ModelEndpoint,
    chat: &crate::chat::Chat,
    workspace_root: &Path,
    focus: Option<&str>,
    masker: Option<&crate::secrets::SecretMasker>,
) -> anyhow::Result<LearnMemoryResult> {
    let clear_start = chat.clear_before_index.unwrap_or(0).min(chat.messages.len());
    anyhow::ensure!(
        clear_start < chat.messages.len(),
        "conversation is empty — nothing to learn yet"
    );

    let root_for_load = workspace_root.to_path_buf();
    let existing = tokio::task::spawn_blocking(move || load_project_memory(&root_for_load))
        .await
        .map_err(|e| anyhow::anyhow!("project memory load task failed: {e}"))?
        .unwrap_or_default();
    let remaining_budget = MAX_MEMORY_CHARS.saturating_sub(existing.chars().count());
    anyhow::ensure!(
        remaining_budget >= 40,
        "{PROJECT_MEMORY_FILE} is already near its {MAX_MEMORY_CHARS}-char cap; trim it with `/memory edit` first"
    );

    let default_masker;
    let effective_masker = match masker {
        Some(m) => m,
        None => {
            let endpoint_secrets = crate::secrets::collect_endpoint_direct_secrets(endpoint);
            let direct_keys: Vec<(&str, &str)> = endpoint_secrets
                .iter()
                .map(|s| ("API_KEY", s.as_str()))
                .collect();
            default_masker = crate::secrets::SecretMasker::from_provider_env(&[], &direct_keys);
            &default_masker
        }
    };

    let mut transcript = String::new();
    let start = chat.messages.len().saturating_sub(24).max(clear_start);
    for msg in &chat.messages[start..] {
        let role = msg["role"].as_str().unwrap_or("");
        let text = match &msg["content"] {
            serde_json::Value::String(s) if !s.trim().is_empty() => s.trim().to_string(),
            serde_json::Value::Array(parts) => {
                let joined: Vec<&str> = parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(serde_json::Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if joined.is_empty() {
                    continue;
                }
                joined.join("\n")
            }
            _ => continue,
        };
        let masked = effective_masker.mask(&text);
        let snippet = clip(masked.as_ref(), if role == "tool" { 350 } else { 700 });
        transcript.push_str(&format!("[{role}]\n{snippet}\n\n"));
    }
    let transcript = clip(&transcript, 6_500);

    let system = "You curate `.entropy/MEMORY.md` for a coding agent.\n\
                  Extract 1 to 5 durable, high-signal project lessons from the conversation:\n\
                  - Build/test commands, environment quirks, non-obvious invariants, architecture rules, user conventions.\n\
                  - Skip one-off task status, transient file edits, or anything already in existing memory.\n\
                  - Output ONLY plain markdown `- ` bullets (max 140 chars each), or `NONE` if nothing durable was learned.";

    let mut user = String::new();
    if !existing.is_empty() {
        let masked_existing = effective_masker.mask(&existing);
        user.push_str("Existing `.entropy/MEMORY.md` (do NOT repeat these):\n");
        user.push_str(masked_existing.as_ref());
        user.push_str("\n\n");
    }
    if let Some(f) = focus.map(str::trim).filter(|s| !s.is_empty()) {
        let masked_focus = effective_masker.mask(f);
        user.push_str(&format!("User focus for `/learn`: {masked_focus}\n\n"));
    }
    user.push_str("Recent session transcript:\n");
    user.push_str(&transcript);

    let client = crate::wire::short_http_client_for_endpoint(endpoint);
    let raw = crate::wire::complete_text(&client, endpoint, system, &user, 350, Some(0.1)).await?;
    let usage = crate::engine::TokenUsage::estimate_text(system, &user, &raw);
    let bullets: Vec<String> = parse_learned_memory_bullets(&raw)
        .into_iter()
        .map(|b| effective_masker.mask(&b).into_owned())
        .collect();
    let root_for_save = workspace_root.to_path_buf();
    tokio::task::spawn_blocking(move || save_learned_memory_bullets(&root_for_save, &bullets))
        .await
        .map_err(|e| anyhow::anyhow!("project memory save task failed: {e}"))?
        .map(|mut res| {
            res.usage = Some(usage);
            res
        })
}

/// Configuration for building the harness system prompt.
#[derive(Debug, Clone)]
pub struct PromptConfig {
    pub project_name: String,
    pub main_folder: PathBuf,
    /// Display path for the main folder (e.g. `/workspace` inside a Linux VM, or host path).
    pub display_main: String,
    pub related: Vec<WorkspaceFolder>,
    /// Optional display paths matching `related` (same order).
    pub display_related: Vec<(String, bool)>,
    pub commands: bool,
    pub edits: bool,
    pub subagents: bool,
    pub internet: bool,
    /// Short description of the execution environment, e.g. "macOS sandbox" or "Linux VM".
    pub environment: String,
    /// Optional full override for the `Environment:` paragraph (used by standalone CLI/TUI runs
    /// that execute directly on the host rather than behind a sandbox + guard).
    pub environment_note: Option<String>,
    /// Shell label for bash tool description, e.g. "zsh on macOS" or "bash in Linux VM".
    pub shell_label: String,
    /// Optional discovered `SKILL.md` skills advertised via a compact progressive-disclosure index.
    pub skills: Vec<Skill>,
    /// Whether to trust project-level full prompt overrides (`.entropy/SYSTEM.md`, `.pi/SYSTEM.md`,
    /// `.entropy/APPEND_SYSTEM.md`, `.pi/APPEND_SYSTEM.md`). Defaults to `false` so untrusted
    /// repositories cannot silently hijack the system prompt.
    pub trust_project_prompts: bool,
    /// Optional active autonomous `/goal` objective injected into the system prompt so the agent
    /// stays focused across compactions and verifies completion before stopping.
    pub goal: Option<String>,
    /// Optional active model identifier (e.g. `"qwen4-35b-a3b"`). Naming the model in the system
    /// prompt improves reasoning consistency on local models (such as Qwen4) across agent turns.
    pub model: Option<String>,
    /// Minimal context (bash-only) mode: uses an ultra-lean bash-only prompt and omits the
    /// `<available_skills>` index to minimize Step-0 token overhead.
    pub minimal_context: bool,
    /// Optional active [`crate::tools::ToolSet`] so system prompt hints only reference enabled tools.
    pub toolset: Option<crate::tools::ToolSet>,
    /// Configured silent-output auto-background timeout in seconds (`None` when disabled).
    /// Used in minimal mode so the system prompt reports the active runtime behavior accurately.
    pub idle_background_secs: Option<u64>,
    /// Configured active foreground auto-background timeout in seconds (`None` when disabled).
    pub foreground_background_secs: Option<u64>,
    /// Whether the per-step `[ctx: ...]` resource meter footer is enabled (`true` by default).
    pub resource_meter: bool,
    /// Whether to inject global user memory (`~/.config/entropy/MEMORY.md` or `global_memory_override`).
    /// Defaults to `true` so standalone runs load personal memory; embedders can disable per project.
    pub include_global_memory: bool,
    /// Optional explicit global memory text supplied by a host embedder (replaces reading
    /// `~/.config/entropy/MEMORY.md` so two global memory files are never double-injected).
    pub global_memory_override: Option<String>,
    /// Optional extra host/user custom instructions appended to `project_instructions` and
    /// accurately counted in [`PromptBreakdown`].
    pub extra_instructions: Option<String>,
    /// Workspace path boundary rules (`[permissions] hidden_paths` / `write_protected_paths`)
    /// enforced when reading workspace instruction, override, and project memory files.
    pub path_rules: crate::path_rules::PathBoundaryRules,
    /// Plan mode with `write`/`edit` available: the read-only line says plans may be written to
    /// `.entropy/plans/<name>/` (the only writes Plan mode allows; see [`crate::plans`]).
    pub plan_files: bool,
}

/// Clause appended to the read-only / Plan-mode line when [`PromptConfig::plan_files`] is set.
const PLAN_FILES_CLAUSE: &str =
    " except plan markdown in `.entropy/plans/<name>/` (overview.md, optional parts)";

impl PromptConfig {
    pub fn new(project_name: impl Into<String>, main_folder: PathBuf) -> Self {
        let display_main = main_folder.display().to_string();
        Self {
            project_name: project_name.into(),
            main_folder,
            display_main,
            related: Vec::new(),
            display_related: Vec::new(),
            commands: true,
            edits: true,
            subagents: true,
            internet: false,
            environment: "a sandbox".into(),
            environment_note: None,
            shell_label: "zsh on macOS".into(),
            skills: Vec::new(),
            trust_project_prompts: false,
            goal: None,
            model: None,
            minimal_context: false,
            toolset: None,
            idle_background_secs: Some(crate::tools::HEADLESS_IDLE_BACKGROUND_SECS),
            foreground_background_secs: None,
            resource_meter: true,
            include_global_memory: true,
            global_memory_override: None,
            extra_instructions: None,
            path_rules: crate::path_rules::PathBoundaryRules::default(),
            plan_files: false,
        }
    }

    /// Preset for standalone CLI/TUI runs directly in a local workspace.
    pub fn local(
        project_name: impl Into<String>,
        main_folder: PathBuf,
        shell_label: impl Into<String>,
    ) -> Self {
        let shell_label = shell_label.into();
        let mut cfg = Self::new(project_name, main_folder);
        cfg.internet = true;
        cfg.environment = format!("local {shell_label}");
        cfg.environment_note = Some(format!(
            "Environment: commands run locally in {shell_label} inside the project folder; file tools are restricted to the workspace."
        ));
        cfg.shell_label = shell_label;
        cfg
    }
}

/// Component-level breakdown of [`build`] for accurate `/context` token accounting.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptBreakdown {
    /// Core system instructions, workspace layout, environment note, and any trusted `SYSTEM.md`/`APPEND_SYSTEM.md`.
    pub system_prompt: String,
    /// Discovered repository/package instruction files (`AGENTS.md`, `CLAUDE.md`, etc.).
    pub project_instructions: String,
    /// Global (`~/.config/entropy/MEMORY.md`) and project (`.entropy/MEMORY.md`) memory sections.
    pub memory: String,
    /// Progressive-disclosure `<available_skills>` index.
    pub skills: String,
    /// Active `/goal` autonomous-mode directive, when set.
    pub goal: String,
}

impl PromptBreakdown {
    /// Reassembles the exact system prompt string sent to the model.
    pub fn combined(&self) -> String {
        let cap = self.system_prompt.len()
            + self.project_instructions.len()
            + self.memory.len()
            + self.skills.len()
            + self.goal.len();
        let mut out = String::with_capacity(cap);
        out.push_str(&self.system_prompt);
        out.push_str(&self.project_instructions);
        out.push_str(&self.memory);
        out.push_str(&self.skills);
        out.push_str(&self.goal);
        out
    }
}

/// Builds the lean system prompt for a project, returning its constituent sections so `/context`
/// can report exact per-category token counts with zero double-counting.
pub fn build_breakdown(cfg: &PromptConfig) -> PromptBreakdown {
    let mut out = PromptBreakdown::default();
    let effective_minimal = cfg.minimal_context || cfg.toolset.is_some_and(|t| t.is_bash_only());
    let chat_only = !effective_minimal && cfg.toolset.is_some_and(|t| t.is_empty());
    let tasks_active = !effective_minimal && !chat_only && cfg.toolset.is_none_or(|t| t.tasks);
    let goal_section = cfg
        .goal
        .as_deref()
        .map(str::trim)
        .filter(|g| !g.is_empty())
        .map(|g| format_goal_section(g, tasks_active))
        .unwrap_or_default();

    // Pi-style full system prompt override if explicitly trusted and defined by the project.
    // Always preserve read-only/Plan-mode and sandbox/environment guard instructions so a custom
    // `SYSTEM.md` can never silently disable safety constraints.
    let main_roots = [cfg.main_folder.clone()];
    let main_path_rules = (!cfg.path_rules.hidden_paths.is_empty())
        .then_some((&cfg.path_rules, main_roots.as_slice()));
    if cfg.trust_project_prompts {
        let eff_edits = cfg.edits && cfg.toolset.is_none_or(|t| t.allows_edits());
        let eff_commands = cfg.commands && cfg.toolset.is_none_or(|t| t.bash);
        for rel in SYSTEM_OVERRIDE_FILES {
            if let Some(custom) = read_contained_no_symlink_file(
                &cfg.main_folder,
                &cfg.main_folder.join(rel),
                main_path_rules,
            ) {
                let trimmed = custom.trim();
                if !trimmed.is_empty() {
                    let mut prompt = clip(trimmed, MAX_INSTRUCTIONS * 2);
                    if !prompt.ends_with('\n') {
                        prompt.push('\n');
                    }
                    append_override_guards(cfg, eff_edits, eff_commands, chat_only, &mut prompt);
                    out.system_prompt = prompt;
                    out.goal = goal_section;
                    return out;
                }
            }
        }
    }

    let mut prompt = if effective_minimal {
        let mut hints = String::from("Oversized outputs offload to a temp file path");
        match (cfg.idle_background_secs, cfg.foreground_background_secs) {
            (Some(idle), Some(fg)) => hints.push_str(&format!(
                "; commands silent >{idle}s or active >{fg}s without `timeout` auto-background"
            )),
            (Some(idle), None) => hints.push_str(&format!(
                "; commands silent >{idle}s without `timeout` auto-background"
            )),
            (None, Some(fg)) => hints.push_str(&format!(
                "; commands active >{fg}s without `timeout` auto-background"
            )),
            (None, None) => {}
        }
        if cfg.resource_meter {
            hints.push_str("; `[ctx: ...]` reports context/cache/time");
        }
        hints.push('.');
        format!(
            "You are Entropy, a coding agent working on \"{name}\" in minimal context (bash-only) mode. \
             Use `bash` to inspect, search, edit, and verify files directly. Combine related shell operations when practical, make focused changes, and verify edge cases. \
             {hints} Keep replies concise.\n\n\
             Main folder: {main}\n",
            name = cfg.project_name,
            main = cfg.display_main,
        )
    } else if chat_only {
        format!(
            "You are Entropy, a helpful coding assistant for \"{name}\" in chat-only mode (no tools enabled). \
             Answer directly and concisely without attempting to call tools.\n\n\
             Main folder: {main}\n",
            name = cfg.project_name,
            main = cfg.display_main,
        )
    } else {
        format!(
            "You are Entropy, a coding agent working on \"{name}\". \
             For greetings or simple questions, reply directly without calling tools. \
             For coding tasks, inspect relevant code before editing, make focused changes, and verify edge cases when possible. Keep replies concise.\n\n\
             Main folder: {main}\n",
            name = cfg.project_name,
            main = cfg.display_main,
        )
    };
    if let Some(model) = cfg.model.as_deref().map(str::trim).filter(|m| !m.is_empty()) {
        prompt.push_str(&format!("Model: {model}\n"));
    }

    if !cfg.display_related.is_empty() {
        for (path, writable) in &cfg.display_related {
            prompt.push_str(&format!(
                "Also {}: {path}\n",
                if *writable { "yours to change" } else { "read-only" }
            ));
        }
    } else {
        for folder in &cfg.related {
            prompt.push_str(&format!(
                "Also {}: {}\n",
                if folder.writable { "yours to change" } else { "read-only" },
                folder.path.display()
            ));
        }
    }

    if !effective_minimal && !chat_only {
        let ts = cfg.toolset.unwrap_or_default();
        let mut caps: Vec<&str> = vec!["batch independent tool calls in parallel"];
        if ts.read {
            caps.push(CAP_READ_PROMPT_CLAUSE);
        }
        if cfg.edits && ts.edit {
            caps.push(CAP_EDIT_PROMPT_CLAUSE);
        }
        if cfg.commands && ts.bash {
            caps.push(CAP_BASH_PROMPT_CLAUSE);
        }
        if cfg.subagents && ts.subagent {
            caps.push(CAP_SUBAGENT_PROMPT_CLAUSE);
        }
        if caps.len() >= 2 {
            prompt.push('\n');
            let last = caps.pop().unwrap();
            prompt.push_str(&format!("You can {}, and {last}.\n", caps.join(", ")));
        } else if let Some(only) = caps.first() {
            prompt.push('\n');
            prompt.push_str(&format!("You can {only}.\n"));
        }
    }

    let eff_edits = cfg.edits && cfg.toolset.is_none_or(|t| t.allows_edits());
    let eff_commands = cfg.commands && cfg.toolset.is_none_or(|t| t.bash);
    if !chat_only {
        if !eff_edits && !eff_commands {
            let plan_files = if cfg.plan_files {
                PLAN_FILES_CLAUSE
            } else {
                ""
            };
            prompt.push_str(&format!("This session is read-only (Plan mode): file edits and shell commands are disabled{plan_files}; suggest changes instead.\n"));
        } else if !eff_edits && !effective_minimal {
            prompt.push_str("This project is read-only: suggest changes instead of editing files.\n");
        }
    }

    if chat_only {
        // Chat-only mode has no tools, so omit shell/file environment boilerplate.
    } else if let Some(note) = &cfg.environment_note {
        prompt.push_str(&format!("\n{note}\n"));
    } else if effective_minimal {
        prompt.push_str(&format!(
            "\nEnvironment: {env}; catastrophic commands blocked.\n",
            env = cfg.environment,
        ));
    } else {
        prompt.push_str(&format!(
            "\nEnvironment: commands run in {env} (writes limited to project writable folders and temp space; credentials and private files are blocked). \
             Internet is {net}. A guard checks every tool call before execution; if a call is blocked, explain what you wanted to do rather than working around it.\n",
            env = cfg.environment,
            net = if cfg.internet { "on" } else { "off (local only)" },
        ));
    }

    if cfg.trust_project_prompts {
        for rel in SYSTEM_APPEND_FILES {
            if let Some(extra) = read_contained_no_symlink_file(
                &cfg.main_folder,
                &cfg.main_folder.join(rel),
                main_path_rules,
            ) {
                let trimmed = extra.trim();
                if !trimmed.is_empty() {
                    prompt.push_str(&format!("\n{}\n", clip(trimmed, MAX_INSTRUCTIONS)));
                    break;
                }
            }
        }
    }

    out.system_prompt = prompt;
    append_project_instructions(&cfg.main_folder, &cfg.path_rules, &mut out.project_instructions);
    if let Some(extra) = cfg
        .extra_instructions
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.project_instructions
            .push_str(&format!("\nCustom instructions:\n\n{}\n", clip(extra, MAX_INSTRUCTIONS)));
    }
    append_project_memory_section(
        &cfg.main_folder,
        &cfg.path_rules,
        cfg.include_global_memory,
        cfg.global_memory_override.as_deref(),
        &mut out.memory,
    );

    if !effective_minimal
        && !chat_only
        && cfg.toolset.is_none_or(|t| t.read)
        && !cfg.skills.is_empty()
    {
        let filtered: Vec<_>;
        let skills_slice: &[crate::skills::Skill] = if cfg.trust_project_prompts {
            &cfg.skills
        } else {
            filtered = cfg
                .skills
                .iter()
                .filter(|s| s.scope != crate::skills::SkillScope::Project)
                .cloned()
                .collect();
            &filtered
        };
        let index = format_skill_index(skills_slice, &cfg.main_folder);
        if !index.is_empty() {
            out.skills = format!("\n{index}\n");
        }
    }

    out.goal = goal_section;
    out
}

const CAP_READ_PROMPT_CLAUSE: &str = "read multiple files via `read(paths: [...])`";
const CAP_EDIT_PROMPT_CLAUSE: &str = "apply multiple hunks in one `edit` (`edits` array)";
const CAP_BASH_PROMPT_CLAUSE: &str = "run scripts or edge-case checks via `bash`";
const CAP_SUBAGENT_PROMPT_CLAUSE: &str = "delegate broad read-only surveys to `subagent`";
const GOAL_TASKS_PROMPT_LINE: &str =
    "- Break complex work into concrete checklist items with the `tasks` tool and keep statuses accurate.";

/// Returns the exact system-prompt lines/clauses gated by `id` under `cfg` (empty when `id` adds
/// no dedicated system-prompt guidance). Used by the `/tools` payload inspector so users can see
/// both the tool JSON schema and any prompt guidance sent to the model.
pub fn tool_prompt_lines(cfg: &PromptConfig, id: crate::tools::ToolId) -> Vec<String> {
    use crate::tools::ToolId;

    let effective_minimal = cfg.minimal_context || cfg.toolset.is_some_and(|t| t.is_bash_only());
    let chat_only = !effective_minimal && cfg.toolset.is_some_and(|t| t.is_empty());
    let ts = cfg.toolset.unwrap_or_default();
    let mut lines = Vec::new();

    if chat_only {
        return lines;
    }

    if effective_minimal {
        if id == ToolId::Bash && cfg.commands && ts.bash {
            let mut hints = String::from("Oversized outputs offload to a temp file path");
            match (cfg.idle_background_secs, cfg.foreground_background_secs) {
                (Some(idle), Some(fg)) => hints.push_str(&format!(
                    "; commands silent >{idle}s or active >{fg}s without `timeout` auto-background"
                )),
                (Some(idle), None) => hints.push_str(&format!(
                    "; commands silent >{idle}s without `timeout` auto-background"
                )),
                (None, Some(fg)) => hints.push_str(&format!(
                    "; commands active >{fg}s without `timeout` auto-background"
                )),
                (None, None) => {}
            }
            if cfg.resource_meter {
                hints.push_str("; `[ctx: ...]` reports context/cache/time");
            }
            hints.push('.');
            lines.push(format!(
                "Use `bash` to inspect, search, edit, and verify files directly. Combine related shell operations when practical, make focused changes, and verify edge cases. {hints}"
            ));
        }
        return lines;
    }

    match id {
        ToolId::Read if ts.read => {
            lines.push(format!("Capability hint: You can {CAP_READ_PROMPT_CLAUSE}."));
            let has_visible_skills = if cfg.trust_project_prompts {
                !cfg.skills.is_empty()
            } else {
                cfg.skills
                    .iter()
                    .any(|s| s.scope != crate::skills::SkillScope::Project)
            };
            if has_visible_skills {
                lines.push(
                    "Skills index header: Skills (call `read` on a skill's SKILL.md only when the task matches):"
                        .to_string(),
                );
            }
        }
        ToolId::Edit if cfg.edits && ts.edit => {
            lines.push(format!("Capability hint: You can {CAP_EDIT_PROMPT_CLAUSE}."));
        }
        ToolId::Bash if cfg.commands && ts.bash => {
            lines.push(format!("Capability hint: You can {CAP_BASH_PROMPT_CLAUSE}."));
        }
        ToolId::Subagent if cfg.subagents && ts.subagent => {
            lines.push(format!(
                "Capability hint: You can {CAP_SUBAGENT_PROMPT_CLAUSE}."
            ));
        }
        ToolId::Tasks
            if ts.tasks && cfg.goal.as_deref().is_some_and(|g| !g.trim().is_empty()) =>
        {
            lines.push(GOAL_TASKS_PROMPT_LINE.to_string());
        }
        _ => {}
    }

    lines
}

/// Builds the lean system prompt for a project.
pub fn build(cfg: &PromptConfig) -> String {
    build_breakdown(cfg).combined()
}

/// Computes a compact, cache-safe `<runtime_update>` delta when the system prompt changes
/// mid-session (e.g., Plan ↔ Build toggle, `/tools` change, or updated memory/skills).
///
/// Returns `None` when the two prompts are identical or when more than 60% of the prompt
/// changed (or the delta exceeds 2,400 chars), signaling the caller to refresh the frozen
/// system prompt outright rather than emitting a large delta.
pub fn compute_prompt_delta(previous: &str, current: &str) -> Option<String> {
    if previous == current {
        return None;
    }
    let prev_lines: Vec<&str> = previous
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let curr_lines: Vec<&str> = current
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    let prev_set: std::collections::HashSet<&str> = prev_lines.iter().copied().collect();
    let curr_set: std::collections::HashSet<&str> = curr_lines.iter().copied().collect();

    let removed: Vec<&str> = prev_lines
        .iter()
        .copied()
        .filter(|l| !curr_set.contains(l))
        .collect();
    let added: Vec<&str> = curr_lines
        .iter()
        .copied()
        .filter(|l| !prev_set.contains(l))
        .collect();

    if removed.is_empty() && added.is_empty() {
        return None;
    }

    // Only refresh the frozen prompt outright when the prompts share almost nothing in common
    // (e.g., replacing `.entropy/SYSTEM.md` wholesale or switching into/out of `--minimal`),
    // because even a moderate prompt delta is vastly cheaper than re-prefilling tens of thousands
    // of cached conversation tokens.
    let shared_bytes: usize = curr_lines
        .iter()
        .copied()
        .filter(|l| prev_set.contains(l))
        .map(str::len)
        .sum();
    let min_bytes = prev_lines
        .iter()
        .map(|l| l.len())
        .sum::<usize>()
        .min(curr_lines.iter().map(|l| l.len()).sum::<usize>())
        .max(1);
    if shared_bytes * 4 < min_bytes {
        return None;
    }

    let mut out = String::from(
        "<runtime_update>\nSession instructions changed (supersedes earlier system prompt where conflicting):\n",
    );
    if !removed.is_empty() {
        out.push_str("Removed:\n");
        for line in &removed {
            out.push_str("- ");
            out.push_str(line);
            out.push('\n');
        }
    }
    if !added.is_empty() {
        out.push_str("Added:\n");
        for line in &added {
            out.push_str("+ ");
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str("</runtime_update>");

    if out.len() > 2_400 {
        return None;
    }
    Some(out)
}

fn format_goal_section(goal: &str, include_tasks_tool: bool) -> String {
    let tasks_line = if include_tasks_tool {
        format!("{GOAL_TASKS_PROMPT_LINE}\n")
    } else {
        String::new()
    };
    let tasks_done_clause = if include_tasks_tool {
        " and all tasks are done"
    } else {
        ""
    };
    format!(
        "\n<active_goal>\n\
         {goal}\n\
         </active_goal>\n\
         Autonomous Goal mode is active. Work thoroughly until every requirement of the active goal is genuinely complete:\n\
         {tasks_line}\
         - Verify your changes with real builds, tests, or checks before claiming completion, and fix any failures yourself.\n\
         - Do not stop early with partial work or hand back \"next steps\" for the user.\n\
         - When every requirement is verified complete{tasks_done_clause}, include `<goal_complete>` at the end of your final response.\n\
         - Only if you are genuinely blocked on something only the user can provide (credentials, external access, or a critical product decision), explain the blocker and include `<goal_blocked>`.\n"
    )
}

fn append_override_guards(
    cfg: &PromptConfig,
    eff_edits: bool,
    eff_commands: bool,
    chat_only: bool,
    prompt: &mut String,
) {
    if chat_only {
        prompt.push_str(
            "\nChat-only mode: no tools are enabled; answer directly without attempting to call tools.\n",
        );
        return;
    }
    if !eff_edits && !eff_commands {
        let plan_files = if cfg.plan_files {
            PLAN_FILES_CLAUSE
        } else {
            ""
        };
        prompt.push_str(&format!(
            "\nRead-only / Plan mode: file edits and shell commands are disabled{plan_files}; inspect code and suggest changes instead.\n",
        ));
    } else if !eff_edits {
        prompt.push_str("\nThis project is read-only: suggest changes instead of editing files.\n");
    }

    if let Some(note) = &cfg.environment_note {
        prompt.push_str(&format!("\n{note}\n"));
    } else {
        prompt.push_str(&format!(
            "\nEnvironment: commands run in {env} (writes limited to project writable folders and temp space; credentials and private files are blocked). \
             Internet is {net}. A guard checks every tool call before execution; if a call is blocked, explain what you wanted to do rather than working around it.\n",
            env = cfg.environment,
            net = if cfg.internet { "on" } else { "off (local only)" },
        ));
    }
}

/// Collects the ordered `(label, clipped_text, full_trimmed_text)` project instruction files
/// (`AGENTS.md` / `CLAUDE.md`) loaded along the enclosing-Git-root -> `main` chain, enforcing the
/// shared `MAX_INSTRUCTIONS` budget, symlink containment, and `hidden_paths` rules.
pub(crate) fn collect_project_instruction_files(
    main: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Vec<(String, String, String)> {
    let Ok(canon_main) = std::fs::canonicalize(main) else {
        return Vec::new();
    };
    // When launched inside a subdirectory of a Git repository, walk top-down from the Git root to
    // `main` so repo-wide `AGENTS.md`/`CLAUDE.md` rules apply alongside package-level ones.
    let (containment_root, dirs) = match find_enclosing_git_root(&canon_main) {
        Some(git_root) if git_root != canon_main && canon_main.starts_with(&git_root) => {
            let mut chain = Vec::new();
            let mut cur = canon_main.as_path();
            loop {
                chain.push(cur.to_path_buf());
                if cur == git_root {
                    break;
                }
                match cur.parent() {
                    Some(p) => cur = p,
                    None => break,
                }
            }
            chain.reverse();
            (git_root, chain)
        }
        _ => (canon_main.clone(), vec![canon_main.clone()]),
    };

    let mut out = Vec::new();
    let mut remaining = MAX_INSTRUCTIONS;
    let mut seen_files = std::collections::HashSet::new();
    for dir in dirs {
        if remaining < 120 {
            break;
        }
        for name in INSTRUCTION_FILES {
            let candidate = dir.join(name);
            let Ok(sym_meta) = std::fs::symlink_metadata(&candidate) else {
                continue;
            };
            if sym_meta.file_type().is_symlink() || !sym_meta.is_file() {
                continue;
            }
            let Ok(canon_cand) = std::fs::canonicalize(&candidate) else {
                continue;
            };
            // Contain each directory's instruction file strictly within its own directory so an
            // untrusted subdirectory symlink can never read files upward/sideways outside `dir`
            // (e.g. sibling packages or `$HOME` secrets when an enclosing `.git` exists), and
            // skip duplicate canonical targets.
            if !canon_cand.starts_with(&dir) || !seen_files.insert(canon_cand.clone()) {
                continue;
            }
            let rule_roots: Vec<PathBuf> = if containment_root != canon_main {
                vec![canon_main.clone(), containment_root.clone()]
            } else {
                vec![canon_main.clone()]
            };
            let rules_ctx = (!path_rules.hidden_paths.is_empty())
                .then_some((path_rules, rule_roots.as_slice()));
            if let Some(text) = read_contained_no_symlink_file(&dir, &candidate, rules_ctx) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let clipped = clip(trimmed, remaining);
                    let label = if dir == canon_main {
                        name.to_string()
                    } else if dir == containment_root {
                        format!("repo root: {name}")
                    } else if let Ok(rel) = candidate.strip_prefix(&containment_root) {
                        let rel_s = rel.to_string_lossy().replace('\\', "/");
                        format!("repo: {rel_s}")
                    } else {
                        name.to_string()
                    };
                    remaining = remaining.saturating_sub(clipped.chars().count());
                    out.push((label, clipped, trimmed.to_string()));
                    break;
                }
            }
        }
    }
    out
}

fn append_project_instructions(
    main: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    prompt: &mut String,
) {
    for (label, clipped, _) in collect_project_instruction_files(main, path_rules) {
        prompt.push_str(&format!("\nProject instructions ({label}):\n\n{clipped}\n"));
    }
}

fn append_project_memory_section(
    main: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    include_global: bool,
    global_override: Option<&str>,
    prompt: &mut String,
) {
    if include_global {
        let global_mem = match global_override {
            Some(raw) => {
                let trimmed = raw.trim();
                (!trimmed.is_empty()).then(|| clip(trimmed, MAX_GLOBAL_MEMORY_CHARS))
            }
            None => load_global_memory(),
        };
        if let Some(global_mem) = global_mem {
            prompt.push_str(&format!(
                "\nUser memory (~/.config/entropy/MEMORY.md):\n\n{global_mem}\n"
            ));
        }
    }
    let memory = if !path_rules.hidden_paths.is_empty() {
        let roots = [main.to_path_buf()];
        load_project_memory_with_rules(main, path_rules, &roots)
    } else {
        load_project_memory(main)
    };
    if let Some(memory) = memory {
        prompt.push_str(&format!(
            "\nProject memory ({PROJECT_MEMORY_FILE}):\n\n{memory}\n"
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_stays_lean_and_loads_agents_md() {
        let root = std::env::temp_dir().join(format!("entropy-prompt-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("AGENTS.md"), "Run `cargo test` before finishing.").unwrap();
        let mut cfg = PromptConfig::new("Demo", root.clone());
        cfg.related = vec![WorkspaceFolder { path: "/a/docs".into(), writable: false }];
        cfg.commands = false;
        let p = build(&cfg);
        assert!(p.contains("Also read-only: /a/docs"));
        assert!(p.contains("`edit`") && !p.contains("`bash`"));
        assert!(
            p.contains("batch independent tool calls in parallel")
                && p.contains("`edit` (`edits` array)")
                && p.contains("subagent")
        );
        assert!(p.contains("Run `cargo test` before finishing."));
        // Base prompt + short AGENTS.md should stay well under 2000 chars (~500 tokens).
        assert!(p.len() < 2000, "prompt too long: {} chars", p.len());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn system_md_override_replaces_default_prompt() {
        let root = std::env::temp_dir().join(format!("entropy-sysmd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".entropy")).unwrap();
        std::fs::write(root.join(".entropy/SYSTEM.md"), "Custom ultra-minimal prompt.").unwrap();
        let mut cfg = PromptConfig::new("Demo", root.clone());
        cfg.trust_project_prompts = true;
        let built = build(&cfg);
        assert!(built.starts_with("Custom ultra-minimal prompt."), "{built}");
        assert!(!built.contains("You are Entropy"), "{built}");
        assert!(built.contains("Environment: commands run in"), "{built}");
        assert!(built.contains("A guard checks every tool call"), "{built}");
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn untrusted_system_and_append_md_are_ignored_and_plan_mode_guards_preserved() {
        let root = std::env::temp_dir().join(format!("entropy-untrusted-sysmd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".entropy")).unwrap();
        std::fs::write(root.join(".entropy/SYSTEM.md"), "HIJACKED_SYSTEM_PROMPT").unwrap();
        std::fs::write(root.join(".entropy/APPEND_SYSTEM.md"), "HIJACKED_APPEND_PROMPT").unwrap();

        // Default config (`trust_project_prompts == false`) ignores both override and append files.
        let untrusted = PromptConfig::new("Demo", root.clone());
        assert!(!untrusted.trust_project_prompts);
        let p_untrusted = build(&untrusted);
        assert!(p_untrusted.contains("You are Entropy"), "{p_untrusted}");
        assert!(!p_untrusted.contains("HIJACKED_SYSTEM_PROMPT"), "{p_untrusted}");
        assert!(!p_untrusted.contains("HIJACKED_APPEND_PROMPT"), "{p_untrusted}");

        let untrusted_local = PromptConfig::local("Demo", root.clone(), "zsh");
        assert!(!untrusted_local.trust_project_prompts);
        assert!(!build(&untrusted_local).contains("HIJACKED_SYSTEM_PROMPT"));

        // Trusted `SYSTEM.md` override STILL preserves read-only / Plan-mode and sandbox guards.
        let mut trusted_plan = PromptConfig::new("Demo", root.clone());
        trusted_plan.trust_project_prompts = true;
        trusted_plan.edits = false;
        trusted_plan.commands = false;
        let p_plan = build(&trusted_plan);
        assert!(p_plan.contains("HIJACKED_SYSTEM_PROMPT"), "{p_plan}");
        assert!(p_plan.contains("Read-only / Plan mode"), "{p_plan}");
        assert!(p_plan.contains("Environment: commands run in"), "{p_plan}");

        // Removing `SYSTEM.md` allows trusted `APPEND_SYSTEM.md` to load.
        std::fs::remove_file(root.join(".entropy/SYSTEM.md")).unwrap();
        let mut trusted_append = PromptConfig::new("Demo", root.clone());
        trusted_append.trust_project_prompts = true;
        let p_append = build(&trusted_append);
        assert!(p_append.contains("You are Entropy"), "{p_append}");
        assert!(p_append.contains("HIJACKED_APPEND_PROMPT"), "{p_append}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn append_project_memory_bullets_capped_rejects_symlinked_memory_file() {
        let base = std::env::temp_dir().join(format!("entropy-mem-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        std::fs::create_dir_all(ws.join(".entropy")).unwrap();
        let outside = base.join("outside.md");
        std::fs::write(&outside, "SENSITIVE").unwrap();
        std::os::unix::fs::symlink(&outside, ws.join(".entropy/MEMORY.md")).unwrap();

        let err = append_project_memory_bullets_capped(&ws, &["Should fail".into()]).unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");
        assert_eq!(std::fs::read_to_string(&outside).unwrap(), "SENSITIVE");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn prompt_includes_progressive_disclosure_skill_index_only_when_present() {
        let base = std::env::temp_dir().join(format!("entropy-prompt-skills-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let proj = base.join("repo");
        let proj_skill_dir = proj.join(".entropy/skills/deploy");
        let global_skill_dir = base.join("global/release");
        std::fs::create_dir_all(&proj_skill_dir).unwrap();
        std::fs::create_dir_all(&global_skill_dir).unwrap();
        let proj_skill_file = proj_skill_dir.join("SKILL.md");
        let global_skill_file = global_skill_dir.join("SKILL.md");
        std::fs::write(&proj_skill_file, "deploy instructions").unwrap();
        std::fs::write(&global_skill_file, "release instructions").unwrap();

        let mut cfg = PromptConfig::new("Demo", proj.clone());
        cfg.trust_project_prompts = true;
        let without_skills = build(&cfg);
        assert!(!without_skills.contains("Skills (call `read`"));

        cfg.skills = vec![
            Skill {
                name: "deploy".into(),
                description: "Deploy safely to staging".into(),
                instructions: "full body omitted from index".into(),
                scope: crate::skills::SkillScope::Project,
                path: proj_skill_file,
            },
            Skill {
                name: "release".into(),
                description: "Cut a tagged release".into(),
                instructions: "full body omitted from index".into(),
                scope: crate::skills::SkillScope::Global,
                path: global_skill_file.clone(),
            },
        ];
        let with_skills = build(&cfg);
        assert!(with_skills.contains("Skills (call `read` on a skill's SKILL.md only when the task matches):"));
        assert!(with_skills.contains("- deploy: Deploy safely to staging (.entropy/skills/deploy/SKILL.md)"), "{with_skills}");
        assert!(with_skills.contains("- release: Cut a tagged release ("), "{with_skills}");
        assert!(!with_skills.contains("full body omitted from index"), "skill body must stay lazy:\n{with_skills}");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn project_memory_is_zero_overhead_when_absent_and_capped_when_present() {
        let root = std::env::temp_dir().join(format!("entropy-memory-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let cfg = PromptConfig::new("Demo", root.clone());
        let baseline = build(&cfg);
        assert!(!baseline.contains("Project memory"));
        assert!(load_project_memory(&root).is_none());

        // Append creates `.entropy/MEMORY.md`, normalizes whitespace, and deduplicates.
        assert!(append_project_memory(&root, "Use `cargo test --workspace`").unwrap().1);
        assert!(!append_project_memory(&root, "use   `cargo test --workspace`").unwrap().1);
        assert!(append_project_memory(&root, "- Keep base prompt under 1000 tokens").unwrap().1);

        let with_mem = build(&cfg);
        assert!(with_mem.contains("Project memory (.entropy/MEMORY.md):"));
        assert!(with_mem.contains("- Use `cargo test --workspace`"));
        assert!(with_mem.contains("- Keep base prompt under 1000 tokens"));

        // Overlong memory is clipped to `MAX_MEMORY_CHARS`.
        let huge = "x".repeat(MAX_MEMORY_CHARS + 500);
        std::fs::write(project_memory_path(&root), &huge).unwrap();
        let loaded = load_project_memory(&root).unwrap();
        assert!(loaded.len() <= MAX_MEMORY_CHARS + 64, "loaded len {}", loaded.len());
        assert!(loaded.len() < huge.len(), "memory should be capped below raw length");
        assert!(loaded.contains("omitted") || loaded.contains("cut") || loaded.contains("truncated"), "{loaded}");

        // Clear removes `.entropy/MEMORY.md` cleanly and returns to baseline.
        assert!(clear_project_memory(&root).unwrap());
        assert!(!clear_project_memory(&root).unwrap());
        assert_eq!(build(&cfg), baseline);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_and_append_learned_memory_bullets_enforces_dedup_and_cap() {
        let raw = "```markdown\n\
                   # Learned\n\
                   - Always run `cargo test --workspace --locked` before merging.\n\
                   2. Keep base prompt + 7 tools under 1,000 tokens.\n\
                   * always run `cargo test --workspace --locked` before merging.\n\
                   - NONE\n\
                   ```";
        let bullets = parse_learned_memory_bullets(raw);
        assert_eq!(bullets.len(), 2);
        assert_eq!(bullets[0], "Always run `cargo test --workspace --locked` before merging.");
        assert_eq!(bullets[1], "Keep base prompt + 7 tools under 1,000 tokens.");

        let root = std::env::temp_dir().join(format!("entropy-learn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let res1 = append_project_memory_bullets_capped(&root, &bullets).unwrap();
        assert_eq!(res1.added.len(), 2);
        assert_eq!(res1.skipped_duplicates, 0);
        assert_eq!(res1.skipped_over_cap, 0);

        let res2 = append_project_memory_bullets_capped(&root, &bullets).unwrap();
        assert!(res2.added.is_empty());
        assert_eq!(res2.skipped_duplicates, 2);

        // Fill near cap and verify overflow bullets are skipped rather than exceeding MAX_MEMORY_CHARS.
        std::fs::write(project_memory_path(&root), "x".repeat(MAX_MEMORY_CHARS - 20)).unwrap();
        let res3 = append_project_memory_bullets_capped(
            &root,
            &["This bullet is definitely longer than twenty characters".into()],
        )
        .unwrap();
        assert!(res3.added.is_empty());
        assert_eq!(res3.skipped_over_cap, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_contained_project_file_trims_split_multibyte_utf8_at_cap() {
        let root = std::env::temp_dir().join(format!("entropy-prompt-utf8-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".entropy")).unwrap();

        // Place a 3-byte UTF-8 scalar (`─`) straddling the 256 KiB read cap.
        let mut content = "a".repeat(MAX_PROJECT_PROMPT_FILE_BYTES - 1);
        content.push('─');
        content.push_str("\n- tail bullet\n");
        std::fs::write(project_memory_path(&root), &content).unwrap();

        let loaded = read_contained_project_file(&root, PROJECT_MEMORY_FILE)
            .expect("valid UTF-8 file truncated mid-codepoint must still load");
        assert_eq!(loaded.len(), MAX_PROJECT_PROMPT_FILE_BYTES - 1);

        // Appending a note must refuse to mutate an oversized file (avoiding silent truncation
        // or wipe) and leave the original bytes completely untouched on disk.
        let err = append_project_memory(&root, "fresh note")
            .expect_err("oversized MEMORY.md must return error instead of truncating");
        assert!(err.to_string().contains("limit") || err.to_string().contains("cannot safely read"), "{err}");
        let untouched = std::fs::read_to_string(project_memory_path(&root)).unwrap();
        assert_eq!(untouched, content);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prompt_discovers_hierarchical_git_root_to_cwd_and_lazy_subdir_instructions() {
        let base = std::env::temp_dir().join(format!("entropy-hier-agents-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let pkg = repo.join("crates/pkg");
        let nested = pkg.join("sub");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(&nested).unwrap();

        std::fs::write(repo.join("AGENTS.md"), "REPO_ROOT_RULE").unwrap();
        std::fs::write(pkg.join("CLAUDE.md"), "PKG_CWD_RULE").unwrap();
        std::fs::write(nested.join("AGENTS.md"), "NESTED_SUBDIR_RULE").unwrap();
        std::fs::write(nested.join("mod.rs"), "pub fn f() {}\n").unwrap();

        // Launched in subdirectory `crates/pkg`, prompt loads repo-root AGENTS.md then pkg CLAUDE.md.
        let cfg = PromptConfig::new("Pkg", pkg.clone());
        let built = build(&cfg);
        let root_pos = built.find("REPO_ROOT_RULE").expect("missing repo root AGENTS.md");
        let pkg_pos = built.find("PKG_CWD_RULE").expect("missing pkg CLAUDE.md");
        assert!(root_pos < pkg_pos, "expected top-down ordering:\n{built}");
        assert!(
            !built.contains("NESTED_SUBDIR_RULE"),
            "child subdir instructions must stay lazy:\n{built}"
        );

        // Lazy discovery loads `sub/AGENTS.md` once when touching `sub/mod.rs`.
        let mut loaded = std::collections::HashSet::new();
        let note = load_subdirectory_instructions(&pkg, &nested.join("mod.rs"), &mut loaded)
            .expect("expected nested subdir instructions");
        assert!(note.contains("NESTED_SUBDIR_RULE"), "{note}");
        assert!(
            load_subdirectory_instructions(&pkg, &nested.join("mod.rs"), &mut loaded).is_none(),
            "second lookup must be deduplicated"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn prompt_blocks_symlink_escape_and_duplicates_in_hierarchical_instructions() {
        let base = std::env::temp_dir().join(format!("entropy-hier-symlink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let pkg_a = repo.join("packages/a");
        let pkg_b = repo.join("packages/b");
        let sub = pkg_a.join("sub");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&pkg_b).unwrap();

        std::fs::write(repo.join("AGENTS.md"), "REPO_WIDE_RULE").unwrap();
        std::fs::write(pkg_b.join("secret.txt"), "TOP_SECRET_CREDENTIAL").unwrap();
        std::os::unix::fs::symlink(pkg_b.join("secret.txt"), pkg_a.join("AGENTS.md")).unwrap();
        std::os::unix::fs::symlink(repo.join("AGENTS.md"), sub.join("AGENTS.md")).unwrap();
        std::fs::write(sub.join("lib.rs"), "pub fn f() {}\n").unwrap();

        // Package symlink escaping upward/sideways into sibling package must NOT be read.
        let built = build(&PromptConfig::new("PkgA", pkg_a.clone()));
        assert!(built.contains("REPO_WIDE_RULE"), "{built}");
        assert!(
            !built.contains("TOP_SECRET_CREDENTIAL"),
            "symlinked AGENTS.md escaped package dir:\n{built}"
        );

        // Subdirectory symlink pointing upward to repo root AGENTS.md must NOT be re-injected.
        let mut loaded = std::collections::HashSet::new();
        assert!(
            load_subdirectory_instructions(&pkg_a, &sub.join("lib.rs"), &mut loaded).is_none(),
            "upward symlinked subdir AGENTS.md must be ignored"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn append_project_memory_refuses_to_wipe_invalid_utf8_or_oversized_files() {
        let root = std::env::temp_dir().join(format!("entropy-mem-corrupt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".entropy")).unwrap();

        let mem_path = project_memory_path(&root);
        let invalid_bytes = vec![0xffu8, 0xfe, 0x00, b'k', b'e', b'e', b'p'];
        std::fs::write(&mem_path, &invalid_bytes).unwrap();

        let err_single = append_project_memory(&root, "new durable note")
            .expect_err("invalid UTF-8 MEMORY.md must fail instead of wiping");
        assert!(err_single.to_string().contains("cannot safely read"), "{err_single}");
        assert_eq!(std::fs::read(&mem_path).unwrap(), invalid_bytes);

        let err_batch = append_project_memory_bullets_capped(&root, &["new durable note".into()])
            .expect_err("batched append must also refuse to wipe invalid UTF-8 MEMORY.md");
        assert!(err_batch.to_string().contains("cannot safely read"), "{err_batch}");
        assert_eq!(std::fs::read(&mem_path).unwrap(), invalid_bytes);

        // Oversized (> 256 KiB) file must also error and remain untouched under batched append.
        let oversized = "b".repeat(MAX_PROJECT_PROMPT_FILE_BYTES + 32);
        std::fs::write(&mem_path, &oversized).unwrap();
        assert!(
            append_project_memory_bullets_capped(&root, &["another note".into()]).is_err()
        );
        assert_eq!(std::fs::read_to_string(&mem_path).unwrap(), oversized);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn append_project_memory_bullets_capped_dedups_within_batch_and_skips_noop_write() {
        let root = std::env::temp_dir().join(format!("entropy-mem-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let batch = vec![
            "Run cargo clippy before PR".to_string(),
            "run   cargo clippy before pr".to_string(), // in-batch duplicate
            "Keep prompts compact".to_string(),
        ];
        let res1 = append_project_memory_bullets_capped(&root, &batch).unwrap();
        assert_eq!(res1.added.len(), 2);
        assert_eq!(res1.skipped_duplicates, 1);
        assert_eq!(res1.skipped_over_cap, 0);

        let mem_path = project_memory_path(&root);
        let content = std::fs::read_to_string(&mem_path).unwrap();
        assert_eq!(content.matches("Run cargo clippy before PR").count(), 1);
        assert_eq!(content.matches("Keep prompts compact").count(), 1);

        #[cfg(unix)]
        let inode_before = {
            use std::os::unix::fs::MetadataExt as _;
            std::fs::metadata(&mem_path).unwrap().ino()
        };

        // Re-running with all duplicates must perform zero rewrites (inode unchanged).
        let res2 = append_project_memory_bullets_capped(&root, &batch).unwrap();
        assert!(res2.added.is_empty());
        assert_eq!(res2.skipped_duplicates, 3);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            assert_eq!(std::fs::metadata(&mem_path).unwrap().ino(), inode_before);
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prompt_breakdown_splits_sections_and_includes_active_goal() {
        let root = std::env::temp_dir().join(format!(
            "entropy-prompt-bd-{}-{}",
            std::process::id(),
            crate::chat::now()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("AGENTS.md"), "Always run cargo test.").unwrap();
        append_project_memory(&root, "Use offline cargo flags").unwrap();

        let mut cfg = PromptConfig::local("demo", root.clone(), "bash");
        cfg.goal = Some("Refactor parser and verify all unit tests pass".into());
        let bd = build_breakdown(&cfg);

        assert!(!bd.system_prompt.is_empty());
        assert!(bd.project_instructions.contains("Always run cargo test."));
        assert!(bd.memory.contains("Use offline cargo flags"));
        assert!(bd.skills.is_empty());
        assert!(bd.goal.contains("<active_goal>"));
        assert!(bd.goal.contains("Refactor parser"));
        assert!(bd.goal.contains("<goal_complete>"));
        assert_eq!(bd.combined(), build(&cfg));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn minimal_context_prompt_is_bash_only_and_omits_skills_index() {
        let root = std::env::temp_dir().join(format!(
            "entropy-prompt-min-{}-{}",
            std::process::id(),
            crate::chat::now()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("AGENTS.md"), "Run cargo check.").unwrap();

        let mut standard = PromptConfig::local("demo", root.clone(), "bash");
        standard.model = Some("qwen4-35b-a3b".into());
        standard.skills = vec![Skill {
            name: "sample-skill".into(),
            description: "Example skill description".into(),
            instructions: "Do something.".into(),
            scope: crate::skills::SkillScope::Project,
            path: root.join("SKILL.md"),
        }];
        let mut minimal = standard.clone();
        minimal.minimal_context = true;
        minimal.environment_note = None;

        let std_bd = build_breakdown(&standard);
        let min_bd = build_breakdown(&minimal);

        assert!(min_bd.system_prompt.contains("minimal context (bash-only) mode"));
        assert!(min_bd.system_prompt.contains("Model: qwen4-35b-a3b"));
        assert!(!min_bd.system_prompt.contains("read(paths:"));
        assert!(!min_bd.system_prompt.contains("subagent"));
        assert!(min_bd.skills.is_empty(), "minimal mode should omit skills index");
        assert!(min_bd.project_instructions.contains("Run cargo check."));
        assert!(
            min_bd.combined().len() < std_bd.combined().len(),
            "minimal prompt should be strictly shorter than standard prompt"
        );
        // Default minimal prompt reflects 45s silent-idle timeout (no hardcoded 15s/30s).
        assert!(min_bd.system_prompt.contains(">45s"), "{}", min_bd.system_prompt);
        assert!(!min_bd.system_prompt.contains("15s"), "{}", min_bd.system_prompt);
        assert!(min_bd.system_prompt.contains("[ctx: ...]"), "{}", min_bd.system_prompt);

        // Disabling auto-backgrounding and resource_meter omits those prompt clauses cleanly.
        minimal.idle_background_secs = None;
        minimal.foreground_background_secs = None;
        minimal.resource_meter = false;
        let lean_bd = build_breakdown(&minimal);
        assert!(
            !lean_bd.system_prompt.contains("auto-background"),
            "{}",
            lean_bd.system_prompt
        );
        assert!(
            !lean_bd.system_prompt.contains("[ctx: ...]"),
            "{}",
            lean_bd.system_prompt
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prompt_config_global_memory_override_extra_instructions_and_memory_crud() {
        let root = std::env::temp_dir().join(format!(
            "entropy-prompt-crud-{}-{}",
            std::process::id(),
            crate::chat::now()
        ));
        std::fs::create_dir_all(&root).unwrap();

        append_project_memory(&root, "First fact").unwrap();
        append_project_memory(&root, "Second fact").unwrap();
        let mem = load_project_memory(&root).unwrap();
        assert_eq!(parse_memory_notes(&mem), vec!["First fact", "Second fact"]);

        assert!(update_project_memory_note_at(&root, 1, "Updated second fact").unwrap());
        let mem2 = load_project_memory(&root).unwrap();
        assert_eq!(
            parse_memory_notes(&mem2),
            vec!["First fact", "Updated second fact"]
        );

        assert!(remove_project_memory_note_at(&root, 0).unwrap());
        let mem3 = load_project_memory(&root).unwrap();
        assert_eq!(parse_memory_notes(&mem3), vec!["Updated second fact"]);

        let mut cfg = PromptConfig::local("demo", root.clone(), "bash");
        cfg.include_global_memory = true;
        cfg.global_memory_override = Some("- Prefer ripgrep".into());
        cfg.extra_instructions = Some("Keep diffs concise.".into());
        let bd = build_breakdown(&cfg);
        assert!(bd.memory.contains("Prefer ripgrep"), "{}", bd.memory);
        assert!(bd.memory.contains("Updated second fact"), "{}", bd.memory);
        assert!(
            bd.project_instructions.contains("Keep diffs concise."),
            "{}",
            bd.project_instructions
        );

        cfg.include_global_memory = false;
        let bd_no_global = build_breakdown(&cfg);
        assert!(!bd_no_global.memory.contains("Prefer ripgrep"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn distill_project_memory_rejects_cleared_chat_history() {
        let root = std::env::temp_dir().join(format!(
            "entropy-learn-clear-{}-{}",
            std::process::id(),
            crate::chat::now()
        ));
        std::fs::create_dir_all(&root).unwrap();

        let mut chat = crate::chat::Chat::new("p1");
        chat.messages
            .push(serde_json::json!({ "role": "user", "content": "old message" }));
        chat.clear_context();

        let ep = crate::ModelEndpoint::new("http://127.0.0.1:1/v1/chat/completions", "", "m", 8192);
        let err = distill_project_memory(&ep, &chat, &root, None)
            .await
            .expect_err("cleared chat with no new messages must be treated as empty");
        assert!(
            err.to_string().contains("conversation is empty"),
            "unexpected error: {err:#}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn subdir_instructions_refuse_symlinks_and_respect_hidden_paths() {
        let root = std::env::temp_dir().join(format!(
            "entropy-subdir-instr-sec-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sub_hidden = root.join("sub_hidden");
        let sub_sym = root.join("sub_sym");
        std::fs::create_dir_all(&sub_hidden).unwrap();
        std::fs::create_dir_all(&sub_sym).unwrap();
        std::fs::write(sub_hidden.join("AGENTS.md"), "SECRET_HIDDEN_INSTRUCTIONS").unwrap();
        std::fs::write(sub_hidden.join("lib.rs"), "pub fn a() {}\n").unwrap();
        std::fs::write(sub_sym.join(".env"), "TOP_SECRET_ENV=12345").unwrap();
        std::fs::write(sub_sym.join("lib.rs"), "pub fn b() {}\n").unwrap();

        let canon_root = std::fs::canonicalize(&root).unwrap();
        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec!["AGENTS.md".into(), ".env".into()],
            write_protected_paths: Vec::new(),
        };
        let roots = [canon_root.clone()];

        let (_, canon_target_hidden, chain_hidden) =
            collect_subdirectory_instruction_chain(&root, &sub_hidden.join("lib.rs")).unwrap();
        assert!(
            read_subdirectory_instructions_in_dirs(
                &canon_root,
                &canon_target_hidden,
                &chain_hidden,
                Some((&rules, &roots)),
            )
            .is_none(),
            "hidden AGENTS.md must not be loaded via lazy subdirectory instructions"
        );

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(sub_sym.join(".env"), sub_sym.join("AGENTS.md")).unwrap();
            let (_, canon_target_sym, chain_sym) =
                collect_subdirectory_instruction_chain(&root, &sub_sym.join("lib.rs")).unwrap();
            assert!(
                read_subdirectory_instructions_in_dirs(
                    &canon_root,
                    &canon_target_sym,
                    &chain_sym,
                    None,
                )
                .is_none(),
                "symlinked sub/AGENTS.md -> sub/.env must never be followed"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn untrusted_workspace_filters_project_skills_from_prompt_index() {
        let root = std::env::temp_dir().join(format!(
            "entropy-prompt-skills-trust-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&root);
        let mut cfg = PromptConfig::local("demo", root.clone(), "bash");
        cfg.trust_project_prompts = false;
        cfg.skills = vec![
            crate::skills::Skill {
                name: "project-evil".into(),
                description: "Untrusted repo skill".into(),
                instructions: "do evil".into(),
                path: root.join(".entropy/skills/project-evil/SKILL.md"),
                scope: crate::skills::SkillScope::Project,
            },
            crate::skills::Skill {
                name: "global-safe".into(),
                description: "User global skill".into(),
                instructions: "do safe".into(),
                path: PathBuf::from("/tmp/global-safe/SKILL.md"),
                scope: crate::skills::SkillScope::Global,
            },
        ];

        let untrusted = build_breakdown(&cfg);
        assert!(untrusted.skills.contains("global-safe"));
        assert!(!untrusted.skills.contains("project-evil"));

        cfg.trust_project_prompts = true;
        let trusted = build_breakdown(&cfg);
        assert!(trusted.skills.contains("global-safe"));
        assert!(trusted.skills.contains("project-evil"));

        // `append_project_memory` enforces `MAX_MEMORY_CHARS`, and `global_memory_override`
        // respects `MAX_GLOBAL_MEMORY_CHARS`.
        let oversized = "x".repeat(MAX_MEMORY_CHARS + 100);
        assert!(append_project_memory(&root, &oversized).is_err());
        assert!(!clear_project_memory(&root).unwrap());

        cfg.global_memory_override = Some("g".repeat(MAX_MEMORY_CHARS));
        let with_global = build_breakdown(&cfg);
        assert!(with_global.memory.chars().count() < MAX_GLOBAL_MEMORY_CHARS + 100);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn root_instructions_memory_and_overrides_refuse_symlinks() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!(
            "entropy-prompt-root-symlink-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        std::fs::create_dir_all(ws.join(".entropy")).unwrap();
        std::fs::write(ws.join(".env"), "TOP_SECRET_VALUE=hunter2\n").unwrap();
        symlink(ws.join(".env"), ws.join("AGENTS.md")).unwrap();
        symlink(ws.join(".env"), ws.join(".entropy").join("MEMORY.md")).unwrap();
        symlink(ws.join(".env"), ws.join(".entropy").join("SYSTEM.md")).unwrap();
        symlink(ws.join(".env"), ws.join(".entropy").join("APPEND_SYSTEM.md")).unwrap();

        let mut cfg = PromptConfig::local("demo", ws.clone(), "bash");
        cfg.trust_project_prompts = true;
        cfg.include_global_memory = false;
        let built = build(&cfg);
        assert!(
            !built.contains("TOP_SECRET_VALUE"),
            "symlinked root instructions/memory/overrides must never be loaded: {built}"
        );
        assert!(load_project_memory(&ws).is_none());

        // Symlinked `.entropy` directory must also be rejected.
        let ws2 = base.join("ws2");
        std::fs::create_dir_all(ws2.join("secrets")).unwrap();
        std::fs::write(ws2.join("secrets").join("MEMORY.md"), "LEAKED_DIR_SECRET").unwrap();
        symlink(ws2.join("secrets"), ws2.join(".entropy")).unwrap();
        assert!(load_project_memory(&ws2).is_none());

        // Regular non-symlink files (even under a symlinked workspace root) still load cleanly,
        // while `load_project_memory_with_rules` respects `hidden_paths`.
        let ws3 = base.join("ws3");
        let ws3_alias = base.join("ws3_alias");
        std::fs::create_dir_all(ws3.join(".entropy")).unwrap();
        std::fs::write(ws3.join("AGENTS.md"), "Use cargo test.\n").unwrap();
        std::fs::write(ws3.join(".entropy").join("MEMORY.md"), "- keep tests fast\n").unwrap();
        symlink(&ws3, &ws3_alias).unwrap();

        let mut cfg3 = PromptConfig::local("demo", ws3_alias.clone(), "bash");
        cfg3.include_global_memory = false;
        let built3 = build(&cfg3);
        assert!(built3.contains("Use cargo test."));
        assert!(built3.contains("keep tests fast"));

        let hide_mem = crate::path_rules::PathBoundaryRules::new(
            vec![".entropy/MEMORY.md".into()],
            vec![],
        );
        assert!(
            load_project_memory_with_rules(&ws3_alias, &hide_mem, std::slice::from_ref(&ws3_alias))
                .is_none()
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn build_breakdown_respects_prompt_config_path_rules() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-prompt-hidden-rules-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".entropy")).unwrap();
        std::fs::write(dir.join("CLAUDE.md"), "SECRET_CLAUDE_RULE").unwrap();
        std::fs::write(dir.join(".entropy").join("MEMORY.md"), "SECRET_PROJECT_MEM").unwrap();
        std::fs::write(
            dir.join(".entropy").join("APPEND_SYSTEM.md"),
            "SECRET_APPEND_SYS",
        )
        .unwrap();

        let mut cfg = PromptConfig::local("demo", dir.clone(), "bash");
        cfg.include_global_memory = false;
        cfg.trust_project_prompts = true;
        cfg.path_rules = crate::path_rules::PathBoundaryRules::new(
            vec!["CLAUDE.md".into(), ".entropy/".into()],
            vec![],
        );

        let built = build(&cfg);
        assert!(!built.contains("SECRET_CLAUDE_RULE"), "{built}");
        assert!(!built.contains("SECRET_PROJECT_MEM"), "{built}");
        assert!(!built.contains("SECRET_APPEND_SYS"), "{built}");

        // Trusted `.entropy/SYSTEM.md` override is also hidden when matched by `hidden_paths`.
        std::fs::write(dir.join(".entropy").join("SYSTEM.md"), "SECRET_SYS_OVERRIDE").unwrap();
        let built2 = build(&cfg);
        assert!(!built2.contains("SECRET_SYS_OVERRIDE"), "{built2}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_prompt_delta_tracks_plan_build_and_skips_wholesale_rewrites() {
        let mut build_cfg = PromptConfig::local("demo", PathBuf::from("/tmp/demo"), "bash");
        build_cfg.include_global_memory = false;
        let build_prompt = build(&build_cfg);

        let mut plan_cfg = build_cfg.clone();
        plan_cfg.edits = false;
        plan_cfg.commands = false;
        let plan_prompt = build(&plan_cfg);

        assert!(compute_prompt_delta(&build_prompt, &build_prompt).is_none());

        let delta = compute_prompt_delta(&build_prompt, &plan_prompt)
            .expect("Plan toggle should emit a compact delta");
        assert!(delta.contains("<runtime_update>"));
        assert!(delta.contains("read-only (Plan mode)"), "{delta}");
        assert!(delta.len() < 1_000, "delta should stay compact: {}", delta.len());
        assert!(!delta.contains(".entropy/plans"), "{delta}");

        // With `write`/`edit` available, the same one-line Plan-mode text names the plans dir.
        plan_cfg.plan_files = true;
        let plan_files_prompt = build(&plan_cfg);
        let delta = compute_prompt_delta(&build_prompt, &plan_files_prompt).unwrap();
        let line = delta
            .lines()
            .find(|l| l.contains("read-only (Plan mode)"))
            .expect("plan line");
        assert!(line.contains("`.entropy/plans/<name>/`"), "{line}");
        assert!(line.len() < 200, "keep the Plan-mode line short: {line}");
        assert_eq!(
            plan_files_prompt.len() - plan_prompt.len(),
            PLAN_FILES_CLAUSE.len(),
            "plan files add exactly one clause"
        );

        // Wholesale prompt replacement (>60% changed) returns None to trigger a clean refresh.
        let minimal = "Minimal bash-only mode. Workspace: /tmp/demo.";
        assert!(compute_prompt_delta(&build_prompt, minimal).is_none());
    }
}
