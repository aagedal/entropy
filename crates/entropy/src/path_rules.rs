//! Deterministic workspace path-boundary rules (`hidden_paths` and `write_protected_paths`).
//!
//! Enforced uniformly across Entropy's in-process workspace tools (`read`, `glob`, `grep`,
//! `write`, `edit`, `lsp` edits, `subagent`), edit previews, and OS shell sandboxes (macOS
//! Seatbelt / Linux Bubblewrap), moving sensitive-file and test/CI protection out of advisory
//! prompt text into deterministic code.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Common sensitive workspace-relative patterns suggested for `hidden_paths` (no read or write).
pub const SUGGESTED_HIDDEN_PATHS: &[&str] = &[
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "secrets/",
];

/// Common workspace-relative patterns suggested for `write_protected_paths` (read-only).
pub const SUGGESTED_WRITE_PROTECTED_PATHS: &[&str] = &[
    "tests/",
    "test/",
    ".github/workflows/",
    "CODEOWNERS",
    "Cargo.lock",
    "package-lock.json",
];

/// Per-workspace deterministic path protection rules.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PathBoundaryRules {
    /// Workspace-relative paths or globs completely hidden from reads, listings, searches, and
    /// writes (e.g. `.env`, `.env.*`, `*.pem`, `secrets/`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hidden_paths: Vec<String>,
    /// Workspace-relative paths or globs kept strictly read-only (e.g. `tests/`,
    /// `.github/workflows/`, `CODEOWNERS`, lockfiles).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub write_protected_paths: Vec<String>,
}

impl PathBoundaryRules {
    /// Constructs normalized, deduplicated path boundary rules.
    pub fn new(
        hidden_paths: impl IntoIterator<Item = String>,
        write_protected_paths: impl IntoIterator<Item = String>,
    ) -> Self {
        let mut out = Self::default();
        for raw in hidden_paths {
            if let Some(norm) = normalize_path_rule(&raw)
                && !out.hidden_paths.contains(&norm)
            {
                out.hidden_paths.push(norm);
            }
        }
        for raw in write_protected_paths {
            if let Some(norm) = normalize_path_rule(&raw)
                && !out.write_protected_paths.contains(&norm)
            {
                out.write_protected_paths.push(norm);
            }
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.hidden_paths.is_empty() && self.write_protected_paths.is_empty()
    }

    pub fn merge(&mut self, other: Self) {
        for raw in other.hidden_paths {
            if let Some(norm) = normalize_path_rule(&raw)
                && !self.hidden_paths.contains(&norm)
            {
                self.hidden_paths.push(norm);
            }
        }
        for raw in other.write_protected_paths {
            if let Some(norm) = normalize_path_rule(&raw)
                && !self.write_protected_paths.contains(&norm)
            {
                self.write_protected_paths.push(norm);
            }
        }
    }

    /// Returns the first matching `hidden_paths` rule for `path` relative to any root in `roots`.
    pub fn matching_hidden_rule(&self, path: &Path, roots: &[PathBuf]) -> Option<&str> {
        if self.hidden_paths.is_empty() {
            return None;
        }
        matching_rule_for_roots(path, roots, &self.hidden_paths)
    }

    /// Returns the first matching rule preventing writes to `path` (`hidden_paths` take precedence,
    /// followed by `write_protected_paths`).
    pub fn matching_write_protected_rule(&self, path: &Path, roots: &[PathBuf]) -> Option<&str> {
        if let Some(rule) = self.matching_hidden_rule(path, roots) {
            return Some(rule);
        }
        if self.write_protected_paths.is_empty() {
            return None;
        }
        matching_rule_for_roots(path, roots, &self.write_protected_paths)
    }

    /// Returns `true` when `path` is hidden under any root in `roots`.
    pub fn is_hidden(&self, path: &Path, roots: &[PathBuf]) -> bool {
        self.matching_hidden_rule(path, roots).is_some()
    }

    /// Allocation-free variant of [`Self::is_hidden`] accepting any slice of root references.
    pub(crate) fn is_hidden_for_paths<P: AsRef<Path>>(&self, path: &Path, roots: &[P]) -> bool {
        if self.hidden_paths.is_empty() {
            return false;
        }
        matching_rule_for_roots(path, roots, &self.hidden_paths).is_some()
    }

    /// Returns the first directory-scoped `hidden_paths` rule (trailing `/` or `/**`) matching
    /// `path` relative to any root in `roots`, ignoring file-only globs such as `*.local`.
    pub(crate) fn matching_hidden_dir_rule(&self, path: &Path, roots: &[PathBuf]) -> Option<&str> {
        if self.hidden_paths.is_empty() {
            return None;
        }
        for root in roots {
            if let Some(rel_posix) = strip_prefix_posix_fs(path, root) {
                for rule in &self.hidden_paths {
                    let norm_cow: std::borrow::Cow<'_, str> = if is_already_normalized_rule(rule) {
                        std::borrow::Cow::Borrowed(rule)
                    } else if let Some(n) = normalize_path_rule(rule) {
                        std::borrow::Cow::Owned(n)
                    } else {
                        continue;
                    };
                    let norm = norm_cow.as_ref();
                    if norm.ends_with('/') {
                        if path_matches_rule(&rel_posix, norm) {
                            return Some(rule.as_str());
                        }
                    } else if let Some(prefix) = norm.strip_suffix("/**") {
                        let rel_trimmed = rel_posix.trim_matches('/');
                        if !rel_trimmed.is_empty()
                            && (glob_match_ci(prefix, rel_trimmed)
                                || glob_match_ci(norm, rel_trimmed))
                        {
                            return Some(rule.as_str());
                        }
                    }
                }
            }
        }
        None
    }

    /// Returns `true` when `path` is a directory whose entire subtree is hidden by a directory-scoped
    /// rule (trailing `/` or `/**`), so directory walkers can safely prune it without hiding
    /// non-matching files inside a directory whose own name happens to match a file glob like `*.local`.
    pub(crate) fn is_hidden_dir(&self, path: &Path, roots: &[PathBuf]) -> bool {
        self.matching_hidden_dir_rule(path, roots).is_some()
    }
}

/// Lexically normalizes `.` and `..` components without following symlinks, so path-boundary
/// checks can inspect both the symlink path itself and its canonical resolved target.
pub(crate) fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    let mut has_root = false;
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::RootDir | Component::Prefix(_) => {
                has_root = true;
                out.push(comp);
            }
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !has_root {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Normalizes a workspace-relative path or glob rule (e.g. `.env.*`, `tests/`, `.github/workflows/`).
/// Rejects empty rules, control characters, and parent-directory (`..`) traversal segments.
pub fn normalize_path_rule(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return None;
    }
    let normalized = trimmed.replace('\\', "/");
    let had_trailing_slash = normalized.ends_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in normalized.split('/') {
        match seg {
            "" | "." => continue,
            ".." => return None,
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        return None;
    }
    let mut out = parts.join("/");
    if had_trailing_slash && !out.ends_with('/') {
        out.push('/');
    }
    Some(out)
}

/// Iterative $O(|p| \cdot |t|)$ case-insensitive glob matcher supporting `*` (non-`/`),
/// `**` (any chars including `/`), `**/` (zero or more directory prefixes), and `?` (single non-`/`).
pub fn glob_match_ci(pattern: &str, text: &str) -> bool {
    // Zero-allocation fast path for literal rules without glob metacharacters.
    if !pattern.contains(['*', '?']) {
        return pattern.eq_ignore_ascii_case(text);
    }
    // Zero-allocation fast path for single-`*` patterns (e.g. `*.pem`, `.env.*`, `src/*.rs`)
    // where `*` matches zero or more non-`/` characters.
    if !pattern.contains('?')
        && let Some((prefix, suffix)) = pattern.split_once('*')
        && !suffix.contains('*')
    {
        if text.len() < prefix.len().saturating_add(suffix.len()) {
            return false;
        }
        let suffix_start = text.len() - suffix.len();
        if !text.is_char_boundary(prefix.len()) || !text.is_char_boundary(suffix_start) {
            return false;
        }
        return text[..prefix.len()].eq_ignore_ascii_case(prefix)
            && text[suffix_start..].eq_ignore_ascii_case(suffix)
            && !text[prefix.len()..suffix_start].contains('/');
    }

    // Stack-allocated fast path for patterns up to 64 chars (avoids 5 heap allocations per check).
    const STACK_CAP: usize = 64;
    let mut stack_p = ['\0'; STACK_CAP];
    let mut pn = 0usize;
    let mut overflow = false;
    for c in pattern.chars() {
        if pn < STACK_CAP {
            stack_p[pn] = c.to_ascii_lowercase();
            pn += 1;
        } else {
            overflow = true;
            break;
        }
    }
    if !overflow {
        let p = &stack_p[..pn];
        let mut dp = [false; STACK_CAP + 1];
        let mut entered = [false; STACK_CAP + 1];
        let mut next = [false; STACK_CAP + 1];
        let mut next_entered = [false; STACK_CAP + 1];
        return glob_match_dp(
            p,
            text,
            &mut dp[..=pn],
            &mut entered[..=pn],
            &mut next[..=pn],
            &mut next_entered[..=pn],
        );
    }

    let p: Vec<char> = pattern.chars().map(|c| c.to_ascii_lowercase()).collect();
    let pn = p.len();
    let mut dp = vec![false; pn + 1];
    let mut entered = vec![false; pn + 1];
    let mut next = vec![false; pn + 1];
    let mut next_entered = vec![false; pn + 1];
    glob_match_dp(&p, text, &mut dp, &mut entered, &mut next, &mut next_entered)
}

fn glob_match_dp<'a>(
    p: &[char],
    text: &str,
    mut dp: &'a mut [bool],
    entered: &mut [bool],
    mut next: &'a mut [bool],
    next_entered: &mut [bool],
) -> bool {
    let pn = p.len();
    dp[0] = true;
    entered[0] = true;
    // Propagate zero-width wildcard transitions at `ti = 0`.
    propagate_zero_width(p, dp, entered);

    for raw_tc in text.chars() {
        let tc = raw_tc.to_ascii_lowercase();
        next.fill(false);
        next_entered.fill(false);
        for pi in 0..pn {
            if !dp[pi] {
                continue;
            }
            if p[pi] == '*' {
                if pi + 1 < pn && p[pi + 1] == '*' {
                    // `**` consumes any char (including `/`) and stays at `pi`.
                    // Do not mark `next_entered[pi]`: once `**` consumes characters, `**/`
                    // must match an actual `/` rather than skipping `/` mid-filename.
                    next[pi] = true;
                } else if tc != '/' {
                    // Single `*` consumes any non-`/` char and stays at `pi`.
                    next[pi] = true;
                }
            } else if (p[pi] == '?' && tc != '/') || p[pi] == tc {
                next[pi + 1] = true;
                next_entered[pi + 1] = true;
            }
        }
        propagate_zero_width(p, next, next_entered);
        std::mem::swap(&mut dp, &mut next);
    }

    dp[pn]
}

fn propagate_zero_width(p: &[char], dp: &mut [bool], entered: &mut [bool]) {
    let pn = p.len();
    for pi in 0..pn {
        if !dp[pi] {
            continue;
        }
        if p[pi] == '*' {
            if pi + 1 < pn && p[pi + 1] == '*' {
                let mut after = pi + 2;
                while after < pn && p[after] == '*' {
                    after += 1;
                }
                dp[after] = true;
                // `**/` can match zero directory segments only at a segment boundary
                // (`pi == 0` or preceded by `/`) when freshly entered (before `**` consumes chars).
                if entered[pi]
                    && (pi == 0 || p[pi - 1] == '/')
                    && after < pn
                    && p[after] == '/'
                {
                    dp[after + 1] = true;
                    entered[after + 1] = true;
                }
            } else {
                dp[pi + 1] = true;
                if entered[pi] {
                    entered[pi + 1] = true;
                }
            }
        }
    }
}

fn is_already_normalized_rule(rule: &str) -> bool {
    !rule.is_empty()
        && rule == rule.trim()
        && !rule.chars().any(char::is_control)
        && !rule.starts_with('/')
        && !rule.starts_with("./")
        && !rule.contains('\\')
        && !rule.contains("//")
        && !rule.split('/').any(|s| s == "." || s == "..")
}

/// Checks whether a normalized workspace-relative POSIX path (`rel_posix`, e.g. `src/.env.local`
/// or `tests/unit.rs`) matches a normalized `rule`.
pub fn path_matches_rule(rel_posix: &str, rule: &str) -> bool {
    let norm_cow: std::borrow::Cow<'_, str> = if is_already_normalized_rule(rule) {
        std::borrow::Cow::Borrowed(rule)
    } else {
        let Some(norm) = normalize_path_rule(rule) else {
            return false;
        };
        std::borrow::Cow::Owned(norm)
    };
    let norm_rule = norm_cow.as_ref();
    let rel = rel_posix.trim_matches('/');
    if rel.is_empty() {
        return false;
    }

    if let Some(dir_rule) = norm_rule.strip_suffix('/') {
        let has_slash = dir_rule.contains('/');
        let has_glob = dir_rule.contains(['*', '?']);
        if !has_slash && !has_glob {
            // Simple directory name like `secrets/` or `tests/`: match at root or nested segment.
            return rel.split('/').any(|seg| seg.eq_ignore_ascii_case(dir_rule));
        }
        if !has_glob {
            // Literal multi-segment dir prefix (e.g. `.github/workflows/`): zero-alloc prefix match.
            return rel.eq_ignore_ascii_case(dir_rule)
                || (rel.len() > dir_rule.len()
                    && rel.is_char_boundary(dir_rule.len())
                    && rel[..dir_rule.len()].eq_ignore_ascii_case(dir_rule)
                    && rel.as_bytes()[dir_rule.len()] == b'/');
        }
        // Root-anchored directory glob (e.g. `crates/*/secrets/`).
        if glob_match_ci(dir_rule, rel) {
            return true;
        }
        let prefix_glob = format!("{dir_rule}/**");
        return glob_match_ci(&prefix_glob, rel);
    }

    // Recursive directory rules ending in `/**` (e.g. `secrets/**`, `tests/**`, `**/secrets/**`)
    // match both the directory itself and any descendant, keeping Linux Bubblewrap/Landlock and
    // git status filtering consistent with `matching_hidden_dir_rule` and macOS Seatbelt.
    if let Some(prefix) = norm_rule.strip_suffix("/**") {
        return glob_match_ci(prefix, rel) || glob_match_ci(norm_rule, rel);
    }

    // File / glob rule without `/`: matches full relative path OR any basename segment (e.g.
    // `.env`, `.env.*`, `*.pem`, `CODEOWNERS` match both at root and inside subdirectories).
    if !norm_rule.contains('/') {
        if glob_match_ci(norm_rule, rel) {
            return true;
        }
        if let Some(base) = rel.rsplit('/').next()
            && base.len() < rel.len()
            && glob_match_ci(norm_rule, base)
        {
            return true;
        }
        return false;
    }

    glob_match_ci(norm_rule, rel)
}

/// Returns `true` when `rel_posix` matches an **exact** strict ancestor directory of a
/// multi-segment `rule` (e.g. `.github` for `.github/workflows/`, `a` or `a/b` for `a/b/c/`,
/// `packages` or `packages/*` for `packages/*/workflows/`), mirroring macOS Seatbelt's
/// `file-write-unlink` ancestor protection.
///
/// Sibling paths inside the ancestor directory (e.g. `.github/ISSUE_TEMPLATE.md`) return `false`.
pub fn path_matches_strict_ancestor_of_rule(rel_posix: &str, rule: &str) -> bool {
    let norm_cow: std::borrow::Cow<'_, str> = if is_already_normalized_rule(rule) {
        std::borrow::Cow::Borrowed(rule)
    } else {
        let Some(norm) = normalize_path_rule(rule) else {
            return false;
        };
        std::borrow::Cow::Owned(norm)
    };
    let norm_rule = norm_cow.as_ref();
    let rel = rel_posix.trim_matches('/');
    if rel.is_empty() {
        return false;
    }
    let trimmed = norm_rule.trim_matches('/');
    let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() <= 1 {
        return false;
    }
    let mut prefix = String::new();
    for seg in &segs[..segs.len() - 1] {
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(seg);
        if *seg == "**" {
            continue;
        }
        if glob_match_ci(&prefix, rel) {
            return true;
        }
    }
    false
}

/// Strips `root` from `path` using filesystem-appropriate prefix comparison (case-insensitive on
/// macOS/Windows, and treating macOS `/private/{tmp,var,etc}` and `/{tmp,var,etc}` as equivalent)
/// and returns the resulting relative path with POSIX `/` separators.
pub(crate) fn strip_prefix_posix_fs<'a>(
    path: &'a Path,
    root: &Path,
) -> Option<std::borrow::Cow<'a, str>> {
    if let Ok(rel) = path.strip_prefix(root) {
        if let Some(s) = rel.to_str()
            && !s.contains('\\')
        {
            return Some(std::borrow::Cow::Borrowed(s));
        }
        let rel_lossy = rel.to_string_lossy();
        return Some(std::borrow::Cow::Owned(if rel_lossy.contains('\\') {
            rel_lossy.replace('\\', "/")
        } else {
            rel_lossy.into_owned()
        }));
    }
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        if let Some(rel) = strip_prefix_components_ci(path, root) {
            return Some(std::borrow::Cow::Owned(rel));
        }
        #[cfg(target_os = "macos")]
        {
            if let Some(alt_root) = macos_private_alias(root)
                && let Some(rel) = strip_prefix_components_ci(path, &alt_root)
            {
                return Some(std::borrow::Cow::Owned(rel));
            }
            if let Some(alt_path) = macos_private_alias(path)
                && let Some(rel) = strip_prefix_components_ci(&alt_path, root)
            {
                return Some(std::borrow::Cow::Owned(rel));
            }
        }
    }
    None
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn strip_prefix_components_ci(path: &Path, root: &Path) -> Option<String> {
    use std::path::Component;
    let mut path_it = path.components();
    for root_comp in root.components() {
        let path_comp = path_it.next()?;
        let eq = match (path_comp, root_comp) {
            (Component::Normal(a), Component::Normal(b)) => a
                .to_string_lossy()
                .eq_ignore_ascii_case(&b.to_string_lossy()),
            (Component::Prefix(a), Component::Prefix(b)) => a
                .as_os_str()
                .to_string_lossy()
                .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy()),
            (a, b) => a == b,
        };
        if !eq {
            return None;
        }
    }
    let rel: PathBuf = path_it.collect();
    let rel_lossy = rel.to_string_lossy();
    Some(if rel_lossy.contains('\\') {
        rel_lossy.replace('\\', "/")
    } else {
        rel_lossy.into_owned()
    })
}

#[cfg(target_os = "macos")]
fn macos_private_alias(path: &Path) -> Option<PathBuf> {
    use std::path::Component;
    let mut comps = path.components();
    if comps.next() != Some(Component::RootDir) {
        return None;
    }
    let Component::Normal(first) = comps.next()? else {
        return None;
    };
    let first_s = first.to_string_lossy();
    if first_s.eq_ignore_ascii_case("private") {
        let Component::Normal(second) = comps.next()? else {
            return None;
        };
        let second_s = second.to_string_lossy();
        if second_s.eq_ignore_ascii_case("tmp")
            || second_s.eq_ignore_ascii_case("var")
            || second_s.eq_ignore_ascii_case("etc")
        {
            let mut out = PathBuf::from("/");
            out.push(second);
            out.extend(comps);
            return Some(out);
        }
        return None;
    }
    if first_s.eq_ignore_ascii_case("tmp")
        || first_s.eq_ignore_ascii_case("var")
        || first_s.eq_ignore_ascii_case("etc")
    {
        let mut out = PathBuf::from("/private");
        out.push(first);
        out.extend(comps);
        return Some(out);
    }
    None
}

fn matching_rule_for_roots<'a, P: AsRef<Path>>(
    path: &Path,
    roots: &[P],
    rules: &'a [String],
) -> Option<&'a str> {
    if rules.is_empty() {
        return None;
    }
    for root in roots {
        if let Some(rel_posix) = strip_prefix_posix_fs(path, root.as_ref()) {
            for rule in rules {
                if path_matches_rule(&rel_posix, rule) {
                    return Some(rule.as_str());
                }
            }
        }
    }
    None
}

/// Converts a workspace-relative path/glob rule under `root_posix` into an APFS-safe
/// case-insensitive POSIX ERE regex suitable for macOS Seatbelt `(regex #"...")`.
pub(crate) fn seatbelt_regex_for_rule(root_posix: &str, rule: &str) -> Option<String> {
    let norm = normalize_path_rule(rule)?;
    let root = root_posix.trim_end_matches('/');
    let root_re = literal_to_ci_ere(root);
    let body = if let Some(dir_rule) = norm.strip_suffix('/') {
        let dir_re = glob_to_ci_ere(dir_rule);
        if !dir_rule.contains('/') && !dir_rule.contains(['*', '?']) {
            format!("^({root_re})(/.*)?/{dir_re}(/.*)?$")
        } else {
            format!("^{root_re}/{dir_re}(/.*)?$")
        }
    } else if norm == "**" {
        format!("^{root_re}(/.*)?$")
    } else if let Some(prefix) = norm.strip_suffix("/**") {
        // Match both the directory itself (`<ws>/<prefix>`) and its descendants (`<ws>/<prefix>/...`),
        // symmetric with `PathBoundaryRules::is_hidden_dir` and trailing-`/` directory rules.
        let prefix_re = glob_to_ci_ere(prefix);
        format!("^{root_re}/{prefix_re}(/.*)?$")
    } else if !norm.contains('/') {
        let base_re = glob_to_ci_ere(&norm);
        format!("^{root_re}(/.*)?/{base_re}$")
    } else {
        let full_re = glob_to_ci_ere(&norm);
        format!("^{root_re}/{full_re}$")
    };
    Some(body)
}

/// Converts a literal workspace-relative subpath (`rel_posix`, e.g. `.github`) under `root_posix`
/// into an APFS-safe case-insensitive POSIX ERE regex matching that exact path.
pub(crate) fn seatbelt_exact_ci_regex(root_posix: &str, rel_posix: &str) -> String {
    let root = root_posix.trim_end_matches('/');
    let root_re = literal_to_ci_ere(root);
    let rel_re = literal_to_ci_ere(rel_posix);
    format!("^{root_re}/{rel_re}$")
}

/// Converts a workspace-relative ancestor glob prefix (`rel_glob`, e.g. `crates/*`) under
/// `root_posix` into an APFS-safe case-insensitive POSIX ERE regex matching that exact ancestor.
pub(crate) fn seatbelt_glob_exact_ci_regex(root_posix: &str, rel_glob: &str) -> String {
    let root = root_posix.trim_end_matches('/');
    let root_re = literal_to_ci_ere(root);
    let rel_re = glob_to_ci_ere(rel_glob);
    format!("^{root_re}/{rel_re}$")
}

/// Converts an absolute path (`abs_posix`, e.g. `/Users/alice/go/src/repo`) into an APFS-safe
/// case-insensitive POSIX ERE regex matching that exact path.
pub(crate) fn seatbelt_abs_exact_ci_regex(abs_posix: &str) -> String {
    let trimmed = abs_posix.trim_end_matches('/');
    let re = literal_to_ci_ere(trimmed);
    format!("^{re}$")
}

/// Converts an absolute path (`abs_posix`, e.g. `/Users/alice/.cargo/credentials.toml`) into an
/// APFS-safe case-insensitive POSIX ERE regex matching both the path and any descendants.
pub(crate) fn seatbelt_abs_subpath_ci_regex(abs_posix: &str) -> String {
    let trimmed = abs_posix.trim_end_matches('/');
    let re = literal_to_ci_ere(trimmed);
    format!("^{re}(/.*)?$")
}

/// Converts a literal path segment/prefix into an APFS-safe case-insensitive POSIX ERE,
/// escaping all regex metacharacters (including `*` and `?`) and matching ASCII letters
/// case-insensitively (`[aA]`).
fn literal_to_ci_ere(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() * 2);
    for ch in raw.chars() {
        if ch.is_ascii_alphabetic() {
            out.push('[');
            out.push(ch.to_ascii_lowercase());
            out.push(ch.to_ascii_uppercase());
            out.push(']');
        } else {
            match ch {
                '.' | '^' | '$' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|'
                | '\\' => {
                    out.push('\\');
                    out.push(ch);
                }
                _ => out.push(ch),
            }
        }
    }
    out
}

fn glob_to_ci_ere(glob: &str) -> String {
    let chars: Vec<char> = glob.chars().collect();
    let mut out = String::with_capacity(glob.len() * 2);
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '*' {
            if i + 1 < chars.len() && chars[i + 1] == '*' {
                let start = i;
                while i < chars.len() && chars[i] == '*' {
                    i += 1;
                }
                if (start == 0 || chars[start - 1] == '/') && i < chars.len() && chars[i] == '/' {
                    out.push_str("(.*/)?");
                    i += 1;
                } else {
                    out.push_str(".*");
                }
            } else {
                out.push_str("[^/]*");
                i += 1;
            }
            continue;
        }
        if ch == '?' {
            out.push_str("[^/]");
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() {
            let lo = ch.to_ascii_lowercase();
            let up = ch.to_ascii_uppercase();
            out.push('[');
            out.push(lo);
            out.push(up);
            out.push(']');
        } else {
            match ch {
                '.' | '^' | '$' | '+' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\' => {
                    out.push('\\');
                    out.push(ch);
                }
                _ => out.push(ch),
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_and_matches_hidden_and_protected_rules() {
        assert_eq!(normalize_path_rule("  .env.*  "), Some(".env.*".into()));
        assert_eq!(normalize_path_rule("./tests\\"), Some("tests/".into()));
        assert_eq!(normalize_path_rule("../etc/passwd"), None);
        assert_eq!(normalize_path_rule("a\0b"), None);

        assert!(path_matches_rule(".env", ".env"));
        assert!(path_matches_rule("apps/web/.env", ".env"));
        assert!(path_matches_rule("apps/web/.ENV.local", ".env.*"));
        assert!(!path_matches_rule("src/environment.rs", ".env.*"));

        assert!(path_matches_rule("certs/server.pem", "*.pem"));
        assert!(path_matches_rule("secrets/prod.json", "secrets/"));
        assert!(path_matches_rule("nested/secrets/api.key", "secrets/"));
        assert!(path_matches_rule(".github/workflows/ci.yml", ".github/workflows/"));
        assert!(!path_matches_rule("docs/.github/workflows/ci.yml", ".github/workflows/"));
        assert!(path_matches_rule("tests/unit/parser.rs", "tests/"));
    }

    #[test]
    fn glob_match_ci_handles_pathological_stars_in_polynomial_time() {
        let pattern = "*".repeat(40) + "a";
        let text = "b".repeat(80);
        assert!(!glob_match_ci(&pattern, &text));
        assert!(glob_match_ci("a/**/b/*.rs", "a/b/main.rs"));
        assert!(glob_match_ci("a/**/b/*.rs", "a/x/y/b/main.rs"));
        assert!(glob_match_ci("**/secrets", "secrets"));
        assert!(glob_match_ci("**/secrets", "nested/secrets"));
        assert!(!glob_match_ci("**/secrets", "mysecrets"));
        assert!(!glob_match_ci("a/**/b", "a/xb"));
        assert!(!glob_match_ci("**/.env", "src/not.env"));
        assert!(!glob_match_ci("**/tests/**", "src/mytests/foo.rs"));
        assert!(glob_match_ci("a/**/**/b", "a/b"));
        assert!(glob_match_ci("a/**/**/b", "a/x/b"));
    }

    #[test]
    fn rules_match_against_workspace_roots() {
        let root = PathBuf::from("/tmp/repo");
        let rules = PathBoundaryRules::new(
            vec![".env".into(), ".env.*".into(), "secrets/".into()],
            vec!["tests/".into(), "CODEOWNERS".into()],
        );
        assert_eq!(
            rules.matching_hidden_rule(&root.join(".env.local"), std::slice::from_ref(&root)),
            Some(".env.*")
        );
        assert_eq!(
            rules.matching_write_protected_rule(
                &root.join(".env.local"),
                std::slice::from_ref(&root)
            ),
            Some(".env.*")
        );
        assert_eq!(
            rules.matching_hidden_rule(&root.join("tests/mod.rs"), std::slice::from_ref(&root)),
            None
        );
        assert_eq!(
            rules.matching_write_protected_rule(
                &root.join("tests/mod.rs"),
                std::slice::from_ref(&root)
            ),
            Some("tests/")
        );
        assert_eq!(
            rules.matching_write_protected_rule(
                &root.join("src/lib.rs"),
                std::slice::from_ref(&root)
            ),
            None
        );
    }

    #[test]
    fn seatbelt_regex_compiles_for_hidden_and_protected_patterns() {
        let r1 = seatbelt_regex_for_rule("/Users/first.last/proj", ".env.*").unwrap();
        let r2 = seatbelt_regex_for_rule("/Users/first.last/proj", ".github/workflows/").unwrap();
        let r3 = seatbelt_regex_for_rule("/Users/first.last/proj", "secrets/").unwrap();
        assert!(r1.contains("\\.[eE][nN][vV]\\.[^/]*$"), "{r1}");
        assert!(r1.contains("[fF][iI][rR][sS][tT]\\.[lL][aA][sS][tT]"), "{r1}");
        assert!(r2.contains("\\.[gG][iI][tT][hH][uU][bB]"), "{r2}");
        assert!(r3.contains("[sS][eE][cC][rR][eE][tT][sS]"), "{r3}");
        // Non-segment `a**/b` must require `/` rather than matching `ab`.
        let r4 = seatbelt_regex_for_rule("/tmp/ws", "a**/b").unwrap();
        assert!(r4.contains("[aA].*/[bB]$"), "{r4}");
    }

    #[test]
    fn path_matches_rule_rejects_embedded_control_characters() {
        assert!(!path_matches_rule("a\0b", "a\0b"));
        assert!(!path_matches_rule("a\nb", "a\nb"));
        assert!(!path_matches_rule("a\tb", "a\tb"));
    }

    #[test]
    fn is_hidden_dir_keeps_root_anchored_globstar_rules_anchored() {
        let root = PathBuf::from("/workspace");
        let rules = PathBoundaryRules::new(vec!["secrets/**".into()], vec![]);
        let roots = std::slice::from_ref(&root);
        assert!(rules.is_hidden_dir(&root.join("secrets"), roots));
        assert!(rules.is_hidden_dir(&root.join("secrets/nested"), roots));
        assert!(
            !rules.is_hidden_dir(&root.join("nested/secrets"), roots),
            "root-anchored `secrets/**` must not prune `nested/secrets`"
        );
    }

    #[cfg(any(target_os = "macos", target_os = "windows"))]
    #[test]
    fn path_rules_strip_prefix_handles_case_and_macos_private_aliases() {
        let root = PathBuf::from("/Users/Alice/Proj");
        let rules = PathBoundaryRules::new(vec!["secrets/".into()], vec!["tests/".into()]);
        let roots = std::slice::from_ref(&root);
        assert_eq!(
            rules.matching_hidden_rule(Path::new("/users/alice/proj/secrets/key.pem"), roots),
            Some("secrets/")
        );
        assert_eq!(
            rules.matching_write_protected_rule(
                Path::new("/USERS/ALICE/PROJ/tests/unit.rs"),
                roots
            ),
            Some("tests/")
        );
        assert!(rules.is_hidden_dir(Path::new("/users/alice/proj/secrets"), roots));

        #[cfg(target_os = "macos")]
        {
            let tmp_root = PathBuf::from("/private/tmp/ws");
            let tmp_roots = std::slice::from_ref(&tmp_root);
            assert_eq!(
                rules.matching_hidden_rule(Path::new("/tmp/ws/secrets/token"), tmp_roots),
                Some("secrets/")
            );
            assert!(rules.is_hidden_dir(Path::new("/tmp/ws/secrets"), tmp_roots));
        }
    }

    #[test]
    fn seatbelt_regex_covers_directory_itself_for_globstar_rules_and_fast_globs_match() {
        let re = seatbelt_regex_for_rule("/tmp/ws", "secrets/**").expect("regex");
        let compiled = regex::Regex::new(&re).expect("valid ERE");
        assert!(
            compiled.is_match("/tmp/ws/secrets"),
            "`secrets/**` Seatbelt regex must also deny reading/statting `<ws>/secrets` itself: {re}"
        );
        assert!(compiled.is_match("/tmp/ws/secrets/key.pem"));
        assert!(!compiled.is_match("/tmp/ws/secrets_public/key.pem"));

        // Verify zero-alloc single-`*` and stack-DP glob fast paths match expected cases.
        assert!(glob_match_ci("*.pem", "CERT.PEM"));
        assert!(!glob_match_ci("*.pem", "dir/cert.pem"));
        assert!(glob_match_ci(".env.*", ".ENV.local"));
        assert!(glob_match_ci("src/*.rs", "src/main.rs"));
        assert!(!glob_match_ci("src/*.rs", "src/sub/main.rs"));
        assert!(glob_match_ci("crates/**/secrets/*.key", "crates/a/b/secrets/x.key"));
        assert!(glob_match_ci("crates/**/secrets/*.key", "crates/secrets/x.key"));
        // Long >64-char glob exercises heap fallback cleanly.
        let long_pat = format!("{}/**/*.txt", "a".repeat(70));
        let long_txt = format!("{}/sub/file.txt", "a".repeat(70));
        assert!(glob_match_ci(&long_pat, &long_txt));

        // `/**` rules match both the directory itself and descendants while remaining root-anchored.
        assert!(path_matches_rule("secrets", "secrets/**"));
        assert!(path_matches_rule("secrets/key.pem", "secrets/**"));
        assert!(!path_matches_rule("secrets_public", "secrets/**"));
        assert!(!path_matches_rule("nested/secrets", "secrets/**"));

        // `lexical_normalize` drops `..` immediately after root (`/.. == /`) while preserving
        // leading `..` on relative paths.
        assert_eq!(
            lexical_normalize(Path::new("/../tmp/ws/config/secret_link")),
            PathBuf::from("/tmp/ws/config/secret_link")
        );
        assert_eq!(
            lexical_normalize(Path::new("/a/../../tmp/ws/config/secret_link")),
            PathBuf::from("/tmp/ws/config/secret_link")
        );
        assert_eq!(
            lexical_normalize(Path::new("../rel/a/../b")),
            PathBuf::from("../rel/b")
        );
        assert!(path_matches_rule("nested/secrets", "**/secrets/**"));
        assert!(path_matches_rule("nested/secrets/k", "**/secrets/**"));
        assert!(path_matches_rule("tests", "tests/**"));
    }
}
