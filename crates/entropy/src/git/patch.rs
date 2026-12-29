use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, bail};

use super::cmd::{MAX_GIT_OUTPUT_BYTES, run_cmd, run_cmd_with_stdin};
use super::worktree::repo_root_for;

/// Validates and applies a unified diff patch file to the repository at `root` via `git apply`.
///
/// Runs `git apply --check` first so conflicting patches fail cleanly without modifying files.
pub async fn apply_patch_file(root: &Path, patch_path: &Path) -> anyhow::Result<String> {
    apply_patch_file_with_options(root, patch_path, false).await
}

fn is_git_symlink_mode_token(token: &str) -> bool {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return true;
    }
    match u32::from_str_radix(trimmed, 8) {
        Ok(mode) => (mode & 0o170000) == 0o120000,
        Err(_) => true,
    }
}

/// Returns `true` when `patch_text` contains any git extended-header entry touching a symlink
/// (`S_ISLNK`, octal `0120000` file-type bits), ignoring diff hunk body lines (`+`/`-`/` `).
pub fn patch_contains_symlink_entries(patch_text: &str) -> bool {
    let mut in_header = false;
    for raw_line in patch_text.lines() {
        let line = raw_line.trim_end_matches(['\r', ' ', '\t']);
        if line.starts_with("diff --git ") {
            in_header = true;
            continue;
        }
        if !in_header {
            continue;
        }
        if line.starts_with("@@ ")
            || line == "GIT binary patch"
            || line.starts_with("Binary files ")
        {
            in_header = false;
            continue;
        }
        for prefix in [
            "new file mode ",
            "new mode ",
            "old mode ",
            "deleted file mode ",
        ] {
            if let Some(mode_tok) = line.strip_prefix(prefix)
                && is_git_symlink_mode_token(mode_tok)
            {
                return true;
            }
        }
        if let Some(rest) = line.strip_prefix("index ")
            && let Some(mode_tok) = rest.split_whitespace().nth(1)
            && is_git_symlink_mode_token(mode_tok)
        {
            return true;
        }
    }
    false
}

/// Extracts file paths referenced in `diff --git` extended headers (`rename from`/`rename to`,
/// `copy from`/`copy to`, `---`/`+++`, and `diff --git` fallback) while ignoring hunk body lines.
fn collect_patch_header_paths(
    patch_text: &str,
    seen: &mut std::collections::HashSet<String>,
    out: &mut Vec<String>,
) {
    let mut in_header = false;
    let mut saw_explicit_path = false;
    let mut pending_diff_git: Option<&str> = None;

    let flush_pending = |pending: &mut Option<&str>,
                         saw_explicit: bool,
                         seen: &mut std::collections::HashSet<String>,
                         out: &mut Vec<String>| {
        if let Some(rest) = pending.take()
            && !saw_explicit
        {
            crate::subagent::parse_diff_git_header(rest, seen, out);
        }
    };

    for raw_line in patch_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_pending(&mut pending_diff_git, saw_explicit_path, seen, out);
            in_header = true;
            saw_explicit_path = false;
            pending_diff_git = Some(rest);
            continue;
        }
        if !in_header {
            continue;
        }
        if line.starts_with("@@ ")
            || line == "GIT binary patch"
            || line.starts_with("Binary files ")
        {
            flush_pending(&mut pending_diff_git, saw_explicit_path, seen, out);
            in_header = false;
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
            .or_else(|| line.strip_prefix("copy from "))
            .or_else(|| line.strip_prefix("copy to "))
        {
            let path = crate::subagent::unescape_git_diff_path(rest);
            if !path.is_empty() && path != "/dev/null" {
                saw_explicit_path = true;
                if seen.insert(path.clone()) {
                    out.push(path);
                }
            }
            continue;
        }
        if let Some((default_prefix, rest)) = line
            .strip_prefix("--- ")
            .map(|r| ("a/", r))
            .or_else(|| line.strip_prefix("+++ ").map(|r| ("b/", r)))
        {
            let path_part = rest.split('\t').next().unwrap_or(rest);
            let unescaped = crate::subagent::unescape_git_diff_path(path_part);
            let stripped = if let Some(s) = unescaped.strip_prefix(default_prefix) {
                s
            } else if pending_diff_git.is_some_and(|hdr| {
                // Support Git's `diff.mnemonicPrefix = true` single-letter prefixes (`i/`, `w/`,
                // `c/`, `o/`) when the enclosing `diff --git` header uses them.
                ["i/", "w/", "c/", "o/"].iter().any(|p| {
                    unescaped.starts_with(p)
                        && (hdr.starts_with(p)
                            || hdr.starts_with(&format!("\"{p}"))
                            || hdr.contains(&format!(" {p}"))
                            || hdr.contains(&format!(" \"{p}")))
                })
            }) {
                &unescaped[2..]
            } else {
                &unescaped
            };
            if !stripped.is_empty() && stripped != "/dev/null" {
                saw_explicit_path = true;
                if seen.insert(stripped.to_string()) {
                    out.push(stripped.to_string());
                }
            }
        }
    }
    flush_pending(&mut pending_diff_git, saw_explicit_path, seen, out);
}

/// Validates patch paths via `git apply --numstat -z` and checks whether the patch modifies any
/// path that already exists as a symlink in the working tree or git index (`120000`).
/// Returns `(touches_symlink, repo_root, validated_repo_rel_paths)`.
/// Fails closed if `git apply --numstat` cannot parse the patch.
async fn validate_patch_paths_for_symlinks(
    root: &Path,
    patch_bytes: &[u8],
) -> anyhow::Result<(bool, PathBuf, Vec<String>)> {
    // Resolve the Git repository toplevel BEFORE running `git apply --numstat -z` so patches
    // targeting paths outside a subdirectory workspace are still reported (and can be explicitly
    // rejected by containment checks instead of being silently filtered out by `git apply`).
    let base_root = repo_root_for(root)
        .await
        .unwrap_or_else(|| root.to_path_buf());
    let numstat = run_cmd_with_stdin(
        "git",
        &["apply", "--numstat", "-z", "-"],
        &base_root,
        Duration::from_secs(10),
        patch_bytes,
    )
    .await
    .context("failed to inspect patch paths for symlink validation")?;
    if !numstat.status.success() {
        let stderr = String::from_utf8_lossy(&numstat.stderr);
        bail!(
            "failed to validate patch paths (`git apply --numstat` exited {}): {}",
            numstat.status,
            stderr.trim()
        );
    }

    // `git apply --numstat -z` emits `<add>\t<del>\t<path>\0` (or for renames,
    // `<add>\t<del>\t\0<old_path>\0<new_path>\0`), EXCEPT in Git's `apply --numstat -z`
    // implementation rename/copy entries emit only `<new_path>` and omit `<old_path>`.
    let mut paths: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut push_unique = |p: String| {
        if !p.is_empty() && seen.insert(p.clone()) {
            paths.push(p);
        }
    };
    let mut fields = numstat.stdout.split(|&b| b == 0).peekable();
    while let Some(field) = fields.next() {
        if field.is_empty() {
            continue;
        }
        let s = String::from_utf8_lossy(field);
        let mut tab_parts = s.splitn(3, '\t');
        let (_add, _del, rest) = match (tab_parts.next(), tab_parts.next(), tab_parts.next()) {
            (Some(a), Some(d), Some(r)) => (a, d, r),
            _ => continue,
        };
        if rest.is_empty() {
            if let Some(old_p) = fields.next()
                && !old_p.is_empty()
            {
                push_unique(String::from_utf8_lossy(old_p).into_owned());
            }
            if let Some(new_p) = fields.next()
                && !new_p.is_empty()
            {
                push_unique(String::from_utf8_lossy(new_p).into_owned());
            }
        } else {
            push_unique(rest.to_string());
        }
    }

    // Supplement `git apply --numstat -z` by scanning patch headers (strictly outside hunk
    // bodies) so `rename from` / `copy from` source paths are always included in symlink,
    // path-rule, workspace-containment, and 3-way rollback snapshot checks.
    collect_patch_header_paths(&String::from_utf8_lossy(patch_bytes), &mut seen, &mut paths);

    if paths.is_empty() {
        return Ok((false, base_root, paths));
    }

    // `git apply --numstat -z` emits paths relative to the Git repository toplevel, not a
    // subdirectory workspace root; resolve the toplevel so both filesystem and index symlink checks
    // inspect the exact paths `git apply` will touch.
    let root_owned = base_root.clone();
    let check_paths = paths.clone();
    let has_worktree_symlink = tokio::task::spawn_blocking(move || {
        for rel in &check_paths {
            let mut cur = root_owned.clone();
            for comp in Path::new(rel).components() {
                match comp {
                    std::path::Component::CurDir => {}
                    std::path::Component::Normal(seg) => {
                        cur.push(seg);
                        if std::fs::symlink_metadata(&cur)
                            .is_ok_and(|m| m.file_type().is_symlink())
                        {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
        }
        false
    })
    .await
    .context("worktree symlink check task panicked")?;
    if has_worktree_symlink {
        return Ok((true, base_root, paths));
    }

    // Also inspect git index entries in case a tracked symlink (`120000`) was removed from disk.
    // Use `--literal-pathspecs` and chunk arguments to avoid glob interpretation and `E2BIG`.
    for chunk in paths.chunks(128) {
        let mut ls_args: Vec<&str> = Vec::with_capacity(chunk.len() + 5);
        ls_args.extend(["--literal-pathspecs", "ls-files", "-s", "-z", "--"]);
        for p in chunk {
            ls_args.push(p.as_str());
        }
        let ls = run_cmd("git", &ls_args, &base_root, Duration::from_secs(10))
            .await
            .context("failed to inspect git index for symlink validation")?;
        if !ls.status.success() {
            let stderr = String::from_utf8_lossy(&ls.stderr);
            bail!(
                "failed to inspect git index for symlink validation (`git ls-files` exited {}): {}",
                ls.status,
                stderr.trim()
            );
        }
        for rec in ls.stdout.split(|&b| b == 0) {
            if rec.is_empty() {
                continue;
            }
            let text = String::from_utf8_lossy(rec);
            if let Some(mode_tok) = text.split_whitespace().next()
                && is_git_symlink_mode_token(mode_tok)
            {
                return Ok((true, base_root, paths));
            }
        }
    }
    Ok((false, base_root, paths))
}

/// Hard size limit for patch files accepted by [`apply_patch_file_with_options`].
const MAX_PATCH_BYTES: usize = MAX_GIT_OUTPUT_BYTES;

/// Validated in-memory unified diff patch ready for TOCTOU-free application via
/// [`apply_prepared_patch`].
#[derive(Debug, Clone)]
pub struct PreparedPatch {
    patch_path: PathBuf,
    patch_bytes: Vec<u8>,
    base_root: PathBuf,
    validated_repo_rels: Vec<String>,
    workspace_rels: Vec<String>,
}

impl PreparedPatch {
    /// Authoritative workspace-relative POSIX paths touched by this patch (derived from
    /// `git apply --numstat -z`, already validated for symlinks, subdirectory containment,
    /// and any configured [`crate::path_rules::PathBoundaryRules`]).
    pub fn touched_workspace_paths(&self) -> &[String] {
        &self.workspace_rels
    }
}

/// Reads and validates a unified diff patch file once into memory:
/// - Rejects symlink patch files and enforces the hard patch size limit (`MAX_PATCH_BYTES`).
/// - Inspects authoritative touched paths via `git apply --numstat -z` and rejects symlink entries
///   (mode `120000` or existing worktree/index symlinks).
/// - Enforces subdirectory containment when `root` is a subdirectory of the Git repository.
/// - Enforces optional [`crate::path_rules::PathBoundaryRules`] (`hidden_paths` and
///   `write_protected_paths`) against every touched workspace path.
pub async fn prepare_patch_file(
    root: &Path,
    patch_path: &Path,
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
) -> anyhow::Result<PreparedPatch> {
    prepare_patch_file_with_limit(root, patch_path, path_rules, MAX_PATCH_BYTES).await
}

async fn prepare_patch_file_with_limit(
    root: &Path,
    patch_path: &Path,
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
    max_patch_bytes: usize,
) -> anyhow::Result<PreparedPatch> {
    let owned_patch = patch_path.to_path_buf();
    let patch_bytes = tokio::task::spawn_blocking(move || {
        crate::fs_util::read_bounded_bytes(&owned_patch, max_patch_bytes, true)
    })
    .await
    .context("patch file read task panicked")?
    .map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            anyhow::anyhow!("Patch file not found: {}", patch_path.display())
        } else {
            anyhow::anyhow!("failed to read patch file `{}`: {e}", patch_path.display())
        }
    })?;

    let patch_text = String::from_utf8_lossy(&patch_bytes);
    let (touches_symlink, base_root, validated_rels) =
        validate_patch_paths_for_symlinks(root, &patch_bytes).await?;
    if patch_contains_symlink_entries(&patch_text) || touches_symlink {
        bail!(
            "refusing to apply patch `{}` because it creates or modifies symlink entries (mode 120000); use `bash` if a symlink change is intended",
            patch_path.display()
        );
    }

    let ws_canon = tokio::fs::canonicalize(root)
        .await
        .unwrap_or_else(|_| root.to_path_buf());
    let base_canon = tokio::fs::canonicalize(&base_root)
        .await
        .unwrap_or_else(|_| base_root.clone());
    let ws_prefix = ws_canon
        .strip_prefix(&base_canon)
        .ok()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);

    let mut workspace_rels: Vec<String> = Vec::with_capacity(validated_rels.len());
    let mut escaped: Vec<String> = Vec::new();
    for rel in &validated_rels {
        let p = Path::new(rel);
        let mut clean = PathBuf::new();
        let mut unsafe_rel = p.is_absolute();
        for comp in p.components() {
            match comp {
                std::path::Component::CurDir => {}
                std::path::Component::Normal(seg) => clean.push(seg),
                std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_) => {
                    unsafe_rel = true;
                    break;
                }
            }
        }
        if unsafe_rel || clean.as_os_str().is_empty() {
            escaped.push(rel.clone());
            continue;
        }
        if let Some(prefix) = &ws_prefix {
            match clean.strip_prefix(prefix) {
                Ok(sub) if !sub.as_os_str().is_empty() => {
                    let norm = sub.to_string_lossy().replace('\\', "/");
                    if !workspace_rels.contains(&norm) {
                        workspace_rels.push(norm);
                    }
                }
                _ => escaped.push(rel.clone()),
            }
        } else {
            let norm = clean.to_string_lossy().replace('\\', "/");
            if !workspace_rels.contains(&norm) {
                workspace_rels.push(norm);
            }
        }
    }
    if !escaped.is_empty() {
        bail!(
            "refusing to apply patch `{}` because it modifies path(s) outside the current workspace: {}",
            patch_path.display(),
            escaped.join(", ")
        );
    }

    if let Some(rules) = path_rules
        && !rules.is_empty()
        && !workspace_rels.is_empty()
    {
        let roots = [ws_canon.clone()];
        let mut blocked_rules: Vec<String> = Vec::new();
        for rel in &workspace_rels {
            let target = ws_canon.join(rel);
            if let Some(rule) = rules.matching_write_protected_rule(&target, &roots) {
                blocked_rules.push(format!("{rel} (`{rule}`)"));
            }
        }
        if !blocked_rules.is_empty() {
            bail!(
                "refusing to apply patch `{}` because it modifies protected/hidden path(s): {}",
                patch_path.display(),
                blocked_rules.join(", ")
            );
        }
    }

    Ok(PreparedPatch {
        patch_path: patch_path.to_path_buf(),
        patch_bytes,
        base_root,
        validated_repo_rels: validated_rels,
        workspace_rels,
    })
}

/// Validates and applies a unified diff patch file to the repository at `root`.
///
/// Always tries strict `git apply --check` + `git apply` first. When `allow_three_way` is `true`
/// and strict application fails (for example when combining multiple parallel `worktree` sub-agent
/// patches touching nearby lines), falls back to `git apply --3way`.
pub async fn apply_patch_file_with_options(
    root: &Path,
    patch_path: &Path,
    allow_three_way: bool,
) -> anyhow::Result<String> {
    apply_patch_file_with_rules(root, patch_path, allow_three_way, None).await
}

/// Variant of [`apply_patch_file_with_options`] that also enforces workspace
/// [`crate::path_rules::PathBoundaryRules`] (`hidden_paths` and `write_protected_paths`) against
/// every path reported by `git apply --numstat -z`.
pub async fn apply_patch_file_with_rules(
    root: &Path,
    patch_path: &Path,
    allow_three_way: bool,
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
) -> anyhow::Result<String> {
    let prepared = prepare_patch_file(root, patch_path, path_rules).await?;
    apply_prepared_patch(root, &prepared, allow_three_way).await
}

#[cfg(test)]
pub(super) async fn apply_patch_file_with_limit(
    root: &Path,
    patch_path: &Path,
    allow_three_way: bool,
    max_patch_bytes: usize,
) -> anyhow::Result<String> {
    let prepared = prepare_patch_file_with_limit(root, patch_path, None, max_patch_bytes).await?;
    apply_prepared_patch(root, &prepared, allow_three_way).await
}

/// Checks whether an already-validated [`PreparedPatch`] applies cleanly (or via `--3way`
/// fallback when `allow_three_way` is `true`) without modifying the working tree.
pub async fn check_prepared_patch(
    root: &Path,
    prepared: &PreparedPatch,
    allow_three_way: bool,
) -> anyhow::Result<String> {
    let check = run_cmd_with_stdin(
        "git",
        &["apply", "--check", "-"],
        root,
        Duration::from_secs(15),
        &prepared.patch_bytes,
    )
    .await?;
    let files = if prepared.validated_repo_rels.is_empty() {
        "0 files".to_string()
    } else {
        prepared.validated_repo_rels.join(", ")
    };
    if check.status.success() {
        return Ok(format!(
            "Dry run OK: patch applies cleanly ({} file(s): {files}).",
            prepared.validated_repo_rels.len()
        ));
    }
    let stderr = String::from_utf8_lossy(&check.stderr).trim().to_string();
    if allow_three_way {
        return Ok(format!(
            "Dry run: strict `git apply --check` reported conflicts on {} file(s) ({files}); 3-way merge will be attempted on apply.\nDetails: {}",
            prepared.validated_repo_rels.len(),
            if stderr.is_empty() { "hunk mismatch" } else { &stderr }
        ));
    }
    bail!(
        "Dry run FAILED ({} file(s): {files}): {}",
        prepared.validated_repo_rels.len(),
        if stderr.is_empty() {
            "git apply --check failed"
        } else {
            &stderr
        }
    );
}

/// Applies an already-validated [`PreparedPatch`] directly from its in-memory bytes via stdin,
/// closing TOCTOU gaps between validation, checkpoint recording, and `git apply`.
pub async fn apply_prepared_patch(
    root: &Path,
    prepared: &PreparedPatch,
    allow_three_way: bool,
) -> anyhow::Result<String> {
    let patch_path = &prepared.patch_path;
    let patch_bytes = &prepared.patch_bytes;
    let base_root = &prepared.base_root;
    let validated_rels = &prepared.validated_repo_rels;

    // Pipe the exact validated in-memory bytes via stdin (`-`) to every `git apply` invocation
    // so the file on disk cannot be swapped between validation and application (closing TOCTOU).
    let check = run_cmd_with_stdin(
        "git",
        &["apply", "--check", "-"],
        root,
        Duration::from_secs(15),
        patch_bytes,
    )
    .await?;

    if !check.status.success() && !allow_three_way {
        let stderr = String::from_utf8_lossy(&check.stderr);
        let msg = stderr.trim();
        bail!(
            "Patch does not apply cleanly: {}",
            if msg.is_empty() {
                "git apply --check failed"
            } else {
                msg
            }
        );
    }

    if check.status.success() {
        let apply = run_cmd_with_stdin(
            "git",
            &["apply", "-"],
            root,
            Duration::from_secs(15),
            patch_bytes,
        )
        .await?;
        if !apply.status.success() {
            let stderr = String::from_utf8_lossy(&apply.stderr);
            let msg = stderr.trim();
            bail!(
                "git apply failed: {}",
                if msg.is_empty() { "unknown error" } else { msg }
            );
        }
        let stat = run_cmd_with_stdin(
            "git",
            &["apply", "--stat", "-"],
            root,
            Duration::from_secs(15),
            patch_bytes,
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
        return if stat.is_empty() {
            Ok(format!("Applied patch {}", patch_path.display()))
        } else {
            Ok(format!("Applied patch:\n{stat}"))
        };
    }

    // Snapshot touched working-tree files and `.git/index` before `git apply --3way` so a
    // merge conflict or command timeout can be rolled back cleanly without leaving `<<<<<<<`
    // conflict markers, lost files/permissions, or unmerged index stages behind.
    enum FileSnap {
        Missing,
        Regular {
            bytes: Vec<u8>,
            perms: std::fs::Permissions,
        },
    }
    enum IndexSnap {
        Missing,
        Present(Vec<u8>),
    }

    let index_path = run_cmd(
        "git",
        &["rev-parse", "--git-path", "index"],
        base_root,
        Duration::from_secs(5),
    )
    .await
    .ok()
    .filter(|o| o.status.success())
    .map(|o| {
        let rel = String::from_utf8_lossy(&o.stdout).trim().to_string();
        let p = PathBuf::from(rel);
        if p.is_absolute() { p } else { base_root.join(p) }
    });
    let rollback_snapshot = {
        let base_for_snap = base_root.clone();
        let idx_for_snap = index_path.clone();
        let rels = validated_rels.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            const MAX_THREE_WAY_SNAP_FILE_BYTES: usize = 32 * 1024 * 1024;
            const MAX_THREE_WAY_SNAP_TOTAL_BYTES: usize = 64 * 1024 * 1024;

            let mut index_lock_existed_before = false;
            let index_snap = match idx_for_snap.as_ref() {
                Some(p) => {
                    let mut lock_os = p.as_os_str().to_os_string();
                    lock_os.push(".lock");
                    index_lock_existed_before = std::fs::symlink_metadata(&lock_os).is_ok();
                    match crate::fs_util::read_bounded_bytes(
                        p,
                        MAX_THREE_WAY_SNAP_FILE_BYTES,
                        true,
                    ) {
                        Ok(bytes) => Some((p.clone(), IndexSnap::Present(bytes))),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            Some((p.clone(), IndexSnap::Missing))
                        }
                        Err(e) => {
                            bail!(
                                "cannot snapshot git index `{}` before 3-way apply: {e}",
                                p.display()
                            );
                        }
                    }
                }
                None => None,
            };
            let mut total_snap_bytes = index_snap
                .as_ref()
                .map_or(0usize, |(_, s)| match s {
                    IndexSnap::Present(b) => b.len(),
                    IndexSnap::Missing => 0,
                });
            let mut file_snaps: Vec<(PathBuf, FileSnap)> = Vec::with_capacity(rels.len());
            for rel in &rels {
                let target = base_for_snap.join(rel);
                match std::fs::symlink_metadata(&target) {
                    Ok(m) if m.is_file() && !m.file_type().is_symlink() => {
                        let remaining =
                            MAX_THREE_WAY_SNAP_TOTAL_BYTES.saturating_sub(total_snap_bytes);
                        let cap = remaining.min(MAX_THREE_WAY_SNAP_FILE_BYTES);
                        let bytes = crate::fs_util::read_bounded_bytes(&target, cap, true)
                            .with_context(|| {
                                format!(
                                    "cannot snapshot `{}` before 3-way apply",
                                    target.display()
                                )
                            })?;
                        total_snap_bytes = total_snap_bytes.saturating_add(bytes.len());
                        file_snaps.push((
                            target,
                            FileSnap::Regular {
                                bytes,
                                perms: m.permissions(),
                            },
                        ));
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                        ) =>
                    {
                        file_snaps.push((target, FileSnap::Missing));
                    }
                    Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {
                        // Directory-to-file replacement (e.g. patch deletes `a/b` and creates
                        // regular file `a`): `a` was a directory holding another touched path,
                        // not a regular file, so record it as `Missing` to remove if created.
                        let prefix = format!("{rel}/");
                        let is_parent_of_touched = rels.iter().any(|other| other.starts_with(&prefix));
                        if is_parent_of_touched {
                            file_snaps.push((target, FileSnap::Missing));
                        } else {
                            bail!(
                                "cannot snapshot non-regular path `{}` before 3-way apply",
                                target.display()
                            );
                        }
                    }
                    Ok(_) => {
                        bail!(
                            "cannot snapshot non-regular path `{}` before 3-way apply",
                            target.display()
                        );
                    }
                    Err(e) => {
                        bail!(
                            "cannot inspect `{}` before 3-way apply: {e}",
                            target.display()
                        );
                    }
                }
            }
            Ok((
                base_for_snap,
                index_snap,
                file_snaps,
                index_lock_existed_before,
            ))
        })
        .await
        .context("3-way apply rollback snapshot task panicked")??
    };

    struct ThreeWayRollbackData {
        base_for_restore: PathBuf,
        idx_snap: Option<(PathBuf, IndexSnap)>,
        file_snaps: Vec<(PathBuf, FileSnap)>,
        index_lock_existed_before: bool,
    }

    fn restore_three_way_rollback_sync(
        data: ThreeWayRollbackData,
        remove_index_lock: bool,
    ) -> Vec<String> {
        let mut errs = Vec::new();
        let mut missing_paths: Vec<PathBuf> = Vec::new();
        let mut regular_snaps: Vec<(PathBuf, Vec<u8>, std::fs::Permissions)> = Vec::new();
        for (path, orig) in data.file_snaps {
            match orig {
                FileSnap::Missing => missing_paths.push(path),
                FileSnap::Regular { bytes, perms } => regular_snaps.push((path, bytes, perms)),
            }
        }
        // Pass 1: Remove newly created files before restoring regular files so file-to-directory
        // replacement conflicts (e.g. file `a` replaced by `a/b`) empty and prune directory `a`
        // before Pass 2 writes the original regular file `a` back.
        for path in &missing_paths {
            match std::fs::symlink_metadata(path) {
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    continue;
                }
                Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {
                    // Still a directory (e.g. dir-to-file apply failed before replacing it);
                    // leave directory cleanup to empty-dir pruning / Pass 2 restoration.
                    continue;
                }
                _ => {}
            }
            if let Err(e) = std::fs::remove_file(path)
                && !matches!(
                    e.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                )
            {
                errs.push(format!("remove {}: {e}", path.display()));
            }
        }
        // Prune empty parent directories deepest-first so nested siblings do not block removal.
        missing_paths.sort_by_key(|a| std::cmp::Reverse(a.components().count()));
        for path in &missing_paths {
            let mut cur = path.parent();
            while let Some(dir) = cur {
                if dir == data.base_for_restore || !dir.starts_with(&data.base_for_restore) {
                    break;
                }
                if std::fs::remove_dir(dir).is_err() {
                    break;
                }
                cur = dir.parent();
            }
        }
        // Pass 2: Restore all snapshotted regular files and permissions.
        for (path, bytes, perms) in regular_snaps {
            if let Some(parent) = path.parent()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                errs.push(format!("create_dir_all {}: {e}", parent.display()));
                continue;
            }
            if let Ok(meta) = std::fs::symlink_metadata(&path) {
                if meta.is_dir() && !meta.file_type().is_symlink() {
                    let _ = std::fs::remove_dir(&path);
                } else if meta.permissions().readonly() {
                    #[allow(clippy::permissions_set_readonly_false)]
                    {
                        let mut writable = meta.permissions();
                        writable.set_readonly(false);
                        let _ = std::fs::set_permissions(&path, writable);
                    }
                }
            }
            if let Err(e) = std::fs::write(&path, bytes) {
                errs.push(format!("write {}: {e}", path.display()));
            } else if let Err(e) = std::fs::set_permissions(&path, perms) {
                errs.push(format!("set_permissions {}: {e}", path.display()));
            }
        }
        if let Some((idx_p, snap)) = data.idx_snap {
            // Never remove a `.git/index.lock` that already existed before we invoked
            // `git apply --3way` (it belongs to another concurrent git process).
            if remove_index_lock && !data.index_lock_existed_before {
                let mut lock_os = idx_p.as_os_str().to_os_string();
                lock_os.push(".lock");
                let lock_path = PathBuf::from(lock_os);
                let _ = std::fs::remove_file(&lock_path);
            }
            if data.index_lock_existed_before {
                return errs;
            }
            match snap {
                IndexSnap::Present(bytes) => {
                    if let Err(e) = crate::fs_util::atomic_write_private(&idx_p, &bytes) {
                        errs.push(format!("restore git index {}: {e}", idx_p.display()));
                    }
                }
                IndexSnap::Missing => {
                    if let Err(e) = std::fs::remove_file(&idx_p)
                        && e.kind() != std::io::ErrorKind::NotFound
                    {
                        errs.push(format!("remove git index {}: {e}", idx_p.display()));
                    }
                }
            }
        }
        errs
    }

    struct ThreeWayRollbackGuard {
        data: Option<ThreeWayRollbackData>,
    }

    impl Drop for ThreeWayRollbackGuard {
        fn drop(&mut self) {
            // If `apply_prepared_patch` is cancelled/dropped mid-`git apply --3way`, restore
            // working-tree files and `.git/index` off the async executor thread.
            if let Some(data) = self.data.take() {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn_blocking(move || {
                        let _ = restore_three_way_rollback_sync(data, true);
                    });
                } else {
                    let _ = restore_three_way_rollback_sync(data, true);
                }
            }
        }
    }

    let mut rollback_guard = ThreeWayRollbackGuard {
        data: Some(ThreeWayRollbackData {
            base_for_restore: rollback_snapshot.0,
            idx_snap: rollback_snapshot.1,
            file_snaps: rollback_snapshot.2,
            index_lock_existed_before: rollback_snapshot.3,
        }),
    };

    let three_way_res = run_cmd_with_stdin(
        "git",
        &["apply", "--3way", "-"],
        root,
        Duration::from_secs(15),
        patch_bytes,
    )
    .await;
    if let Ok(ref three_way) = three_way_res
        && three_way.status.success()
    {
        rollback_guard.data = None;
        let stat = run_cmd_with_stdin(
            "git",
            &["apply", "--stat", "-"],
            root,
            Duration::from_secs(15),
            patch_bytes,
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
        return if stat.is_empty() {
            Ok(format!("Applied patch (3-way merge) {}", patch_path.display()))
        } else {
            Ok(format!("Applied patch (3-way merge):\n{stat}"))
        };
    }

    let remove_lock = three_way_res.is_err();
    let rollback_data = rollback_guard.data.take();
    let rollback_errors = match rollback_data {
        Some(data) => tokio::task::spawn_blocking(move || {
            restore_three_way_rollback_sync(data, remove_lock)
        })
        .await
        .unwrap_or_else(|e| vec![format!("rollback task panicked: {e}")]),
        None => Vec::new(),
    };

    let restore_note = if rollback_errors.is_empty() {
        "working tree and index restored".to_string()
    } else {
        format!("rollback partially failed: {}", rollback_errors.join("; "))
    };
    match three_way_res {
        Ok(three_way) => {
            let stderr = String::from_utf8_lossy(&three_way.stderr);
            let msg = stderr.trim();
            bail!(
                "3-way patch apply failed ({restore_note}): {}",
                if msg.is_empty() {
                    "git apply --3way reported merge conflicts"
                } else {
                    msg
                }
            );
        }
        Err(err) => {
            bail!("3-way patch apply failed ({restore_note}): {err:#}");
        }
    }
}
