use std::path::{Path, PathBuf};

use super::LandlockPolicy;
#[cfg(target_os = "linux")]
use super::LinuxSandboxBackend;
use super::paths::{
    HomeSensitiveContext, collect_nonsensitive_home_entries, is_safe_custom_sensitive_target,
    is_safe_sandbox_temp_dir, is_sensitive_path, is_shared_system_temp_dir,
    is_system_denylisted_path, path_eq_fs, path_starts_with_fs, resolve_best_effort,
    resolve_best_effort_depth, sensitive_targets,
};

/// If `resolv_path` resolves to a regular file under `run_prefix` (outside `/run/systemd/resolve`),
/// returns its canonical path so Linux `workspace-net` sandboxes can mount/allow just that single
/// DNS file (e.g. `/run/NetworkManager/resolv.conf`, `/run/resolvconf/resolv.conf`) without
/// exposing `/run` sockets.
pub(super) fn resolved_resolv_conf_under(resolv_path: &Path, run_prefix: &Path) -> Option<PathBuf> {
    let canon = std::fs::canonicalize(resolv_path).ok()?;
    let meta = std::fs::metadata(&canon).ok()?;
    if !meta.is_file() {
        return None;
    }
    let systemd_resolve = run_prefix.join("systemd").join("resolve");
    if canon.starts_with(run_prefix) && !canon.starts_with(&systemd_resolve) {
        Some(canon)
    } else {
        None
    }
}

/// Builds the argument list for Linux Bubblewrap (`bwrap`) confining writes to `workspace_root`.
pub fn build_linux_bwrap_args(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
) -> Vec<String> {
    build_linux_bwrap_args_with_extras(workspace_root, home_dir, shell_program, command, allow_network, &[])
}

/// Variant of [`build_linux_bwrap_args`] bind-mounting additional writable cache directories.
pub fn build_linux_bwrap_args_with_extras(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> Vec<String> {
    build_linux_bwrap_args_with_temp(
        workspace_root,
        home_dir,
        None,
        shell_program,
        command,
        allow_network,
        extra_writable,
    )
}

fn build_linux_bwrap_args_with_temp(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> Vec<String> {
    let targets = sensitive_targets(home_dir, Some(workspace_root));
    build_linux_bwrap_args_inner(
        workspace_root,
        home_dir,
        session_temp_dir,
        shell_program,
        command,
        allow_network,
        extra_writable,
        &targets,
        None,
        &crate::path_rules::PathBoundaryRules::default(),
    )
}

#[cfg(any(target_os = "linux", test))]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_linux_bwrap_args_checked(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    home_ctx: Option<&HomeSensitiveContext>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Result<Vec<String>, String> {
    build_linux_bwrap_args_impl(
        workspace_root,
        home_dir,
        session_temp_dir,
        shell_program,
        command,
        allow_network,
        extra_writable,
        sensitive,
        home_ctx,
        path_rules,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_linux_bwrap_args_inner(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    home_ctx: Option<&HomeSensitiveContext>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Vec<String> {
    build_linux_bwrap_args_impl(
        workspace_root,
        home_dir,
        session_temp_dir,
        shell_program,
        command,
        allow_network,
        extra_writable,
        sensitive,
        home_ctx,
        path_rules,
        false,
    )
    .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn build_linux_bwrap_args_impl(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    home_ctx: Option<&HomeSensitiveContext>,
    path_rules: &crate::path_rules::PathBoundaryRules,
    fail_closed_on_hidden_truncation: bool,
) -> Result<Vec<String>, String> {
    let ws = resolve_best_effort(workspace_root).display().to_string();
    let mut args: Vec<String> = vec![
        "--die-with-parent".into(),
        "--unshare-pid".into(),
        "--unshare-ipc".into(),
        "--unshare-uts".into(),
        "--cap-drop".into(),
        "ALL".into(),
        "--new-session".into(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--dev".into(),
        "/dev".into(),
        "--proc".into(),
        "/proc".into(),
        "--tmpfs".into(),
        "/tmp".into(),
        // Mask host `/var/tmp` so UNIX sockets in host `/var/tmp` aren't exposed through `--ro-bind / /`.
        "--tmpfs".into(),
        "/var/tmp".into(),
        // Mask host `/run` so sandboxed commands cannot reach D-Bus user bus, Docker, or SSH sockets.
        "--tmpfs".into(),
        "/run".into(),
    ];

    if let Some(tmpdir) = session_temp_dir
        && tmpdir.exists()
        && is_safe_sandbox_temp_dir(tmpdir, home_dir)
        && !is_shared_system_temp_dir(tmpdir)
    {
        let s = resolve_best_effort(tmpdir).display().to_string();
        args.push("--bind".into());
        args.push(s.clone());
        args.push(s);
    }

    if allow_network {
        args.push("--ro-bind-try".into());
        args.push("/run/systemd/resolve".into());
        args.push("/run/systemd/resolve".into());
        if let Some(resolv_target) =
            resolved_resolv_conf_under(Path::new("/etc/resolv.conf"), Path::new("/run"))
        {
            let target_str = resolv_target.display().to_string();
            args.push("--ro-bind-try".into());
            args.push(target_str.clone());
            args.push(target_str);
        }
    }

    // Bind-mount any configured extra writable cache dirs (when existing, non-sensitive, not
    // overlapping the workspace when `path_rules` are active, and not traversing an intermediate
    // symlink into a sensitive/system location).
    let ws_root_resolved = resolve_best_effort(workspace_root);
    for path in extra_writable {
        if !path.exists() {
            continue;
        }
        let Some(canon) = resolve_best_effort_depth(path, 0) else {
            continue;
        };
        if !path_rules.is_empty()
            && (canon == ws_root_resolved
                || path_starts_with_fs(&ws_root_resolved, &canon)
                || path_starts_with_fs(&canon, &ws_root_resolved))
        {
            continue;
        }
        let sensitive_hit = match home_ctx {
            Some(ctx) => ctx.is_sensitive(path, &canon) || ctx.is_cache_credential(path, &canon),
            None => is_sensitive_path(path, home_dir) || is_sensitive_path(&canon, home_dir),
        };
        if !sensitive_hit
            && !is_system_denylisted_path(path, &canon)
            && !has_symlink_pointing_to_sensitive(path, home_dir)
        {
            let s = canon.display().to_string();
            args.push("--bind".into());
            args.push(s.clone());
            args.push(s);
        }
    }

    let path_rule_scan = if !path_rules.is_empty() {
        let scan = collect_bwrap_path_rule_scan(&ws_root_resolved, home_dir, path_rules, 256);
        if fail_closed_on_hidden_truncation
            && scan.truncated
            && (!path_rules.hidden_paths.is_empty()
                || !path_rules.write_protected_paths.is_empty())
        {
            let active_rule = if !path_rules.hidden_paths.is_empty() {
                "`permissions.hidden_paths`"
            } else {
                "`permissions.write_protected_paths`"
            };
            return Err(format!(
                "Bubblewrap sandbox refused to execute: workspace `{}` exceeded path_rules scan/mount cap while {active_rule} is active; narrow path rules or run unsandboxed with explicit approval.",
                ws_root_resolved.display()
            ));
        }
        Some(scan)
    } else {
        None
    };

    // Bind-mount the workspace BEFORE masking sensitive paths, so even if `workspace_root` is
    // `$HOME` or an ancestor, credential masks applied below win. If a symlink directly inside
    // `ws_root_resolved` is protected by `write_protected_paths`, mount `ws_root_resolved`
    // read-only and carve writable non-protected siblings so the symlink cannot be unlinked.
    let ws_root_needs_ro_carve = path_rule_scan
        .as_ref()
        .is_some_and(|scan| scan.ro_link_parents.contains(&ws_root_resolved));
    args.push(if ws_root_needs_ro_carve {
        "--ro-bind".into()
    } else {
        "--bind".into()
    });
    args.push(ws.clone());
    args.push(ws.clone());
    args.push("--chdir".into());
    args.push(ws);

    // Enforce workspace `path_rules` inside Bubblewrap (applied AFTER workspace bind and BEFORE
    // `sensitive` credential masks so a `write_protected_paths` `--ro-bind` — which may come from
    // an untrusted `.entropy/config.toml` — can never unmask sensitive directories):
    // - strict ancestor directories of `write_protected_paths` are mounted `--ro-bind` (with
    //   non-protected siblings re-bound `--bind`) so `rename(2)` on parent directories fails with
    //   `EBUSY`/`EROFS` instead of moving protected subtrees aside
    // - `write_protected_paths` existing under workspace are re-bound read-only (`--ro-bind`)
    // - `hidden_paths` existing under workspace are masked (`--tmpfs` for dirs, `/dev/null` for files)
    if let Some(scan) = path_rule_scan {
        let roots = [ws_root_resolved.clone()];
        let hidden_set: std::collections::HashSet<PathBuf> =
            scan.hidden.iter().map(|(p, _)| p.clone()).collect();
        let ro_set: std::collections::HashSet<PathBuf> = scan.ro.iter().cloned().collect();

        let mut carved_ancestors: std::collections::BTreeSet<PathBuf> =
            std::collections::BTreeSet::new();
        for ro_path in &scan.ro {
            if !ro_path.starts_with(&ws_root_resolved) {
                continue;
            }
            let mut cur = ro_path.parent();
            while let Some(par) = cur {
                if par == ws_root_resolved || !par.starts_with(&ws_root_resolved) {
                    break;
                }
                carved_ancestors.insert(par.to_path_buf());
                cur = par.parent();
            }
        }
        for link_par in &scan.ro_link_parents {
            if !link_par.starts_with(&ws_root_resolved) {
                continue;
            }
            let mut cur = Some(link_par.as_path());
            while let Some(par) = cur {
                if par == ws_root_resolved || !par.starts_with(&ws_root_resolved) {
                    break;
                }
                carved_ancestors.insert(par.to_path_buf());
                cur = par.parent();
            }
        }

        // Order ancestors shallowest-first so parent `--ro-bind` precedes child re-binds.
        let mut ordered_carved: Vec<PathBuf> = Vec::new();
        if ws_root_needs_ro_carve {
            ordered_carved.push(ws_root_resolved.clone());
        }
        let mut sub_ancestors: Vec<PathBuf> = carved_ancestors.iter().cloned().collect();
        sub_ancestors.sort_by_key(|p| (p.components().count(), p.clone()));
        ordered_carved.extend(sub_ancestors);

        let mut sibling_mounts = 0usize;
        const MAX_SIBLING_BINDS: usize = 1024;
        for anc in &ordered_carved {
            if anc != &ws_root_resolved {
                if hidden_set.contains(anc)
                    || ro_set.contains(anc)
                    || is_sensitive_path(anc, home_dir)
                    || has_symlink_pointing_to_sensitive(anc, home_dir)
                {
                    continue;
                }
                let s = anc.display().to_string();
                args.push("--ro-bind".into());
                args.push(s.clone());
                args.push(s);
            }
            let Ok(rd) = std::fs::read_dir(anc) else {
                continue;
            };
            let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            children.sort();
            for child in children {
                if sibling_mounts >= MAX_SIBLING_BINDS {
                    break;
                }
                let Ok(meta) = std::fs::symlink_metadata(&child) else {
                    continue;
                };
                if meta.file_type().is_symlink() {
                    continue;
                }
                if hidden_set.contains(&child)
                    || ro_set.contains(&child)
                    || carved_ancestors.contains(&child)
                    || path_rules.is_hidden(&child, &roots)
                    || path_rules
                        .matching_write_protected_rule(&child, &roots)
                        .is_some()
                    || is_sensitive_path(&child, home_dir)
                    || has_symlink_pointing_to_sensitive(&child, home_dir)
                {
                    continue;
                }
                let s = child.display().to_string();
                args.push("--bind".into());
                args.push(s.clone());
                args.push(s);
                sibling_mounts += 1;
            }
        }

        for ro_path in scan.ro {
            if is_sensitive_path(&ro_path, home_dir)
                || has_symlink_pointing_to_sensitive(&ro_path, home_dir)
            {
                continue;
            }
            let s = ro_path.display().to_string();
            args.push("--ro-bind".into());
            args.push(s.clone());
            args.push(s);
        }
        for (h_path, is_dir) in scan.hidden {
            let s = h_path.display().to_string();
            if is_dir {
                args.push("--tmpfs".into());
                args.push(s);
            } else {
                args.push("--ro-bind".into());
                args.push("/dev/null".into());
                args.push(s);
            }
        }
    }

    // Mask sensitive credential directories with empty tmpfs mounts and files with `/dev/null`.
    // Applied LAST so no prior `--bind` or `write_protected_paths` `--ro-bind` can unmask them.
    // Skip symlink paths (their canonical target is also in `sensitive` and gets masked directly
    // without breaking `bwrap`).
    for p in sensitive {
        let Ok(meta) = std::fs::symlink_metadata(p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            args.push("--tmpfs".into());
            args.push(p.display().to_string());
        } else if meta.is_file() {
            args.push("--ro-bind".into());
            args.push("/dev/null".into());
            args.push(p.display().to_string());
        }
    }

    if !allow_network {
        args.push("--unshare-net".into());
    }

    args.push("--".into());
    args.push(shell_program.to_string());
    args.push("-c".into());
    args.push(command.to_string());
    Ok(args)
}

/// Checks every ancestor prefix of `path` to ensure no intermediate symlink resolves into a
/// sensitive credential directory (ignoring standard OS symlinks like macOS `/var` -> `/private/var`).
pub(super) fn has_symlink_pointing_to_sensitive(path: &Path, home_dir: Option<&Path>) -> bool {
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp);
        if let Ok(meta) = std::fs::symlink_metadata(&cur)
            && meta.file_type().is_symlink()
        {
            let target = resolve_best_effort(&cur);
            // Ignore macOS's standard root-level `/var -> /private/var` and `/tmp -> /private/tmp`
            // symlinks which are ancestors of every temp/user path on macOS.
            if (cur == Path::new("/var") && target == Path::new("/private/var"))
                || (cur == Path::new("/tmp") && target == Path::new("/private/tmp"))
            {
                continue;
            }
            if is_sensitive_path(&target, home_dir) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if `rules` explicitly mentions `dir_name` (e.g. `.git`, `target`,
/// `node_modules`) or matches it via a specific (non-wildcard-only) glob segment so directory-skip
/// optimizations never hide a rule that targets it.
pub(super) fn path_rules_mention_dir(rules: &crate::path_rules::PathBoundaryRules, dir_name: &str) -> bool {
    rules
        .hidden_paths
        .iter()
        .chain(rules.write_protected_paths.iter())
        .any(|r| {
            r.split(['/', '\\']).any(|seg| {
                if seg.is_empty() {
                    return false;
                }
                if seg.eq_ignore_ascii_case(dir_name) {
                    return true;
                }
                // Match targeted globs like `build*` or `*cache*` without letting pure
                // wildcards (`*` / `**`) defeat skip-dir pruning for `node_modules`/`target`.
                let has_literal = seg.chars().any(|c| !matches!(c, '*' | '?'));
                has_literal && crate::path_rules::glob_match_ci(seg, dir_name)
            })
        })
}

#[cfg(test)]
pub(super) type PathRuleTargets = (Vec<(PathBuf, bool)>, Vec<PathBuf>);

pub(super) struct PathRuleScan {
    pub hidden: Vec<(PathBuf, bool)>,
    pub ro: Vec<PathBuf>,
    /// Parent directories of workspace symlinks that matched `write_protected_paths` (or led to
    /// protected/hidden descendants via a symlinked directory), so OS sandboxes can carve/deny
    /// unlink on the symlink's directory and prevent replacing the symlink itself.
    pub ro_link_parents: Vec<PathBuf>,
    pub truncated: bool,
}

/// Bounded BFS walk of `ws_root` returning existing `(hidden_files_and_dirs, write_protected_paths)`
/// matching `rules` for OS sandbox mount/policy enforcement. Also includes validated external
/// targets of hidden workspace symlinks so symlinks pointing outside `ws_root` cannot bypass
/// `hidden_paths`. Aligned with `tools::workspace::fs_tools::walk_files_in_workspace` skip dirs.
const SANDBOX_WALK_SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".build",
    "DerivedData",
    ".next",
];

#[cfg(test)]
pub(super) fn collect_bwrap_path_rule_targets(
    ws_root: &Path,
    home_dir: Option<&Path>,
    rules: &crate::path_rules::PathBoundaryRules,
    limit: usize,
) -> PathRuleTargets {
    let scan = collect_bwrap_path_rule_scan(ws_root, home_dir, rules, limit);
    (scan.hidden, scan.ro)
}

#[cfg(test)]
pub(super) fn collect_bwrap_path_rule_targets_checked(
    ws_root: &Path,
    home_dir: Option<&Path>,
    rules: &crate::path_rules::PathBoundaryRules,
    limit: usize,
) -> (Vec<(PathBuf, bool)>, Vec<PathBuf>, bool) {
    let scan = collect_bwrap_path_rule_scan(ws_root, home_dir, rules, limit);
    (scan.hidden, scan.ro, scan.truncated)
}

pub(super) fn collect_bwrap_path_rule_scan(
    ws_root: &Path,
    home_dir: Option<&Path>,
    rules: &crate::path_rules::PathBoundaryRules,
    limit: usize,
) -> PathRuleScan {
    let mut hidden: Vec<(PathBuf, bool)> = Vec::new();
    let mut hidden_seen = std::collections::HashSet::new();
    let mut ro: Vec<PathBuf> = Vec::new();
    let mut ro_seen = std::collections::HashSet::new();
    let mut ro_link_parents: Vec<PathBuf> = Vec::new();
    let mut ro_link_parents_seen = std::collections::HashSet::new();
    let roots = [ws_root.to_path_buf()];
    let canon_home = home_dir.map(resolve_best_effort);
    let skip_dirs: Vec<&'static str> = SANDBOX_WALK_SKIP_DIRS
        .iter()
        .copied()
        .filter(|dir| !path_rules_mention_dir(rules, dir))
        .collect();

    let max_depth = 12usize;
    let max_visited = limit.saturating_mul(64).max(4096);
    // Queue entries: `(lexical_dir, depth, in_write_protected, via_symlink, symlink_anchor)`.
    // When descending through a symlinked directory, `via_symlink` is `true` and `symlink_anchor`
    // records the first symlink path under `ws_root` so we can protect its parent against unlink.
    let mut queue: std::collections::VecDeque<(PathBuf, usize, bool, bool, Option<PathBuf>)> =
        std::collections::VecDeque::from([(ws_root.to_path_buf(), 0, false, false, None)]);
    // Cycle guard keyed by `(symlink_anchor, canonical_dir)` so a symlink pointing to an already-
    // walked real directory (e.g. `current -> a_releases/v1`) is still walked under its own
    // lexical prefix (`current/...`) while cycles within symlink traversal terminate immediately.
    let mut visited_symlink_dirs: std::collections::HashSet<(PathBuf, PathBuf)> =
        std::collections::HashSet::new();
    let mut visited = 0usize;
    let mut truncated = false;

    let mut record_link_parent = |link_path: &Path| {
        if let Some(par) = link_path.parent()
            && par.starts_with(ws_root)
            && ro_link_parents_seen.insert(par.to_path_buf())
        {
            ro_link_parents.push(par.to_path_buf());
        }
    };

    while let Some((dir, depth, in_write_protected, via_symlink, symlink_anchor)) =
        queue.pop_front()
    {
        if depth > max_depth {
            truncated = true;
            continue;
        }
        if visited >= max_visited {
            truncated = true;
            break;
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            visited += 1;
            if visited > max_visited {
                truncated = true;
                break;
            }
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            if p.strip_prefix(ws_root).is_err() {
                continue;
            }
            let is_skipped_dir = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| skip_dirs.contains(&name));
            if meta.file_type().is_symlink() {
                if rules.is_hidden(&p, &roots) {
                    if let Ok(canon) = std::fs::canonicalize(&p)
                        && let Ok(target_meta) = std::fs::metadata(&canon)
                    {
                        let allow_target = canon.starts_with(ws_root)
                            || is_safe_custom_sensitive_target(
                                &canon,
                                &canon,
                                home_dir,
                                canon_home.as_deref(),
                                Some((ws_root, ws_root)),
                            );
                        if allow_target {
                            if hidden.len() < limit && hidden_seen.insert(canon.clone()) {
                                hidden.push((canon, target_meta.is_dir()));
                            } else if hidden.len() >= limit {
                                truncated = true;
                            }
                        }
                    }
                    continue;
                }
                let mut next_in_wp = in_write_protected;
                if !in_write_protected && rules.matching_write_protected_rule(&p, &roots).is_some()
                {
                    record_link_parent(&p);
                    if let Ok(canon) = std::fs::canonicalize(&p)
                        && canon.starts_with(ws_root)
                    {
                        if ro.len() < limit && ro_seen.insert(canon.clone()) {
                            ro.push(canon);
                        } else if ro.len() >= limit {
                            truncated = true;
                        }
                    }
                    next_in_wp = true;
                }
                // Traverse symlinked directories under their lexical path (with a canonical-dir
                // cycle guard) so descendants matching `hidden_paths` or `write_protected_paths`
                // (e.g. `current/.env` where `current -> releases/v1`) record their canonical
                // targets across Seatbelt, Bubblewrap, and Landlock.
                if !is_skipped_dir
                    && (!next_in_wp || !rules.hidden_paths.is_empty())
                    && let Ok(canon) = std::fs::canonicalize(&p)
                    && let Ok(target_meta) = std::fs::metadata(&canon)
                    && target_meta.is_dir()
                {
                    let allow_dir = canon.starts_with(ws_root)
                        || (!rules.hidden_paths.is_empty()
                            && is_safe_custom_sensitive_target(
                                &canon,
                                &canon,
                                home_dir,
                                canon_home.as_deref(),
                                Some((ws_root, ws_root)),
                            ));
                    let anchor = symlink_anchor.clone().unwrap_or_else(|| p.clone());
                    if allow_dir && visited_symlink_dirs.insert((anchor.clone(), canon)) {
                        if depth < max_depth {
                            queue.push_back((p, depth + 1, next_in_wp, true, Some(anchor)));
                        } else {
                            truncated = true;
                        }
                    }
                }
                continue;
            }
            let is_dir = meta.is_dir();
            if rules.is_hidden(&p, &roots) {
                let target = if via_symlink {
                    match std::fs::canonicalize(&p) {
                        Ok(canon) => {
                            let allow_target = canon.starts_with(ws_root)
                                || is_safe_custom_sensitive_target(
                                    &canon,
                                    &canon,
                                    home_dir,
                                    canon_home.as_deref(),
                                    Some((ws_root, ws_root)),
                                );
                            if !allow_target {
                                continue;
                            }
                            if let Some(ref anchor) = symlink_anchor {
                                record_link_parent(anchor);
                            }
                            canon
                        }
                        Err(_) => continue,
                    }
                } else {
                    p
                };
                if hidden.len() < limit {
                    if hidden_seen.insert(target.clone()) {
                        hidden.push((target, is_dir));
                    }
                } else {
                    truncated = true;
                }
                continue;
            }
            let mut next_in_wp = in_write_protected;
            if !in_write_protected && rules.matching_write_protected_rule(&p, &roots).is_some() {
                let target = if via_symlink {
                    match std::fs::canonicalize(&p) {
                        Ok(canon) if canon.starts_with(ws_root) => {
                            if let Some(ref anchor) = symlink_anchor {
                                record_link_parent(anchor);
                            }
                            Some(canon)
                        }
                        _ => None,
                    }
                } else {
                    Some(p.clone())
                };
                if let Some(target) = target {
                    if ro.len() < limit {
                        if ro_seen.insert(target.clone()) {
                            ro.push(target);
                        }
                    } else {
                        truncated = true;
                    }
                    next_in_wp = true;
                }
            }
            // Still recurse into write-protected directories when `hidden_paths` are configured
            // so nested hidden files (e.g. `tests/.env`) are masked on top of `--ro-bind`, while
            // tracking `next_in_wp = true` so children never consume redundant `--ro-bind` slots.
            if is_dir && !is_skipped_dir && (!next_in_wp || !rules.hidden_paths.is_empty()) {
                if depth < max_depth {
                    queue.push_back((p, depth + 1, next_in_wp, via_symlink, symlink_anchor.clone()));
                } else {
                    truncated = true;
                }
            }
        }
    }
    if truncated {
        tracing::warn!(
            workspace = %ws_root.display(),
            hidden_count = hidden.len(),
            ro_count = ro.len(),
            visited,
            "Bubblewrap path_rules walk hit scan/mount cap; some deeply nested entries may not be mounted individually"
        );
    }
    PathRuleScan {
        hidden,
        ro,
        ro_link_parents,
        truncated,
    }
}

/// Builds a Linux Landlock allow-list policy confining writes to `workspace_root`, temp space,
/// and approved `extra_writable` paths while withholding read & write access from sensitive
/// credential paths (`~/.ssh`, `~/.aws`, `~/.config/gh`, etc.).
pub fn build_linux_landlock_policy(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> LandlockPolicy {
    build_linux_landlock_policy_with_rules(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        &crate::path_rules::PathBoundaryRules::default(),
    )
}

/// Variant of [`build_linux_landlock_policy`] that also enforces workspace
/// [`crate::path_rules::PathBoundaryRules`] (`hidden_paths` and `write_protected_paths`) by carving
/// out existing matching entries under `workspace_root` (omitting `hidden_paths` and granting only
/// read-only access to `write_protected_paths`).
/// Carves all `excluded` paths (e.g. the workspace root and any external `hidden_paths` symlink
/// targets) out of a read-only system ancestor (e.g. `/opt`, `/var/lib`, `/nix`, `/etc`) so
/// additive Landlock `PATH_BENEATH` rules on that ancestor cannot leak hidden files.
pub(super) fn carve_paths_from_readonly_ancestor(
    ancestor: &Path,
    excluded: &[&Path],
    read_only_paths: &mut Vec<PathBuf>,
    read_dir_only_paths: &mut Vec<PathBuf>,
) {
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };
    let mut stack = vec![ancestor.to_path_buf()];
    let mut visited = std::collections::HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        push_unique(read_dir_only_paths, cur.clone());
        let Ok(rd) = std::fs::read_dir(&cur) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for entry in entries {
            let resolved = resolve_best_effort(&entry);
            let mut is_excluded_or_inside = false;
            let mut is_strict_ancestor = false;
            for &ex in excluded {
                if path_starts_with_fs(&entry, ex) || path_starts_with_fs(&resolved, ex) {
                    is_excluded_or_inside = true;
                    break;
                }
                if path_starts_with_fs(ex, &entry) || path_starts_with_fs(ex, &resolved) {
                    is_strict_ancestor = true;
                }
            }
            if is_excluded_or_inside {
                continue;
            }
            if is_strict_ancestor {
                if entry.is_dir() && !entry.is_symlink() {
                    stack.push(entry);
                }
            } else {
                push_unique(read_only_paths, entry);
            }
        }
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn build_linux_landlock_policy_with_rules_checked(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Result<LandlockPolicy, String> {
    build_linux_landlock_policy_with_rules_impl(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        path_rules,
        true,
    )
}

pub fn build_linux_landlock_policy_with_rules(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> LandlockPolicy {
    build_linux_landlock_policy_with_rules_impl(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        path_rules,
        false,
    )
    .unwrap_or_else(|_| LandlockPolicy {
        read_only_paths: Vec::new(),
        read_dir_only_paths: Vec::new(),
        read_write_paths: Vec::new(),
        block_tcp_network: !allow_network,
    })
}

fn build_linux_landlock_policy_with_rules_impl(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
    fail_closed_on_hidden_truncation: bool,
) -> Result<LandlockPolicy, String> {
    let mut read_only_paths: Vec<PathBuf> = Vec::new();
    let mut read_dir_only_paths: Vec<PathBuf> = Vec::new();
    let mut read_write_paths: Vec<PathBuf> = Vec::new();

    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };

    let ws = resolve_best_effort(workspace_root);
    let precollected_scan =
        (!path_rules.is_empty()).then(|| collect_bwrap_path_rule_scan(&ws, home_dir, path_rules, 256));
    if fail_closed_on_hidden_truncation
        && (!path_rules.hidden_paths.is_empty() || !path_rules.write_protected_paths.is_empty())
        && precollected_scan.as_ref().is_some_and(|s| s.truncated)
    {
        let active_rule = if !path_rules.hidden_paths.is_empty() {
            "`permissions.hidden_paths`"
        } else {
            "`permissions.write_protected_paths`"
        };
        return Err(format!(
            "Linux Landlock sandbox refused to execute: workspace `{}` exceeded path_rules scan/mount cap while {active_rule} is active; narrow path rules or run unsandboxed with explicit approval.",
            ws.display()
        ));
    }

    // Precompute canonical home & sensitive targets once before adding read-only system prefixes
    // so additive Landlock rules on `/var/lib`, `/opt`, `/nix`, `/etc`, or `/var/cache` carve out
    // `$HOME` (e.g. CI runner homes under `/var/lib/gitlab-runner` or `/opt/runner`) and any
    // env-referenced credentials located under those prefixes (e.g. `KUBECONFIG=/etc/...`).
    let canon_home = home_dir.map(resolve_best_effort);
    let mut home_ctx = home_dir.map(|h| HomeSensitiveContext::new(h, Some(workspace_root)));
    if let (Some(ctx), Some(scan)) = (home_ctx.as_mut(), precollected_scan.as_ref()) {
        for (h_path, _) in &scan.hidden {
            if !h_path.starts_with(&ws) {
                ctx.add_extra_sensitive(h_path.clone());
            }
        }
    }
    let sensitive_resolved: Vec<PathBuf> = sensitive_targets(home_dir, Some(workspace_root))
        .into_iter()
        .map(|p| resolve_best_effort(&p))
        .collect();

    // Standard system prefixes needed for shells, compilers, shared libraries, and DNS/certs.
    // Omit blanket `/run` (D-Bus/Docker/SSH sockets) and blanket `/proc` (which exposes
    // `/proc/$PPID/environ` and other host processes' environments when running without a PID
    // namespace), granting only read-only system info procfs files and the shell's `/proc/self`.
    // Note: Landlock `PATH_BENEATH` rules bind to the resolved inode at `open()` time, so
    // `/proc/self` covers only the direct shell PID (not grandchildren); Bubblewrap (`bwrap`)
    // with `--unshare-pid` is preferred on Linux for full per-process `/proc` support.
    for sys_dir in [
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/lib32",
        "/etc",
        "/proc/self",
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/proc/stat",
        "/proc/uptime",
        "/proc/loadavg",
        "/proc/version",
        "/proc/filesystems",
        "/proc/sys/kernel",
        "/sys",
        // Real `devtmpfs` read-only pseudo-devices only (omit blanket `/dev` so `/dev/pts` and
        // `/dev/shm` stay withheld, and omit `/dev/stdin`/`/dev/stdout`/`/dev/stderr`/`/dev/fd`
        // symlinks into `/proc/self/fd/*` which resolve to `pipefs`/`sockfs` FDs and fail
        // `landlock_add_rule` with `EBADFD`; `/proc/self` above already covers them).
        "/dev/urandom",
        "/dev/random",
        "/opt",
        "/nix",
        "/var/lib",
        "/var/cache",
    ] {
        let target = if sys_dir == "/proc/self" {
            PathBuf::from(sys_dir)
        } else {
            resolve_best_effort(Path::new(sys_dir))
        };
        let mut excluded: Vec<&Path> = Vec::new();
        if !path_rules.is_empty() {
            if path_starts_with_fs(&ws, &target) {
                excluded.push(ws.as_path());
            }
            if let Some(scan) = precollected_scan.as_ref() {
                for (h_path, _) in &scan.hidden {
                    if !h_path.starts_with(&ws) && path_starts_with_fs(h_path, &target) {
                        excluded.push(h_path.as_path());
                    }
                }
            }
        }
        if let Some(ch) = canon_home.as_ref()
            && path_starts_with_fs(ch, &target)
            && !excluded.contains(&ch.as_path())
        {
            excluded.push(ch.as_path());
        }
        for s_path in &sensitive_resolved {
            if path_starts_with_fs(s_path, &target) && !excluded.contains(&s_path.as_path()) {
                excluded.push(s_path.as_path());
            }
        }
        if !excluded.is_empty() {
            if !excluded.iter().any(|e| path_eq_fs(e, &target)) {
                carve_paths_from_readonly_ancestor(
                    &target,
                    &excluded,
                    &mut read_only_paths,
                    &mut read_dir_only_paths,
                );
            }
            continue;
        }
        push_unique(&mut read_only_paths, target);
    }
    if allow_network {
        push_unique(&mut read_only_paths, PathBuf::from("/run/systemd/resolve"));
        if let Some(resolv_target) =
            resolved_resolv_conf_under(Path::new("/etc/resolv.conf"), Path::new("/run"))
        {
            push_unique(&mut read_only_paths, resolv_target);
        }
    }

    // Enumerate non-sensitive top-level entries inside `$HOME` (descending through nested
    // sensitive containers like `~/.config` so `~/.config/git` remains readable while
    // `~/.config/gh`, `~/.config/gcloud`, and `~/.config/entropy` stay completely withheld).
    // When `path_rules` are active, carve out the workspace root from the `$HOME` read-only pass
    // (descending through strict ancestors like `~/projects`) so a read-only `$HOME` ancestor rule
    // cannot leak workspace `hidden_paths` under additive Landlock semantics.
    let carve_ws = (!path_rules.is_empty()).then_some(ws.as_path());
    if let (Some(home), Some(ctx)) = (home_dir, home_ctx.as_ref()) {
        collect_nonsensitive_home_entries(home, ctx, &mut read_only_paths, true, carve_ws);
    }

    // Workspace root gets read-write access. If the user launched directly inside `$HOME` or an
    // ancestor of sensitive credential dirs, only grant write on its non-sensitive children so
    // credential dirs can never be opened.
    if ws.parent().is_none() {
        // Never grant writable access to filesystem root `/`.
    } else if home_ctx.as_ref().map_or_else(
        || is_system_denylisted_path(&ws, &ws),
        |ctx| ctx.is_sensitive(&ws, &ws) || ctx.has_existing_cache_credentials_under(&ws, &ws),
    ) {
        if let Some(ctx) = home_ctx.as_ref() {
            if path_rules.is_empty() {
                let mut ws_entries = Vec::new();
                collect_nonsensitive_home_entries(&ws, ctx, &mut ws_entries, false, None);
                for entry in ws_entries {
                    push_unique(&mut read_write_paths, entry);
                }
            } else {
                collect_workspace_entries_with_scan(
                    &ws,
                    path_rules,
                    Some(ctx),
                    precollected_scan.as_ref(),
                    &mut read_only_paths,
                    &mut read_dir_only_paths,
                    &mut read_write_paths,
                );
            }
        }
    } else if !path_rules.is_empty() {
        collect_workspace_entries_with_scan(
            &ws,
            path_rules,
            None,
            precollected_scan.as_ref(),
            &mut read_only_paths,
            &mut read_dir_only_paths,
            &mut read_write_paths,
        );
    } else {
        push_unique(&mut read_write_paths, ws.clone());
    }

    // Dedicated per-session temp directory and writable pseudo-devices.
    // Omit blanket `/tmp`, `/var/tmp`, `/dev/pts`, `/dev/shm`, and `/dev/tty` so sandboxed
    // processes cannot reach host UNIX sockets, host controlling TTY, other user PTYs, or host
    // shared memory.
    if is_safe_sandbox_temp_dir(temp_dir, home_dir) && !is_shared_system_temp_dir(temp_dir) {
        push_unique(&mut read_write_paths, resolve_best_effort(temp_dir));
    }
    for rw in [
        PathBuf::from("/dev/null"),
        PathBuf::from("/dev/zero"),
        PathBuf::from("/dev/full"),
    ] {
        push_unique(&mut read_write_paths, rw);
    }

    // Approved extra writable cache directories (rejecting sensitive targets & symlinks to them).
    // If an extra writable cache dir (e.g. `~/.cargo`) currently contains sensitive cache
    // credential files (`~/.cargo/credentials*`), allow only its non-credential children.
    for path in extra_writable {
        let Some(resolved) = resolve_best_effort_depth(path, 0) else {
            continue;
        };
        if !path_rules.is_empty()
            && (resolved == ws
                || path_starts_with_fs(&ws, &resolved)
                || path_starts_with_fs(&resolved, &ws))
        {
            continue;
        }
        let is_sensitive = home_ctx.as_ref().map_or_else(
            || is_system_denylisted_path(path, &resolved),
            |ctx| ctx.is_sensitive(path, &resolved) || ctx.is_cache_credential(path, &resolved),
        );
        if !is_sensitive {
            if let Some(ctx) = home_ctx.as_ref()
                && ctx.has_existing_cache_credentials_under(&resolved, &resolved)
            {
                collect_nonsensitive_home_entries(
                    &resolved,
                    ctx,
                    &mut read_write_paths,
                    false,
                    carve_ws,
                );
            } else {
                push_unique(&mut read_write_paths, resolved);
            }
        }
    }

    Ok(LandlockPolicy {
        read_only_paths,
        read_dir_only_paths,
        read_write_paths,
        block_tcp_network: !allow_network,
    })
}

/// Carves `ws` into per-entry Landlock `read_only_paths`, `read_dir_only_paths`, and
/// `read_write_paths` so existing `hidden_paths` are completely omitted from file-read/write rules,
/// `write_protected_paths` are granted read-only access (descending into write-protected
/// directories that contain nested hidden entries), and carved non-sensitive ancestor directories
/// receive `FS_READ_DIR` only so tools like `ls`, `git status`, `rg .`, and `fd` can enumerate
/// workspace directories without gaining `open()` access to hidden files.
#[cfg(test)]
pub(super) fn collect_workspace_entries_with_path_rules(
    ws: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    home_ctx: Option<&HomeSensitiveContext>,
    precollected: Option<&PathRuleTargets>,
    read_only_paths: &mut Vec<PathBuf>,
    read_dir_only_paths: &mut Vec<PathBuf>,
    read_write_paths: &mut Vec<PathBuf>,
) {
    let owned_scan;
    let scan_ref = match precollected {
        Some((hidden, ro)) => {
            owned_scan = PathRuleScan {
                hidden: hidden.clone(),
                ro: ro.clone(),
                ro_link_parents: Vec::new(),
                truncated: false,
            };
            Some(&owned_scan)
        }
        None => None,
    };
    collect_workspace_entries_with_scan(
        ws,
        path_rules,
        home_ctx,
        scan_ref,
        read_only_paths,
        read_dir_only_paths,
        read_write_paths,
    );
}

fn collect_workspace_entries_with_scan(
    ws: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    home_ctx: Option<&HomeSensitiveContext>,
    precollected: Option<&PathRuleScan>,
    read_only_paths: &mut Vec<PathBuf>,
    read_dir_only_paths: &mut Vec<PathBuf>,
    read_write_paths: &mut Vec<PathBuf>,
) {
    let owned_scan;
    let scan = match precollected {
        Some(s) => s,
        None => {
            owned_scan = collect_bwrap_path_rule_scan(ws, None, path_rules, 256);
            &owned_scan
        }
    };
    let hidden_hits = &scan.hidden;
    let ro_hits = &scan.ro;
    if hidden_hits.is_empty()
        && ro_hits.is_empty()
        && scan.ro_link_parents.is_empty()
        && home_ctx.is_none()
    {
        if !read_write_paths.contains(&ws.to_path_buf()) {
            read_write_paths.push(ws.to_path_buf());
        }
        return;
    }

    let mut hidden_set: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut ro_set: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut ancestors_of_any: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut ancestors_of_hidden: std::collections::HashSet<PathBuf> =
        std::collections::HashSet::new();

    for (h, _) in hidden_hits {
        if !h.starts_with(ws) {
            continue;
        }
        let mut cur = h.parent();
        while let Some(par) = cur {
            ancestors_of_any.insert(par.to_path_buf());
            ancestors_of_hidden.insert(par.to_path_buf());
            if par == ws {
                break;
            }
            cur = par.parent();
        }
        hidden_set.insert(h.clone());
    }
    for r in ro_hits {
        let mut cur = r.parent();
        while let Some(par) = cur {
            ancestors_of_any.insert(par.to_path_buf());
            if par == ws {
                break;
            }
            cur = par.parent();
        }
        ro_set.insert(r.clone());
    }
    for link_par in &scan.ro_link_parents {
        if !link_par.starts_with(ws) {
            continue;
        }
        let mut cur = Some(link_par.as_path());
        while let Some(par) = cur {
            ancestors_of_any.insert(par.to_path_buf());
            if par == ws {
                break;
            }
            cur = par.parent();
        }
    }

    let roots = [ws.to_path_buf()];
    let mut ro_seen: std::collections::HashSet<PathBuf> = read_only_paths.iter().cloned().collect();
    let mut rw_seen: std::collections::HashSet<PathBuf> =
        read_write_paths.iter().cloned().collect();
    let mut queue: std::collections::VecDeque<(PathBuf, bool)> =
        std::collections::VecDeque::from([(ws.to_path_buf(), false)]);

    while let Some((dir, in_ro)) = queue.pop_front() {
        // Grant `FS_READ_DIR` only on non-sensitive carved ancestor directories so directory
        // enumeration (`ls`, `git status`, `rg .`, `fd`) works without allowing `open()` on
        // hidden files. Skip sensitive ancestors (e.g. `$HOME` containing `~/.ssh`) and skip
        // subdirectories already covered by an ancestor in `read_dir_only_paths`.
        let is_sensitive_dir = home_ctx.is_some_and(|ctx| {
            ctx.is_sensitive(&dir, &dir)
                || ctx.is_sensitive_parent_dir(&dir, &dir)
                || ctx.has_existing_cache_credentials_under(&dir, &dir)
        });
        if !is_sensitive_dir
            && !read_dir_only_paths
                .iter()
                .any(|existing| path_starts_with_fs(&dir, existing))
        {
            read_dir_only_paths.push(dir.clone());
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            // Never pass symlinks to Landlock `PATH_BENEATH` (`open(..., O_PATH)` follows symlinks
            // and would grant access to external, hidden, or write-protected targets).
            if meta.file_type().is_symlink() {
                continue;
            }
            let is_dir = meta.is_dir();
            let is_sensitive_ancestor = is_dir
                && home_ctx.is_some_and(|ctx| {
                    ctx.is_sensitive_parent_dir(&p, &p)
                        || ctx.has_existing_cache_credentials_under(&p, &p)
                });
            if let Some(ctx) = home_ctx
                && (ctx.is_cache_credential(&p, &p)
                    || (ctx.is_sensitive(&p, &p) && !is_sensitive_ancestor))
            {
                continue;
            }
            if hidden_set.contains(&p) || path_rules.is_hidden(&p, &roots) {
                continue;
            }
            let is_wp = in_ro
                || ro_set.contains(&p)
                || path_rules.matching_write_protected_rule(&p, &roots).is_some();
            if is_wp {
                if is_dir && (ancestors_of_hidden.contains(&p) || is_sensitive_ancestor) {
                    queue.push_back((p, true));
                } else if ro_seen.insert(p.clone()) {
                    read_only_paths.push(p);
                }
            } else if is_dir && (ancestors_of_any.contains(&p) || is_sensitive_ancestor) {
                queue.push_back((p, false));
            } else if rw_seen.insert(p.clone()) {
                read_write_paths.push(p);
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn cached_bwrap_path() -> PathBuf {
    static BWRAP: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BWRAP
        .get_or_init(|| find_in_path("bwrap").unwrap_or_else(|| PathBuf::from("bwrap")))
        .clone()
}

#[cfg(target_os = "linux")]
fn find_in_path(bin: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt as _;
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        // Ignore relative PATH entries (e.g. `.`) to prevent hijacking the sandbox binary in untrusted dirs.
        if !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(bin);
        if let Ok(meta) = std::fs::metadata(&candidate)
            && meta.is_file()
            && (meta.permissions().mode() & 0o111) != 0
        {
            return Some(candidate);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn probe_bwrap_usable() -> bool {
    use std::sync::OnceLock;
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| {
        let Some(bwrap_bin) = find_in_path("bwrap") else {
            return false;
        };
        std::process::Command::new(bwrap_bin)
            .args([
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--unshare-net",
                "--cap-drop",
                "ALL",
                "--new-session",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--",
                "/bin/sh",
                "-c",
                "true",
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

#[cfg(target_os = "linux")]
pub(super) fn detect_linux_backend() -> Option<LinuxSandboxBackend> {
    if probe_bwrap_usable() {
        return Some(LinuxSandboxBackend::Bubblewrap);
    }
    landlock::probe_abi_version().map(|abi_version| LinuxSandboxBackend::Landlock { abi_version })
}

#[cfg(target_os = "linux")]
pub(super) mod landlock {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::sync::OnceLock;

    use super::LandlockPolicy;

    // Landlock syscall numbers are architecture-independent across modern Linux (x86_64, aarch64, etc.).
    const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
    const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;

    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    const FS_EXECUTE: u64 = 1 << 0;
    const FS_WRITE_FILE: u64 = 1 << 1;
    const FS_READ_FILE: u64 = 1 << 2;
    const FS_READ_DIR: u64 = 1 << 3;
    const FS_REMOVE_DIR: u64 = 1 << 4;
    const FS_REMOVE_FILE: u64 = 1 << 5;
    const FS_MAKE_CHAR: u64 = 1 << 6;
    const FS_MAKE_DIR: u64 = 1 << 7;
    const FS_MAKE_REG: u64 = 1 << 8;
    const FS_MAKE_SOCK: u64 = 1 << 9;
    const FS_MAKE_FIFO: u64 = 1 << 10;
    const FS_MAKE_BLOCK: u64 = 1 << 11;
    const FS_MAKE_SYM: u64 = 1 << 12;
    const FS_REFER: u64 = 1 << 13; // ABI v2 (Linux 5.19)
    const FS_TRUNCATE: u64 = 1 << 14; // ABI v3 (Linux 6.2)
    const FS_IOCTL_DEV: u64 = 1 << 15; // ABI v5 (Linux 6.10)

    const NET_BIND_TCP: u64 = 1 << 0; // ABI v4 (Linux 6.7)
    const NET_CONNECT_TCP: u64 = 1 << 1; // ABI v4 (Linux 6.7)
    const SCOPE_ABSTRACT_UNIX_SOCKET: u64 = 1 << 0; // ABI v6 (Linux 6.12)
    const SCOPE_SIGNAL: u64 = 1 << 1; // ABI v6 (Linux 6.12)

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
        scoped: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: libc::c_int,
    }

    pub(in crate::sandbox) struct PreparedRule {
        path: CString,
        allowed_access: u64,
        required: bool,
        allow_symlink: bool,
    }

    /// Pre-validated Landlock ruleset ready for async-signal-safe application inside `pre_exec`.
    pub(in crate::sandbox) struct PreparedLandlock {
        abi_version: u32,
        handled_access_fs: u64,
        handled_access_net: u64,
        rules: Vec<PreparedRule>,
    }

    pub(in crate::sandbox) fn probe_abi_version() -> Option<u32> {
        static ABI: OnceLock<Option<u32>> = OnceLock::new();
        *ABI.get_or_init(|| {
            // SAFETY: querying the supported Landlock ABI version with NULL attr and size 0.
            let res = unsafe {
                libc::syscall(
                    SYS_LANDLOCK_CREATE_RULESET,
                    std::ptr::null::<libc::c_void>(),
                    0usize,
                    LANDLOCK_CREATE_RULESET_VERSION as libc::c_ulong,
                )
            };
            if res >= 1 { Some(res as u32) } else { None }
        })
    }

    fn handled_fs_for_abi(abi: u32) -> u64 {
        let mut mask = FS_EXECUTE
            | FS_WRITE_FILE
            | FS_READ_FILE
            | FS_READ_DIR
            | FS_REMOVE_DIR
            | FS_REMOVE_FILE
            | FS_MAKE_CHAR
            | FS_MAKE_DIR
            | FS_MAKE_REG
            | FS_MAKE_SOCK
            | FS_MAKE_FIFO
            | FS_MAKE_BLOCK
            | FS_MAKE_SYM;
        if abi >= 2 {
            mask |= FS_REFER;
        }
        if abi >= 3 {
            mask |= FS_TRUNCATE;
        }
        if abi >= 5 {
            mask |= FS_IOCTL_DEV;
        }
        mask
    }

    fn ro_access(is_dir: bool, _abi: u32) -> u64 {
        let mut mask = FS_EXECUTE | FS_READ_FILE;
        if is_dir {
            mask |= FS_READ_DIR;
        }
        mask
    }

    fn rw_access(is_dir: bool, abi: u32) -> u64 {
        if is_dir {
            handled_fs_for_abi(abi)
        } else {
            let mut mask = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE;
            if abi >= 3 {
                mask |= FS_TRUNCATE;
            }
            if abi >= 5 {
                mask |= FS_IOCTL_DEV;
            }
            mask
        }
    }

    impl PreparedLandlock {
        #[cfg(test)]
        pub(in crate::sandbox) fn from_policy(policy: &LandlockPolicy, abi_version: u32) -> Self {
            Self::from_policy_with_required(policy, abi_version, &[])
                .expect("empty required paths cannot fail preparation")
        }

        #[cfg(test)]
        pub(in crate::sandbox) fn rule_count(&self) -> usize {
            self.rules.len()
        }

        pub(in crate::sandbox) fn from_policy_with_required(
            policy: &LandlockPolicy,
            abi_version: u32,
            required_paths: &[std::path::PathBuf],
        ) -> Result<Self, String> {
            let handled_access_fs = handled_fs_for_abi(abi_version);
            let handled_access_net = if policy.block_tcp_network && abi_version >= 4 {
                NET_BIND_TCP | NET_CONNECT_TCP
            } else {
                0
            };

            let mut rules = Vec::with_capacity(
                policy.read_only_paths.len()
                    + policy.read_dir_only_paths.len()
                    + policy.read_write_paths.len(),
            );

            for p in &policy.read_only_paths {
                let allow_symlink = p == std::path::Path::new("/proc/self");
                let meta_res = if allow_symlink {
                    std::fs::metadata(p)
                } else {
                    std::fs::symlink_metadata(p)
                };
                if let Ok(meta) = meta_res
                    && (allow_symlink || !meta.file_type().is_symlink())
                    && let Ok(cpath) = CString::new(p.as_os_str().as_bytes())
                {
                    rules.push(PreparedRule {
                        path: cpath,
                        allowed_access: ro_access(meta.is_dir(), abi_version),
                        required: false,
                        allow_symlink,
                    });
                }
            }
            for p in &policy.read_dir_only_paths {
                if let Ok(meta) = std::fs::symlink_metadata(p)
                    && !meta.file_type().is_symlink()
                    && meta.is_dir()
                    && let Ok(cpath) = CString::new(p.as_os_str().as_bytes())
                {
                    rules.push(PreparedRule {
                        path: cpath,
                        allowed_access: FS_READ_DIR,
                        required: false,
                        allow_symlink: false,
                    });
                }
            }
            for p in &policy.read_write_paths {
                let required = required_paths.iter().any(|req| req == p);
                match std::fs::symlink_metadata(p) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        if required {
                            return Err(format!(
                                "required Landlock path `{}` is a symlink",
                                p.display()
                            ));
                        }
                    }
                    Ok(meta) => match CString::new(p.as_os_str().as_bytes()) {
                        Ok(cpath) => {
                            rules.push(PreparedRule {
                                path: cpath,
                                allowed_access: rw_access(meta.is_dir(), abi_version),
                                required,
                                allow_symlink: false,
                            });
                        }
                        Err(err) if required => {
                            return Err(format!(
                                "required Landlock path `{}` contains interior NUL byte: {err}",
                                p.display()
                            ));
                        }
                        Err(_) => {}
                    },
                    Err(err) if required => {
                        return Err(format!(
                            "required Landlock path `{}` is inaccessible: {err}",
                            p.display()
                        ));
                    }
                    Err(_) => {}
                }
            }

            for req in required_paths {
                if !policy.read_write_paths.iter().any(|p| p == req) {
                    return Err(format!(
                        "required Landlock path `{}` was excluded from the read-write policy",
                        req.display()
                    ));
                }
            }

            Ok(Self {
                abi_version,
                handled_access_fs,
                handled_access_net,
                rules,
            })
        }

        /// Applies the Landlock ruleset in the forked child process right before `exec`.
        /// Uses strictly async-signal-safe raw syscalls with zero heap allocations.
        pub(in crate::sandbox) fn apply_in_child(&self) -> std::io::Result<()> {
            let scoped = if self.abi_version >= 6 {
                SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL
            } else {
                0
            };
            let attr = LandlockRulesetAttr {
                handled_access_fs: self.handled_access_fs,
                handled_access_net: self.handled_access_net,
                scoped,
            };
            let attr_size: usize = if self.abi_version >= 6 {
                std::mem::size_of::<LandlockRulesetAttr>()
            } else if self.abi_version >= 4 {
                std::mem::size_of::<u64>() * 2
            } else {
                std::mem::size_of::<u64>()
            };

            // SAFETY: valid pointer to repr(C) `LandlockRulesetAttr` sized for the kernel ABI.
            let ruleset_fd = unsafe {
                libc::syscall(
                    SYS_LANDLOCK_CREATE_RULESET,
                    &attr as *const LandlockRulesetAttr,
                    attr_size,
                    0 as libc::c_ulong,
                )
            };
            if ruleset_fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let ruleset_fd = ruleset_fd as libc::c_int;

            for rule in &self.rules {
                // SAFETY: `rule.path` is a NUL-terminated CString prepared prior to `fork`.
                // Use `O_NOFOLLOW` on every path except `/proc/self` so a symlink swapped in by a
                // sandboxed process can never grant Landlock rules to an arbitrary host target.
                let open_flags = if rule.allow_symlink {
                    libc::O_PATH | libc::O_CLOEXEC
                } else {
                    libc::O_PATH | libc::O_CLOEXEC | libc::O_NOFOLLOW
                };
                let fd = unsafe { libc::open(rule.path.as_ptr(), open_flags) };
                if fd < 0 {
                    if rule.required {
                        let err = std::io::Error::last_os_error();
                        unsafe {
                            libc::close(ruleset_fd);
                        }
                        return Err(err);
                    }
                    continue;
                }
                // `open(..., O_PATH | O_NOFOLLOW)` returns an `O_PATH` fd to the symlink inode
                // itself rather than failing with `ELOOP`; verify with `fstat` and reject symlinks.
                if !rule.allow_symlink {
                    let mut st: libc::stat = unsafe { std::mem::zeroed() };
                    let fstat_rc = unsafe { libc::fstat(fd, &mut st) };
                    if fstat_rc < 0 || (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
                        unsafe {
                            libc::close(fd);
                        }
                        if rule.required {
                            let err = if fstat_rc < 0 {
                                std::io::Error::last_os_error()
                            } else {
                                std::io::Error::from_raw_os_error(libc::ELOOP)
                            };
                            unsafe {
                                libc::close(ruleset_fd);
                            }
                            return Err(err);
                        }
                        continue;
                    }
                }
                let path_beneath = LandlockPathBeneathAttr {
                    allowed_access: rule.allowed_access,
                    parent_fd: fd,
                };
                // SAFETY: valid packed `LandlockPathBeneathAttr` referencing open `O_PATH` fd.
                let rc = unsafe {
                    libc::syscall(
                        SYS_LANDLOCK_ADD_RULE,
                        ruleset_fd as libc::c_long,
                        LANDLOCK_RULE_PATH_BENEATH as libc::c_ulong,
                        &path_beneath as *const LandlockPathBeneathAttr,
                        0 as libc::c_ulong,
                    )
                };
                let add_err = if rc < 0 && rule.required {
                    Some(std::io::Error::last_os_error())
                } else {
                    None
                };
                // SAFETY: closing the temporary `O_PATH` descriptor.
                unsafe {
                    libc::close(fd);
                }
                if let Some(err) = add_err {
                    unsafe {
                        libc::close(ruleset_fd);
                    }
                    return Err(err);
                }
                if rc < 0 {
                    continue;
                }
            }

            // Landlock requires `PR_SET_NO_NEW_PRIVS` before `landlock_restrict_self`.
            // SAFETY: standard `prctl` call with pointer-width integer arguments.
            if unsafe {
                libc::prctl(
                    libc::PR_SET_NO_NEW_PRIVS,
                    1 as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                )
            } != 0
            {
                let err = std::io::Error::last_os_error();
                unsafe {
                    libc::close(ruleset_fd);
                }
                return Err(err);
            }

            // SAFETY: enforces the finalized ruleset on the current child process.
            let restrict_rc = unsafe {
                libc::syscall(
                    SYS_LANDLOCK_RESTRICT_SELF,
                    ruleset_fd as libc::c_long,
                    0 as libc::c_ulong,
                )
            };
            let restrict_err = if restrict_rc < 0 {
                Some(std::io::Error::last_os_error())
            } else {
                None
            };
            unsafe {
                libc::close(ruleset_fd);
            }
            if let Some(err) = restrict_err {
                return Err(err);
            }
            Ok(())
        }
    }
}
