use std::path::{Path, PathBuf};

use super::linux::{collect_bwrap_path_rule_scan, has_symlink_pointing_to_sensitive};
use super::paths::{
    is_safe_sandbox_temp_dir, is_sensitive_path, is_shared_system_temp_dir,
    is_system_denylisted_path, path_eq_fs, path_starts_with_fs, resolve_best_effort,
    sensitive_targets,
};

/// Escapes a filesystem path for inclusion inside a Seatbelt SBPL string literal.
pub(super) fn sbpl_escape(path: &Path) -> String {
    let raw = path.display().to_string();
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Formats a POSIX ERE string as a macOS Seatbelt `(regex ...)` operand.
///
/// Prefers Seatbelt's `#"..."` raw regex literal (which passes backslashes directly to the regex
/// engine so `\.` matches a literal dot) whenever the regex contains no `"`. Because macOS
/// `/usr/bin/sandbox-exec` does **not** recognize `\"` inside `#"..."` raw literals, any regex
/// containing `"` falls back to a standard SBPL `"..."` string literal with `\` and `"` escaped.
/// Control characters are always stripped.
pub(super) fn sbpl_regex_expr(regex: &str) -> String {
    if !regex.contains('"') {
        let mut out = String::with_capacity(regex.len() + 3);
        out.push_str("#\"");
        for ch in regex.chars() {
            if !ch.is_control() {
                out.push(ch);
            }
        }
        out.push('"');
        out
    } else {
        let mut out = String::with_capacity(regex.len() + 8);
        out.push('"');
        for ch in regex.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                c if c.is_control() => {}
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }
}

/// Builds a macOS Seatbelt SBPL profile allowing workspace + temp writes only, denying reads of
/// sensitive credential folders, and optionally denying outbound network connections.
pub fn build_macos_seatbelt_profile(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
) -> String {
    build_macos_seatbelt_profile_with_extras(workspace_root, home_dir, temp_dir, allow_network, &[])
}

/// Variant of [`build_macos_seatbelt_profile`] granting additional write subpaths (e.g. `~/.cargo`).
pub fn build_macos_seatbelt_profile_with_extras(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> String {
    let targets = sensitive_targets(home_dir, Some(workspace_root));
    build_macos_seatbelt_profile_inner(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        &targets,
        &crate::path_rules::PathBoundaryRules::default(),
    )
    .expect("empty path_rules cannot trigger scan truncation")
}

pub(super) fn build_macos_seatbelt_profile_inner(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Result<String, String> {
    let ws_resolved = resolve_best_effort(workspace_root);
    let ws = sbpl_escape(&ws_resolved);
    let mut writable_roots: Vec<PathBuf> = vec![ws_resolved.clone()];
    let mut tmp_rules = String::new();
    let mut unix_sock_subpaths = format!("  (subpath \"{ws}\")\n");
    if is_safe_sandbox_temp_dir(temp_dir, home_dir) {
        let tmp_raw = sbpl_escape(temp_dir);
        let tmp_canon = resolve_best_effort(temp_dir);
        let tmp_canon_esc = sbpl_escape(&tmp_canon);
        writable_roots.push(temp_dir.to_path_buf());
        if tmp_canon != temp_dir {
            writable_roots.push(tmp_canon.clone());
        }
        tmp_rules.push_str(&format!("  (subpath \"{tmp_raw}\")\n"));
        if tmp_canon_esc != tmp_raw {
            tmp_rules.push_str(&format!("  (subpath \"{tmp_canon_esc}\")\n"));
        }
        if !is_shared_system_temp_dir(temp_dir) {
            unix_sock_subpaths.push_str(&format!("  (subpath \"{tmp_raw}\")\n"));
            if tmp_canon_esc != tmp_raw {
                unix_sock_subpaths.push_str(&format!("  (subpath \"{tmp_canon_esc}\")\n"));
            }
        }
    }

    let mut rules = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow process-fork)\n\
         (allow process-exec*)\n\
         (allow process-info* (target same-sandbox))\n\
         (allow signal (target same-sandbox))\n\
         (allow sysctl-read)\n\
         (allow mach-lookup\n\
         \x20 (global-name \"com.apple.system.logger\")\n\
         \x20 (global-name \"com.apple.system.opendirectoryd.libinfo\")\n\
         \x20 (global-name \"com.apple.system.opendirectoryd.membership\")\n\
         \x20 (global-name \"com.apple.system.notification_center\")\n\
         \x20 (global-name \"com.apple.cfprefsd.daemon\")\n\
         \x20 (global-name \"com.apple.cfprefsd.agent\")\n\
         \x20 (global-name \"com.apple.CoreServices.coreservicesd\")\n\
         \x20 (global-name \"com.apple.bsd.dirhelper\")\n\
         \x20 (global-name \"com.apple.FSEvents\"))\n\
         (allow file-read*)\n\
         (allow file-ioctl (literal \"/dev/null\"))\n",
    );

    // Restrict file writes strictly to the workspace, isolated session temp dir, configured caches, and /dev/null.
    let mut extra_rules = String::new();
    for path in extra_writable {
        let resolved = resolve_best_effort(path);
        if !is_sensitive_path(path, home_dir)
            && !is_sensitive_path(&resolved, home_dir)
            && !is_system_denylisted_path(path, &resolved)
            && !has_symlink_pointing_to_sensitive(path, home_dir)
        {
            writable_roots.push(resolved.clone());
            let esc = sbpl_escape(&resolved);
            extra_rules.push_str(&format!("  (subpath \"{esc}\")\n"));
        }
    }
    rules.push_str(&format!(
        "(allow file-write*\n\
         \x20 (subpath \"{ws}\")\n\
         {tmp_rules}\
         {extra_rules}\
         \x20 (literal \"/dev/null\")\n\
         \x20 (literal \"/dev/dtracehelper\"))\n"
    ));

    // Explicitly deny `/dev/tty` reads (preventing host TTY snooping; write and ioctl are already
    // denied by default) and BOTH reading and writing sensitive credential directories/files.
    // Emitted AFTER `(allow file-write* ...)` because Seatbelt uses last-match-wins precedence.
    rules.push_str("(deny file-read* (literal \"/dev/tty\"))\n");
    let mut protected_sensitive_ancestors = std::collections::BTreeSet::new();
    for target in sensitive {
        let esc = sbpl_escape(target);
        let target_posix = target.to_string_lossy().replace('\\', "/");
        let ci_re = crate::path_rules::seatbelt_abs_subpath_ci_regex(&target_posix);
        let re_expr = sbpl_regex_expr(&ci_re);
        rules.push_str(&format!(
            "(deny file-read* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n\
             (deny file-write* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n"
        ));
        // When a writable root (e.g. `$HOME` workspace or an `extra_writable` ancestor of
        // `$CARGO_HOME/credentials.toml`) contains a nested sensitive path, deny `file-write-unlink`
        // on every intermediate ancestor directory so `mv ~/.config ~/.config_moved` cannot move
        // sensitive targets out from under Seatbelt's lexical path rules.
        for wroot in &writable_roots {
            if path_starts_with_fs(target, wroot) && !path_eq_fs(target, wroot) {
                let mut cur = target.parent();
                while let Some(anc) = cur {
                    if !path_starts_with_fs(anc, wroot) || path_eq_fs(anc, wroot) {
                        break;
                    }
                    let s = anc.to_string_lossy().replace('\\', "/");
                    let trimmed = s.trim_end_matches('/').to_string();
                    if !trimmed.is_empty() {
                        protected_sensitive_ancestors.insert(trimmed);
                    }
                    cur = anc.parent();
                }
            }
        }
    }
    for ancestor in protected_sensitive_ancestors {
        let re = crate::path_rules::seatbelt_abs_exact_ci_regex(&ancestor);
        let re_expr = sbpl_regex_expr(&re);
        rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
    }
    if !path_rules.is_empty() {
        let ws_posix = ws_resolved.to_string_lossy().replace('\\', "/");
        let ws_posix = ws_posix.trim_end_matches('/');
        let mut protected_ancestors = std::collections::BTreeSet::new();
        let mut protected_glob_ancestors = std::collections::BTreeSet::new();
        for rule in path_rules
            .hidden_paths
            .iter()
            .chain(path_rules.write_protected_paths.iter())
        {
            let Some(norm) = crate::path_rules::normalize_path_rule(rule) else {
                continue;
            };
            let trimmed = norm.trim_matches('/');
            let mut prefix = String::new();
            let mut has_wild = false;
            let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
            if segs.len() > 1 {
                for seg in &segs[..segs.len() - 1] {
                    if *seg == "**" {
                        has_wild = true;
                        if !prefix.is_empty() {
                            prefix.push('/');
                        }
                        prefix.push_str(seg);
                        continue;
                    }
                    if seg.contains('*') || seg.contains('?') {
                        has_wild = true;
                    }
                    if !prefix.is_empty() {
                        prefix.push('/');
                    }
                    prefix.push_str(seg);
                    if has_wild {
                        protected_glob_ancestors.insert(prefix.clone());
                    } else {
                        protected_ancestors.insert(prefix.clone());
                    }
                }
            }
        }
        // Protect existing ancestor directories of matched hidden/write-protected paths from
        // `rename(2)` (closing both single-segment moves into `$TMPDIR`/`extra_writable` and
        // `**`-prefixed directory renames inside the workspace), and deny resolved symlink
        // targets of hidden and write-protected workspace symlinks (both external and in-workspace
        // targets whose canonical paths do not themselves match the lexical rule).
        let scan = collect_bwrap_path_rule_scan(&ws_resolved, home_dir, path_rules, 256);
        let (hidden_hits, ro_hits, truncated) = (scan.hidden, scan.ro, scan.truncated);
        for link_par in &scan.ro_link_parents {
            if let Ok(rel) = link_par.strip_prefix(&ws_resolved) {
                let mut cur = Some(rel);
                while let Some(par) = cur {
                    let rel_posix = par.to_string_lossy().replace('\\', "/");
                    let rel_posix = rel_posix.trim_matches('/');
                    if !rel_posix.is_empty() {
                        protected_ancestors.insert(rel_posix.to_string());
                    }
                    cur = par.parent();
                }
            }
        }
        if truncated
            && (!path_rules.hidden_paths.is_empty()
                || !path_rules.write_protected_paths.is_empty())
        {
            let active_rule = if !path_rules.hidden_paths.is_empty() {
                "`permissions.hidden_paths`"
            } else {
                "`permissions.write_protected_paths`"
            };
            return Err(format!(
                "macOS Seatbelt sandbox refused to execute: workspace `{}` exceeded path_rules scan cap while {active_rule} is active; narrow path rules or run unsandboxed with explicit approval.",
                ws_resolved.display()
            ));
        }
        let ws_roots = std::slice::from_ref(&ws_resolved);
        let mut resolved_hidden_targets: Vec<PathBuf> = Vec::new();
        let mut resolved_ro_targets: Vec<PathBuf> = Vec::new();
        for (h_path, _) in &hidden_hits {
            if let Ok(rel) = h_path.strip_prefix(&ws_resolved) {
                let mut cur = rel.parent();
                while let Some(par) = cur {
                    let rel_posix = par.to_string_lossy().replace('\\', "/");
                    let rel_posix = rel_posix.trim_matches('/');
                    if !rel_posix.is_empty() {
                        protected_ancestors.insert(rel_posix.to_string());
                    }
                    cur = par.parent();
                }
                if !path_rules.is_hidden(h_path, ws_roots)
                    && !resolved_hidden_targets.contains(h_path)
                {
                    resolved_hidden_targets.push(h_path.clone());
                }
            } else if !resolved_hidden_targets.contains(h_path) {
                resolved_hidden_targets.push(h_path.clone());
            }
        }
        for ro_path in &ro_hits {
            if let Ok(rel) = ro_path.strip_prefix(&ws_resolved) {
                let mut cur = rel.parent();
                while let Some(par) = cur {
                    let rel_posix = par.to_string_lossy().replace('\\', "/");
                    let rel_posix = rel_posix.trim_matches('/');
                    if !rel_posix.is_empty() {
                        protected_ancestors.insert(rel_posix.to_string());
                    }
                    cur = par.parent();
                }
                if path_rules.matching_write_protected_rule(ro_path, ws_roots).is_none()
                    && !resolved_ro_targets.contains(ro_path)
                {
                    resolved_ro_targets.push(ro_path.clone());
                }
            } else if !resolved_ro_targets.contains(ro_path) {
                resolved_ro_targets.push(ro_path.clone());
            }
        }
        for ancestor in protected_ancestors {
            let re = crate::path_rules::seatbelt_exact_ci_regex(ws_posix, &ancestor);
            let re_expr = sbpl_regex_expr(&re);
            rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
        }
        for ancestor in protected_glob_ancestors {
            let re = crate::path_rules::seatbelt_glob_exact_ci_regex(ws_posix, &ancestor);
            let re_expr = sbpl_regex_expr(&re);
            rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
        }
        for target in resolved_hidden_targets {
            let esc = sbpl_escape(&target);
            let target_posix = target.to_string_lossy().replace('\\', "/");
            let ci_re = crate::path_rules::seatbelt_abs_subpath_ci_regex(&target_posix);
            let re_expr = sbpl_regex_expr(&ci_re);
            rules.push_str(&format!(
                "(deny file-read* file-write* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n"
            ));
        }
        for target in resolved_ro_targets {
            let esc = sbpl_escape(&target);
            let target_posix = target.to_string_lossy().replace('\\', "/");
            let ci_re = crate::path_rules::seatbelt_abs_subpath_ci_regex(&target_posix);
            let re_expr = sbpl_regex_expr(&ci_re);
            rules.push_str(&format!(
                "(deny file-write* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n"
            ));
        }
        // Also collect other writable roots (`temp_dir` and safe `extra_writable`) so
        // single-segment rules (e.g. `.env`, `secrets/`, `tests/`) remain denied even if a
        // newly created directory is renamed across same-volume writable roots.
        // If any writable root is a strict ancestor of `ws_resolved` (e.g. `~/go` containing
        // workspace `~/go/src/org/repo`), deny `file-write-unlink` on `ws_resolved` and every
        // intermediate ancestor up to that root so a sandboxed command cannot `mv` the workspace
        // out from under Seatbelt's `^<ws_resolved>/...` path-rule regexes.
        let mut extra_rule_roots: Vec<String> = Vec::new();
        let mut protected_ws_ancestors = std::collections::BTreeSet::new();
        let mut record_ws_ancestors_under = |writable_root: &Path| {
            if path_starts_with_fs(&ws_resolved, writable_root)
                && !path_eq_fs(&ws_resolved, writable_root)
            {
                let mut cur = ws_resolved.as_path();
                while path_starts_with_fs(cur, writable_root) && !path_eq_fs(cur, writable_root) {
                    let s = cur.to_string_lossy().replace('\\', "/");
                    let trimmed = s.trim_end_matches('/').to_string();
                    if !trimmed.is_empty() {
                        protected_ws_ancestors.insert(trimmed);
                    }
                    let Some(par) = cur.parent() else {
                        break;
                    };
                    cur = par;
                }
            }
        };
        if is_safe_sandbox_temp_dir(temp_dir, home_dir) {
            let tmp_canon = resolve_best_effort(temp_dir);
            record_ws_ancestors_under(temp_dir);
            record_ws_ancestors_under(&tmp_canon);
            for p in [temp_dir, tmp_canon.as_path()] {
                let s = p.to_string_lossy().replace('\\', "/");
                let trimmed = s.trim_end_matches('/').to_string();
                if !trimmed.is_empty() && trimmed != ws_posix && !extra_rule_roots.contains(&trimmed) {
                    extra_rule_roots.push(trimmed);
                }
            }
        }
        for path in extra_writable {
            let resolved = resolve_best_effort(path);
            if !is_sensitive_path(path, home_dir)
                && !is_sensitive_path(&resolved, home_dir)
                && !is_system_denylisted_path(path, &resolved)
                && !has_symlink_pointing_to_sensitive(path, home_dir)
            {
                record_ws_ancestors_under(&resolved);
                let s = resolved.to_string_lossy().replace('\\', "/");
                let trimmed = s.trim_end_matches('/').to_string();
                if !trimmed.is_empty() && trimmed != ws_posix && !extra_rule_roots.contains(&trimmed) {
                    extra_rule_roots.push(trimmed);
                }
            }
        }
        for ancestor in protected_ws_ancestors {
            let re = crate::path_rules::seatbelt_abs_exact_ci_regex(&ancestor);
            let re_expr = sbpl_regex_expr(&re);
            rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
        }
        for rule in &path_rules.hidden_paths {
            if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(ws_posix, rule) {
                let re_expr = sbpl_regex_expr(&re);
                rules.push_str(&format!(
                    "(deny file-read* file-write* (regex {re_expr}))\n"
                ));
            }
            if let Some(norm) = crate::path_rules::normalize_path_rule(rule)
                && (!norm.trim_end_matches('/').contains('/') || norm.starts_with("**/"))
            {
                for extra_root in &extra_rule_roots {
                    if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(extra_root, rule) {
                        let re_expr = sbpl_regex_expr(&re);
                        rules.push_str(&format!(
                            "(deny file-read* file-write* (regex {re_expr}))\n"
                        ));
                    }
                }
            }
        }
        for rule in &path_rules.write_protected_paths {
            if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(ws_posix, rule) {
                let re_expr = sbpl_regex_expr(&re);
                rules.push_str(&format!("(deny file-write* (regex {re_expr}))\n"));
            }
            if let Some(norm) = crate::path_rules::normalize_path_rule(rule)
                && (!norm.trim_end_matches('/').contains('/') || norm.starts_with("**/"))
            {
                for extra_root in &extra_rule_roots {
                    if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(extra_root, rule) {
                        let re_expr = sbpl_regex_expr(&re);
                        rules.push_str(&format!("(deny file-write* (regex {re_expr}))\n"));
                    }
                }
            }
        }
    }

    if allow_network {
        rules.push_str(
            "(allow mach-lookup\n\
             \x20 (global-name \"com.apple.SystemConfiguration.configd\")\n\
             \x20 (global-name \"com.apple.SystemConfiguration.DNSConfiguration\")\n\
             \x20 (global-name \"com.apple.networkd\")\n\
             \x20 (global-name \"com.apple.dnssd.service\")\n\
             \x20 (global-name \"com.apple.mDNSResponder\")\n\
             \x20 (global-name \"com.apple.trustd.agent\"))\n\
             (allow network-outbound (remote ip))\n\
             (allow network-inbound (local ip))\n\
             (allow network-bind (local ip))\n",
        );
    }
    // Confine local UNIX domain sockets to workspace & dedicated temp directories in BOTH
    // offline and network-enabled modes so sandboxed commands cannot connect to host
    // SSH/GPG/Docker/tmux sockets. `(remote|local unix-socket ...)` accepts only a single
    // filter expression in Apple Seatbelt SBPL, so wrap the subpaths in `(require-any ...)`.
    let mut outbound_unix_sock_filters = unix_sock_subpaths.clone();
    if allow_network {
        // macOS `getaddrinfo` / `libsystem_dnssd` resolves DNS over `/private/var/run/mDNSResponder`.
        outbound_unix_sock_filters
            .push_str("  (path-literal \"/private/var/run/mDNSResponder\")\n");
    }
    rules.push_str(&format!(
        "(allow network-outbound (remote unix-socket (require-any\n{outbound_unix_sock_filters})))\n\
         (allow network-inbound (local unix-socket (require-any\n{unix_sock_subpaths})))\n\
         (allow network-bind (local unix-socket (require-any\n{unix_sock_subpaths})))\n"
    ));

    Ok(rules)
}
