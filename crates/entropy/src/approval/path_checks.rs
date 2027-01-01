//! Workspace symlink-escape detection, unquoted shell-glob detection, and `hidden_paths` /
//! `write_protected_paths` boundary checks for `ApprovalRules`.

use serde_json::Value;

use super::dangerous::{
    expand_brace_candidates, extract_cd_or_pushd_target, extract_embedded_shell_commands,
    extract_env_chdir_dirs, extract_piped_echo_printf_commands, find_exec_commands,
    reconstruct_shell_command, xargs_command_start,
};
use super::safety::{
    has_dangerous_builtin_exec_flags, is_builtin_safe_command, is_safe_relative_cd_segment,
    is_safe_stdin_pipeline_filter, split_safe_unix_and_chains, split_safe_unix_pipeline,
};
use super::shell_parse::{
    ScanParenResult, has_shell_metacharacters, normalize_cmd_basename, scan_dollar_brace_end,
    shell_split_unquote, shell_split_unquote_for_deny_with_herestrings, shell_split_unquote_impl,
    split_shell_segments_checked, strip_env_and_wrappers,
};
use super::{ApprovalRules, parse_bash_args_object};

impl ApprovalRules {
    /// Returns `true` when `command` (or its explicit `cwd`) references any path matching
    /// `self.hidden_paths`, preventing auto-allow of read-only `bash` commands (e.g. `rg . .env`,
    /// `ls secrets/`, `diff Cargo.toml .env`, `git show HEAD:.env`) without explicit user approval.
    pub(super) fn bash_command_touches_hidden_path(&self, command: &str, cwd: Option<&str>) -> bool {
        if self.hidden_paths.is_empty() {
            return false;
        }
        bash_command_touches_path_rules_depth(&self.hidden_paths, command, cwd, 0, false)
    }

    /// Returns `true` when `permissions.write_protected_paths` is configured without OS sandbox
    /// enforcement, `command` is not strictly a built-in read-only inspection command/pipeline,
    /// and `command` (or its `cwd`) references any write-protected path, exact strict ancestor
    /// directory of a multi-segment write-protected rule, or unquoted shell glob.
    pub(super) fn bash_command_mutates_write_protected_path(&self, command: &str, cwd: Option<&str>) -> bool {
        if self.write_protected_paths.is_empty() || self.sandbox_enforces_path_rules {
            return false;
        }
        if is_builtin_readonly_only_command(command) {
            return false;
        }
        bash_command_touches_path_rules_depth(&self.write_protected_paths, command, cwd, 0, true)
            || bash_command_has_unquoted_glob_depth(command, 0)
    }

    /// Checks boundary guards for `worktree` sub-agent `bash` calls.
    ///
    /// Always checks workspace-escaping symlinks (even when an OS sandbox is active, since
    /// Seatbelt/Bubblewrap/Landlock permit reading non-denylisted host files). When the OS
    /// sandbox is disabled (`!sandbox_enabled`), also enforces `hidden_paths`,
    /// `write_protected_paths`, and unsandboxed bulk-reader guards.
    pub(crate) fn check_worktree_bash_boundary(
        &self,
        effective_args: &str,
        workspace_root: &std::path::Path,
        sandbox_enabled: bool,
    ) -> Option<&'static str> {
        if self.bash_command_escapes_workspace_via_symlink(effective_args, workspace_root) {
            return Some(
                "bash arguments traverse a symlink escaping the workspace or touching restricted paths",
            );
        }
        if !sandbox_enabled {
            let parsed = parse_bash_args_object(effective_args);
            let cmd = parsed
                .as_ref()
                .and_then(|v| v.get("command"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim();
            let cwd = parsed
                .as_ref()
                .and_then(|v| v.get("cwd"))
                .and_then(Value::as_str);
            if !cmd.is_empty() {
                if self.bash_command_touches_hidden_path(cmd, cwd) {
                    return Some("bash command references a configured hidden_paths target");
                }
                if !self.hidden_paths.is_empty()
                    && self.bash_command_unsandboxed_bulk_reader_with_hidden_paths_depth(cmd, 0, false)
                {
                    return Some(
                        "unsandboxed bulk-reader command could expose configured hidden_paths",
                    );
                }
                if !self.write_protected_paths.is_empty()
                    && !is_builtin_readonly_only_command(cmd)
                    && (bash_command_touches_path_rules_depth(
                        &self.write_protected_paths,
                        cmd,
                        cwd,
                        0,
                        true,
                    ) || bash_command_has_unquoted_glob_depth(cmd, 0))
                {
                    return Some(
                        "unsandboxed bash command may mutate a configured write_protected_paths target",
                    );
                }
            }
        }
        None
    }

    /// Checks on-disk symlink resolution for `bash` command arguments and `cwd` against
    /// `workspace_root`, returning `true` when an auto-allowed unsandboxed command would follow a
    /// workspace symlink outside `workspace_root` or into a configured `hidden_paths` (or
    /// `write_protected_paths` for mutating commands) target.
    pub fn bash_command_escapes_workspace_via_symlink(
        &self,
        raw_args: &str,
        workspace_root: &std::path::Path,
    ) -> bool {
        self.bash_command_escapes_workspace_via_symlink_with_default_cwd(
            raw_args,
            workspace_root,
            None,
        )
    }

    /// Variant of [`Self::bash_command_escapes_workspace_via_symlink`] that resolves relative
    /// command arguments against `default_cwd` (e.g. a persistent shell's live working directory)
    /// whenever the `bash` tool call omits an explicit `"cwd"`.
    pub fn bash_command_escapes_workspace_via_symlink_with_default_cwd(
        &self,
        raw_args: &str,
        workspace_root: &std::path::Path,
        default_cwd: Option<&std::path::Path>,
    ) -> bool {
        // Even when `sandbox_enforces_path_rules` is true, Seatbelt/Bubblewrap/Landlock permit
        // reading non-denylisted host files outside `workspace_root`, so external symlink escapes
        // must still be checked; only skip the in-workspace `hidden_paths`/`write_protected_paths`
        // sub-checks below when OS sandboxing already enforces them.
        let Ok(canon_root) = std::fs::canonicalize(workspace_root) else {
            return false;
        };
        let Some(parsed) = parse_bash_args_object(raw_args) else {
            return false;
        };
        let cmd = parsed
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim();
        if cmd.is_empty() {
            return false;
        }
        let readonly_only = is_builtin_readonly_only_command(cmd);
        let check_path_escape = |candidate: &std::path::Path| -> bool {
            // Walk prefixes from the candidate upward until an existing path is found so both
            // direct symlinks (`key -> ~/.ssh/id_rsa`) and paths through symlinked dirs
            // (`docs/id_rsa` where `docs -> ~/.ssh`, or `dangling_link/..`) are caught.
            let mut probe = candidate.to_path_buf();
            let mut tail: Vec<std::ffi::OsString> = Vec::new();
            let mut saw_symlink = false;
            loop {
                match std::fs::symlink_metadata(&probe) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            saw_symlink = true;
                        }
                        break;
                    }
                    Err(_) => {
                        if let Some(name) = probe.file_name() {
                            tail.push(name.to_os_string());
                        } else if matches!(
                            probe.components().next_back(),
                            Some(std::path::Component::ParentDir)
                        ) {
                            tail.push(std::ffi::OsString::from(".."));
                        } else if matches!(
                            probe.components().next_back(),
                            Some(std::path::Component::CurDir)
                        ) {
                            // Strip trailing `.` and keep probing parent components.
                        } else {
                            return false;
                        }
                        if !probe.pop() {
                            return false;
                        }
                    }
                }
            }
            // Also detect symlinked parent directories between `workspace_root` (or `canon_root`
            // when `workspace_root` itself traverses a symlink such as `/tmp` -> `/private/tmp`)
            // and `probe`.
            if !saw_symlink
                && let Some((base, rel)) =
                    crate::path_rules::strip_prefix_posix_fs(&probe, &canon_root)
                        .map(|rel| (canon_root.as_path(), rel))
                        .or_else(|| {
                            crate::path_rules::strip_prefix_posix_fs(&probe, workspace_root)
                                .map(|rel| (workspace_root, rel))
                        })
            {
                let mut cur = base.to_path_buf();
                for comp in std::path::Path::new(rel.as_ref()).components() {
                    cur.push(comp);
                    if std::fs::symlink_metadata(&cur)
                        .is_ok_and(|m| m.file_type().is_symlink())
                    {
                        saw_symlink = true;
                        break;
                    }
                }
            }
            if !saw_symlink {
                return false;
            }
            let Ok(mut canon) = std::fs::canonicalize(&probe) else {
                // Dangling or unreadable symlink: fail closed and require user confirmation.
                return true;
            };
            for part in tail.into_iter().rev() {
                canon.push(part);
            }
            let canon = crate::path_rules::lexical_normalize(&canon);
            if !canon.starts_with(&canon_root) {
                return true;
            }
            if !self.sandbox_enforces_path_rules
                && let Ok(rel_canon) = canon.strip_prefix(&canon_root)
            {
                let rel_str = rel_canon.to_string_lossy().replace('\\', "/");
                if !rel_str.is_empty() {
                    if self
                        .hidden_paths
                        .iter()
                        .any(|r| crate::path_rules::path_matches_rule(&rel_str, r))
                    {
                        return true;
                    }
                    if !readonly_only
                        && self
                            .write_protected_paths
                            .iter()
                            .any(|r| crate::path_rules::path_matches_rule(&rel_str, r))
                    {
                        return true;
                    }
                }
            }
            false
        };

        let mut effective_dir = workspace_root.to_path_buf();
        if let Some(cwd_str) = parsed.get("cwd").and_then(Value::as_str).map(str::trim)
            && !cwd_str.is_empty()
        {
            let p = if std::path::Path::new(cwd_str).is_absolute() {
                std::path::PathBuf::from(cwd_str)
            } else {
                workspace_root.join(cwd_str)
            };
            if check_path_escape(&p) {
                return true;
            }
            effective_dir = p;
        } else if let Some(persisted) = default_cwd {
            let p = if persisted.is_absolute() {
                persisted.to_path_buf()
            } else {
                workspace_root.join(persisted)
            };
            if check_path_escape(&p) {
                return true;
            }
            effective_dir = p;
        }

        bash_command_escapes_workspace_via_symlink_depth(
            cmd,
            &effective_dir,
            &check_path_escape,
            0,
        )
    }
}

/// Entries the glob walk may inspect before giving up and treating the glob as escaping.
const MAX_GLOB_ESCAPE_ENTRIES: usize = 4_096;

/// Returns `true` when an unquoted shell glob in `path` could expand to something that escapes
/// the workspace (e.g. `rg KEY *` with a `docs -> ../outside` symlink in the folder).
///
/// Probing the literal token only finds a missing file, so each glob component is expanded
/// against the filesystem instead. It over-approximates: every entry in a globbed directory
/// counts, whether or not the pattern would match it, and a walk over budget counts as escaping.
fn glob_matches_escape_workspace(
    path: &std::path::Path,
    check_path_escape: &impl Fn(&std::path::Path) -> bool,
) -> bool {
    fn walk(
        dir: std::path::PathBuf,
        rest: &[std::path::Component<'_>],
        check_path_escape: &impl Fn(&std::path::Path) -> bool,
        budget: &mut usize,
    ) -> bool {
        let mut dir = dir;
        for (i, comp) in rest.iter().enumerate() {
            if !comp.as_os_str().to_string_lossy().contains(['*', '?', '[']) {
                dir.push(comp);
                continue;
            }
            let Ok(entries) = std::fs::read_dir(&dir) else {
                return false;
            };
            for entry in entries.flatten() {
                if *budget == 0 {
                    return true;
                }
                *budget -= 1;
                let entry_path = entry.path();
                if check_path_escape(&entry_path) {
                    return true;
                }
                if i + 1 < rest.len()
                    && entry_path.is_dir()
                    && walk(entry_path, &rest[i + 1..], check_path_escape, budget)
                {
                    return true;
                }
            }
            return false;
        }
        check_path_escape(&dir)
    }
    let components: Vec<_> = path.components().collect();
    let mut budget = MAX_GLOB_ESCAPE_ENTRIES;
    walk(std::path::PathBuf::new(), &components, check_path_escape, &mut budget)
}

fn bash_command_escapes_workspace_via_symlink_depth(
    cmd: &str,
    initial_dir: &std::path::Path,
    check_path_escape: &impl Fn(&std::path::Path) -> bool,
    depth: usize,
) -> bool {
    if depth > 4 {
        return true;
    }
    let (segments, seg_depth_exceeded) = split_shell_segments_checked(cmd);
    if seg_depth_exceeded {
        return true;
    }
    let mut pipe_tokens: Vec<Vec<String>> = Vec::with_capacity(segments.len());
    for seg in &segments {
        let (raw_tokens, _) = shell_split_unquote_for_deny_with_herestrings(seg);
        let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
        pipe_tokens.push(raw_tokens[stripped_start..].to_vec());
    }
    let pipe_slices: Vec<&[String]> = pipe_tokens.iter().map(Vec::as_slice).collect();
    for piped in extract_piped_echo_printf_commands(cmd, &pipe_slices) {
        if bash_command_escapes_workspace_via_symlink_depth(
            &piped,
            initial_dir,
            check_path_escape,
            depth + 1,
        ) {
            return true;
        }
    }
    let mut effective_dir = initial_dir.to_path_buf();
    let mut prev_dir: Option<std::path::PathBuf> = None;
    let mut dir_stack: Vec<std::path::PathBuf> = Vec::new();
    for seg in segments {
        let mut herestrings = Vec::new();
        let mut redir_targets = Vec::new();
        let tokens = shell_split_unquote_impl(
            &seg,
            true,
            Some(&mut herestrings),
            Some(&mut redir_targets),
        );
        let lower_tokens: Vec<String> = tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
        let stripped_start = tokens.len() - strip_env_and_wrappers(&tokens).len();
        let orig_tokens = &tokens[stripped_start..];
        let lower_slice = &lower_tokens[stripped_start..];
        // Apply any `env -C <dir>` / `env --chdir=<dir>` wrapper directory changes scoped to this
        // segment, checking each step for symlink escape.
        let mut seg_dir = effective_dir.clone();
        for chdir in extract_env_chdir_dirs(&tokens[..stripped_start]) {
            let next_dir = if std::path::Path::new(chdir).is_absolute() {
                std::path::PathBuf::from(chdir)
            } else {
                seg_dir.join(chdir)
            };
            if check_path_escape(&next_dir) {
                return true;
            }
            seg_dir = next_dir;
        }
        // Quoted patterns (e.g. `rg 'a.*b'`) never glob, so only expand when the shell would.
        let seg_has_unquoted_glob = segment_has_unquoted_glob(&seg);
        let check_candidate_str = |raw: &str, base_dir: &std::path::Path, allow_dash: bool| -> bool {
            let check_one = |cand: &str| -> bool {
                if cand.is_empty() || (!allow_dash && cand.starts_with('-')) {
                    return false;
                }
                let p = if std::path::Path::new(cand).is_absolute() {
                    std::path::PathBuf::from(cand)
                } else {
                    base_dir.join(cand)
                };
                check_path_escape(&p)
                    || (seg_has_unquoted_glob
                        && cand.contains(['*', '?', '['])
                        && glob_matches_escape_workspace(&p, check_path_escape))
            };
            if check_one(raw) {
                return true;
            }
            if raw.contains('{') && raw.contains('}') {
                match expand_brace_candidates(raw, 64, 4) {
                    None => return true,
                    Some(expanded) => {
                        if expanded.iter().any(|c| check_one(c)) {
                            return true;
                        }
                    }
                }
            }
            false
        };
        let herestring_tokens: Vec<String> = herestrings
            .iter()
            .flat_map(|h| shell_split_unquote(h))
            .collect();
        let first_base = orig_tokens.first().map(|first| normalize_cmd_basename(first));
        let is_cd = first_base.as_deref() == Some("cd");
        let is_pushd = first_base.as_deref() == Some("pushd");
        let is_popd = first_base.as_deref() == Some("popd");
        let is_dir_change = is_cd || is_pushd;
        let exec_candidate = (!is_dir_change)
            .then(|| tokens.first().filter(|t| t.contains('/') || t.contains('\\')))
            .flatten();
        let candidate_iter = if is_dir_change {
            None
        } else {
            Some(exec_candidate.into_iter().chain(tokens.iter().skip(1)))
        };
        let mut after_double_dash = false;
        for tok in candidate_iter
            .into_iter()
            .flatten()
            .chain(redir_targets.iter())
            .chain(herestring_tokens.iter())
        {
            if !after_double_dash && tok == "--" {
                after_double_dash = true;
                continue;
            }
            if after_double_dash {
                if check_candidate_str(tok, &seg_dir, true) {
                    return true;
                }
                continue;
            }
            let primary = tok.strip_prefix("--").map_or(tok.as_str(), |rest| {
                rest.split_once('=').map_or("", |(_, v)| v)
            });
            if check_candidate_str(primary, &seg_dir, false) {
                return true;
            }
            if let Some((_, rhs)) = tok.split_once('=')
                && check_candidate_str(rhs, &seg_dir, false)
            {
                return true;
            }
            if let Some((_, rhs)) = tok.split_once(':')
                && check_candidate_str(rhs, &seg_dir, false)
            {
                return true;
            }
            let stripped = tok.trim_start_matches(['@', '<', '>']);
            if stripped.len() < tok.len() && check_candidate_str(stripped, &seg_dir, false) {
                return true;
            }
            // Inspect attached short-flag path payloads (e.g. `-f./symlink`, `-C./symlink`,
            // `-d@./symlink`, and bundled forms such as `tar -xf./symlink` or `curl -fsSLo./symlink`).
            if tok.starts_with('-')
                && !tok.starts_with("--")
                && tok.len() > 2
                && tok.is_char_boundary(2)
            {
                let check_payload = |payload: &str| -> bool {
                    if payload.is_empty() {
                        return false;
                    }
                    if check_candidate_str(payload, &seg_dir, false) {
                        return true;
                    }
                    let payload_stripped = payload.trim_start_matches(['@', '<', '>']);
                    payload_stripped.len() < payload.len()
                        && check_candidate_str(payload_stripped, &seg_dir, false)
                };
                if check_payload(&tok[2..]) {
                    return true;
                }
                let bytes = tok.as_bytes();
                let scan_limit = bytes.len().min(10);
                for pos in 1..scan_limit {
                    let b = bytes[pos];
                    if !b.is_ascii_alphabetic() {
                        break;
                    }
                    if pos > 1
                        && matches!(
                            b,
                            b'o' | b'O' | b'f' | b'C' | b'd' | b'T' | b'K' | b'E' | b'w' | b'i'
                                | b'r' | b'c' | b'F' | b'I' | b'e' | b'm' | b's' | b'a' | b'b'
                                | b'H' | b'L' | b'p' | b't' | b'x'
                        )
                        && pos + 1 < bytes.len()
                        && tok.is_char_boundary(pos + 1)
                        && check_payload(&tok[pos + 1..])
                    {
                        return true;
                    }
                }
            }
        }
        if is_dir_change {
            if let Some(target) = extract_cd_or_pushd_target(orig_tokens) {
                if target.contains('{') && target.contains('}') {
                    match expand_brace_candidates(target, 64, 4) {
                        None => return true,
                        Some(expanded) => {
                            for cand in &expanded {
                                if cand.is_empty() {
                                    continue;
                                }
                                let cand_dir = if std::path::Path::new(cand).is_absolute() {
                                    std::path::PathBuf::from(cand)
                                } else {
                                    seg_dir.join(cand)
                                };
                                if check_path_escape(&cand_dir) {
                                    return true;
                                }
                            }
                            if expanded.len() > 1 {
                                // Multi-branch brace expansion on `cd`/`pushd` leaves the
                                // resulting directory ambiguous across shells; fail closed.
                                return true;
                            }
                        }
                    }
                }
                let next_dir = if std::path::Path::new(target).is_absolute() {
                    std::path::PathBuf::from(target)
                } else {
                    seg_dir.join(target)
                };
                if check_path_escape(&next_dir) {
                    return true;
                }
                if is_pushd {
                    dir_stack.push(effective_dir.clone());
                } else {
                    prev_dir = Some(effective_dir.clone());
                }
                effective_dir = next_dir;
                continue;
            } else if is_cd && orig_tokens.iter().skip(1).any(|t| t == "-") {
                if let Some(prev) = prev_dir.replace(effective_dir.clone()) {
                    effective_dir = prev;
                }
                continue;
            }
        } else if is_popd {
            if let Some(prev) = dir_stack.pop() {
                effective_dir = prev;
            }
            continue;
        }
        let mut nested = extract_embedded_shell_commands(orig_tokens, &herestrings);
        if let Some(idx) = xargs_command_start(orig_tokens) {
            nested.push(reconstruct_shell_command(&orig_tokens[idx..]));
        }
        nested.extend(find_exec_commands(orig_tokens, lower_slice));
        for embedded in nested {
            if bash_command_escapes_workspace_via_symlink_depth(
                &embedded,
                &seg_dir,
                check_path_escape,
                depth + 1,
            ) {
                return true;
            }
        }
    }
    false
}

fn bash_command_has_unquoted_glob_depth(command: &str, depth: usize) -> bool {
    if depth > 4 {
        return true;
    }
    let (segments, seg_depth_exceeded) = split_shell_segments_checked(command);
    if seg_depth_exceeded {
        return true;
    }
    let mut pipe_tokens: Vec<Vec<String>> = Vec::with_capacity(segments.len());
    for seg in &segments {
        let (raw_tokens, _) = shell_split_unquote_for_deny_with_herestrings(seg);
        let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
        pipe_tokens.push(raw_tokens[stripped_start..].to_vec());
    }
    let pipe_slices: Vec<&[String]> = pipe_tokens.iter().map(Vec::as_slice).collect();
    for piped in extract_piped_echo_printf_commands(command, &pipe_slices) {
        if bash_command_has_unquoted_glob_depth(&piped, depth + 1) {
            return true;
        }
    }
    for seg in segments {
        if segment_has_unquoted_glob(&seg) {
            return true;
        }
        let (raw_tokens, herestrings) = shell_split_unquote_for_deny_with_herestrings(&seg);
        let lower_tokens: Vec<String> =
            raw_tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
        let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
        let orig_tokens = &raw_tokens[stripped_start..];
        let lower_slice = &lower_tokens[stripped_start..];
        let mut nested = extract_embedded_shell_commands(orig_tokens, &herestrings);
        if let Some(idx) = xargs_command_start(orig_tokens) {
            nested.push(reconstruct_shell_command(&orig_tokens[idx..]));
        }
        nested.extend(find_exec_commands(orig_tokens, lower_slice));
        for embedded in nested {
            if bash_command_has_unquoted_glob_depth(&embedded, depth + 1) {
                return true;
            }
        }
    }
    false
}

fn is_builtin_readonly_only_command(trimmed: &str) -> bool {
    let trimmed = trimmed.trim();
    if trimmed.is_empty() {
        return false;
    }
    if !has_shell_metacharacters(trimmed) {
        return is_builtin_safe_command(trimmed, false) && !has_dangerous_builtin_exec_flags(trimmed);
    }
    if cfg!(windows) {
        return false;
    }
    let Some(chains) = split_safe_unix_and_chains(trimmed) else {
        return false;
    };
    if chains.len() > 6 {
        return false;
    }
    chains.iter().enumerate().all(|(chain_idx, chain_part)| {
        let Some(segments) = split_safe_unix_pipeline(chain_part) else {
            return false;
        };
        if segments.len() > 6 {
            return false;
        }
        if chain_idx == 0
            && chains.len() >= 2
            && segments.len() == 1
            && is_safe_relative_cd_segment(chain_part)
        {
            return true;
        }
        segments.iter().enumerate().all(|(idx, seg)| {
            (is_builtin_safe_command(seg, false) && !has_dangerous_builtin_exec_flags(seg))
                || (idx > 0 && is_safe_stdin_pipeline_filter(seg))
        })
    })
}

fn bash_command_touches_path_rules_depth(
    rules: &[String],
    command: &str,
    cwd: Option<&str>,
    depth: usize,
    include_strict_ancestors: bool,
) -> bool {
    if depth > 4 {
        return true;
    }
    let normalize_candidate = |raw: &str| -> String {
        let cleaned = raw
            .trim()
            .trim_matches(['"', '\'', '`', '(', ')', '{', '}', ',', ';']);
        if cleaned.is_empty() {
            return String::new();
        }
        let posix = cleaned.replace('\\', "/");
        let norm = crate::path_rules::lexical_normalize(std::path::Path::new(&posix));
        let s = norm.to_string_lossy().replace('\\', "/");
        let trimmed = s.trim_start_matches("./").trim_start_matches('/');
        if trimmed == "." {
            String::new()
        } else {
            trimmed.to_string()
        }
    };
    let is_abs = |raw: &str| -> bool {
        let cleaned = raw
            .trim()
            .trim_matches(['"', '\'', '`', '(', ')', '{', '}', ',', ';']);
        let posix = cleaned.replace('\\', "/");
        if posix.starts_with('/') {
            return true;
        }
        let bytes = posix.as_bytes();
        bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2] == b'/'
    };
    let is_parent_rel = |raw: &str| -> bool {
        let cleaned = raw
            .trim()
            .trim_matches(['"', '\'', '`', '(', ')', '{', '}', ',', ';']);
        let posix = cleaned.replace('\\', "/");
        posix == ".." || posix.starts_with("../")
    };
    let is_abs_or_parent = |raw: &str| -> bool { is_abs(raw) || is_parent_rel(raw) };
    let matches_norm = |rel: &str, check_ancestors: bool| -> bool {
        !rel.is_empty()
            && rules.iter().any(|rule| {
                crate::path_rules::path_matches_rule(rel, rule)
                    || (check_ancestors
                        && crate::path_rules::path_matches_strict_ancestor_of_rule(rel, rule))
            })
    };
    let matches_norm_or_suffix =
        |rel: &str, check_suffixes: bool, check_ancestors: bool| -> bool {
            if matches_norm(rel, check_ancestors) {
                return true;
            }
            if check_suffixes {
                let mut rest = rel;
                while let Some((_, tail)) = rest.split_once('/') {
                    if matches_norm(tail, check_ancestors) {
                        return true;
                    }
                    rest = tail;
                }
            }
            false
        };
    let matches_hidden = |candidate: &str,
                          base_dir: Option<&str>,
                          base_abs_or_parent: bool,
                          check_ancestors: bool|
     -> bool {
        let cleaned = candidate
            .trim()
            .trim_matches(['"', '\'', '`', '(', ')', '{', '}', ',', ';']);
        let cand_abs = is_abs(candidate);
        let cand_abs_or_parent = cand_abs || is_parent_rel(candidate);
        let rel = normalize_candidate(candidate);
        if matches_norm_or_suffix(&rel, cand_abs_or_parent, check_ancestors) {
            return true;
        }
        if let Some(dir) = base_dir
            && !dir.is_empty()
            && !cand_abs
        {
            if !rel.is_empty() {
                let joined = normalize_candidate(&format!("{dir}/{rel}"));
                if matches_norm_or_suffix(
                    &joined,
                    base_abs_or_parent || is_parent_rel(&joined),
                    check_ancestors,
                ) {
                    return true;
                }
            } else if !cleaned.is_empty()
                && matches_norm_or_suffix(dir, base_abs_or_parent, check_ancestors)
            {
                // Candidate normalized to `.` (e.g. `.`, `./`, `sub/..`), resolving to `base_dir`
                // itself (e.g. `cd .github && chmod 000 .` or `env -C .github rm -rf .`).
                return true;
            }
        }
        false
    };

    let mut effective_cwd_abs_or_parent = cwd.is_some_and(is_abs_or_parent);
    let mut effective_cwd = cwd.map(normalize_candidate).filter(|s| !s.is_empty());
    let mut prev_cwd: Option<(Option<String>, bool)> = None;
    let mut cwd_stack: Vec<(Option<String>, bool)> = Vec::new();
    if let Some(dir) = effective_cwd.as_deref()
        && matches_norm_or_suffix(dir, effective_cwd_abs_or_parent, false)
    {
        return true;
    }
    let (segments, seg_depth_exceeded) = split_shell_segments_checked(command);
    if seg_depth_exceeded {
        return true;
    }
    let mut pipe_tokens: Vec<Vec<String>> = Vec::with_capacity(segments.len());
    for seg in &segments {
        let (raw_tokens, _) = shell_split_unquote_for_deny_with_herestrings(seg);
        let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
        pipe_tokens.push(raw_tokens[stripped_start..].to_vec());
    }
    let pipe_slices: Vec<&[String]> = pipe_tokens.iter().map(Vec::as_slice).collect();
    for piped in extract_piped_echo_printf_commands(command, &pipe_slices) {
        if bash_command_touches_path_rules_depth(
            rules,
            &piped,
            effective_cwd.as_deref(),
            depth + 1,
            include_strict_ancestors,
        ) {
            return true;
        }
    }
    for seg in segments {
        let mut herestrings = Vec::new();
        let mut redir_targets = Vec::new();
        let tokens = shell_split_unquote_impl(
            &seg,
            true,
            Some(&mut herestrings),
            Some(&mut redir_targets),
        );
        let lower_tokens: Vec<String> = tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
        let stripped_start = tokens.len() - strip_env_and_wrappers(&tokens).len();
        let orig_tokens = &tokens[stripped_start..];
        let lower_slice = &lower_tokens[stripped_start..];
        // Apply any `env -C <dir>` / `env --chdir=<dir>` wrapper directory changes scoped to this segment.
        let mut seg_cwd = effective_cwd.clone();
        let mut seg_cwd_abs_or_parent = effective_cwd_abs_or_parent;
        for chdir in extract_env_chdir_dirs(&tokens[..stripped_start]) {
            if chdir.contains('{') && chdir.contains('}') {
                match expand_brace_candidates(chdir, 64, 4) {
                    None => return true,
                    Some(expanded) => {
                        for cand in &expanded {
                            let c_abs = is_abs(cand);
                            let c_dir = match seg_cwd.as_deref() {
                                Some(base) if !c_abs => {
                                    normalize_candidate(&format!("{base}/{cand}"))
                                }
                                _ => normalize_candidate(cand),
                            };
                            let c_abs_or_parent =
                                c_abs || seg_cwd_abs_or_parent || is_parent_rel(&c_dir);
                            if matches_norm_or_suffix(&c_dir, c_abs_or_parent, false) {
                                return true;
                            }
                        }
                        if expanded.len() > 1 {
                            return true;
                        }
                    }
                }
            }
            let target_abs = is_abs(chdir);
            let next_dir = match seg_cwd.as_deref() {
                Some(base) if !target_abs => normalize_candidate(&format!("{base}/{chdir}")),
                _ => normalize_candidate(chdir),
            };
            let next_abs_or_parent =
                target_abs || seg_cwd_abs_or_parent || is_parent_rel(&next_dir);
            if matches_norm_or_suffix(&next_dir, next_abs_or_parent, false) {
                return true;
            }
            seg_cwd_abs_or_parent = !next_dir.is_empty() && next_abs_or_parent;
            seg_cwd = (!next_dir.is_empty()).then_some(next_dir);
        }
        // Track `cd <dir>`, `pushd <dir>`, and `popd` across chained segments (e.g.
        // `cd config && rg . secrets.json`, `pushd config && cat secrets.json`,
        // `cd -- -secrets && cat key`).
        let mut is_dir_change = false;
        if let Some(first) = orig_tokens.first() {
            let first_base = normalize_cmd_basename(first);
            if first_base == "cd" || first_base == "pushd" {
                is_dir_change = true;
                if let Some(target) = extract_cd_or_pushd_target(orig_tokens) {
                    if target.contains('{') && target.contains('}') {
                        match expand_brace_candidates(target, 64, 4) {
                            None => return true,
                            Some(expanded) => {
                                for cand in &expanded {
                                    let c_abs = is_abs(cand);
                                    let c_dir = match seg_cwd.as_deref() {
                                        Some(base) if !c_abs => {
                                            normalize_candidate(&format!("{base}/{cand}"))
                                        }
                                        _ => normalize_candidate(cand),
                                    };
                                    let c_abs_or_parent =
                                        c_abs || seg_cwd_abs_or_parent || is_parent_rel(&c_dir);
                                    if matches_norm_or_suffix(&c_dir, c_abs_or_parent, false) {
                                        return true;
                                    }
                                }
                                if expanded.len() > 1 {
                                    // Multi-branch brace expansion on `cd`/`pushd` (e.g.
                                    // `cd config{,} && cat secrets.json`) leaves the resulting
                                    // working directory ambiguous across shells; fail closed.
                                    return true;
                                }
                            }
                        }
                    }
                    let target_abs = is_abs(target);
                    let next_dir = match seg_cwd.as_deref() {
                        Some(base) if !target_abs => {
                            normalize_candidate(&format!("{base}/{target}"))
                        }
                        _ => normalize_candidate(target),
                    };
                    let next_abs_or_parent =
                        target_abs || seg_cwd_abs_or_parent || is_parent_rel(&next_dir);
                    if matches_norm_or_suffix(&next_dir, next_abs_or_parent, false) {
                        return true;
                    }
                    if first_base == "pushd" {
                        cwd_stack.push((effective_cwd.clone(), effective_cwd_abs_or_parent));
                    } else {
                        prev_cwd = Some((effective_cwd.clone(), effective_cwd_abs_or_parent));
                    }
                    effective_cwd_abs_or_parent = !next_dir.is_empty() && next_abs_or_parent;
                    effective_cwd = (!next_dir.is_empty()).then_some(next_dir);
                    seg_cwd = effective_cwd.clone();
                    seg_cwd_abs_or_parent = effective_cwd_abs_or_parent;
                } else if first_base == "cd"
                    && orig_tokens.iter().skip(1).any(|t| t == "-")
                    && let Some((prev, prev_abs)) =
                        prev_cwd.replace((effective_cwd.clone(), effective_cwd_abs_or_parent))
                {
                    effective_cwd = prev;
                    effective_cwd_abs_or_parent = prev_abs;
                    seg_cwd = effective_cwd.clone();
                    seg_cwd_abs_or_parent = effective_cwd_abs_or_parent;
                }
            } else if first_base == "popd" {
                is_dir_change = true;
                if let Some((prev, prev_abs)) = cwd_stack.pop() {
                    effective_cwd = prev;
                    effective_cwd_abs_or_parent = prev_abs;
                    seg_cwd = effective_cwd.clone();
                    seg_cwd_abs_or_parent = effective_cwd_abs_or_parent;
                }
            }
        }
        let herestring_tokens: Vec<String> = herestrings
            .iter()
            .flat_map(|h| shell_split_unquote(h))
            .collect();
        for (tok, check_ancestors) in tokens[..stripped_start]
            .iter()
            .map(|t| (t, false))
            .chain(
                orig_tokens
                    .iter()
                    .map(|t| (t, include_strict_ancestors && !is_dir_change)),
            )
            .chain(
                redir_targets
                    .iter()
                    .map(|t| (t, include_strict_ancestors)),
            )
            .chain(
                herestring_tokens
                    .iter()
                    .map(|t| (t, include_strict_ancestors)),
            )
        {
            let check_with_braces = |cand: &str, base_dir: Option<&str>| -> bool {
                if matches_hidden(cand, base_dir, seg_cwd_abs_or_parent, check_ancestors) {
                    return true;
                }
                if cand.contains('{') && cand.contains('}') {
                    match expand_brace_candidates(cand, 64, 4) {
                        None => return true,
                        Some(expanded) => {
                            if expanded.iter().any(|c| {
                                matches_hidden(c, base_dir, seg_cwd_abs_or_parent, check_ancestors)
                            }) {
                                return true;
                            }
                        }
                    }
                }
                false
            };
            if check_with_braces(tok, seg_cwd.as_deref()) {
                return true;
            }
            if let Some((_, rhs)) = tok.split_once('=')
                && check_with_braces(rhs, seg_cwd.as_deref())
            {
                return true;
            }
            // Check git `rev:path` syntax (e.g. `git show HEAD:.env`, `git show :config/secrets.json`).
            if let Some((_, rhs)) = tok.split_once(':')
                && check_with_braces(rhs, seg_cwd.as_deref())
            {
                return true;
            }
            // Check `@path` syntax (e.g. `curl -d @.env`) and leading redirections (`<.env`).
            let stripped = tok.trim_start_matches(['@', '<', '>']);
            if stripped.len() < tok.len()
                && check_with_braces(stripped, seg_cwd.as_deref())
            {
                return true;
            }
            // Inspect attached short-flag path payloads (e.g. `-f.env`, `-Csecrets`, `-d@.env`,
            // `-oCargo.lock`, and bundled forms such as `curl -fsSLo.env`, `wget -qOCargo.lock`,
            // or `tar -xf.env`).
            if tok.starts_with('-')
                && !tok.starts_with("--")
                && tok.len() > 2
                && tok.is_char_boundary(2)
            {
                let check_payload = |payload: &str| -> bool {
                    if payload.is_empty() {
                        return false;
                    }
                    if check_with_braces(payload, seg_cwd.as_deref()) {
                        return true;
                    }
                    let payload_stripped = payload.trim_start_matches(['@', '<', '>']);
                    payload_stripped.len() < payload.len()
                        && check_with_braces(payload_stripped, seg_cwd.as_deref())
                };
                if check_payload(&tok[2..]) {
                    return true;
                }
                let bytes = tok.as_bytes();
                let scan_limit = bytes.len().min(10);
                for pos in 1..scan_limit {
                    let b = bytes[pos];
                    if !b.is_ascii_alphabetic() {
                        break;
                    }
                    if pos > 1
                        && matches!(
                            b,
                            b'o' | b'O' | b'f' | b'C' | b'd' | b'T' | b'K' | b'E' | b'w' | b'i'
                                | b'r' | b'c' | b'F' | b'I' | b'e' | b'm' | b's' | b'a' | b'b'
                                | b'H' | b'L' | b'p' | b't' | b'x'
                        )
                        && pos + 1 < bytes.len()
                        && tok.is_char_boundary(pos + 1)
                        && check_payload(&tok[pos + 1..])
                    {
                        return true;
                    }
                }
            }
        }
        let mut nested = extract_embedded_shell_commands(orig_tokens, &herestrings);
        if let Some(idx) = xargs_command_start(orig_tokens) {
            nested.push(reconstruct_shell_command(&orig_tokens[idx..]));
        }
        nested.extend(find_exec_commands(orig_tokens, lower_slice));
        for embedded in nested {
            if bash_command_touches_path_rules_depth(
                rules,
                &embedded,
                seg_cwd.as_deref(),
                depth + 1,
                include_strict_ancestors,
            ) {
                return true;
            }
        }
    }
    false
}

impl ApprovalRules {

    /// Returns `true` when `hidden_paths` is configured without OS sandbox enforcement and
    /// `command` invokes a directory- or repository-scanning reader (`rg`, `fd`, `tree`, `ls`,
    /// `diff`, `git grep`, `git show`, `git log`, `git diff`, `git ls-files`, `git blame`) that
    /// could traverse or dump hidden files not explicitly named on argv.
    ///
    /// With OS sandbox enforcement only the git readers stay gated: the sandbox masks hidden
    /// files in the working tree, but not their copies in `.git` objects, the index or stashes,
    /// so `git log -p` / `git show HEAD` / `git diff --cached` could still print a committed or
    /// staged hidden file (matching how `git show HEAD:.env` is already gated).
    pub(super) fn bash_command_unsandboxed_bulk_reader_with_hidden_paths(&self, command: &str) -> bool {
        if self.hidden_paths.is_empty() {
            return false;
        }
        self.bash_command_unsandboxed_bulk_reader_with_hidden_paths_depth(
            command,
            0,
            self.sandbox_enforces_path_rules,
        )
    }

    fn bash_command_unsandboxed_bulk_reader_with_hidden_paths_depth(
        &self,
        command: &str,
        depth: usize,
        git_only: bool,
    ) -> bool {
        if depth > 4 {
            return true;
        }
        let (segments, seg_depth_exceeded) = split_shell_segments_checked(command);
        if seg_depth_exceeded {
            return true;
        }
        let mut pipe_tokens: Vec<Vec<String>> = Vec::with_capacity(segments.len());
        for seg in &segments {
            let (raw_tokens, _) = shell_split_unquote_for_deny_with_herestrings(seg);
            let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
            pipe_tokens.push(raw_tokens[stripped_start..].to_vec());
        }
        let pipe_slices: Vec<&[String]> = pipe_tokens.iter().map(Vec::as_slice).collect();
        for piped in extract_piped_echo_printf_commands(command, &pipe_slices) {
            if self.bash_command_unsandboxed_bulk_reader_with_hidden_paths_depth(
                &piped,
                depth + 1,
                git_only,
            ) {
                return true;
            }
        }
        for seg in segments {
            if !git_only && segment_has_unquoted_glob(&seg) {
                return true;
            }
            let (raw_tokens, herestrings) = shell_split_unquote_for_deny_with_herestrings(&seg);
            let lower_tokens: Vec<String> =
                raw_tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
            let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
            let orig_tokens = &raw_tokens[stripped_start..];
            let lower_slice = &lower_tokens[stripped_start..];
            if let Some(first) = orig_tokens.first() {
                let bin = normalize_cmd_basename(first);
                if !git_only
                    && matches!(
                    bin.as_str(),
                    "rg" | "grep"
                        | "ag"
                        | "ack"
                        | "fd"
                        | "fdfind"
                        | "find"
                        | "tree"
                        | "ls"
                        | "exa"
                        | "eza"
                        | "diff"
                        | "tar"
                        | "zip"
                ) {
                    return true;
                }
                if bin == "git" {
                    let mut g = 1usize;
                    while g < orig_tokens.len() && orig_tokens[g].starts_with('-') {
                        let f = orig_tokens[g].as_str();
                        g += 1;
                        if matches!(
                            f,
                            "-C" | "-c"
                                | "--git-dir"
                                | "--work-tree"
                                | "--namespace"
                                | "--config-env"
                                | "--exec-path"
                                | "--super-prefix"
                                | "--attr-source"
                        ) && g < orig_tokens.len()
                        {
                            g += 1;
                        }
                    }
                    if let Some(sub) = orig_tokens.get(g) {
                        let sub_lower = sub.to_ascii_lowercase();
                        if matches!(
                            sub_lower.as_str(),
                            "grep"
                                | "show"
                                | "log"
                                | "diff"
                                | "ls-files"
                                | "blame"
                                | "stash"
                                | "archive"
                                | "cat-file"
                        ) {
                            return true;
                        }
                        if sub_lower == "status"
                            && orig_tokens[g + 1..].iter().any(|t| {
                                if t.starts_with("--") {
                                    let flag = t.split('=').next().unwrap_or(t);
                                    flag.len() >= 4
                                        && ("--untracked-files".starts_with(flag)
                                            || "--ignored".starts_with(flag))
                                } else {
                                    t.starts_with('-') && t[1..].contains('u')
                                }
                            })
                        {
                            return true;
                        }
                    }
                }
            }
            let mut nested = extract_embedded_shell_commands(orig_tokens, &herestrings);
            if let Some(idx) = xargs_command_start(orig_tokens) {
                nested.push(reconstruct_shell_command(&orig_tokens[idx..]));
            }
            nested.extend(find_exec_commands(orig_tokens, lower_slice));
            for embedded in nested {
                if self.bash_command_unsandboxed_bulk_reader_with_hidden_paths_depth(
                    &embedded,
                    depth + 1,
                    git_only,
                ) {
                    return true;
                }
            }
        }
        false
    }
}

pub(super) fn segment_has_unquoted_glob(seg: &str) -> bool {
    let bytes = seg.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_ansi_single = false;
    let mut ansi_escaped = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_ansi_single {
            if ansi_escaped {
                ansi_escaped = false;
            } else if b == b'\\' {
                ansi_escaped = true;
            } else if b == b'\'' {
                in_ansi_single = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                match scan_dollar_brace_end(seg, i + 2, 0, true, None) {
                    ScanParenResult::Closed(end_j) => {
                        i = end_j;
                        continue;
                    }
                    ScanParenResult::Unclosed | ScanParenResult::DepthExceeded => return true,
                }
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            in_ansi_single = true;
            i += 2;
            continue;
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            match scan_dollar_brace_end(seg, i + 2, 0, false, None) {
                ScanParenResult::Closed(end_j) => {
                    i = end_j;
                    continue;
                }
                ScanParenResult::Unclosed | ScanParenResult::DepthExceeded => return true,
            }
        }
        match b {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            b'*' | b'?' | b'[' => return true,
            _ => i += 1,
        }
    }
    // Fail closed on unclosed quotes so malformed quoting cannot hide an unquoted glob.
    in_single || in_ansi_single || in_double
}
