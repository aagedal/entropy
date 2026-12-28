//! Built-in safe read-only/verification command allowlisting, safe Unix pipeline and `&&`-chain
//! decomposition, external/traversal path checks, and destructive infra/SQL command detection.

use super::dangerous::{
    extract_embedded_shell_commands, extract_piped_echo_printf_commands, find_exec_commands,
    reconstruct_shell_command, xargs_command_start,
};
use super::shell_parse::{
    extract_inline_command_substitutions, has_shell_metacharacters_for_platform,
    is_versioned_interpreter_base, matches_command_prefix, normalize_cmd_basename,
    normalize_whitespace, shell_split_unquote, shell_split_unquote_for_deny_with_herestrings,
    split_shell_segments_checked, strip_env_and_wrappers,
};

/// Returns `true` when `target` is a plain relative subdirectory path staying strictly inside
/// the primary workspace (no absolute path, Windows drive prefix, `..`, `~`, leading `-`, globs,
/// or shell metacharacters).
pub(super) fn is_safe_relative_subpath(target: &str) -> bool {
    if target.is_empty()
        || target.starts_with('/')
        || target.starts_with('~')
        || target.starts_with('-')
        || (target.len() >= 2
            && target.as_bytes()[0].is_ascii_alphabetic()
            && target.as_bytes()[1] == b':')
        || has_shell_metacharacters_for_platform(target, false)
        || target
            .bytes()
            .any(|b| matches!(b, b'*' | b'?' | b'[' | b']' | b'\\' | b'\0' | b'\n' | b'\r'))
    {
        return false;
    }
    target.split('/').all(|comp| comp != "..")
}

/// Returns `true` when `seg` is a plain leading `cd <relative-subpath>` command staying strictly
/// inside the current workspace directory (no absolute path, `..`, `~`, `-`, flags, or globs).
pub(super) fn is_safe_relative_cd_segment(seg: &str) -> bool {
    let trimmed = seg.trim();
    if trimmed.is_empty() || has_shell_metacharacters_for_platform(trimmed, false) {
        return false;
    }
    let tokens = shell_split_unquote(trimmed);
    if tokens.len() != 2 || tokens[0] != "cd" {
        return false;
    }
    is_safe_relative_subpath(tokens[1].as_str())
}

/// Returns `true` when `seg` is a purely stdin-only downstream pipeline filter (`head -n 20`,
/// `tail -n 30`, `wc -l`, `sort -u`, `uniq -c`) with **no** file-path arguments and no
/// output/exec flags (`-o`, `--output`, `--files0-from`, `--compress-program`).
pub(super) fn is_safe_stdin_pipeline_filter(seg: &str) -> bool {
    let tokens = shell_split_unquote(seg);
    let Some(bin) = tokens.first().map(String::as_str) else {
        return false;
    };
    let args = &tokens[1..];
    match bin {
        "head" | "tail" => {
            let mut expect_num = false;
            for arg in args {
                if expect_num {
                    if !is_signed_digits(arg) {
                        return false;
                    }
                    expect_num = false;
                    continue;
                }
                if matches!(arg.as_str(), "-n" | "-c" | "--lines" | "--bytes") {
                    expect_num = true;
                } else if let Some(val) = arg
                    .strip_prefix("-n")
                    .or_else(|| arg.strip_prefix("-c"))
                    .or_else(|| arg.strip_prefix("--lines="))
                    .or_else(|| arg.strip_prefix("--bytes="))
                {
                    if !is_signed_digits(val) {
                        return false;
                    }
                } else if let Some(rest) = arg.strip_prefix('-') {
                    // Legacy `-20` count or benign `-q`/`-v`/`-z` flags.
                    if !(is_signed_digits(rest)
                        || (!rest.is_empty() && rest.chars().all(|c| matches!(c, 'q' | 'v' | 'z'))))
                    {
                        return false;
                    }
                } else {
                    // Any positional argument would be a file path -> reject.
                    return false;
                }
            }
            !expect_num
        }
        "wc" => args.iter().all(|a| {
            matches!(
                a.as_str(),
                "--lines" | "--words" | "--bytes" | "--chars" | "--max-line-length"
            ) || (a.starts_with('-')
                && !a.starts_with("--")
                && a.len() > 1
                && a[1..].chars().all(|c| matches!(c, 'l' | 'w' | 'c' | 'm' | 'L')))
        }),
        "sort" => args.iter().all(|a| {
            matches!(
                a.as_str(),
                "--ignore-leading-blanks"
                    | "--dictionary-order"
                    | "--ignore-case"
                    | "--general-numeric-sort"
                    | "--ignore-nonprinting"
                    | "--month-sort"
                    | "--human-numeric-sort"
                    | "--numeric-sort"
                    | "--reverse"
                    | "--stable"
                    | "--unique"
                    | "--version-sort"
                    | "--zero-terminated"
            ) || (a.starts_with('-')
                && !a.starts_with("--")
                && a.len() > 1
                && a[1..].chars().all(|c| {
                    matches!(c, 'b' | 'd' | 'f' | 'g' | 'h' | 'i' | 'M' | 'n' | 'r' | 's' | 'u' | 'V' | 'z')
                }))
        }),
        "uniq" => args.iter().all(|a| {
            matches!(
                a.as_str(),
                "--count"
                    | "--repeated"
                    | "--all-repeated"
                    | "--ignore-case"
                    | "--unique"
                    | "--zero-terminated"
            ) || (a.starts_with('-')
                && !a.starts_with("--")
                && a.len() > 1
                && a[1..].chars().all(|c| matches!(c, 'c' | 'd' | 'D' | 'i' | 'u' | 'z')))
        }),
        "cut" => {
            let mut expect_val = false;
            let mut ok = true;
            for a in args {
                if expect_val {
                    expect_val = false;
                    continue;
                }
                if matches!(a.as_str(), "-b" | "-c" | "-d" | "-f" | "--bytes" | "--characters" | "--delimiter" | "--fields") {
                    expect_val = true;
                } else if a.starts_with("-b")
                    || a.starts_with("-c")
                    || a.starts_with("-d")
                    || a.starts_with("-f")
                    || a.starts_with("--bytes=")
                    || a.starts_with("--characters=")
                    || a.starts_with("--delimiter=")
                    || a.starts_with("--fields=")
                    || matches!(a.as_str(), "-s" | "--only-delimited" | "--complement" | "-z" | "--zero-terminated")
                {
                    continue;
                } else {
                    ok = false;
                    break;
                }
            }
            ok && !expect_val
        }
        "tr" => {
            // `tr` only reads stdin and writes stdout (never takes file paths); allow standard flags + 1-2 sets.
            let mut positionals = 0usize;
            let mut ok = true;
            for a in args {
                if a.starts_with('-') && a.len() > 1 {
                    let valid_flag = matches!(
                        a.as_str(),
                        "--complement" | "--delete" | "--squeeze-repeats" | "--truncate-set1"
                    ) || (!a.starts_with("--")
                        && a[1..].chars().all(|c| matches!(c, 'c' | 'C' | 'd' | 's' | 't')));
                    if !valid_flag {
                        ok = false;
                        break;
                    }
                } else {
                    positionals += 1;
                }
            }
            ok && (1..=2).contains(&positionals)
        }
        "grep" => {
            // Allow stdin-only `grep` with at most one positional pattern (reject `-f`/`--file` and file paths).
            let mut expect_val = false;
            let mut has_explicit_pat = false;
            let mut positionals = 0usize;
            let mut end_flags = false;
            let mut ok = true;
            for a in args {
                if expect_val {
                    expect_val = false;
                    continue;
                }
                if !end_flags && a == "--" {
                    end_flags = true;
                    continue;
                }
                if !end_flags && a.starts_with('-') && a.len() > 1 {
                    if a == "-e" || a == "--regexp" {
                        has_explicit_pat = true;
                        expect_val = true;
                    } else if a.starts_with("--regexp=") {
                        has_explicit_pat = true;
                    } else if matches!(a.as_str(), "-A" | "-B" | "-C" | "-m" | "--after-context" | "--before-context" | "--context" | "--max-count") {
                        expect_val = true;
                    } else if a.starts_with("--after-context=")
                        || a.starts_with("--before-context=")
                        || a.starts_with("--context=")
                        || a.starts_with("--max-count=")
                        || matches!(
                            a.as_str(),
                            "--extended-regexp"
                                | "--fixed-strings"
                                | "--ignore-case"
                                | "--invert-match"
                                | "--line-number"
                                | "--count"
                                | "--only-matching"
                                | "--quiet"
                                | "--silent"
                                | "--word-regexp"
                                | "--line-regexp"
                                | "--color=never"
                        )
                        || (!a.starts_with("--")
                            && a[1..].chars().all(|c| {
                                matches!(c, 'E' | 'F' | 'i' | 'v' | 'n' | 'c' | 'o' | 'q' | 'w' | 'x' | 'H' | 'h' | 's')
                            }))
                    {
                        continue;
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    positionals += 1;
                }
            }
            ok && !expect_val && ((has_explicit_pat && positionals == 0) || (!has_explicit_pat && positionals == 1))
        }
        _ => false,
    }
}

fn is_signed_digits(s: &str) -> bool {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Splits a Unix command on unquoted `&&` chains while rejecting single background `&` (except
/// inside `2>&1`), `||`, `;`, subshells, and unbalanced quotes.
pub(super) fn split_safe_unix_and_chains(command: &str) -> Option<Vec<&str>> {
    let bytes = command.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut parts: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' && !in_single {
            if matches!(bytes.get(i + 1), Some(&b'\n') | Some(&b'\r')) {
                return None;
            }
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if b == b'"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single && matches!(b, b'`' | b'$') {
            return None;
        }
        if !in_single && !in_double && b == b'&' && bytes.get(i + 1) == Some(&b'&') {
            // Reject `&&&` or empty segments.
            if bytes.get(i + 2) == Some(&b'&') {
                return None;
            }
            let part = command[start..i].trim();
            if part.is_empty() {
                return None;
            }
            parts.push(part);
            i += 2;
            start = i;
            continue;
        }
        i += 1;
    }
    if in_single || in_double || escaped {
        return None;
    }
    let tail = command[start..].trim();
    if tail.is_empty() {
        return None;
    }
    parts.push(tail);
    Some(parts)
}

/// Splits a Unix command on unquoted single `|` pipes (rejecting `||`, `;`, `&`, subshells,
/// expansions, quotes errors, and file redirects other than a standalone `2>&1` token).
/// Returns `Some(segments)` with at least 1 segment only when the command actually uses `|` or
/// `2>&1` and every cleaned segment is free of shell metacharacters.
pub(super) fn split_safe_unix_pipeline(command: &str) -> Option<Vec<String>> {
    let bytes = command.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut raw_segments: Vec<&str> = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' && !in_single {
            if matches!(bytes.get(i + 1), Some(&b'\n') | Some(&b'\r')) {
                return None;
            }
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if b == b'"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single && matches!(b, b'`' | b'$') {
            return None;
        }
        if !in_single && !in_double && b == b'|' {
            // Reject `||` (OR chaining) and `|&` (bash stderr pipe alias only handled cleanly via 2>&1).
            if matches!(bytes.get(i + 1), Some(&b'|') | Some(&b'&')) {
                return None;
            }
            raw_segments.push(&command[seg_start..i]);
            seg_start = i + 1;
        }
        i += 1;
    }
    if in_single || in_double || escaped {
        return None;
    }
    raw_segments.push(&command[seg_start..]);

    let mut cleaned_segments = Vec::with_capacity(raw_segments.len());
    for raw in raw_segments {
        let seg = strip_safe_stderr_merge(raw.trim())?;
        if seg.is_empty() || has_shell_metacharacters_for_platform(&seg, false) {
            return None;
        }
        cleaned_segments.push(seg);
    }
    Some(cleaned_segments)
}

/// Removes standalone unquoted `2>&1` tokens from a single pipeline segment.
fn strip_safe_stderr_merge(seg: &str) -> Option<String> {
    if !seg.contains("2>&1") {
        return Some(seg.to_string());
    }
    let bytes = seg.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut out = String::with_capacity(seg.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            out.push(seg[i..].chars().next()?);
            escaped = false;
            i += seg[i..].chars().next()?.len_utf8();
            continue;
        }
        if b == b'\\' && !in_single {
            out.push('\\');
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
            out.push('\'');
            i += 1;
            continue;
        }
        if b == b'"' && !in_single {
            in_double = !in_double;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_single
            && !in_double
            && seg[i..].starts_with("2>&1")
            && (i == 0 || bytes[i - 1].is_ascii_whitespace())
            && (i + 4 == bytes.len() || bytes[i + 4].is_ascii_whitespace())
        {
            i += 4;
            continue;
        }
        let ch = seg[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    Some(out.trim().to_string())
}

/// Returns a descriptive reason if `command` invokes a high-impact destructive infrastructure
/// or SQL operation (`terraform destroy`, `terraform apply -destroy`, `kubectl delete`,
/// `helm uninstall`/`delete`, or SQL `DROP TABLE` / `DROP DATABASE` / `TRUNCATE TABLE`) that
/// should always require explicit human confirmation rather than being auto-allowed by prefix or
/// safe-pipeline rules.
pub fn is_destructive_infra_or_sql_command(command: &str) -> Option<&'static str> {
    is_destructive_infra_or_sql_inner(command, 0)
}

fn is_destructive_infra_or_sql_inner(command: &str, depth: usize) -> Option<&'static str> {
    if depth > 4 {
        return Some("excessively nested or unbalanced shell quoting/substitution");
    }
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = normalize_whitespace(&trimmed.to_ascii_lowercase());
    if contains_sql_phrase(&lower, "drop table")
        || contains_sql_phrase(&lower, "drop database")
        || contains_sql_phrase(&lower, "truncate table")
    {
        return Some("destructive SQL (`DROP`/`TRUNCATE`)");
    }

    let (segments, seg_depth_exceeded) = split_shell_segments_checked(trimmed);
    if seg_depth_exceeded {
        return Some("excessively nested or unbalanced shell quoting/substitution");
    }
    let mut parsed_for_pipes: Vec<Vec<String>> = Vec::with_capacity(segments.len());
    for seg in &segments {
        let (tokens, _) = shell_split_unquote_for_deny_with_herestrings(seg);
        let cleaned: Vec<String> = tokens
            .iter()
            .map(|t| {
                t.trim_start_matches(['(', '{', '!'])
                    .trim_end_matches([')', '}'])
                    .to_string()
            })
            .filter(|t| !t.is_empty())
            .collect();
        let mut slice: &[String] = &cleaned;
        loop {
            let next = strip_env_and_wrappers(slice);
            let after_priv = strip_sudo_or_doas(next);
            if after_priv.len() == slice.len() {
                slice = after_priv;
                break;
            }
            slice = after_priv;
        }
        parsed_for_pipes.push(slice.to_vec());
    }
    let pipe_slices: Vec<&[String]> = parsed_for_pipes.iter().map(Vec::as_slice).collect();
    for piped in extract_piped_echo_printf_commands(trimmed, &pipe_slices) {
        if let Some(reason) = is_destructive_infra_or_sql_inner(&piped, depth + 1) {
            return Some(reason);
        }
    }
    for seg in segments {
        let (tokens, herestrings) = shell_split_unquote_for_deny_with_herestrings(&seg);
        if !tokens.is_empty() {
            // Also check SQL phrases after shell unquoting (catches `"DR""OP TABLE users"`).
            let unquoted_lower = normalize_whitespace(&tokens.join(" ").to_ascii_lowercase());
            if contains_sql_phrase(&unquoted_lower, "drop table")
                || contains_sql_phrase(&unquoted_lower, "drop database")
                || contains_sql_phrase(&unquoted_lower, "truncate table")
            {
                return Some("destructive SQL (`DROP`/`TRUNCATE`)");
            }
        }
        // Inspect inline command substitutions `$(...)` and backticks inside the segment.
        for sub_cmd in extract_inline_command_substitutions(&seg) {
            if let Some(reason) = is_destructive_infra_or_sql_inner(&sub_cmd, depth + 1) {
                return Some(reason);
            }
        }

        let cleaned: Vec<String> = tokens
            .iter()
            .map(|t| {
                t.trim_start_matches(['(', '{', '!'])
                    .trim_end_matches([')', '}'])
                    .to_string()
            })
            .filter(|t| !t.is_empty())
            .collect();
        let mut slice: &[String] = &cleaned;
        loop {
            let next = strip_env_and_wrappers(slice);
            let after_priv = strip_sudo_or_doas(next);
            if after_priv.len() == slice.len() {
                slice = after_priv;
                break;
            }
            slice = after_priv;
        }

        // Inspect embedded shell payloads (`sudo bash -c 'terraform destroy'`, `env -S`, `xargs`,
        // `find -exec`, here-strings) after stripping leading env assignments, grouping tokens,
        // and wrappers.
        let mut nested = extract_embedded_shell_commands(slice, &herestrings);
        if let Some(xargs_idx) = xargs_command_start(slice) {
            nested.push(reconstruct_shell_command(&slice[xargs_idx..]));
        }
        let lower_slice: Vec<String> = slice.iter().map(|t| t.to_ascii_lowercase()).collect();
        nested.extend(find_exec_commands(slice, &lower_slice));
        for embedded in nested {
            if let Some(reason) = is_destructive_infra_or_sql_inner(&embedded, depth + 1) {
                return Some(reason);
            }
        }

        let Some(raw_bin) = slice.first() else {
            continue;
        };
        let bin = normalize_cmd_basename(raw_bin);
        if !matches!(bin.as_str(), "terraform" | "tofu" | "kubectl" | "helm") {
            continue;
        }
        // Skip global options (including two-token `--flag value` options such as `-n prod` or
        // `-chdir infra`) to locate the true subcommand.
        let mut idx = 1usize;
        let mut sub: Option<String> = None;
        while idx < slice.len() {
            let tok = slice[idx].as_str();
            idx += 1;
            if tok == "--" {
                sub = slice.get(idx).map(|s| s.to_ascii_lowercase());
                idx = idx.saturating_add(1);
                break;
            }
            if tok.starts_with('-') {
                if !tok.contains('=') && infra_flag_takes_value(bin.as_str(), tok) && idx < slice.len() {
                    idx += 1;
                }
                continue;
            }
            sub = Some(tok.to_ascii_lowercase());
            break;
        }
        let rest = slice.get(idx..).unwrap_or(&[]);
        match (bin.as_str(), sub.as_deref()) {
            ("terraform" | "tofu", Some("destroy")) => return Some("`terraform destroy`"),
            ("terraform" | "tofu", Some("apply"))
                if rest.iter().any(|a| {
                    let al = a.to_ascii_lowercase();
                    matches!(
                        al.as_str(),
                        "-destroy"
                            | "--destroy"
                            | "-destroy=true"
                            | "--destroy=true"
                            | "-destroy=1"
                            | "--destroy=1"
                    )
                }) =>
            {
                return Some("`terraform apply -destroy`");
            }
            ("kubectl", Some("delete")) => return Some("`kubectl delete`"),
            ("helm", Some("uninstall" | "delete")) => return Some("`helm uninstall/delete`"),
            _ => {}
        }
    }
    None
}

fn strip_sudo_or_doas(tokens: &[String]) -> &[String] {
    let Some(first) = tokens.first() else {
        return tokens;
    };
    let bin = normalize_cmd_basename(first);
    if bin != "sudo" && bin != "doas" {
        return tokens;
    }
    let mut idx = 1usize;
    while idx < tokens.len() {
        let flag = tokens[idx].as_str();
        if flag == "--" {
            idx += 1;
            break;
        }
        if flag.starts_with('-') {
            let takes_val = !flag.contains('=')
                && if bin == "sudo" {
                    matches!(
                        flag,
                        "-u" | "-g"
                            | "-h"
                            | "-p"
                            | "-C"
                            | "-D"
                            | "-R"
                            | "-T"
                            | "-U"
                            | "--user"
                            | "--group"
                            | "--host"
                            | "--prompt"
                            | "--chdir"
                            | "--chroot"
                            | "--command-timeout"
                            | "--other-user"
                    )
                } else {
                    matches!(flag, "-u" | "-C")
                };
            idx += 1;
            if takes_val && idx < tokens.len() {
                idx += 1;
            }
        } else {
            break;
        }
    }
    &tokens[idx..]
}

fn contains_sql_phrase(lower: &str, phrase: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find(phrase) {
        let start = from + rel;
        let end = start + phrase.len();
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric() && bytes[start - 1] != b'_';
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_';
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

fn infra_flag_takes_value(bin: &str, flag: &str) -> bool {
    match bin {
        "terraform" | "tofu" => matches!(flag, "-chdir"),
        "kubectl" => matches!(
            flag,
            "-n" | "--namespace"
                | "--context"
                | "--cluster"
                | "--user"
                | "--kubeconfig"
                | "-s"
                | "--server"
                | "--token"
                | "--as"
                | "--as-group"
                | "--as-uid"
                | "--certificate-authority"
                | "--client-certificate"
                | "--client-key"
                | "--cache-dir"
                | "--request-timeout"
                | "-v"
                | "--v"
        ),
        "helm" => matches!(
            flag,
            "-n" | "--namespace"
                | "--kube-context"
                | "--kubeconfig"
                | "--kube-apiserver"
                | "--kube-as-user"
                | "--kube-as-group"
                | "--kube-ca-file"
                | "--kube-token"
                | "--registry-config"
                | "--repository-cache"
                | "--repository-config"
        ),
        _ => false,
    }
}

/// Built-in purely read-only inspection prefixes auto-allowed under `ApprovalPolicy::Commands`
/// when no shell chaining/redirection operators are present.
const BUILTIN_READONLY_PREFIXES: &[&str] = &[
    "ls",
    "pwd",
    "echo",
    "wc",
    "which",
    "whoami",
    "uname",
    "date",
    "stat",
    "file",
    "diff",
    "tree",
    "rg",
    "fd",
    "git status",
    "git diff",
    "git log",
    "git show",
    "git rev-parse",
    "git remote -v",
    "git branch --show-current",
    "git branch -a",
    "git branch -v",
    "git ls-files",
    "git blame",
    "git merge-base",
    "git describe",
    "git stash list",
    "git worktree list",
    "git grep",
    "cargo --version",
    "rustc --version",
    "node --version",
    "python3 --version",
    "go version",
];

/// Built-in local build/test verification prefixes that execute repository code (e.g. `build.rs`,
/// proc-macros, `conftest.py`, `init()`). Auto-allowed under `ApprovalPolicy::Commands` ONLY when
/// the workspace is trusted or OS sandboxing is active (`ApprovalRules::allow_trusted_verify`).
const BUILTIN_VERIFY_PREFIXES: &[&str] = &[
    "cargo check",
    "cargo build",
    "cargo test",
    "cargo nextest",
    "cargo clippy",
    "cargo fmt --check",
    "cargo metadata",
    "go test",
    "go vet",
    "pytest",
    "python3 -m pytest",
    "python3 -m unittest",
    "uv run pytest",
    "uv run ruff check",
    "ruff check",
    "ruff format --check",
    "mypy",
    "pyright",
    "basedpyright",
    "tsc --noEmit",
    "npx --no-install tsc --noEmit",
    "node --test",
    "npm test",
    "npm run test",
    "npm run typecheck",
    "npm run lint",
    "pnpm test",
    "pnpm run test",
    "pnpm run typecheck",
    "yarn test",
    "bun test",
    "vitest run",
    "jest",
    "eslint",
    "biome check",
    "swift test",
    "swift build",
];

/// Returns `true` when `command` invokes a built-in CLI tool with arbitrary-command-execution or
/// config-injection flags (`rg --pre`, `fd -x`, `git -c`, `cargo --config`/`-Z`, `npm --onload-script`,
/// etc.) that must never be auto-allowed via a coarse session prefix (e.g. `"rg"`, `"fd"`, `"git"`).
pub(super) fn has_dangerous_builtin_exec_flags(command: &str) -> bool {
    let tokens = shell_split_unquote(command);
    let Some((first, args)) = unwrap_builtin_verify_wrapper(&tokens) else {
        return false;
    };
    let unwrapped_wrapper = tokens
        .first()
        .is_some_and(|orig| !std::ptr::eq(orig.as_str(), first));
    let first_cmd = normalize_cmd_basename(first);
    if unwrapped_wrapper
        && (is_versioned_interpreter_base(&first_cmd)
            || matches!(
                first_cmd.as_str(),
                "sh" | "bash"
                    | "zsh"
                    | "dash"
                    | "fish"
                    | "ksh"
                    | "csh"
                    | "tcsh"
                    | "cmd"
                    | "powershell"
                    | "pwsh"
                    | "python"
                    | "python3"
                    | "node"
                    | "bun"
                    | "ruby"
                    | "perl"
                    | "php"
                    | "lua"
                    | "env"
                    | "xargs"
                    | "eval"
                    | "exec"
            ))
    {
        return true;
    }
    match first_cmd.as_str() {
        "fd" | "fdfind" => args.iter().any(|t| {
            matches!(t.as_str(), "-x" | "-X" | "--exec" | "--exec-batch")
                || t.starts_with("--exec=")
                || t.starts_with("--exec-batch=")
                || (t.starts_with('-')
                    && !t.starts_with("--")
                    && (t.contains('x') || t.contains('X')))
        }),
        "rg" => args.iter().any(|t| {
            t == "--pre"
                || t.starts_with("--pre=")
                || t == "--hostname-bin"
                || t.starts_with("--hostname-bin=")
        }),
        "git" => {
            let mut subcmd = "";
            let mut skip_next = false;
            for t in args {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if t.starts_with('-') {
                    if matches!(
                        t.as_str(),
                        "-c" | "-C"
                            | "--config-env"
                            | "--git-dir"
                            | "--work-tree"
                            | "--exec-path"
                            | "--namespace"
                            | "--super-prefix"
                            | "--attr-source"
                    ) {
                        skip_next = true;
                    }
                    continue;
                }
                subcmd = t.as_str();
                break;
            }
            if matches!(
                subcmd,
                "config" | "difftool" | "mergetool" | "filter-branch" | "send-email"
            ) {
                return true;
            }
            args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                t == "-c"
                    || (t.starts_with("-c") && t.len() > 2)
                    || flag == "--config"
                    || (flag.starts_with("--") && flag.len() >= 4 && "--config".starts_with(flag))
                    || flag == "--config-env"
                    || flag == "--exec-path"
                    || (flag.starts_with("--") && flag.len() >= 5 && "--ext-diff".starts_with(flag))
                    || (flag.starts_with("--") && flag.len() >= 7 && "--textconv".starts_with(flag))
                    || (flag.starts_with("--")
                        && flag.len() >= 4
                        && "--open-files-in-pager".starts_with(flag))
                    || (flag.starts_with("--")
                        && flag.len() >= 4
                        && "--upload-pack".starts_with(flag))
                    || (flag.starts_with("--")
                        && flag.len() >= 5
                        && "--receive-pack".starts_with(flag))
                    || (flag.starts_with("--") && flag.len() >= 4 && "--exec".starts_with(flag))
                    || (flag.starts_with("--") && flag.len() >= 5 && "--output".starts_with(flag))
                    || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('O'))
                    || (subcmd == "clone"
                        && (t == "-u"
                            || (t.starts_with('-')
                                && !t.starts_with("--")
                                && t[1..].contains('u'))))
                    || (subcmd == "rebase"
                        && (t == "-x"
                            || (t.starts_with('-')
                                && !t.starts_with("--")
                                && t[1..].contains('x'))))
                    || (subcmd == "submodule" && t == "foreach")
                    || (subcmd == "bisect" && t == "run")
            })
        }
        "cargo" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(flag, "--config" | "--config-file" | "--archive-file")
                || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('Z'))
        }),
        "go" => args.iter().any(|t| {
            if t.starts_with('-') {
                let trimmed = t.trim_start_matches('-');
                let flag = trimmed.split('=').next().unwrap_or(trimmed);
                let flag = flag.strip_prefix("test.").unwrap_or(flag);
                return matches!(
                    flag,
                    "exec" | "toolexec" | "vettool" | "ldflags" | "gcflags" | "asmflags" | "gccgoflags"
                );
            }
            false
        }),
        "npm" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(
                flag,
                "--script-shell" | "--onload-script" | "--userconfig" | "--globalconfig"
            )
        }),
        "pnpm" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(flag, "--script-shell" | "--config") || flag.starts_with("--config.")
        }),
        "node" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(
                flag,
                "-e" | "--eval"
                    | "-p"
                    | "--print"
                    | "-r"
                    | "--require"
                    | "--import"
                    | "--loader"
                    | "--experimental-loader"
            ) || (t.starts_with('-')
                && !t.starts_with("--")
                && t[1..].bytes().any(|b| matches!(b, b'e' | b'p' | b'r')))
        }),
        "bun" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(
                flag,
                "-e" | "--eval"
                    | "-p"
                    | "--print"
                    | "-r"
                    | "--preload"
                    | "-c"
                    | "--config"
                    | "--cwd"
                    | "--env-file"
            ) || (t.starts_with('-')
                && !t.starts_with("--")
                && t[1..].bytes().any(|b| matches!(b, b'e' | b'p' | b'r' | b'c')))
        }),
        "mypy" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(flag, "--python-executable" | "--config-file" | "-c" | "--command")
                || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('c'))
        }),
        "pytest" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            let is_blocked_long = flag.starts_with("--")
                && flag.len() >= 3
                && flag != "--co"
                && flag != "--collect-only"
                && [
                    "--rootdir",
                    "--override-ini",
                    "--confcutdir",
                    "--basetemp",
                ]
                .iter()
                .any(|b| b.starts_with(flag));
            matches!(flag, "-c" | "-o" | "-p")
                || is_blocked_long
                || (t.starts_with('-')
                    && !t.starts_with("--")
                    && t[1..].bytes().any(|b| matches!(b, b'c' | b'o' | b'p')))
        }),
        "eslint" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(
                flag,
                "-c" | "--config"
                    | "-f"
                    | "--format"
                    | "--rulesdir"
                    | "--resolve-plugins-relative-to"
                    | "--plugin"
                    | "-o"
                    | "--output-file"
            ) || (t.starts_with('-')
                && !t.starts_with("--")
                && t[1..].bytes().any(|b| matches!(b, b'c' | b'f' | b'o')))
        }),
        "jest" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            let lower = flag.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "-c" | "--config"
                    | "--outputfile"
                    | "--output-file"
                    | "--setupfiles"
                    | "--setupfilesafterenv"
                    | "--globalsetup"
                    | "--globalteardown"
                    | "--preset"
                    | "--resolver"
                    | "--runner"
                    | "--testenvironment"
                    | "--testrunner"
                    | "--transform"
                    | "--reporters"
            ) || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('c'))
        }),
        "vitest" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            let lower = flag.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "-c" | "--config"
                    | "--outputfile"
                    | "--output-file"
                    | "--setupfiles"
                    | "--globalsetup"
                    | "--root"
                    | "--dir"
            ) || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('c'))
        }),
        "ruff" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(flag, "--config" | "-o" | "--output-file")
                || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('o'))
        }),
        "biome" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(flag, "--config-path" | "--log-path")
        }),
        "tree" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            flag == "-o" || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('o'))
        }),
        "yarn" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(flag, "--use-yarnrc" | "--cwd")
        }),
        "make" | "gmake" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(
                flag,
                "-f" | "--file"
                    | "--makefile"
                    | "-E"
                    | "--eval"
                    | "-C"
                    | "--directory"
                    | "-I"
                    | "--include-dir"
            ) || (t.starts_with('-')
                && !t.starts_with("--")
                && t[1..].chars().any(|c| matches!(c, 'f' | 'E' | 'C' | 'I')))
                || t.split_once('=')
                    .is_some_and(|(k, _)| matches!(k, "SHELL" | ".SHELLFLAGS" | "MAKE" | "MAKEFLAGS"))
        }),
        "just" => args.iter().any(|t| {
            let flag = t.split('=').next().unwrap_or(t.as_str());
            matches!(
                flag,
                "-f" | "--justfile"
                    | "-d"
                    | "--working-directory"
                    | "--shell"
                    | "--shell-arg"
                    | "--set"
                    | "--dotenv-filename"
                    | "--dotenv-path"
                    | "-E"
            ) || (t.starts_with('-')
                && !t.starts_with("--")
                && t[1..].chars().any(|c| matches!(c, 'f' | 'd' | 'E')))
        }),
        _ => false,
    }
}

pub(super) fn is_builtin_safe_command(command: &str, allow_verify: bool) -> bool {
    let matched_readonly = BUILTIN_READONLY_PREFIXES
        .iter()
        .any(|p| matches_command_prefix(command, p));
    let matched_verify = allow_verify
        && BUILTIN_VERIFY_PREFIXES
            .iter()
            .any(|p| matches_command_prefix(command, p));
    if !matched_readonly && !matched_verify {
        return false;
    }
    // Unquote shell tokens before checking dangerous flags so `fd '-x'`, `fd -Hx`, `rg '--pre'`,
    // `git diff '--ext-diff'`, `go test -exec`, `ruff check --fix`, `tsc --noEmit false` cannot
    // smuggle execution or file mutation past safe-prefix allowlisting.
    let tokens = shell_split_unquote(command);
    let Some((first, args)) = unwrap_builtin_verify_wrapper(&tokens) else {
        return false;
    };
    match first {
        "ls" => {
            !has_external_or_traversal_arg(command, args)
                && !args.iter().any(|t| {
                    let flag = t.split('=').next().unwrap_or(t.as_str());
                    matches!(
                        flag,
                        "-L" | "-H"
                            | "--dereference"
                            | "--dereference-command-line"
                            | "--dereference-command-line-symlink-to-dir"
                    ) || (t.starts_with('-')
                        && !t.starts_with("--")
                        && (t[1..].contains('L') || t[1..].contains('H')))
                })
        }
        "stat" => {
            !has_external_or_traversal_arg(command, args)
                && !args.iter().any(|t| {
                    t == "-L"
                        || t == "--dereference"
                        || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('L'))
                })
        }
        "diff" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            let has_no_deref = args.iter().any(|t| t == "--no-dereference");
            !args.iter().any(|t| {
                t == "-X"
                    || t == "--exclude-from"
                    || t.starts_with("--exclude-from=")
                    || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('X'))
                    || (!has_no_deref
                        && (t == "-r"
                            || t == "--recursive"
                            || (t.starts_with('-')
                                && !t.starts_with("--")
                                && t[1..].contains('r'))))
            })
        }
        "file" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                t == "-f"
                    || t == "--files-from"
                    || t.starts_with("--files-from=")
                    || t == "-m"
                    || t == "--magic-file"
                    || t.starts_with("--magic-file=")
                    || t == "-L"
                    || t == "--dereference"
                    || (t.starts_with('-')
                        && !t.starts_with("--")
                        && (t[1..].contains('f') || t[1..].contains('m') || t[1..].contains('L')))
            })
        }
        "fd" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "-x" | "-X" | "--exec" | "--exec-batch" | "-L" | "--follow"
                ) || t.starts_with("--exec=")
                    || t.starts_with("--exec-batch=")
                    || (t.starts_with('-')
                        && !t.starts_with("--")
                        && (t.contains('x') || t.contains('X') || t[1..].contains('L')))
            })
        }
        "rg" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                t == "--pre"
                    || t.starts_with("--pre=")
                    || t == "--hostname-bin"
                    || t.starts_with("--hostname-bin=")
                    || t == "-f"
                    || t == "--file"
                    || t.starts_with("--file=")
                    || t == "--in"
                    || t.starts_with("--in=")
                    || t == "--in0"
                    || t.starts_with("--in0=")
                    || t == "-L"
                    || t == "--follow"
                    || (t.starts_with('-')
                        && !t.starts_with("--")
                        && (t[1..].contains('f') || t[1..].contains('L')))
            })
        }
        "wc" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                flag.starts_with("--") && flag.len() >= 3 && "--files0-from".starts_with(flag)
            })
        }
        "tree" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                t == "-o"
                    || t.starts_with("-o=")
                    || t == "--output"
                    || t.starts_with("--output=")
                    || t == "-l"
                    || (t.starts_with('-')
                        && !t.starts_with("--")
                        && (t[1..].contains('o') || t[1..].contains('l')))
            })
        }
        "git" => {
            // `git remote -v` only permits bare listing (reject `git remote -v set-url/add/remove/update`).
            if args.first().map(String::as_str) == Some("remote") && args.len() > 2 {
                return false;
            }
            // `git branch -a`/`-v`/`--show-current` must only allow read-only listing/query flags
            // (reject mutating flags like `-d`/`-D`/`-m`/`-M`/`-f`/`-C`/`--set-upstream-to`/`--edit-description`
            // and positional branch creation args like `git branch -v newbranch`).
            if args.first().map(String::as_str) == Some("branch")
                && !is_readonly_git_branch_args(&args[1..])
            {
                return false;
            }
            // `git grep -f <file>` / `--file=<file>` reads arbitrary external files as patterns.
            if args.first().map(String::as_str) == Some("grep")
                && (has_external_or_traversal_arg(command, args)
                    || args.iter().any(|t| {
                        let flag = t.split('=').next().unwrap_or(t.as_str());
                        t == "-f"
                            || (flag.starts_with("--")
                                && flag.len() >= 4
                                && "--file".starts_with(flag))
                            || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('f'))
                    }))
            {
                return false;
            }
            // `git blame --contents <file>` / `-S <revs-file>` / `--ignore-revs-file=<file>` can
            // read and print arbitrary external host files without approval.
            if args.first().map(String::as_str) == Some("blame")
                && (has_external_or_traversal_arg(command, args)
                    || args.iter().any(|t| {
                        let flag = t.split('=').next().unwrap_or(t.as_str());
                        t == "-S"
                            || (flag.starts_with("--")
                                && flag.len() >= 4
                                && ("--contents".starts_with(flag)
                                    || "--ignore-revs-file".starts_with(flag)))
                            || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('S'))
                    }))
            {
                return false;
            }
            // `git diff` implicitly activates `--no-index` when a path argument points outside the
            // working tree (e.g. `git diff /dev/null /etc/passwd`), allowing arbitrary file reads.
            if args.first().map(String::as_str) == Some("diff")
                && has_git_diff_external_or_traversal_arg(command, args)
            {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                (flag.starts_with("--") && flag.len() >= 5 && "--output".starts_with(flag))
                    || (flag.starts_with("--") && flag.len() >= 5 && "--ext-diff".starts_with(flag))
                    || (flag.starts_with("--") && flag.len() >= 7 && "--textconv".starts_with(flag))
                    || (flag.starts_with("--") && flag.len() >= 8 && "--no-index".starts_with(flag))
                    || (flag.starts_with("--")
                        && flag.len() >= 4
                        && "--open-files-in-pager".starts_with(flag))
                    || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('O'))
                    || t == "-c"
                    || (t.starts_with("-c") && t.len() > 2)
                    || flag == "--config-env"
                    || flag == "--exec-path"
            })
        }
        "cargo" => {
            if args.first().map(String::as_str) == Some("--version") {
                return matches!(
                    args.iter().map(String::as_str).collect::<Vec<_>>().as_slice(),
                    ["--version"] | ["--version", "-v" | "--verbose"]
                );
            }
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "--config"
                        | "--fix"
                        | "--manifest-path"
                        | "--target-dir"
                        | "--archive-file"
                        | "--config-file"
                ) || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('Z'))
            })
        }
        "rustc" => {
            // `rustc` processes `@<response-file>` arguments even when `--version` is present,
            // so restrict auto-allowed `rustc --version` strictly to bare version queries.
            matches!(
                args.iter().map(String::as_str).collect::<Vec<_>>().as_slice(),
                ["--version"] | ["--version", "-v" | "--verbose"]
            )
        }
        "python3" => {
            // Unwrapped `python3 -m <tool>` is handled above; direct `python3` is only auto-allowed
            // for bare `python3 --version`.
            matches!(
                args.iter().map(String::as_str).collect::<Vec<_>>().as_slice(),
                ["--version"]
            )
        }
        "go" => {
            if args.first().map(String::as_str) == Some("version") {
                return args.len() == 1;
            }
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                if t.starts_with('-') {
                    let trimmed = t.trim_start_matches('-');
                    let flag = trimmed.split('=').next().unwrap_or(trimmed);
                    let flag = flag.strip_prefix("test.").unwrap_or(flag);
                    return matches!(
                        flag,
                        "exec"
                            | "toolexec"
                            | "vettool"
                            | "o"
                            | "overlay"
                            | "modfile"
                            | "c"
                            | "C"
                            | "outputdir"
                            | "coverprofile"
                            | "cpuprofile"
                            | "memprofile"
                            | "blockprofile"
                            | "mutexprofile"
                            | "trace"
                            | "ldflags"
                            | "gcflags"
                            | "asmflags"
                            | "gccgoflags"
                    );
                }
                false
            })
        }
        "ruff" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "--fix"
                        | "--fix-only"
                        | "--unsafe-fixes"
                        | "--add-noqa"
                        | "--cache-dir"
                        | "-o"
                        | "--output-file"
                        | "--config"
                ) || t.starts_with("--fix=")
                    || t.starts_with("--output-file=")
                    || t.starts_with("--add-noqa=")
                    || t.starts_with("--cache-dir=")
                    || t.starts_with("-o=")
                    || t.starts_with("--config=")
                    || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('o'))
            })
        }
        "pytest" => {
            const BLOCKED_LONG_FLAGS: &[&str] = &[
                "--rootdir",
                "--override-ini",
                "--basetemp",
                "--junitxml",
                "--junit-xml",
                "--log-file",
                "--resultlog",
                "--cov",
                "--cov-report",
                "--cache-dir",
                "--confcutdir",
                "--import-mode",
                "--pyargs",
                "--pastebin",
                "--html",
            ];
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            let mut end_of_flags = false;
            for t in args {
                if !end_of_flags && t == "--" {
                    end_of_flags = true;
                    continue;
                }
                if !end_of_flags && t.starts_with('-') {
                    let flag = t.split('=').next().unwrap_or(t);
                    let is_blocked_long = flag.starts_with("--")
                        && flag.len() >= 3
                        && flag != "--co"
                        && flag != "--collect-only"
                        && (BLOCKED_LONG_FLAGS.iter().any(|b| b.starts_with(flag))
                            || flag.starts_with("--cov-")
                            || flag.starts_with("--log-file-")
                            || flag.starts_with("--junit-")
                            || flag.starts_with("--cache-"));
                    if matches!(flag, "-c" | "-o" | "-p")
                        || is_blocked_long
                        || (!t.starts_with("--")
                            && t[1..].bytes().any(|b| matches!(b, b'c' | b'o' | b'p')))
                    {
                        return false;
                    }
                    continue;
                }
                if is_external_or_traversal_path(t) {
                    return false;
                }
            }
            true
        }
        "tsc" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            for (i, t) in args.iter().enumerate() {
                if t.starts_with('@') {
                    return false;
                }
                let lower = t.to_ascii_lowercase();
                if lower == "--noemit" {
                    if let Some(next) = args.get(i + 1)
                        && next.eq_ignore_ascii_case("false")
                    {
                        return false;
                    }
                } else if (lower.starts_with("--noemit=") && lower != "--noemit=true")
                    || matches!(
                        lower.as_str(),
                        "--emitdeclarationonly"
                            | "--tsbuildinfofile"
                            | "--outfile"
                            | "--outdir"
                            | "--init"
                            | "--generatetrace"
                            | "--generatecpuprofile"
                            | "--incremental"
                            | "--composite"
                            | "-b"
                            | "--build"
                            | "-i"
                            | "-p"
                            | "--project"
                    )
                    || lower.starts_with("--emitdeclarationonly=")
                    || lower.starts_with("--tsbuildinfofile=")
                    || lower.starts_with("--outfile=")
                    || lower.starts_with("--outdir=")
                    || lower.starts_with("--generatetrace=")
                    || lower.starts_with("--generatecpuprofile=")
                    || lower.starts_with("--incremental=")
                    || lower.starts_with("--composite=")
                    || lower.starts_with("--project=")
                    || (lower.starts_with('-')
                        && !lower.starts_with("--")
                        && (lower[1..].contains('i') || lower[1..].contains('p')))
                {
                    return false;
                }
            }
            true
        }
        "eslint" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "--fix"
                        | "--fix-type"
                        | "-o"
                        | "--output-file"
                        | "-c"
                        | "--config"
                        | "-f"
                        | "--format"
                        | "--rulesdir"
                        | "--resolve-plugins-relative-to"
                        | "--plugin"
                        | "--cache-location"
                ) || (t.starts_with('-')
                    && !t.starts_with("--")
                    && t[1..].bytes().any(|b| matches!(b, b'o' | b'c' | b'f')))
            })
        }
        "biome" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "--write"
                        | "--unsafe"
                        | "--apply"
                        | "--apply-unsafe"
                        | "--config-path"
                        | "--log-path"
                )
            })
        }
        "node" => {
            if args.first().map(String::as_str) == Some("--version") {
                return args.len() == 1;
            }
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "-e" | "--eval"
                        | "-p"
                        | "--print"
                        | "-r"
                        | "--require"
                        | "--import"
                        | "--loader"
                        | "--experimental-loader"
                        | "--env-file"
                        | "--env-file-if-exists"
                        | "--test-reporter-destination"
                        | "--test-update-snapshots"
                        | "--cpu-prof"
                        | "--cpu-prof-dir"
                        | "--heap-prof"
                        | "--heap-prof-dir"
                        | "--diagnostic-dir"
                        | "--report-directory"
                        | "--report-filename"
                        | "--redirect-warnings"
                        | "--inspect"
                        | "--inspect-brk"
                        | "--inspect-port"
                        | "--run"
                        | "--watch"
                        | "--watch-path"
                ) || (t.starts_with('-')
                    && !t.starts_with("--")
                    && t[1..].bytes().any(|b| matches!(b, b'e' | b'p' | b'r')))
            })
        }
        "mypy" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "--python-executable"
                        | "--config-file"
                        | "--cache-dir"
                        | "--shadow-file"
                        | "--custom-typeshed-dir"
                        | "--custom-typing-module"
                        | "--install-types"
                        | "-c"
                        | "--command"
                        | "--junit-xml"
                ) || flag.ends_with("-report")
                    || (t.starts_with('-')
                        && !t.starts_with("--")
                        && t[1..].bytes().any(|b| b == b'c'))
            })
        }
        "jest" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                let lower = flag.to_ascii_lowercase();
                matches!(
                    lower.as_str(),
                    "-u" | "--updatesnapshot"
                        | "--update-snapshot"
                        | "-c"
                        | "--config"
                        | "--outputfile"
                        | "--output-file"
                        | "--coveragedirectory"
                        | "--coverage-directory"
                        | "--cachedirectory"
                        | "--cache-directory"
                        | "--setupfiles"
                        | "--setupfilesafterenv"
                        | "--globalsetup"
                        | "--globalteardown"
                        | "--preset"
                        | "--resolver"
                        | "--runner"
                        | "--testenvironment"
                        | "--testrunner"
                        | "--transform"
                        | "--reporters"
                        | "--watch"
                        | "--watchall"
                        | "--init"
                ) || (t.starts_with('-')
                    && !t.starts_with("--")
                    && t[1..].bytes().any(|b| matches!(b, b'u' | b'c')))
            })
        }
        "vitest" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                let lower = flag.to_ascii_lowercase();
                matches!(
                    lower.as_str(),
                    "-u" | "--update"
                        | "-c"
                        | "--config"
                        | "--outputfile"
                        | "--output-file"
                        | "--setupfiles"
                        | "--globalsetup"
                        | "--root"
                        | "--dir"
                        | "--merge-reports"
                        | "--coverage.reportsdirectory"
                        | "--watch"
                ) || (t.starts_with('-')
                    && !t.starts_with("--")
                    && t[1..].bytes().any(|b| matches!(b, b'u' | b'c')))
            })
        }
        "bun" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "-u" | "--update-snapshots"
                        | "-e"
                        | "--eval"
                        | "-p"
                        | "--print"
                        | "-r"
                        | "--preload"
                        | "-c"
                        | "--config"
                        | "--cwd"
                        | "--env-file"
                        | "--coverage-dir"
                        | "--reporter-outfile"
                        | "--watch"
                ) || (t.starts_with('-')
                    && !t.starts_with("--")
                    && t[1..].bytes().any(|b| matches!(b, b'u' | b'e' | b'p' | b'r' | b'c')))
            })
        }
        "npm" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "-C" | "--prefix"
                        | "--userconfig"
                        | "--globalconfig"
                        | "--script-shell"
                        | "--onload-script"
                        | "--cache"
                        | "-w"
                        | "--workspace"
                        | "--workspaces"
                ) || (t.starts_with('-')
                    && !t.starts_with("--")
                    && t[1..].bytes().any(|b| matches!(b, b'C' | b'w')))
            })
        }
        "pnpm" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "-C" | "--dir" | "--config" | "--store-dir" | "--script-shell"
                ) || flag.starts_with("--config.")
                    || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('C'))
            })
        }
        "yarn" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "--cwd" | "--modules-folder" | "--cache-folder" | "--global-folder"
                )
            })
        }
        "swift" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "-C" | "--package-path"
                        | "--scratch-path"
                        | "--build-path"
                        | "--cache-path"
                        | "--config-path"
                        | "--security-path"
                        | "--manifest-cache"
                ) || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('C'))
            })
        }
        "pyright" | "basedpyright" => {
            if has_external_or_traversal_arg(command, args) {
                return false;
            }
            !args.iter().any(|t| {
                let flag = t.split('=').next().unwrap_or(t.as_str());
                matches!(
                    flag,
                    "-p" | "--project"
                        | "--pythonpath"
                        | "--typeshedpath"
                        | "--typeshed-path"
                        | "--venvpath"
                        | "--venv-path"
                        | "--createstub"
                ) || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('p'))
            })
        }
        "unittest" => !has_external_or_traversal_arg(command, args),
        "date" => {
            // GNU/BusyBox `date -f <file>` prints every line of an arbitrary file to stderr,
            // `-r <file>` probes arbitrary file mtimes, and `-s` attempts clock mutation.
            !has_external_or_traversal_arg(command, args)
                && !args.iter().any(|t| {
                    let flag = t.split('=').next().unwrap_or(t.as_str());
                    matches!(
                        flag,
                        "-f" | "--file" | "-r" | "--reference" | "-s" | "--set"
                    ) || (t.starts_with('-')
                        && !t.starts_with("--")
                        && t[1..].bytes().any(|b| matches!(b, b'f' | b'r' | b's')))
                })
        }
        _ => true,
    }
}

/// Validates that `git branch <args...>` only uses read-only listing/query flags and never
/// mutates refs, upstream tracking, or invokes `$EDITOR` (`-d`/`-D`/`-m`/`-M`/`-f`/`-C`/
/// `--set-upstream-to`/`--unset-upstream`/`--edit-description` or branch-creation positionals).
fn is_readonly_git_branch_args(branch_args: &[String]) -> bool {
    let mut list_mode = false;
    let mut i = 0usize;
    while i < branch_args.len() {
        let tok = branch_args[i].as_str();
        if tok == "--" {
            // Positional args after `--` are only safe when `--list` is active.
            return list_mode;
        }
        if !tok.starts_with('-') {
            if !list_mode {
                return false;
            }
            i += 1;
            continue;
        }
        let (flag, has_inline_val) = match tok.split_once('=') {
            Some((f, _)) => (f, true),
            None => (tok, false),
        };
        match flag {
            "--list" => {
                list_mode = true;
                i += 1;
            }
            "-a" | "--all" | "-r" | "--remotes" | "-v" | "-vv" | "--verbose"
            | "--show-current" | "--color" | "--no-color" | "--abbrev" | "--no-abbrev"
            | "--column" | "--no-column" | "-i" | "--ignore-case" | "--no-merged" | "--merged"
            | "--contains" | "--no-contains" => {
                if !has_inline_val
                    && matches!(flag, "--merged" | "--no-merged" | "--contains" | "--no-contains")
                    && branch_args
                        .get(i + 1)
                        .is_some_and(|next| !next.starts_with('-'))
                {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--sort" | "--format" | "--points-at" => {
                if has_inline_val {
                    i += 1;
                } else if branch_args
                    .get(i + 1)
                    .is_some_and(|next| !next.starts_with('-'))
                {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            // Allow combined short read-only flags such as `-av`, `-rv`, `-avv`, `-va`.
            _ if flag.starts_with('-')
                && !flag.starts_with("--")
                && !has_inline_val
                && flag.len() > 1
                && flag[1..].bytes().all(|b| matches!(b, b'a' | b'r' | b'v' | b'i')) =>
            {
                i += 1;
            }
            _ => return false,
        }
    }
    true
}

/// Unwraps leading verify runner wrappers (`python3 -m <tool>`, `uv run <tool>`,
/// `npx --no-install <tool>`) so the underlying tool's flag/path guards apply identically.
fn unwrap_builtin_verify_wrapper(tokens: &[String]) -> Option<(&str, &[String])> {
    let first = tokens.first()?.as_str();
    let first_base = normalize_cmd_basename(first);
    match (
        first_base.as_str(),
        tokens.get(1).map(String::as_str),
        tokens.get(2).map(String::as_str),
    ) {
        ("python3", Some("-m"), Some(tool))
        | ("uv", Some("run"), Some(tool))
        | ("npx", Some("--no-install"), Some(tool)) => Some((tool, &tokens[3..])),
        ("npx", Some(tool), _) if !tool.starts_with('-') => Some((tool, &tokens[2..])),
        _ => Some((first, &tokens[1..])),
    }
}

fn is_external_or_traversal_path(t: &str) -> bool {
    let bytes = t.as_bytes();
    let has_drive_prefix = bytes.len() >= 2
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && bytes.get(2) != Some(&b':');
    t.starts_with('/')
        || t.starts_with('\\')
        || t.starts_with('~')
        || t.contains("..")
        || has_drive_prefix
}

/// Like [`is_external_or_traversal_path`], but allows Git revision ranges such as
/// `HEAD~1..HEAD` or `origin/main..HEAD` while rejecting `..` path traversal components
/// (`..`, `../secret`, `a/../b`) and external/absolute/home/drive paths that trigger
/// `git diff`'s implicit `--no-index` mode.
fn is_git_diff_external_or_traversal_path(t: &str) -> bool {
    let bytes = t.as_bytes();
    let has_drive_prefix = bytes.len() >= 2
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && bytes.get(2) != Some(&b':');
    t.starts_with('/')
        || t.starts_with('\\')
        || t.starts_with('~')
        || has_drive_prefix
        || t.split(['/', '\\']).any(|seg| seg == "..")
}

fn has_git_diff_external_or_traversal_arg(command: &str, args: &[String]) -> bool {
    if command.split_whitespace().skip(1).any(|raw| {
        let stripped = raw.trim_matches(['"', '\'']);
        if is_git_diff_external_or_traversal_path(stripped) {
            return true;
        }
        if let Some((_, val)) = stripped.split_once('=') {
            return is_git_diff_external_or_traversal_path(val.trim_matches(['"', '\'']));
        }
        false
    }) {
        return true;
    }
    args.iter().any(|t| {
        if let Some((_, val)) = t.split_once('=')
            && t.starts_with('-')
        {
            return is_git_diff_external_or_traversal_path(val);
        }
        !t.starts_with('-') && is_git_diff_external_or_traversal_path(t)
    })
}

/// Returns `true` if a single-dash short option token attaches an external or traversal path
/// without `=` (e.g. `-f/etc/passwd`, `-X../secrets`, `-If~/keys`).
fn has_attached_short_flag_external_path(tok: &str) -> bool {
    let Some(after_dash) = tok.strip_prefix('-') else {
        return false;
    };
    if after_dash.starts_with('-') {
        return false;
    }
    let mut chars = after_dash.chars();
    if chars.next().is_none() {
        return false;
    }
    let after_first = chars.as_str();
    if !after_first.is_empty() && is_external_or_traversal_path(after_first) {
        return true;
    }
    // Also check after any leading ASCII-alpha short-flag bundle (e.g. `-If/etc/passwd`).
    let bytes = tok.as_bytes();
    let mut idx = 1usize;
    while idx < bytes.len() && bytes[idx].is_ascii_alphabetic() {
        idx += 1;
    }
    idx > 2 && idx < tok.len() && is_external_or_traversal_path(&tok[idx..])
}

/// Returns `true` if any raw whitespace-delimited token (after the command name) or any
/// unquoted argument (including `--flag=value` and attached `-f/path` values) references an
/// absolute, home-relative, drive-prefixed, or `..`-traversing path outside the workspace.
fn has_external_or_traversal_arg(command: &str, args: &[String]) -> bool {
    if command
        .split_whitespace()
        .skip(1)
        .any(|raw| {
            let stripped = raw.trim_matches(['"', '\'']);
            if is_external_or_traversal_path(stripped)
                || has_attached_short_flag_external_path(stripped)
            {
                return true;
            }
            if let Some((_, val)) = stripped.split_once('=') {
                return is_external_or_traversal_path(val.trim_matches(['"', '\'']));
            }
            false
        })
    {
        return true;
    }
    args.iter().any(|t| {
        if let Some((_, val)) = t.split_once('=')
            && t.starts_with('-')
        {
            return is_external_or_traversal_path(val);
        }
        if has_attached_short_flag_external_path(t) {
            return true;
        }
        !t.starts_with('-') && is_external_or_traversal_path(t)
    })
}
