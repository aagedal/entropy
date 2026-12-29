//! Built-in catastrophic/destructive command denylisting, recursive `rm` and critical-system
//! target checks, brace expansion, and embedded-shell/`xargs`/`find -exec` extraction.

use super::shell_parse::{
    bundled_short_flag_consumes_next, normalize_cmd_basename, normalize_whitespace,
    shell_split_unquote_for_deny, shell_split_unquote_for_deny_with_herestrings,
    split_shell_segments_checked, strip_env_and_wrappers, tokens_invoke_shell,
};

fn is_dangerous_rm_segment(tokens: &[String], base_dir: Option<&str>) -> bool {
    let Some(first) = tokens.first().map(String::as_str) else {
        return false;
    };
    if normalize_cmd_basename(first) != "rm" {
        return false;
    }
    let mut recursive = false;
    let mut no_preserve_root = false;
    let mut end_of_flags = false;
    let mut targets: Vec<&str> = Vec::new();
    for tok in &tokens[1..] {
        let t = tok.as_str();
        if !end_of_flags && t == "--" {
            end_of_flags = true;
            continue;
        }
        if !end_of_flags && t.starts_with("--") {
            if t.len() >= 3 && "--recursive".starts_with(t) {
                recursive = true;
            } else if t.len() >= 6 && "--no-preserve-root".starts_with(t) {
                no_preserve_root = true;
            }
            continue;
        }
        if !end_of_flags && t.starts_with('-') && t.len() > 1 {
            if t[1..].contains('r') {
                recursive = true;
            }
            continue;
        }
        targets.push(t);
    }
    if no_preserve_root {
        return true;
    }
    if !recursive {
        return false;
    }
    targets.into_iter().any(|t| {
        if is_critical_system_target(t) || is_workspace_wiping_rm_target(t) {
            return true;
        }
        if let Some(resolved) = resolve_target_against_dir(base_dir, t) {
            return is_critical_system_target(&resolved)
                || is_workspace_wiping_rm_target(&resolved);
        }
        false
    })
}

fn resolve_target_against_dir(base_dir: Option<&str>, target: &str) -> Option<String> {
    let dir = base_dir?.trim();
    if dir.is_empty()
        || target.is_empty()
        || target.starts_with('/')
        || target.starts_with('~')
        || target.starts_with('$')
    {
        return None;
    }
    let joined = if dir == "/" {
        format!("/{target}")
    } else {
        format!("{}/{target}", dir.trim_end_matches('/'))
    };
    Some(joined)
}

fn update_tracked_dir(cur: Option<&str>, target: &str) -> Option<String> {
    let t = target.trim();
    if t.is_empty() {
        return None;
    }
    if t.starts_with('/') || t.starts_with('~') || t.starts_with('$') {
        return Some(t.to_string());
    }
    resolve_target_against_dir(cur, t).or_else(|| Some(t.to_string()))
}

/// Targets that wipe the entire current working directory or its git repository (`rm -rf .`,
/// `rm -rf *`, `rm -rf ./*`, `rm -rf .git`, `rm -rf .git/*`, `rm -rf ././.`), including Bash/Zsh
/// brace expansions like `rm -rf {.,x}`.
fn is_workspace_wiping_rm_target(raw: &str) -> bool {
    if !raw.contains('{') {
        return is_workspace_wiping_rm_target_single(raw);
    }
    match expand_brace_candidates(raw, 64, 4) {
        Some(cands) => cands
            .iter()
            .any(|c| is_workspace_wiping_rm_target_single(c)),
        None => true,
    }
}

fn is_workspace_wiping_rm_target_single(raw: &str) -> bool {
    let mut collapsed = String::with_capacity(raw.len());
    let mut prev_slash = false;
    for ch in raw.chars() {
        if ch == '/' {
            if !prev_slash {
                collapsed.push('/');
            }
            prev_slash = true;
        } else {
            collapsed.push(ch);
            prev_slash = false;
        }
    }
    let mut s = collapsed.trim_end_matches('/');
    loop {
        if let Some(rest) = s.strip_prefix("./") {
            s = rest.trim_start_matches('/');
        } else if let Some(rest) = s.strip_suffix("/.") {
            s = rest.trim_end_matches('/');
        } else {
            break;
        }
    }
    matches!(s, "" | "." | "*") || s.split('/').any(|part| part == ".git")
}

/// Bounded Bash/Zsh brace expansion for destructive-target inspection (`{a,b}` and `{a..b}`).
/// Returns `None` (fail closed) when nesting exceeds `max_depth` or expanded candidates exceed
/// `max_candidates`.
pub(super) fn expand_brace_candidates(raw: &str, max_candidates: usize, max_depth: usize) -> Option<Vec<String>> {
    fn find_first_brace_group(s: &str) -> Option<(usize, usize)> {
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                // Skip `${var}` parameter expansion, not brace expansion.
                if i > 0 && bytes[i - 1] == b'$' {
                    i += 1;
                    continue;
                }
                let start = i;
                let mut depth = 0usize;
                let mut j = i;
                while j < bytes.len() {
                    if bytes[j] == b'{' {
                        depth += 1;
                    } else if bytes[j] == b'}' {
                        depth -= 1;
                        if depth == 0 {
                            let inner = &s[start + 1..j];
                            if has_top_level_comma(inner) || inner.contains("..") {
                                return Some((start, j));
                            }
                            break;
                        }
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        None
    }

    fn has_top_level_comma(inner: &str) -> bool {
        let mut depth = 0usize;
        for b in inner.bytes() {
            match b {
                b'{' => depth += 1,
                b'}' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => return true,
                _ => {}
            }
        }
        false
    }

    fn split_top_level_commas(inner: &str) -> Vec<&str> {
        let mut parts = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (idx, b) in inner.bytes().enumerate() {
            match b {
                b'{' => depth += 1,
                b'}' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    parts.push(&inner[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
        parts.push(&inner[start..]);
        parts
    }

    let mut current = vec![raw.to_string()];
    for _ in 0..max_depth {
        let mut next = Vec::new();
        let mut expanded_any = false;
        for item in &current {
            if let Some((open, close)) = find_first_brace_group(item) {
                expanded_any = true;
                let prefix = &item[..open];
                let inner = &item[open + 1..close];
                let suffix = &item[close + 1..];
                let alts: Vec<&str> = if has_top_level_comma(inner) {
                    split_top_level_commas(inner)
                } else if let Some((a, rest)) = inner.split_once("..") {
                    // Range expression `{start..end[..incr]}`: enumerate integer and single-ASCII
                    // character ranges up to `max_candidates`, failing closed (`None`) when a
                    // valid range exceeds the candidate budget.
                    let (b, step_opt) = match rest.split_once("..") {
                        Some((b, s)) => (b, Some(s)),
                        None => (rest, None),
                    };
                    let step_parsed: Option<Result<i64, ()>> = step_opt.map(|s| {
                        s.parse::<i64>()
                            .ok()
                            .filter(|&v| v != 0)
                            .ok_or(())
                    });
                    if matches!(step_parsed, Some(Err(()))) {
                        return None;
                    }
                    let step_mag = step_parsed
                        .and_then(Result::ok)
                        .map(|v| v.unsigned_abs())
                        .unwrap_or(1);

                    let mut range_alts: Option<Vec<String>> = None;
                    if let (Ok(start_i), Ok(end_i)) = (a.parse::<i64>(), b.parse::<i64>()) {
                        let a_digits = a.strip_prefix('-').unwrap_or(a);
                        let b_digits = b.strip_prefix('-').unwrap_or(b);
                        let pad_width = if (a_digits.len() > 1 && a_digits.starts_with('0'))
                            || (b_digits.len() > 1 && b_digits.starts_with('0'))
                        {
                            Some(a_digits.len().max(b_digits.len()))
                        } else {
                            None
                        };
                        let diff = start_i.abs_diff(end_i);
                        let count = (diff / step_mag).saturating_add(1);
                        if count as usize > max_candidates.saturating_sub(next.len()) {
                            return None;
                        }
                        let mut vals = Vec::with_capacity(count as usize);
                        let mut cur = start_i;
                        let forward = start_i <= end_i;
                        let step_i = step_mag.min(i64::MAX as u64) as i64;
                        loop {
                            let formatted = if let Some(w) = pad_width {
                                if cur < 0 {
                                    format!("-{:0width$}", cur.unsigned_abs(), width = w)
                                } else {
                                    format!("{cur:0width$}", width = w)
                                }
                            } else {
                                cur.to_string()
                            };
                            vals.push(formatted);
                            if forward {
                                match cur.checked_add(step_i) {
                                    Some(n) if n <= end_i => cur = n,
                                    _ => break,
                                }
                            } else {
                                match cur.checked_sub(step_i) {
                                    Some(n) if n >= end_i => cur = n,
                                    _ => break,
                                }
                            }
                        }
                        range_alts = Some(vals);
                    } else if a.len() == 1 && b.len() == 1 {
                        let start_b = a.as_bytes()[0];
                        let end_b = b.as_bytes()[0];
                        let diff = start_b.abs_diff(end_b) as u64;
                        let count = (diff / step_mag).saturating_add(1);
                        if count as usize > max_candidates.saturating_sub(next.len()) {
                            return None;
                        }
                        let mut vals = Vec::with_capacity(count as usize);
                        let mut cur = start_b;
                        let forward = start_b <= end_b;
                        let step_u8 = step_mag.min(u8::MAX as u64) as u8;
                        loop {
                            vals.push((cur as char).to_string());
                            if forward {
                                match cur.checked_add(step_u8) {
                                    Some(n) if n <= end_b => cur = n,
                                    _ => break,
                                }
                            } else {
                                match cur.checked_sub(step_u8) {
                                    Some(n) if n >= end_b => cur = n,
                                    _ => break,
                                }
                            }
                        }
                        range_alts = Some(vals);
                    }

                    if let Some(vals) = range_alts {
                        for alt in vals {
                            if next.len() >= max_candidates {
                                return None;
                            }
                            let mut combined =
                                String::with_capacity(prefix.len() + alt.len() + suffix.len());
                            combined.push_str(prefix);
                            combined.push_str(&alt);
                            combined.push_str(suffix);
                            next.push(combined);
                        }
                        continue;
                    }
                    vec![a, b]
                } else {
                    vec![inner]
                };
                for alt in alts {
                    if next.len() >= max_candidates {
                        return None;
                    }
                    let mut combined = String::with_capacity(prefix.len() + alt.len() + suffix.len());
                    combined.push_str(prefix);
                    combined.push_str(alt);
                    combined.push_str(suffix);
                    next.push(combined);
                }
            } else {
                if next.len() >= max_candidates {
                    return None;
                }
                next.push(item.clone());
            }
        }
        current = next;
        if !expanded_any {
            return Some(current);
        }
    }
    if current.iter().any(|s| find_first_brace_group(s).is_some()) {
        return None;
    }
    Some(current)
}

/// Returns `true` when `raw` is a clean literal temporary-directory target under `/tmp/...` or
/// `/private/tmp/...` without parent-directory traversal (`..`), `.`, or shell/glob expansion.
fn is_safe_tmp_rm_target(raw: &str) -> bool {
    let after_prefix = raw
        .strip_prefix("/tmp/")
        .or_else(|| raw.strip_prefix("/private/tmp/"));
    let Some(rest) = after_prefix else {
        return false;
    };
    if rest
        .bytes()
        .any(|b| matches!(b, b'$' | b'`' | b'{' | b'}' | b'*' | b'?' | b'[' | b']' | b'~' | b'\\'))
    {
        return false;
    }
    let mut saw_component = false;
    for part in rest.split('/') {
        if part.is_empty() {
            continue;
        }
        if part == "." || part == ".." {
            return false;
        }
        saw_component = true;
    }
    saw_component
}

/// Returns `true` when a `rm` segment invokes recursive deletion (`-r` / `-R` / `--recursive`)
/// against any target outside `/tmp` / `$TMPDIR` (or with no explicit targets).
fn is_non_tmp_recursive_rm_segment(tokens: &[String]) -> bool {
    let Some(first) = tokens.first().map(String::as_str) else {
        return false;
    };
    if normalize_cmd_basename(first) != "rm" {
        return false;
    }
    let mut recursive = false;
    let mut end_of_flags = false;
    let mut targets: Vec<&str> = Vec::new();
    for tok in &tokens[1..] {
        let t = tok.as_str();
        if !end_of_flags && t == "--" {
            end_of_flags = true;
            continue;
        }
        if !end_of_flags && t.starts_with("--") {
            let lower = t.to_ascii_lowercase();
            if lower.len() >= 3 && "--recursive".starts_with(&lower) {
                recursive = true;
            }
            continue;
        }
        if !end_of_flags && t.starts_with('-') && t.len() > 1 {
            if t[1..].contains(['r', 'R']) {
                recursive = true;
            }
            continue;
        }
        targets.push(t);
    }
    if !recursive {
        return false;
    }
    targets.is_empty() || targets.into_iter().any(|t| !is_safe_tmp_rm_target(t))
}

/// Decodes common `echo -e` / `printf` backslash escapes (`\n`, `\r`, `\t`, `\\`) into their
/// literal characters so piped command payloads split cleanly into shell segments.
fn decode_echo_printf_escapes(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn format_printf_payload(fmt: &str, args: &[String]) -> String {
    if args.is_empty() {
        return decode_echo_printf_escapes(fmt);
    }
    let mut out = String::new();
    let mut arg_idx = 0usize;
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.peek().copied() {
                Some('%') => {
                    chars.next();
                    out.push('%');
                }
                Some('s' | 'b') => {
                    let spec = chars.next();
                    if let Some(arg) = args.get(arg_idx) {
                        arg_idx += 1;
                        if spec == Some('b') {
                            out.push_str(&decode_echo_printf_escapes(arg));
                        } else {
                            out.push_str(arg);
                        }
                    }
                }
                _ => out.push('%'),
            }
        } else {
            out.push(c);
        }
    }
    if arg_idx < args.len() {
        for extra in &args[arg_idx..] {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(extra);
        }
    }
    decode_echo_printf_escapes(&out)
}

/// When `raw` pipes or process-substitutes into a shell sink (`|`, `<(`, `=(`), extracts command
/// payloads produced by `echo`/`printf` segments so inputs like `echo 'rm -rf /' | sh`,
/// `printf 'sudo id\n' | bash`, or `bash <(echo 'terraform destroy')` are inspected recursively.
pub(super) fn extract_piped_echo_printf_commands(
    raw: &str,
    segment_slices: &[&[String]],
) -> Vec<String> {
    if !(raw.contains('|') || raw.contains("<(") || raw.contains("=(")) {
        return Vec::new();
    }
    if !segment_slices.iter().any(|s| tokens_invoke_shell(s)) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for tokens in segment_slices {
        let Some(first) = tokens.first() else {
            continue;
        };
        let base = normalize_cmd_basename(&first.to_ascii_lowercase());
        if base == "echo" {
            let mut idx = 1usize;
            while idx < tokens.len() {
                let tok = tokens[idx].as_str();
                if tok == "--" {
                    idx += 1;
                    break;
                }
                if tok.starts_with('-')
                    && tok.len() > 1
                    && tok[1..].bytes().all(|b| matches!(b, b'n' | b'e' | b'E'))
                {
                    idx += 1;
                    continue;
                }
                break;
            }
            if idx < tokens.len() {
                let joined = tokens[idx..].join(" ");
                let decoded = decode_echo_printf_escapes(&joined);
                if !decoded.trim().is_empty() {
                    out.push(decoded);
                }
            }
        } else if base == "printf" {
            let mut idx = 1usize;
            while idx < tokens.len() {
                let tok = tokens[idx].as_str();
                if tok == "--" {
                    idx += 1;
                    break;
                }
                if tok == "-v" {
                    idx = (idx + 2).min(tokens.len());
                    continue;
                }
                break;
            }
            if let Some(fmt) = tokens.get(idx) {
                let payload = format_printf_payload(fmt, &tokens[idx + 1..]);
                if !payload.trim().is_empty() {
                    out.push(payload);
                }
            }
        }
    }
    out
}

/// Recursively inspects shell segments, subshells, wrappers, and `-c` payloads for any recursive
/// `rm -r`/`rm -rf` targeting non-`/tmp` paths.
pub(crate) fn contains_non_tmp_recursive_rm(raw: &str) -> bool {
    contains_non_tmp_recursive_rm_depth(raw, 0)
}

fn contains_non_tmp_recursive_rm_depth(raw: &str, depth: usize) -> bool {
    if depth > 4 {
        return true;
    }
    let (segments, seg_depth_exceeded) = split_shell_segments_checked(raw);
    if seg_depth_exceeded {
        return true;
    }
    let mut parsed: Vec<(Vec<String>, Vec<String>, usize)> = Vec::with_capacity(segments.len());
    for seg in &segments {
        let (raw_tokens, herestrings) = shell_split_unquote_for_deny_with_herestrings(seg);
        let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
        parsed.push((raw_tokens, herestrings, stripped_start));
    }
    let slices: Vec<&[String]> = parsed.iter().map(|(rt, _, s)| &rt[*s..]).collect();
    for piped in extract_piped_echo_printf_commands(raw, &slices) {
        if contains_non_tmp_recursive_rm_depth(&piped, depth + 1) {
            return true;
        }
    }
    for (raw_tokens, herestrings, stripped_start) in &parsed {
        let orig_tokens = &raw_tokens[*stripped_start..];
        let tokens: Vec<String> = orig_tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
        if is_non_tmp_recursive_rm_segment(orig_tokens) {
            return true;
        }
        for embedded in extract_embedded_shell_commands(orig_tokens, herestrings) {
            if contains_non_tmp_recursive_rm_depth(&embedded, depth + 1) {
                return true;
            }
        }
        if let Some(idx) = xargs_command_start(orig_tokens) {
            let inner = reconstruct_shell_command(&orig_tokens[idx..]);
            if contains_non_tmp_recursive_rm_depth(&inner, depth + 1) {
                return true;
            }
        }
        if tokens
            .first()
            .map(String::as_str)
            .is_some_and(|f| normalize_cmd_basename(f) == "find")
        {
            for inner in find_exec_commands(orig_tokens, &tokens) {
                if contains_non_tmp_recursive_rm_depth(&inner, depth + 1) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn is_critical_system_target(raw: &str) -> bool {
    if !raw.contains('{') {
        return is_critical_system_target_single(raw);
    }
    match expand_brace_candidates(raw, 64, 4) {
        Some(cands) => cands.iter().any(|c| is_critical_system_target_single(c)),
        None => true,
    }
}

fn is_critical_system_target_single(raw: &str) -> bool {
    const CRITICAL_TOP_LEVEL_DIRS: &[&str] = &[
        "etc", "usr", "users", "home", "system", "library", "var", "boot", "root",
    ];
    let trimmed = raw.trim_end_matches('/');
    let collapsed_slashes: String = {
        let mut s = String::with_capacity(raw.len());
        let mut prev_slash = false;
        for ch in raw.chars() {
            if ch == '/' {
                if !prev_slash {
                    s.push(ch);
                }
                prev_slash = true;
            } else {
                s.push(ch);
                prev_slash = false;
            }
        }
        s
    };
    let is_root = !raw.is_empty() && raw.bytes().all(|b| b == b'/');
    let is_critical_abs = raw.starts_with('/') && {
        let parts: Vec<&str> = raw
            .split('/')
            .filter(|p| !p.is_empty() && *p != ".")
            .collect();
        match parts.as_slice() {
            [] => true,
            [top] => {
                top.starts_with(['*', '?', '[', '$'])
                    || CRITICAL_TOP_LEVEL_DIRS
                        .iter()
                        .any(|d| top.eq_ignore_ascii_case(d))
            }
            [top, child] => {
                CRITICAL_TOP_LEVEL_DIRS
                    .iter()
                    .any(|d| top.eq_ignore_ascii_case(d))
                    && child.starts_with(['*', '?', '['])
            }
            _ => false,
        }
    };
    is_root
        || is_critical_abs
        || matches!(
            collapsed_slashes.as_str(),
            "/" | "/*" | "/." | "/./" | "/./*" | "~" | "~/" | "~/*" | "$home" | "${home}" | ".." | "../"
        )
        || matches!(trimmed, "/." | "~" | "$home" | "${home}" | "..")
        || raw.starts_with('~')
        || raw.starts_with("$home/")
        || raw.starts_with("${home")
        || raw.starts_with("../")
        || raw.contains("/../")
        || raw.ends_with("/..")
}

pub(super) fn extract_cd_or_pushd_target(orig_tokens: &[String]) -> Option<&str> {
    let mut iter = orig_tokens.iter().skip(1);
    while let Some(tok) = iter.next() {
        if tok == "--" {
            return iter.next().map(String::as_str);
        }
        if tok.starts_with('-') {
            continue;
        }
        // `pushd +N` rotates the directory stack rather than naming a directory.
        if tok.starts_with('+')
            && tok.len() > 1
            && tok[1..].bytes().all(|b| b.is_ascii_digit())
        {
            continue;
        }
        return Some(tok.as_str());
    }
    None
}

pub(super) fn extract_env_chdir_dirs(prefix_tokens: &[String]) -> Vec<&str> {
    let mut dirs = Vec::new();
    let mut idx = 0usize;
    while idx < prefix_tokens.len() {
        if normalize_cmd_basename(&prefix_tokens[idx]) != "env" {
            idx += 1;
            continue;
        }
        idx += 1;
        while idx < prefix_tokens.len() {
            let arg = prefix_tokens[idx].as_str();
            if arg == "--" {
                idx += 1;
                break;
            }
            if let Some(val) = arg.strip_prefix("--chdir=") {
                if !val.is_empty() {
                    dirs.push(val);
                }
                idx += 1;
                continue;
            }
            if arg == "-C" || arg == "--chdir" {
                if let Some(val) = prefix_tokens.get(idx + 1) {
                    dirs.push(val.as_str());
                    idx += 2;
                } else {
                    idx += 1;
                }
                continue;
            }
            if arg.starts_with('-') && !arg.starts_with("--") && arg.len() > 2 {
                let bytes = arg.as_bytes();
                let mut c_pos = None;
                let mut valid_prefix = true;
                for (pos, &b) in bytes[1..].iter().enumerate() {
                    if b == b'C' {
                        c_pos = Some(1 + pos);
                        break;
                    }
                    if !matches!(b, b'i' | b'0' | b'v') {
                        valid_prefix = false;
                        break;
                    }
                }
                if valid_prefix && let Some(pos) = c_pos {
                    if pos + 1 < arg.len() {
                        dirs.push(&arg[pos + 1..]);
                        idx += 1;
                    } else if let Some(val) = prefix_tokens.get(idx + 1) {
                        dirs.push(val.as_str());
                        idx += 2;
                    } else {
                        idx += 1;
                    }
                    continue;
                }
            }
            if arg.starts_with('-') {
                let takes_val = env_flag_takes_value(arg);
                idx += 1;
                if takes_val && idx < prefix_tokens.len() {
                    idx += 1;
                }
                continue;
            }
            if arg.contains('=') {
                idx += 1;
                continue;
            }
            break;
        }
    }
    dirs
}

pub(super) fn env_flag_takes_value(arg: &str) -> bool {
    let arg_bytes = arg.as_bytes();
    matches!(
        arg,
        "-u" | "-c" | "-C" | "-a" | "-p" | "-P" | "--unset" | "--chdir" | "--argv0"
    ) || (!arg.starts_with("--")
        && arg_bytes.len() > 2
        && arg_bytes[1..arg_bytes.len() - 1]
            .iter()
            .all(|b| matches!(b, b'i' | b'0' | b'v'))
        && matches!(
            arg_bytes[arg_bytes.len() - 1],
            b'u' | b'c' | b'C' | b'a' | b'p' | b'P'
        ))
}

pub(super) fn flock_flag_takes_value(arg: &str) -> bool {
    matches!(
        arg,
        "--wait" | "--timeout" | "--conflict-exit-code" | "--start" | "--length"
    ) || bundled_short_flag_consumes_next(arg, b"sxeunoFvhV", b"wE")
}

pub(super) fn find_env_split_string_flag(tok: &str) -> Option<usize> {
    if !tok.starts_with('-') || tok.starts_with("--") {
        return None;
    }
    for (pos, b) in tok.as_bytes()[1..].iter().enumerate() {
        match b {
            b's' | b'S' => return Some(pos),
            b'i' | b'0' | b'v' => continue,
            // Value-taking flags (`-u`, `-c`, `-C`, `-a`) or any unknown flag consume
            // the remainder of the token as their attached argument.
            _ => return None,
        }
    }
    None
}

fn extract_shell_c_command_mode(tokens: &[String], attached_o: bool) -> Option<&str> {
    let is_fish = tokens
        .first()
        .is_some_and(|t| normalize_cmd_basename(t) == "fish");
    let mut has_c = false;
    let mut i = 1;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" || tok == "-" {
            return if has_c {
                tokens.get(i + 1).map(String::as_str)
            } else {
                None
            };
        }
        if tok.eq_ignore_ascii_case("--rcfile") || tok.eq_ignore_ascii_case("--init-file") {
            i += 2;
            continue;
        }
        if is_fish {
            if tok.eq_ignore_ascii_case("--command") {
                has_c = true;
                i += 1;
                continue;
            }
            if let Some(rest) = strip_ascii_prefix_ci(tok, "--command=")
                && !rest.is_empty()
            {
                return Some(rest);
            }
            if tok.eq_ignore_ascii_case("--init-command") {
                i += 2;
                continue;
            }
            if let Some(rest) = strip_ascii_prefix_ci(tok, "--init-command=")
                && !rest.is_empty()
            {
                i += 1;
                continue;
            }
            if tok.starts_with('-') && !tok.starts_with("--") && tok.len() > 1 {
                let bytes = &tok.as_bytes()[1..];
                if let Some(pos) = bytes.iter().position(|&b| b == b'C') {
                    // `-C` consumes the rest of the token if attached, or the next token if trailing.
                    if pos + 1 == bytes.len() {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }
            }
        }
        if tok.starts_with('-') || tok.starts_with('+') {
            if !tok.starts_with("--") {
                let bytes = &tok.as_bytes()[1..];
                if attached_o {
                    let mut opt_args = 0usize;
                    for (pos, &b) in bytes.iter().enumerate() {
                        if b == b'c' && tok.starts_with('-') {
                            has_c = true;
                        } else if matches!(b, b'o' | b'O') {
                            if pos + 1 < bytes.len() {
                                // `zsh`/`dash` treat remaining bytes after `-o` as the attached
                                // option name (e.g. `zsh -oerrexit -c "..."`).
                                break;
                            }
                            opt_args += 1;
                        }
                    }
                    i += 1 + opt_args;
                } else {
                    if tok.starts_with('-') && bytes.contains(&b'c') {
                        has_c = true;
                    }
                    let opt_args = bytes.iter().filter(|b| matches!(b, b'o' | b'O')).count();
                    i += 1 + opt_args;
                }
                continue;
            }
            i += 1;
            continue;
        }
        return has_c.then_some(tok);
    }
    None
}

/// Strips a pure-ASCII prefix from `s` case-insensitively without slicing inside a multi-byte
/// UTF-8 code point.
fn strip_ascii_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let bytes = s.as_bytes();
    let pb = prefix.as_bytes();
    if bytes.len() >= pb.len() && bytes[..pb.len()].eq_ignore_ascii_case(pb) {
        Some(&s[pb.len()..])
    } else {
        None
    }
}

/// Collects all `-c`/`--command` and `-C`/`--init-command` payloads from a `fish` invocation
/// before `--`, since `fish` executes both init commands and multiple `-c` payloads on startup.
fn extract_fish_commands(tokens: &[String]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 1;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" || tok == "-" {
            break;
        }
        if tok.eq_ignore_ascii_case("--init-command") || tok.eq_ignore_ascii_case("--command") {
            if let Some(arg) = tokens.get(i + 1).map(String::as_str)
                && !arg.is_empty()
                && !out.contains(&arg)
            {
                out.push(arg);
            }
            i += 2;
            continue;
        }
        if let Some(arg) = ["--init-command=", "--command="]
            .into_iter()
            .find_map(|p| strip_ascii_prefix_ci(tok, p))
        {
            if !arg.is_empty() && !out.contains(&arg) {
                out.push(arg);
            }
            i += 1;
            continue;
        }
        if tok.starts_with('-') && !tok.starts_with("--") && tok.len() > 1 {
            let bytes = &tok.as_bytes()[1..];
            if let Some(pos) = bytes.iter().position(|&b| b == b'C' || b == b'c') {
                if pos + 1 < bytes.len() {
                    let arg = &tok[1 + pos + 1..];
                    if !arg.is_empty() && !out.contains(&arg) {
                        out.push(arg);
                    }
                    i += 1;
                } else {
                    if let Some(arg) = tokens.get(i + 1).map(String::as_str)
                        && !arg.is_empty()
                        && !out.contains(&arg)
                    {
                        out.push(arg);
                    }
                    i += 2;
                }
                continue;
            }
        }
        i += 1;
    }
    out
}

fn extract_shell_c_commands(tokens: &[String]) -> Vec<&str> {
    let mut cmds = Vec::new();
    let is_fish = tokens
        .first()
        .is_some_and(|t| normalize_cmd_basename(t) == "fish");
    if is_fish {
        for cmd in extract_fish_commands(tokens) {
            if !cmds.contains(&cmd) {
                cmds.push(cmd);
            }
        }
    }
    for attached_o in [false, true] {
        if let Some(cmd) = extract_shell_c_command_mode(tokens, attached_o)
            && !cmds.contains(&cmd)
        {
            cmds.push(cmd);
        }
    }
    cmds
}

fn requote_shell_arg_for_env_reconstruct(tok: &str) -> String {
    if !tok.is_empty()
        && tok.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'/' | b'.' | b'_' | b'-' | b':' | b'=' | b'+' | b'@' | b',')
        })
    {
        tok.to_string()
    } else {
        format!("'{}'", tok.replace('\'', "'\\''"))
    }
}

pub(super) fn reconstruct_shell_command(tokens: &[String]) -> String {
    tokens
        .iter()
        .map(|t| requote_shell_arg_for_env_reconstruct(t))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Decodes GNU/BSD `env -S` escape sequences (notably `\_` → space, `\t`, `\n`, `\r`, `\#`,
/// `\$`, `\\`) so `env -S 'sudo\_id'` splits into `sudo id` during recursive deny inspection.
fn decode_env_split_string_payload(payload: &str) -> String {
    let mut out = String::with_capacity(payload.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = payload.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\\' && matches!(chars.peek(), Some('\'' | '\\')) {
                out.push(ch);
                if let Some(next) = chars.next() {
                    out.push(next);
                }
                continue;
            }
            if ch == '\'' {
                in_single = false;
            }
            out.push(ch);
            continue;
        }
        if ch == '\\' {
            match chars.peek().copied() {
                Some('_') => {
                    chars.next();
                    out.push(' ');
                }
                Some('t') => {
                    chars.next();
                    out.push('\t');
                }
                Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('r') => {
                    chars.next();
                    out.push('\r');
                }
                Some('f') => {
                    chars.next();
                    out.push('\x0c');
                }
                Some('v') => {
                    chars.next();
                    out.push('\x0b');
                }
                Some(next) => {
                    chars.next();
                    out.push('\\');
                    out.push(next);
                }
                None => out.push('\\'),
            }
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = true;
        } else if ch == '"' {
            in_double = !in_double;
        }
        out.push(ch);
    }
    out
}

fn reconstruct_env_split_string(leading: &[String], payload: &str, trailing: &[String]) -> String {
    // Reconstruct the full `env` invocation by preserving any flags preceding `-S` (such as
    // `-C <dir>` / `--chdir=<dir>`) and placing the `-S` payload before remaining argv tokens so
    // `env -C / -S "rm -rf etc"`, `env -S "FOO=1" sudo id`, and `env -S "rm -rf" /` are all
    // inspected in full.
    let decoded_payload = decode_env_split_string_payload(payload);
    let mut parts = Vec::with_capacity(2 + leading.len() + trailing.len());
    parts.push("env".to_string());
    for tok in leading {
        parts.push(requote_shell_arg_for_env_reconstruct(tok));
    }
    if !decoded_payload.trim().is_empty() {
        parts.push(decoded_payload);
    }
    for tok in trailing {
        parts.push(requote_shell_arg_for_env_reconstruct(tok));
    }
    parts.join(" ")
}

pub(super) fn is_shell_binary_base(base: &str) -> bool {
    matches!(
        base,
        "sh" | "bash"
            | "rbash"
            | "zsh"
            | "dash"
            | "fish"
            | "ksh"
            | "mksh"
            | "ash"
            | "csh"
            | "tcsh"
            | "cmd"
            | "powershell"
            | "pwsh"
    )
}

/// Extracts embedded command payloads from Windows `cmd` / `cmd.exe` (`/c`, `/k`).
fn extract_cmd_commands(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 1;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        let lower = tok.to_ascii_lowercase();
        if lower == "/c" || lower == "/k" {
            if i + 1 < tokens.len() {
                let payload = tokens[i + 1..].join(" ");
                if !payload.trim().is_empty() {
                    out.push(payload);
                }
            }
            break;
        }
        if lower.starts_with("/c") || lower.starts_with("/k") {
            let mut rest = tok[2..].to_string();
            if i + 1 < tokens.len() {
                if !rest.is_empty() {
                    rest.push(' ');
                }
                rest.push_str(&tokens[i + 1..].join(" "));
            }
            if !rest.trim().is_empty() {
                out.push(rest);
            }
            break;
        }
        i += 1;
    }
    out
}

/// Decodes a PowerShell `-EncodedCommand` base64 UTF-16LE payload into a UTF-8 string.
fn decode_powershell_encoded_command(encoded: &str) -> Option<String> {
    use base64::Engine as _;
    let cleaned: String = encoded.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(cleaned)
        .ok()?;
    if bytes.is_empty() || bytes.len() % 2 != 0 {
        return None;
    }
    let (pairs, _) = bytes.as_chunks::<2>();
    let units: Vec<u16> = pairs
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect();
    String::from_utf16(&units).ok()
}

/// Extracts embedded command payloads from `powershell` / `pwsh` (`-c`, `-command`, `-encodedcommand`).
fn extract_powershell_commands(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 1;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        let Some(flag_raw) = tok.strip_prefix('-').or_else(|| tok.strip_prefix('/')) else {
            break;
        };
        let flag = flag_raw.to_ascii_lowercase();
        if flag.is_empty() || flag == "-" {
            break;
        }
        // `-File` / `-f` executes a script file rather than an inline command string.
        if flag == "f" || "file".starts_with(flag.as_str()) {
            break;
        }
        // `-Command` accepts unambiguous prefixes (`-c`, `-co`, ..., `-command`) and `-Command:...`.
        if let Some((name, val)) = flag.split_once(':') {
            if "command".starts_with(name) && !name.is_empty() {
                let mut rest = tok[1 + name.len() + 1..].to_string();
                if i + 1 < tokens.len() {
                    if !rest.is_empty() {
                        rest.push(' ');
                    }
                    rest.push_str(&tokens[i + 1..].join(" "));
                }
                if !rest.trim().is_empty() {
                    out.push(rest);
                }
                break;
            }
            if (name == "ec" || ("encodedcommand".starts_with(name) && !name.is_empty()))
                && !val.is_empty()
            {
                if let Some(decoded) = decode_powershell_encoded_command(&tok[1 + name.len() + 1..])
                    && !decoded.trim().is_empty()
                {
                    out.push(decoded);
                }
                break;
            }
            i += 1;
            continue;
        }
        if "command".starts_with(flag.as_str()) {
            if i + 1 < tokens.len() {
                let payload = tokens[i + 1..].join(" ");
                if !payload.trim().is_empty() {
                    out.push(payload);
                }
            }
            break;
        }
        if flag == "ec" || (flag.starts_with('e') && "encodedcommand".starts_with(flag.as_str())) {
            if let Some(encoded) = tokens.get(i + 1)
                && let Some(decoded) = decode_powershell_encoded_command(encoded)
                && !decoded.trim().is_empty()
            {
                out.push(decoded);
            }
            break;
        }
        let takes_value = matches!(
            flag.as_str(),
            "ep" | "executionpolicy"
                | "inputformat"
                | "if"
                | "outputformat"
                | "of"
                | "windowstyle"
                | "w"
                | "workingdirectory"
                | "wd"
                | "configurationname"
                | "config"
                | "custompipename"
                | "settingsfile"
                | "version"
                | "v"
        );
        i += if takes_value { 2 } else { 1 };
    }
    out
}

pub(super) fn extract_embedded_shell_commands(tokens: &[String], herestrings: &[String]) -> Vec<String> {
    let Some(first) = tokens.first().map(String::as_str) else {
        return Vec::new();
    };
    let first_base = normalize_cmd_basename(first);
    let mut out = Vec::new();
    if first_base == "env" {
        const SPLIT_PREFIX: &str = "--split-string=";
        let mut i = 1;
        while i < tokens.len() {
            let tok = tokens[i].as_str();
            if tok == "--" {
                break;
            }
            if !tok.starts_with('-') {
                if tok.contains('=') {
                    i += 1;
                    continue;
                }
                break;
            }
            if tok.eq_ignore_ascii_case("--split-string") {
                if let Some(embedded) = tokens.get(i + 1) {
                    let leading = &tokens[1..i];
                    let trailing = tokens.get(i + 2..).unwrap_or(&[]);
                    out.push(reconstruct_env_split_string(leading, embedded, trailing));
                }
                break;
            } else if tok.len() >= SPLIT_PREFIX.len()
                && tok.as_bytes()[..SPLIT_PREFIX.len()]
                    .eq_ignore_ascii_case(SPLIT_PREFIX.as_bytes())
            {
                let payload = &tok[SPLIT_PREFIX.len()..];
                let leading = &tokens[1..i];
                let trailing = tokens.get(i + 1..).unwrap_or(&[]);
                out.push(reconstruct_env_split_string(leading, payload, trailing));
                break;
            } else if let Some(pos) = find_env_split_string_flag(tok) {
                let leading = &tokens[1..i];
                let after_s = &tok[1 + pos + 1..];
                if after_s.is_empty() {
                    if let Some(embedded) = tokens.get(i + 1) {
                        let trailing = tokens.get(i + 2..).unwrap_or(&[]);
                        out.push(reconstruct_env_split_string(leading, embedded, trailing));
                    }
                } else {
                    let trailing = tokens.get(i + 1..).unwrap_or(&[]);
                    out.push(reconstruct_env_split_string(leading, after_s, trailing));
                }
                break;
            }
            i += 1;
            if env_flag_takes_value(tok) && i < tokens.len() {
                i += 1;
            }
        }
    } else if first_base == "flock" {
        const CMD_PREFIX: &str = "--command=";
        let mut i = 1;
        let mut found_cmd = false;
        while i < tokens.len() && tokens[i].starts_with('-') {
            let tok = tokens[i].as_str();
            if tok == "--" {
                i += 1;
                break;
            }
            if tok == "-c" || tok == "--command" {
                if let Some(embedded) = tokens.get(i + 1) {
                    out.push(embedded.clone());
                }
                found_cmd = true;
                break;
            } else if let Some(payload) = tok.strip_prefix(CMD_PREFIX) {
                out.push(payload.to_string());
                found_cmd = true;
                break;
            } else if !tok.starts_with("--") && tok.len() > 2 {
                let bytes = &tok.as_bytes()[1..];
                if let Some(pos) = bytes.iter().position(|&b| b == b'c')
                    && bytes[..pos].iter().all(|b| b"sxeunoFvhV".contains(b))
                {
                    let after_c = &tok[1 + pos + 1..];
                    if after_c.is_empty() {
                        if let Some(embedded) = tokens.get(i + 1) {
                            out.push(embedded.clone());
                        }
                    } else {
                        out.push(after_c.to_string());
                    }
                    found_cmd = true;
                    break;
                }
            }
            i += 1;
            if flock_flag_takes_value(tok) && i < tokens.len() {
                i += 1;
            }
        }
        // Handle `flock [options] [--] <lockfile> -c <command>` (positional lockfile before `-c`).
        if !found_cmd {
            if i < tokens.len() {
                i += 1;
            }
            if let Some(next) = tokens.get(i).map(String::as_str) {
                if next == "-c" || next == "--command" {
                    if let Some(embedded) = tokens.get(i + 1) {
                        out.push(embedded.clone());
                    }
                } else if let Some(payload) = next.strip_prefix(CMD_PREFIX) {
                    out.push(payload.to_string());
                }
            }
        }
    } else if first_base == "script" {
        const CMD_PREFIX: &str = "--command=";
        let mut i = 1;
        let mut skipped_typescript = false;
        while i < tokens.len() {
            let tok = tokens[i].as_str();
            if tok == "--" {
                break;
            }
            if !tok.starts_with('-') {
                // Linux util-linux `script` uses permuting getopt_long, allowing
                // `script /dev/null -c '<cmd>'`. Skip at most one positional `<typescript>`
                // operand before looking for a trailing `-c`/`--command`.
                if !skipped_typescript {
                    skipped_typescript = true;
                    i += 1;
                    continue;
                }
                break;
            }
            if tok == "-c" || tok == "--command" {
                if let Some(embedded) = tokens.get(i + 1) {
                    out.push(embedded.clone());
                }
                break;
            } else if let Some(payload) = tok.strip_prefix(CMD_PREFIX) {
                out.push(payload.to_string());
                break;
            } else if !tok.starts_with("--") && tok.len() > 2 {
                let bytes = &tok.as_bytes()[1..];
                if let Some(pos) = bytes.iter().position(|&b| b == b'c')
                    && bytes[..pos].iter().all(|b| b"adefFkpqr".contains(b))
                {
                    let after_c = &tok[1 + pos + 1..];
                    if after_c.is_empty() {
                        if let Some(embedded) = tokens.get(i + 1) {
                            out.push(embedded.clone());
                        }
                    } else {
                        out.push(after_c.to_string());
                    }
                    break;
                }
            }
            i += 1;
            if (matches!(
                tok,
                "-I" | "-O"
                    | "-B"
                    | "-T"
                    | "-E"
                    | "-o"
                    | "-m"
                    | "--log-in"
                    | "--log-out"
                    | "--log-io"
                    | "--log-timing"
                    | "--logging-format"
                    | "--echo"
                    | "--output-limit"
            ) || bundled_short_flag_consumes_next(tok, b"adefFkpqr", b"IOBTEom"))
                && i < tokens.len()
            {
                i += 1;
            }
        }
    } else if first_base == "eval" {
        let mut start = 1;
        if tokens.get(start).map(String::as_str) == Some("--") {
            start += 1;
        }
        if start < tokens.len() {
            out.push(tokens[start..].join(" "));
        }
    } else if first_base == "cmd" {
        out.extend(extract_cmd_commands(tokens));
        for hs in herestrings {
            out.push(hs.clone());
        }
    } else if matches!(first_base.as_str(), "powershell" | "pwsh") {
        out.extend(extract_powershell_commands(tokens));
        for hs in herestrings {
            out.push(hs.clone());
        }
    } else if is_shell_binary_base(first_base.as_str()) {
        for embedded in extract_shell_c_commands(tokens) {
            out.push(embedded.to_string());
        }
        for hs in herestrings {
            out.push(hs.clone());
        }
    }
    if !herestrings.is_empty()
        && !is_shell_binary_base(first_base.as_str())
        && tokens_invoke_shell(tokens)
    {
        out.extend(herestrings.iter().cloned());
    }
    out
}

/// Returns the token index where `xargs`'s wrapped command starts (skipping `xargs` flags and
/// their arguments), or `None` if `orig_tokens` is not an `xargs` invocation with a command.
pub(super) fn xargs_command_start(orig_tokens: &[String]) -> Option<usize> {
    let first = orig_tokens.first()?.as_str();
    let first_base = normalize_cmd_basename(first);
    if first_base != "xargs" {
        return None;
    }
    let mut idx = 1;
    while idx < orig_tokens.len() {
        let tok = orig_tokens[idx].as_str();
        if tok == "--" {
            idx += 1;
            break;
        }
        if !tok.starts_with('-') {
            break;
        }
        idx += 1;
        // Note: GNU xargs `-e`, `-i`, `-l`, `--eof`, `--replace`, and `--max-lines` take
        // `optional_argument` (value must be attached, e.g. `-i{}` or `--replace={}`), so they
        // NEVER consume a separate following argv token — the next token is the wrapped command.
        let takes_val = bundled_short_flag_consumes_next(tok, b"0prtxo", b"adEIJLnPRsS")
            || matches!(
                tok,
                "--arg-file"
                    | "--delimiter"
                    | "--max-args"
                    | "--max-procs"
                    | "--max-chars"
                    | "--process-slot-var"
            );
        if takes_val && idx < orig_tokens.len() {
            idx += 1;
        }
    }
    (idx < orig_tokens.len()).then_some(idx)
}

/// Extracts the starting path operands of a `find` command (defaulting to `["."]` when none are
/// given before the first predicate/expression), handling GNU (`-H`, `-L`, `-P`, `-O*`, `-D <opt>`)
/// and BSD/macOS (`-f <path>`, `-E`, `-X`, `-d`, `-s`, `-x`) leading options.
fn find_starting_paths(orig_tokens: &[String]) -> Vec<&str> {
    let mut paths = Vec::new();
    let mut i = 1usize;
    while i < orig_tokens.len() {
        let tok = orig_tokens[i].as_str();
        if matches!(tok, "-H" | "-L" | "-P" | "-E" | "-X" | "-d" | "-s" | "-x")
            || tok.starts_with("-O")
        {
            i += 1;
            continue;
        }
        if tok == "-D" {
            i += 2;
            continue;
        }
        if tok == "-f" {
            if let Some(p) = orig_tokens.get(i + 1) {
                paths.push(p.as_str());
            }
            i += 2;
            continue;
        }
        if tok == "--" {
            i += 1;
            while i < orig_tokens.len() {
                let p = orig_tokens[i].as_str();
                if p.starts_with('-') || matches!(p, "(" | "!" | "," | ";") {
                    break;
                }
                paths.push(p);
                i += 1;
            }
            break;
        }
        if tok.starts_with('-') || matches!(tok, "(" | "!" | "," | ";") {
            break;
        }
        paths.push(tok);
        i += 1;
    }
    if paths.is_empty() {
        paths.push(".");
    }
    paths
}

/// Extracts reconstructed inner command strings from `find ... -exec/-execdir/-ok/-okdir <cmd> ;/+`.
pub(super) fn find_exec_commands(orig_tokens: &[String], lower_tokens: &[String]) -> Vec<String> {
    let Some(first) = lower_tokens.first().map(String::as_str) else {
        return Vec::new();
    };
    let first_base = normalize_cmd_basename(first);
    if first_base != "find" {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (i, tok) in lower_tokens.iter().enumerate().skip(1) {
        if matches!(tok.as_str(), "-exec" | "-execdir" | "-ok" | "-okdir")
            && i + 1 < orig_tokens.len()
        {
            let end = orig_tokens[i + 1..]
                .iter()
                .position(|t| t == ";" || t == "+")
                .map_or(orig_tokens.len(), |rel| i + 1 + rel);
            if end > i + 1 {
                out.push(reconstruct_shell_command(&orig_tokens[i + 1..end]));
            }
        }
    }
    out
}

pub(super) fn collect_unquoted_segments_recursive(
    raw: &str,
    depth: usize,
    out: &mut Vec<String>,
    depth_exceeded: &mut bool,
) {
    if depth > 4 {
        *depth_exceeded = true;
        return;
    }
    let (segments, seg_depth_exceeded) = split_shell_segments_checked(raw);
    if seg_depth_exceeded {
        *depth_exceeded = true;
    }
    let mut parsed_for_collect: Vec<(Vec<String>, Vec<String>, usize)> =
        Vec::with_capacity(segments.len());
    for seg in segments {
        let (raw_tokens, herestrings) = shell_split_unquote_for_deny_with_herestrings(&seg);
        let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
        parsed_for_collect.push((raw_tokens, herestrings, stripped_start));
    }
    let collect_slices: Vec<&[String]> = parsed_for_collect
        .iter()
        .map(|(rt, _, s)| &rt[*s..])
        .collect();
    for piped in extract_piped_echo_printf_commands(raw, &collect_slices) {
        let embedded_norm = normalize_whitespace(&piped.to_ascii_lowercase());
        if !embedded_norm.is_empty() {
            out.push(embedded_norm);
        }
        collect_unquoted_segments_recursive(&piped, depth + 1, out, depth_exceeded);
    }
    for (raw_tokens, herestrings, stripped_start) in parsed_for_collect {
        let lower_tokens: Vec<String> = raw_tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
        let orig_tokens = &raw_tokens[stripped_start..];
        let tokens = &lower_tokens[stripped_start..];
        let joined = tokens.join(" ");
        if !joined.is_empty() {
            out.push(joined);
        }
        let mut nested = extract_embedded_shell_commands(orig_tokens, &herestrings);
        if let Some(idx) = xargs_command_start(orig_tokens) {
            nested.push(reconstruct_shell_command(&orig_tokens[idx..]));
        }
        nested.extend(find_exec_commands(orig_tokens, tokens));
        for embedded in nested {
            let embedded_norm = normalize_whitespace(&embedded.to_ascii_lowercase());
            if !embedded_norm.is_empty() {
                out.push(embedded_norm);
            }
            // Preserve original case and newlines when recursing so `\UXXXXXXXX` escapes
            // and multiline embedded scripts decode and split cleanly.
            collect_unquoted_segments_recursive(&embedded, depth + 1, out, depth_exceeded);
        }
    }
}

pub(super) fn match_builtin_dangerous_with_dir(
    raw: &str,
    initial_dir: Option<&str>,
) -> Option<&'static str> {
    match_builtin_dangerous_depth(raw, 0, initial_dir)
}

fn match_builtin_dangerous_depth(
    raw: &str,
    depth: usize,
    initial_dir: Option<&str>,
) -> Option<&'static str> {
    if depth > 4 {
        return Some("excessively nested or unbalanced shell quoting/substitution");
    }
    if raw.contains(":(){:|:&};:") {
        return Some("dangerous low-level disk/fork operation");
    }

    let (segments, seg_depth_exceeded) = split_shell_segments_checked(raw);
    if seg_depth_exceeded {
        return Some("excessively nested or unbalanced shell quoting/substitution");
    }

    // Parse each segment once (avoiding redundant shell unquoting/wrapper-stripping passes) while
    // simultaneously checking for piped, process-substituted, command-substituted, or here-string
    // remote script execution (`curl/wget ... | sh`, `bash <(curl ...)`, zsh `sh =(curl ...)`,
    // `eval "$(curl ...)"`, `sh -c "$(curl ...)"`, `bash <<< "$(curl ...)"`, ``eval `curl ...` ``).
    let check_remote_exec = raw.contains('|')
        || raw.contains("<(")
        || raw.contains("=(")
        || raw.contains("$(")
        || raw.contains('`')
        || raw.contains("<<<");
    let mut has_remote_fetch = false;
    let mut has_shell_sink = false;
    let mut parsed_segments = Vec::with_capacity(segments.len());

    for seg in &segments {
        let (raw_tokens, herestrings) = shell_split_unquote_for_deny_with_herestrings(seg);
        let stripped_start = raw_tokens.len() - strip_env_and_wrappers(&raw_tokens).len();
        if check_remote_exec
            && let Some(first_orig) = raw_tokens.get(stripped_start)
        {
            let base = normalize_cmd_basename(first_orig);
            if base == "curl" || base == "wget" {
                has_remote_fetch = true;
            }
            if tokens_invoke_shell(&raw_tokens[stripped_start..]) {
                has_shell_sink = true;
            }
            if has_remote_fetch && has_shell_sink {
                return Some("piped remote script execution (`curl/wget | sh`)");
            }
        }
        parsed_segments.push((raw_tokens, herestrings, stripped_start));
    }

    let piped_commands = if has_shell_sink {
        let slices: Vec<&[String]> = parsed_segments
            .iter()
            .map(|(rt, _, s)| &rt[*s..])
            .collect();
        extract_piped_echo_printf_commands(raw, &slices)
    } else {
        Vec::new()
    };

    let mut effective_dir: Option<String> = initial_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let mut prev_dir: Option<Option<String>> = None;
    let mut dir_stack: Vec<Option<String>> = Vec::new();
    let mut shell_sink_dirs: Vec<Option<String>> = Vec::new();

    for (raw_tokens, herestrings, stripped_start) in parsed_segments {
        let orig_tokens = &raw_tokens[stripped_start..];
        let tokens: Vec<String> = orig_tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
        let Some(first) = tokens.first().map(String::as_str) else {
            continue;
        };
        let first_base_owned = normalize_cmd_basename(first);
        let first_base = first_base_owned.as_str();

        // Track per-segment `env -C <dir>` / `env --chdir=<dir>` wrapper directory changes and
        // cross-segment `cd`/`pushd`/`popd` so `cd / && rm -rf etc` or `env -C / chmod -R 777 usr`
        // cannot bypass critical-system target matching.
        let mut seg_dir = effective_dir.clone();
        for chdir in extract_env_chdir_dirs(&raw_tokens[..stripped_start]) {
            seg_dir = update_tracked_dir(seg_dir.as_deref(), chdir);
        }
        if has_shell_sink
            && tokens_invoke_shell(orig_tokens)
            && !shell_sink_dirs.contains(&seg_dir)
        {
            shell_sink_dirs.push(seg_dir.clone());
        }
        if first_base == "cd" || first_base == "pushd" {
            if let Some(target) = extract_cd_or_pushd_target(orig_tokens) {
                let next = update_tracked_dir(seg_dir.as_deref(), target);
                if first_base == "pushd" {
                    dir_stack.push(effective_dir.clone());
                } else {
                    prev_dir = Some(effective_dir.clone());
                }
                effective_dir = next;
            } else if first_base == "cd" {
                if orig_tokens.iter().skip(1).any(|t| t == "-") {
                    if let Some(prev) = prev_dir.replace(effective_dir.clone()) {
                        effective_dir = prev;
                    }
                } else {
                    // `cd`, `cd -P`, `cd -L`, `cd --` with no operand all change to `~`.
                    prev_dir = Some(effective_dir.clone());
                    effective_dir = Some("~".to_string());
                }
            }
            continue;
        } else if first_base == "popd" {
            if let Some(prev) = dir_stack.pop() {
                effective_dir = prev;
            }
            continue;
        }

        // Recursively inspect `env -S`/`-iS "<cmd>"`, `eval "<cmd>"`, and
        // `sh`/`bash`/`zsh`/`dash`/`fish` `-c "<cmd>"` or `<<< "<cmd>"` payloads.
        for embedded in extract_embedded_shell_commands(orig_tokens, &herestrings) {
            if let Some(reason) =
                match_builtin_dangerous_depth(&embedded, depth + 1, seg_dir.as_deref())
            {
                return Some(reason);
            }
        }

        if matches!(first_base, "sudo" | "doas" | "su" | "pkexec") {
            return Some("privileged execution (`sudo`/`doas`/`su`/`pkexec`)");
        }

        // Inspect commands invoked via `xargs` (e.g. `echo / | xargs rm -rf` or `xargs -P 4 rm -rf`).
        // Walk case-preserving `orig_tokens` so `-P <max-procs>` is distinguished from no-arg `-p`.
        if let Some(idx) = xargs_command_start(orig_tokens) {
            let inner = reconstruct_shell_command(&orig_tokens[idx..]);
            if let Some(reason) =
                match_builtin_dangerous_depth(&inner, depth + 1, seg_dir.as_deref())
            {
                return Some(reason);
            }
            // `echo / | xargs rm -rf` has target on stdin, so catch `xargs rm -rf` directly
            // (including wrapper-prefixed `xargs env rm -rf` and GNU `--rec` abbreviation).
            let inner_stripped = strip_env_and_wrappers(&orig_tokens[idx..]);
            if let Some(inner_first) = inner_stripped.first() {
                let inner_base = normalize_cmd_basename(&inner_first.to_ascii_lowercase());
                if inner_base == "rm"
                    && inner_stripped[1..].iter().any(|orig_t| {
                        let t = orig_t.to_ascii_lowercase();
                        (t.starts_with("--") && t.len() >= 3 && "--recursive".starts_with(&t))
                            || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('r'))
                    })
                {
                    return Some("destructive recursive delete via `xargs rm -r`");
                }
            }
        }

        // Inspect `find ... -delete` and `find ... -exec <cmd>`.
        if first_base == "find" {
            if tokens[1..].iter().any(|t| t == "-delete") {
                return Some("destructive file deletion via `find -delete`");
            }
            let find_roots = find_starting_paths(orig_tokens);
            let find_targets_critical_or_workspace = find_roots.iter().any(|p| {
                is_critical_system_target(p)
                    || is_workspace_wiping_rm_target(p)
                    || resolve_target_against_dir(seg_dir.as_deref(), p).is_some_and(|r| {
                        is_critical_system_target(&r) || is_workspace_wiping_rm_target(&r)
                    })
            });
            for inner in find_exec_commands(orig_tokens, &tokens) {
                if let Some(reason) =
                    match_builtin_dangerous_depth(&inner, depth + 1, seg_dir.as_deref())
                {
                    return Some(reason);
                }
                if find_targets_critical_or_workspace {
                    let inner_tokens = shell_split_unquote_for_deny(&inner);
                    let inner_stripped = strip_env_and_wrappers(&inner_tokens);
                    if let Some(inner_first) = inner_stripped.first() {
                        let inner_base =
                            normalize_cmd_basename(&inner_first.to_ascii_lowercase());
                        if inner_base == "rm"
                            && inner_stripped[1..].iter().any(|orig_t| {
                                let t = orig_t.to_ascii_lowercase();
                                (t.starts_with("--")
                                    && t.len() >= 3
                                    && "--recursive".starts_with(&t))
                                    || (t.starts_with('-')
                                        && !t.starts_with("--")
                                        && t[1..].contains('r'))
                            })
                        {
                            return Some("destructive recursive delete via `find -exec rm -r`");
                        }
                    }
                }
            }
        }

        // Block `chmod -R 777 /` (recursive world-writable permissions on root/home/system paths).
        if first_base == "chmod" {
            let has_recursive = tokens[1..].iter().any(|t| {
                t == "--recursive"
                    || (t.starts_with('-') && !t.starts_with("--") && t.contains('r'))
            });
            let has_world_write = tokens[1..]
                .iter()
                .any(|t| matches!(t.as_str(), "777" | "0777" | "a+rwx" | "a=rwx"));
            if has_recursive
                && has_world_write
                && tokens[1..].iter().any(|t| {
                    is_critical_system_target(t)
                        || resolve_target_against_dir(seg_dir.as_deref(), t)
                            .is_some_and(|r| is_critical_system_target(&r))
                })
            {
                return Some("destructive recursive `chmod 777` on root/home/system path");
            }
        }

        if first_base == "mkfs"
            || first_base.starts_with("mkfs.")
            || (first_base == "dd"
                && tokens[1..]
                    .iter()
                    .any(|t| t.starts_with("if=") || t.starts_with("of=")))
        {
            return Some("dangerous low-level disk/fork operation");
        }

        if is_dangerous_rm_segment(&tokens, seg_dir.as_deref()) {
            return Some("destructive recursive delete of root/home (`rm -rf`)");
        }

        if first_base == "git" {
            let mut idx = 1;
            while idx < tokens.len() && tokens[idx].starts_with('-') {
                let flag = tokens[idx].as_str();
                let orig_flag = orig_tokens[idx].as_str();
                idx += 1;
                if (matches!(orig_flag, "-c" | "-C")
                    || matches!(
                        flag,
                        "--config-env"
                            | "--git-dir"
                            | "--work-tree"
                            | "--exec-path"
                            | "--namespace"
                            | "--super-prefix"
                            | "--attr-source"
                    ))
                    && idx < tokens.len()
                {
                    idx += 1;
                }
            }
            let subcmd = tokens.get(idx).map(String::as_str).unwrap_or("");
            let rest = &tokens[idx.min(tokens.len())..];
            match subcmd {
                "push"
                    if rest.iter().skip(1).any(|t| {
                        t == "--force"
                            || (t.starts_with('-') && !t.starts_with("--") && t.contains('f'))
                            || t.starts_with('+')
                    }) =>
                {
                    return Some("destructive force-push (`git push --force` / `-f`)");
                }
                "push"
                    if rest
                        .iter()
                        .skip(1)
                        .any(|t| t.len() >= 4 && "--mirror".starts_with(t.as_str())) =>
                {
                    return Some("destructive mirror push (`git push --mirror`)");
                }
                "push"
                    if rest.iter().skip(1).any(|t| {
                        (t.len() >= 4 && "--delete".starts_with(t.as_str()))
                            || (t.starts_with(':') && t.len() > 1)
                            || (t.starts_with('-') && !t.starts_with("--") && t.contains('d'))
                    }) =>
                {
                    return Some("destructive remote branch deletion (`git push --delete` / `:ref`)");
                }
                "reset"
                    if rest
                        .iter()
                        .skip(1)
                        .any(|t| t.len() >= 3 && "--hard".starts_with(t.as_str())) =>
                {
                    return Some("destructive working-tree reset (`git reset --hard`)");
                }
                "clean"
                    if rest.iter().skip(1).any(|t| {
                        (t.len() >= 3 && "--force".starts_with(t.as_str()))
                            || (t.starts_with('-') && !t.starts_with("--") && t.contains('f'))
                    }) =>
                {
                    return Some("destructive untracked-file removal (`git clean -f`)");
                }
                "restore"
                    if rest
                        .iter()
                        .skip(1)
                        .any(|t| matches!(t.as_str(), "." | "./" | ":/" | "*")) =>
                {
                    return Some("destructive working-tree discard (`git restore .`)");
                }
                "checkout"
                    if rest
                        .iter()
                        .skip(1)
                        .any(|t| {
                            matches!(t.as_str(), "." | "./" | ":/" | "*")
                                || t == "-f"
                                || (t.len() >= 3 && "--force".starts_with(t.as_str()))
                                || (t.starts_with('-') && !t.starts_with("--") && t[1..].contains('f'))
                        }) =>
                {
                    return Some("destructive working-tree discard (`git checkout .` / `-f`)");
                }
                "branch"
                    if orig_tokens.get(idx + 1..).is_some_and(|args| {
                        let has_upper_d = args.iter().any(|t| {
                            t == "-D"
                                || (t.starts_with('-') && !t.starts_with("--") && t.contains('D'))
                        });
                        let has_delete = args.iter().any(|t| {
                            t == "-d"
                                || (t.len() >= 4 && "--delete".starts_with(t.as_str()))
                                || (t.starts_with('-') && !t.starts_with("--") && t.contains('d'))
                        });
                        let has_force = args.iter().any(|t| {
                            t == "-f"
                                || (t.len() >= 4 && "--force".starts_with(t.as_str()))
                                || (t.starts_with('-') && !t.starts_with("--") && t.contains('f'))
                        });
                        has_upper_d || (has_delete && has_force)
                    }) =>
                {
                    return Some("destructive forced branch deletion (`git branch -D`)");
                }
                _ => {}
            }
        }
    }

    if !piped_commands.is_empty() {
        if shell_sink_dirs.is_empty() {
            shell_sink_dirs.push(effective_dir);
        }
        for piped in &piped_commands {
            for sink_dir in &shell_sink_dirs {
                if let Some(reason) =
                    match_builtin_dangerous_depth(piped, depth + 1, sink_dir.as_deref())
                {
                    return Some(reason);
                }
            }
        }
    }

    None
}
