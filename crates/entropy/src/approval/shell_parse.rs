//! POSIX/Bash/Zsh shell word splitting, ANSI-C escapes, quote/redirection/heredoc/backtick/
//! parameter-expansion scanning, segment splitting, and command-prefix helpers.

use super::dangerous::{
    env_flag_takes_value, expand_brace_candidates, extract_embedded_shell_commands,
    find_env_split_string_flag, flock_flag_takes_value, is_shell_binary_base,
    xargs_command_start,
};

pub(crate) fn extract_inline_command_substitutions(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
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
        if b == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if in_double {
            if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                let start = i + 2;
                match scan_dollar_brace_end(input, start, 0, true, Some(&mut out)) {
                    ScanParenResult::Closed(end_j) => {
                        i = end_j;
                    }
                    ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                        let body = input[start..].trim();
                        if !body.is_empty() {
                            out.push(body.to_string());
                        }
                        break;
                    }
                }
                continue;
            }
            if b == b'"' {
                in_double = false;
                i += 1;
                continue;
            }
        } else {
            if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                in_ansi_single = true;
                i += 2;
                continue;
            }
            if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                let start = i + 2;
                match scan_dollar_brace_end(input, start, 0, false, Some(&mut out)) {
                    ScanParenResult::Closed(end_j) => {
                        i = end_j;
                    }
                    ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                        let body = input[start..].trim();
                        if !body.is_empty() {
                            out.push(body.to_string());
                        }
                        break;
                    }
                }
                continue;
            }
            if b == b'\'' {
                in_single = true;
                i += 1;
                continue;
            }
            if b == b'"' {
                in_double = true;
                i += 1;
                continue;
            }
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            let start = i + 2;
            match scan_dollar_paren_end(input, start, 0) {
                ScanParenResult::Closed(end_j) => {
                    let body = input[start..end_j - 1].trim();
                    if !body.is_empty() {
                        out.push(body.to_string());
                    }
                    i = end_j;
                }
                ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                    // Fail closed: still surface the remainder so destructive checks inspect it.
                    let body = input[start..].trim();
                    if !body.is_empty() {
                        out.push(body.to_string());
                    }
                    break;
                }
            }
            continue;
        }
        if b == b'`' {
            let start = i + 1;
            if let Some(end_j) = scan_backtick_end(bytes, start) {
                let unescaped = unescape_backtick_body(&input[start..end_j - 1], in_double);
                let body = unescaped.trim();
                if !body.is_empty() {
                    out.push(body.to_string());
                }
                i = end_j;
            } else {
                let body = input[start..].trim();
                if !body.is_empty() {
                    out.push(body.to_string());
                }
                break;
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Normalizes a command token to its lowercase executable basename, splitting on both `/` and `\`
/// and stripping a trailing `.exe` suffix so Windows paths and `.exe` aliases cannot bypass
/// hard-deny, wrapper-stripping, or session-prefix safety checks.
pub(super) fn normalize_cmd_basename(tok: &str) -> String {
    let base = tok
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(tok)
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

pub(super) fn is_versioned_interpreter_base(base: &str) -> bool {
    ["python", "ruby", "perl", "php", "lua"].iter().any(|interp| {
        base.strip_prefix(interp).is_some_and(|rest| {
            !rest.is_empty()
                && rest.starts_with(|c: char| c.is_ascii_digit())
                && rest
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.' || c == '-')
        })
    })
}

/// Suggests a clean session-allow prefix for a `bash` command (e.g. `"git add"`, `"cargo fmt"`,
/// `"pytest"`), or `None` if the command uses chaining/redirection/subshells or invokes a shell,
/// interpreter, or generic execution wrapper.
pub fn suggest_command_prefix(command: &str) -> Option<String> {
    let trimmed = command.trim();
    if trimmed.is_empty() || has_shell_metacharacters(trimmed) {
        return None;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let first = *tokens.first()?;
    if first.starts_with('-')
        || first.contains('=')
        || first.contains(['\'', '"', '\\'])
        || first.chars().any(char::is_control)
    {
        // Leading flag/zsh `-` modifier, env var assignment (e.g. `RUST_LOG=debug cargo test`),
        // quoted/escaped binary (e.g. `'bash'`, `"python3"`, `'git'`), or control characters —
        // skip prefix suggestion.
        return None;
    }

    // Never suggest a bare shell, interpreter, or generic runner as a session-wide allow prefix:
    // allowing `"bash"` or `"python3"` would auto-allow `bash -c '...'` / `python3 -c '...'`.
    const UNSAFE_PREFIX_BINS: &[&str] = &[
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "ksh",
        "ash",
        "csh",
        "tcsh",
        "cmd",
        "cmd.exe",
        "pwsh",
        "powershell",
        "powershell.exe",
        "python",
        "python3",
        "node",
        "ruby",
        "perl",
        "php",
        "lua",
        "deno",
        "bun",
        "awk",
        "gawk",
        "mawk",
        "nawk",
        "sed",
        "env",
        "xargs",
        "find",
        "exec",
        "eval",
        "sudo",
        "doas",
        "su",
        "pkexec",
        "ssh",
        "tar",
        "busybox",
        "nohup",
        "timeout",
        "stdbuf",
        "setsid",
        "nice",
        "ionice",
        "chrt",
        "taskset",
        "command",
        "time",
        "builtin",
        "fd",
        "fdfind",
        "rg",
        "rm",
        "curl",
        "wget",
        "chmod",
        "chown",
        "dd",
        "osascript",
        "strace",
        "arch",
        "flock",
        "script",
        "wsl",
        "noglob",
        "nocorrect",
        "repeat",
        "caffeinate",
        "uvx",
        "bunx",
        "pnpx",
        "pipx",
    ];
    const SUBCOMMAND_BINS: &[&str] = &[
        "git", "cargo", "npm", "pnpm", "yarn", "uv", "pip", "pip3", "docker", "kubectl", "gh",
        "go", "rustup", "just", "make", "gmake", "npx", "brew", "terraform", "helm", "swift",
    ];
    let first_base = normalize_cmd_basename(first);
    if UNSAFE_PREFIX_BINS.contains(&first_base.as_str())
        || is_versioned_interpreter_base(&first_base)
    {
        return None;
    }
    if SUBCOMMAND_BINS.contains(&first_base.as_str()) {
        let second = tokens.get(1)?;
        if !second.starts_with('-')
            && !second.contains('/')
            && !second.contains('.')
            && !second.contains(['\'', '"', '\\'])
            && !second.chars().any(char::is_control)
        {
            let second_lower = second.to_ascii_lowercase();
            // Generic exec subcommands can run arbitrary commands/interpreters if allowed as a
            // 2-token prefix. For `uv run <tool>`, narrow to a 3-token prefix when `<tool>` is
            // itself a safe non-interpreter binary (e.g. `uv run pytest`); refuse the rest.
            if first_base == "uv" && second_lower == "run" {
                let third = tokens.get(2)?;
                if third.starts_with('-')
                    || third.contains('/')
                    || third.contains('\\')
                    || third.contains(['\'', '"'])
                    || third.chars().any(char::is_control)
                {
                    return None;
                }
                let third_base = normalize_cmd_basename(third);
                if UNSAFE_PREFIX_BINS.contains(&third_base.as_str())
                    || is_versioned_interpreter_base(&third_base)
                {
                    return None;
                }
                return Some(format!("{first} {second} {third}"));
            }
            if first_base == "npx" {
                let second_base = normalize_cmd_basename(second);
                if UNSAFE_PREFIX_BINS.contains(&second_base.as_str())
                    || is_versioned_interpreter_base(&second_base)
                {
                    return None;
                }
            }
            if matches!(
                (first_base.as_str(), second_lower.as_str()),
                ("docker", "run" | "exec" | "rm" | "rmi" | "compose")
                    | ("npm" | "pnpm" | "yarn", "exec" | "dlx")
                    | ("kubectl", "exec" | "run" | "delete" | "apply")
                    | ("terraform", "destroy" | "apply")
                    | ("helm", "uninstall" | "delete")
                    | ("cargo", "run")
                    | ("go", "run")
                    | ("uv", "tool")
                    | ("swift", "run" | "repl")
                    | (
                        "git",
                        "config"
                            | "submodule"
                            | "bisect"
                            | "filter-branch"
                            | "difftool"
                            | "mergetool"
                    )
            ) {
                return None;
            }
            return Some(format!("{first} {second}"));
        }
        return None;
    }

    Some(first.to_string())
}

/// Returns true if `command` contains shell chaining, piping, redirection, backgrounding, or
/// subshell substitution characters that could smuggle a second command past prefix matching.
pub fn has_shell_metacharacters(command: &str) -> bool {
    has_shell_metacharacters_for_platform(command, cfg!(windows))
}

pub(super) fn has_shell_metacharacters_for_platform(command: &str, is_windows: bool) -> bool {
    let bytes = command.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if is_windows && matches!(b, b'\n' | b'\r') {
            // `cmd.exe` splits commands on CR/LF even inside double quotes.
            return true;
        }
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        // On Windows `cmd.exe`, `\` is a path separator — NOT an escape for `"`!
        if !is_windows && b == b'\\' && !in_single {
            // POSIX `\<newline>` line continuation splices tokens across lines (e.g. `rg --p\
            // re sh foo`); treat it as a shell metacharacter so auto-allow never runs it.
            if matches!(bytes.get(i + 1), Some(&b'\n') | Some(&b'\r')) {
                return true;
            }
            escaped = true;
            i += 1;
            continue;
        }
        if !is_windows && b == b'\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if b == b'"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single {
            // Outside single quotes, backticks and `$` (covering `$(...)`, `${...}`, `$'...'`
            // ANSI-C quoting which desynchronizes quote parsing, and variable expansion) are unsafe.
            // On Windows `cmd.exe`, `%`, `!`, and `^` also enable variable expansion / escaping.
            if b == b'`' || b == b'$' || (is_windows && matches!(b, b'%' | b'!' | b'^')) {
                return true;
            }
        }
        if !in_single
            && !in_double
            && matches!(
                b,
                b';' | b'|' | b'&' | b'>' | b'<' | b'\n' | b'\r' | b'(' | b')' | b'{' | b'}'
            )
        {
            return true;
        }
        i += 1;
    }
    // Fail closed on unbalanced quotes or trailing backslash.
    in_single || in_double || escaped
}

/// Word-boundary prefix match (`"git status"` matches `"git status"` and `"git status -s"`,
/// but NOT `"git status2"`).
pub fn matches_command_prefix(command: &str, prefix: &str) -> bool {
    let mut pre_iter = prefix.split_whitespace();
    let Some(first_pre) = pre_iter.next() else {
        return false;
    };
    let mut cmd_iter = command.split_whitespace();
    if cmd_iter.next() != Some(first_pre) {
        return false;
    }
    for p in pre_iter {
        if cmd_iter.next() != Some(p) {
            return false;
        }
    }
    true
}

pub(super) fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Minimal POSIX/Bash/Zsh shell word splitter that strips single, ANSI-C (`$'...'`), and double
/// quotes plus backslash escapes so quoted/escaped tokens (`'rm'`, `r\m`, `$'\x72\x6d'`, `'-x'`,
/// `'--force'`) cannot bypass allow/deny inspection.
pub(super) fn shell_split_unquote(input: &str) -> Vec<String> {
    shell_split_unquote_impl(input, false, None, None)
}

/// Like [`shell_split_unquote`], but also treats unquoted redirection operators (`<`, `>`, `>>`,
/// `<>`, `>|`, `>!`, `>>|`, `>>!`, `<<`, `<<-`, `<<<`, `<&`, `>&`, `>&|`, `>&!`, `&>`, `&>|`,
/// `&>!`, `&>>`, `&>>|`, `&>>!`, with optional leading fd digits) as word boundaries and strips
/// both the redirection operator and its target word anywhere in the simple command so attached
/// redirections like `sudo</dev/null id` or `rm</dev/null -rf /</dev/null` cannot smuggle denied
/// commands or targets.
pub(super) fn shell_split_unquote_for_deny(input: &str) -> Vec<String> {
    shell_split_unquote_impl(input, true, None, None)
}

/// Like [`shell_split_unquote_for_deny`], but also captures unquoted `<<<` here-string target
/// words so shell commands receiving code via here-strings (`bash <<< 'rm -rf /'`) can be
/// inspected recursively.
pub(super) fn shell_split_unquote_for_deny_with_herestrings(input: &str) -> (Vec<String>, Vec<String>) {
    let mut herestrings = Vec::new();
    let tokens = shell_split_unquote_impl(input, true, Some(&mut herestrings), None);
    (tokens, herestrings)
}

fn decode_ansi_c_escape(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<char> {
    let esc = chars.next()?;
    match esc {
        'a' => Some('\x07'),
        'b' => Some('\x08'),
        'e' | 'E' => Some('\x1b'),
        'f' => Some('\x0c'),
        'n' => Some('\n'),
        'r' => Some('\r'),
        't' => Some('\t'),
        'v' => Some('\x0b'),
        '\\' => Some('\\'),
        '\'' => Some('\''),
        '"' => Some('"'),
        '?' => Some('?'),
        'x' | 'u' | 'U' => {
            let max_digits = match esc {
                'x' => 2,
                'u' => 4,
                _ => 8,
            };
            let mut val = 0u32;
            let mut count = 0;
            while count < max_digits {
                let Some(&c) = chars.peek() else { break };
                let Some(d) = c.to_digit(16) else { break };
                chars.next();
                val = (val << 4) | d;
                count += 1;
            }
            if count > 0 {
                char::from_u32(val).or(Some('?'))
            } else {
                Some(esc)
            }
        }
        '0'..='7' => {
            let mut val = esc.to_digit(8).unwrap_or(0);
            for _ in 0..2 {
                let Some(&c) = chars.peek() else { break };
                let Some(d) = c.to_digit(8) else { break };
                chars.next();
                val = (val << 3) | d;
            }
            char::from_u32(val & 0xff).or(Some('?'))
        }
        other => Some(other),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PendingRedirTarget {
    None,
    FileTarget,
    HereDoc,
    HereString,
}

pub(super) fn shell_split_unquote_impl(
    input: &str,
    strip_redirections: bool,
    mut herestrings: Option<&mut Vec<String>>,
    mut redir_targets: Option<&mut Vec<String>>,
) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut cur_all_unquoted = true;
    let mut cur_all_unquoted_digits = true;
    let mut pending_redir = PendingRedirTarget::None;
    let mut in_single = false;
    let mut in_ansi_single = false;
    let mut in_double = false;
    let mut escaped = false;

    let flush_word = |tokens: &mut Vec<String>,
                      herestrings: &mut Option<&mut Vec<String>>,
                      redir_targets: &mut Option<&mut Vec<String>>,
                      cur: &mut String,
                      in_token: &mut bool,
                      cur_all_unquoted: &mut bool,
                      cur_all_unquoted_digits: &mut bool,
                      pending_redir: &mut PendingRedirTarget| {
        if *in_token {
            let word = std::mem::take(cur);
            match *pending_redir {
                PendingRedirTarget::None => tokens.push(word),
                PendingRedirTarget::FileTarget => {
                    *pending_redir = PendingRedirTarget::None;
                    if let Some(targets) = redir_targets.as_mut()
                        && !word.is_empty()
                    {
                        targets.push(word);
                    }
                }
                PendingRedirTarget::HereDoc => *pending_redir = PendingRedirTarget::None,
                PendingRedirTarget::HereString => {
                    *pending_redir = PendingRedirTarget::None;
                    if let Some(hs) = herestrings.as_mut()
                        && !word.is_empty()
                    {
                        hs.push(word);
                    }
                }
            }
            *in_token = false;
        }
        *cur_all_unquoted = true;
        *cur_all_unquoted_digits = true;
    };

    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if escaped {
            cur.push(ch);
            in_token = true;
            cur_all_unquoted = false;
            cur_all_unquoted_digits = false;
            escaped = false;
            continue;
        }
        if in_ansi_single {
            if ch == '\\' {
                if let Some(decoded) = decode_ansi_c_escape(&mut chars) {
                    cur.push(decoded);
                }
            } else if ch == '\'' {
                in_ansi_single = false;
            } else {
                cur.push(ch);
            }
            in_token = true;
            cur_all_unquoted = false;
            cur_all_unquoted_digits = false;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            in_token = true;
            cur_all_unquoted = false;
            cur_all_unquoted_digits = false;
            continue;
        }
        if in_double {
            match ch {
                '"' => in_double = false,
                '\\' => match chars.peek().copied() {
                    Some('$' | '`' | '"' | '\\') => {
                        if let Some(next) = chars.next() {
                            cur.push(next);
                        }
                    }
                    Some('\n') => {
                        chars.next();
                    }
                    _ => cur.push('\\'),
                },
                _ => cur.push(ch),
            }
            in_token = true;
            cur_all_unquoted = false;
            cur_all_unquoted_digits = false;
            continue;
        }
        if strip_redirections
            && (ch == '<'
                || ch == '>'
                || (ch == '&' && matches!(chars.peek(), Some(&'>'))))
        {
            // Flush any preceding non-fd word (e.g. `sudo` in `sudo</dev/null`). If the current
            // token is an unquoted numeric FD (`2` in `2>/dev/null`) or a Bash/Zsh named FD
            // allocator (`{fd}` / `{arr[0]}` in `{fd}>/dev/null`), discard it with the operator.
            if pending_redir == PendingRedirTarget::None
                && in_token
                && !cur.is_empty()
                && ch != '&'
                && (cur_all_unquoted_digits
                    || (cur_all_unquoted && is_named_fd_prefix(&cur)))
            {
                cur.clear();
                in_token = false;
                cur_all_unquoted = true;
                cur_all_unquoted_digits = true;
            } else {
                flush_word(
                    &mut tokens,
                    &mut herestrings,
                    &mut redir_targets,
                    &mut cur,
                    &mut in_token,
                    &mut cur_all_unquoted,
                    &mut cur_all_unquoted_digits,
                    &mut pending_redir,
                );
            }
            // Consume multi-character redirection operator (`>>`, `>|`, `>!`, `>>|`, `>>!`,
            // `>&`, `>&|`, `>&!`, `<>`, `<<`, `<<-`, `<<<`, `<&`, `&>`, `&>|`, `&>!`, `&>>`,
            // `&>>|`, `&>>!`).
            let mut next_target = PendingRedirTarget::FileTarget;
            match ch {
                '<' => match chars.peek().copied() {
                    Some('<') => {
                        chars.next();
                        match chars.peek().copied() {
                            Some('<') => {
                                chars.next();
                                next_target = PendingRedirTarget::HereString;
                            }
                            Some('-') => {
                                chars.next();
                                next_target = PendingRedirTarget::HereDoc;
                            }
                            _ => {
                                next_target = PendingRedirTarget::HereDoc;
                            }
                        }
                    }
                    Some('>' | '&') => {
                        chars.next();
                    }
                    _ => {}
                },
                '>' => match chars.peek().copied() {
                    Some('>' | '&') => {
                        chars.next();
                        if matches!(chars.peek(), Some(&('|' | '!'))) {
                            chars.next();
                        }
                    }
                    Some('|' | '!') => {
                        chars.next();
                    }
                    _ => {}
                },
                '&' => {
                    // Consume `>` (optional second `>` for `&>>`, and optional Zsh clobber `|`/`!`).
                    if matches!(chars.peek(), Some(&'>')) {
                        chars.next();
                        if matches!(chars.peek(), Some(&'>')) {
                            chars.next();
                        }
                        if matches!(chars.peek(), Some(&('|' | '!'))) {
                            chars.next();
                        }
                    }
                }
                _ => {}
            }
            pending_redir = next_target;
            continue;
        }
        match ch {
            '\\' => {
                if matches!(chars.peek(), Some(&'\n')) {
                    // POSIX line continuation: unquoted `\<newline>` is removed before tokenization.
                    chars.next();
                } else if cur.len() >= 2
                    && cur.as_bytes()[0].is_ascii_alphabetic()
                    && cur.as_bytes()[1] == b':'
                    && matches!(chars.peek(), Some(c) if !c.is_whitespace() && !matches!(c, '\'' | '"'))
                {
                    // Preserve Windows drive-path backslashes (e.g. `C:\msys64\usr\bin\rm.exe`)
                    // while keeping POSIX backslash-unquoting (`r\m -rf /`) intact.
                    cur.push('\\');
                    in_token = true;
                    cur_all_unquoted_digits = false;
                } else {
                    escaped = true;
                    in_token = true;
                    cur_all_unquoted = false;
                    cur_all_unquoted_digits = false;
                }
            }
            '$' if matches!(chars.peek(), Some(&'\'')) => {
                chars.next();
                in_ansi_single = true;
                in_token = true;
                cur_all_unquoted = false;
                cur_all_unquoted_digits = false;
            }
            '$' if matches!(chars.peek(), Some(&'"')) => {
                chars.next();
                in_double = true;
                in_token = true;
                cur_all_unquoted = false;
                cur_all_unquoted_digits = false;
            }
            '\'' => {
                in_single = true;
                in_token = true;
                cur_all_unquoted = false;
                cur_all_unquoted_digits = false;
            }
            '"' => {
                in_double = true;
                in_token = true;
                cur_all_unquoted = false;
                cur_all_unquoted_digits = false;
            }
            c if c.is_whitespace() => {
                flush_word(
                    &mut tokens,
                    &mut herestrings,
                    &mut redir_targets,
                    &mut cur,
                    &mut in_token,
                    &mut cur_all_unquoted,
                    &mut cur_all_unquoted_digits,
                    &mut pending_redir,
                );
            }
            other => {
                if !other.is_ascii_digit() {
                    cur_all_unquoted_digits = false;
                }
                cur.push(other);
                in_token = true;
            }
        }
    }
    flush_word(
        &mut tokens,
        &mut herestrings,
        &mut redir_targets,
        &mut cur,
        &mut in_token,
        &mut cur_all_unquoted,
        &mut cur_all_unquoted_digits,
        &mut pending_redir,
    );
    tokens
}

/// Returns `true` when `token` matches a Bash/Zsh automatic FD-allocation prefix (`{fd}` or
/// `{arr[0]}`) immediately preceding a redirection operator (`{fd}>/dev/null <cmd>`).
fn is_named_fd_prefix(token: &str) -> bool {
    let Some(inner) = token.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
        return false;
    };
    let name = match inner.split_once('[') {
        Some((n, rest)) => {
            if !rest.ends_with(']') || rest.len() < 2 {
                return false;
            }
            n
        }
        None => inner,
    };
    !name.is_empty()
        && !name.as_bytes()[0].is_ascii_digit()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Returns `true` when `arg` is a single-dash short option (or bundle of boolean short flags
/// ending in a value-taking flag) whose value is the next argv token rather than attached inline.
pub(super) fn bundled_short_flag_consumes_next(arg: &str, bool_flags: &[u8], val_flags: &[u8]) -> bool {
    if !arg.starts_with('-') || arg.starts_with("--") || arg.len() < 2 {
        return false;
    }
    let bytes = &arg.as_bytes()[1..];
    for (pos, &b) in bytes.iter().enumerate() {
        if bool_flags.contains(&b) {
            continue;
        }
        if val_flags.contains(&b) {
            return pos + 1 == bytes.len();
        }
        return false;
    }
    false
}

/// Strips leading `KEY=VAL` environment assignments and thin command wrappers (`env`, `command`,
/// `exec`, `nohup`, `nice`, `time`) so dangerous commands behind wrappers are still inspected.
pub(super) fn strip_env_and_wrappers(tokens: &[String]) -> &[String] {
    let mut idx = 0;
    while idx < tokens.len() {
        let t = tokens[idx].as_str();
        if let Some((raw_lhs, _)) = t.split_once('=')
            && let lhs = raw_lhs.strip_suffix('+').unwrap_or(raw_lhs)
            && !lhs.is_empty()
            && lhs
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !lhs.as_bytes()[0].is_ascii_digit()
        {
            idx += 1;
            continue;
        }
        // Strip pipeline negation, shell control keywords, and leading redirections
        // (e.g. `! sudo id`, `if true; then rm -rf /`, `</dev/null rm -rf /`, `2>/dev/null sudo`).
        if matches!(
            t,
            "!" | "if" | "then" | "elif" | "else" | "do" | "while" | "until" | "coproc"
        ) {
            idx += 1;
            continue;
        }
        if is_redirection_token(t) {
            idx += 1;
            if is_bare_redirection_operator(t) && idx < tokens.len() {
                idx += 1;
            }
            continue;
        }
        let base = normalize_cmd_basename(t);
        match base.as_str() {
            "env" => {
                // Inspect ONLY `env`'s own leading options (stopping at `--` or the first
                // non-option/non-assignment operand) so flags belonging to the wrapped command
                // (e.g. `env sudo -s`) never trick us into skipping `env` stripping.
                let mut scan = idx + 1;
                let mut has_split_string = false;
                while scan < tokens.len() {
                    let arg = tokens[scan].as_str();
                    if arg == "--" {
                        break;
                    }
                    if arg.starts_with('-') {
                        if arg.eq_ignore_ascii_case("--split-string")
                            || arg.to_ascii_lowercase().starts_with("--split-string=")
                            || find_env_split_string_flag(arg).is_some()
                        {
                            has_split_string = true;
                            break;
                        }
                        let takes_val = env_flag_takes_value(arg);
                        scan += 1;
                        if takes_val && scan < tokens.len() {
                            scan += 1;
                        }
                        continue;
                    }
                    if arg.contains('=') {
                        scan += 1;
                        continue;
                    }
                    break;
                }
                if has_split_string {
                    break;
                }
                idx = if scan < tokens.len() && tokens[scan] == "--" {
                    scan + 1
                } else {
                    scan
                };
            }
            "exec" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if (arg == "-a"
                        || (!arg.starts_with("--")
                            && arg.len() > 2
                            && arg.as_bytes()[1..arg.len() - 1]
                                .iter()
                                .all(|b| matches!(b, b'c' | b'l'))
                            && arg.as_bytes()[arg.len() - 1] == b'a'))
                        && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "command" | "builtin" | "nohup" | "setsid" | "busybox" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    if tokens[idx] == "--" {
                        idx += 1;
                        break;
                    }
                    idx += 1;
                }
            }
            "-" | "noglob" | "nocorrect" => {
                idx += 1;
            }
            "repeat" => {
                // Zsh `repeat <count> <cmd>` (or `repeat <count> do <cmd>; done`): strip `repeat`
                // and its count operand so the wrapped command is inspected directly.
                idx += 1;
                if idx < tokens.len() {
                    idx += 1;
                }
            }
            "time" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if (matches!(arg, "--format" | "--output")
                        || bundled_short_flag_consumes_next(arg, b"apvqhlV", b"fo"))
                        && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "caffeinate" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if bundled_short_flag_consumes_next(arg, b"dimsu", b"tw")
                        && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "arch" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if matches!(arg, "-arch" | "-d" | "-e") && idx < tokens.len() {
                        idx += 1;
                    }
                }
            }
            "flock" => {
                // `flock [options] <file|dir> <command> [args...]` or `flock [options] <file|dir> -c <command>`.
                // If `-c`/`--command` is used, break out so `extract_embedded_shell_commands` inspects the payload.
                let mut scan = idx + 1;
                let mut has_cmd_flag = false;
                while scan < tokens.len() && tokens[scan].starts_with('-') {
                    let arg = tokens[scan].as_str();
                    if arg == "--" {
                        scan += 1;
                        break;
                    }
                    let is_c_flag = arg == "-c"
                        || arg == "--command"
                        || arg.starts_with("--command=")
                        || (!arg.starts_with("--")
                            && arg.len() > 1
                            && arg.as_bytes()[1..].contains(&b'c')
                            && arg.as_bytes()[1..]
                                .iter()
                                .take_while(|&&b| b != b'c')
                                .all(|b| b"sxeunoFvhV".contains(b)));
                    if is_c_flag {
                        has_cmd_flag = true;
                        break;
                    }
                    scan += 1;
                    if flock_flag_takes_value(arg) && scan < tokens.len() {
                        scan += 1;
                    }
                }
                if !has_cmd_flag {
                    if scan < tokens.len() {
                        scan += 1;
                    }
                    if let Some(next) = tokens.get(scan)
                        && (next == "-c"
                            || next == "--command"
                            || next.starts_with("--command="))
                    {
                        has_cmd_flag = true;
                    }
                }
                if has_cmd_flag {
                    break;
                }
                idx = scan;
            }
            "strace" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if (matches!(
                        arg,
                        "--output"
                            | "--trace"
                            | "--attach"
                            | "--string-limit"
                            | "--sort-by"
                            | "--user"
                            | "--env"
                            | "--interruptible"
                            | "--trace-path"
                            | "--columns"
                            | "--status"
                            | "--signal"
                            | "--read"
                            | "--write"
                            | "--fault"
                            | "--inject"
                    ) || bundled_short_flag_consumes_next(
                        arg,
                        b"fFcCdikqrtTvwxyzZnDKVh",
                        b"eopsSuEIPaObXU",
                    )) && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "timeout" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    let arg_bytes = arg.as_bytes();
                    // Only treat combined short flags as value-taking when all leading flags
                    // before `-k`/`-s` are valid boolean short flags of `timeout` (`-v`), so
                    // attached values like `-k5s` or `-sbus` do not eat the duration/command.
                    let takes_val = matches!(arg, "-k" | "-s" | "--kill-after" | "--signal")
                        || (!arg.starts_with("--")
                            && arg_bytes.len() > 2
                            && arg_bytes[1..arg_bytes.len() - 1]
                                .iter()
                                .all(|b| *b == b'v')
                            && matches!(arg_bytes[arg_bytes.len() - 1], b'k' | b's'));
                    if takes_val && idx < tokens.len() {
                        idx += 1;
                    }
                }
                // Skip timeout duration operand (e.g. `10`, `5s`).
                if idx < tokens.len() {
                    idx += 1;
                }
            }
            "nice" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if (arg == "--adjustment" || bundled_short_flag_consumes_next(arg, &[], b"n"))
                        && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "stdbuf" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if (matches!(arg, "--input" | "--output" | "--error")
                        || bundled_short_flag_consumes_next(arg, &[], b"ioe"))
                        && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "ionice" => {
                idx += 1;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if (matches!(
                        arg,
                        "--class" | "--classdata" | "--pid" | "--pgid" | "--uid"
                    ) || bundled_short_flag_consumes_next(arg, b"t", b"cnpPu"))
                        && idx < tokens.len()
                    {
                        idx += 1;
                    }
                }
            }
            "chrt" => {
                idx += 1;
                let mut query_or_pid_only = false;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if (matches!(
                        arg,
                        "--sched-runtime"
                            | "--sched-period"
                            | "--sched-deadline"
                            | "-T"
                            | "-P"
                            | "-D"
                    ) || bundled_short_flag_consumes_next(arg, b"bdfiorRav", b"TPD"))
                        && idx < tokens.len()
                    {
                        idx += 1;
                    } else if matches!(arg, "-m" | "--max" | "-p" | "--pid")
                        || (arg.starts_with('-')
                            && !arg.starts_with("--")
                            && arg[1..].bytes().any(|b| matches!(b, b'm' | b'p')))
                    {
                        query_or_pid_only = true;
                    }
                }
                // Consume mandatory priority operand when launching a wrapped command.
                if !query_or_pid_only && idx < tokens.len() {
                    idx += 1;
                }
            }
            "taskset" => {
                idx += 1;
                let mut pid_mode = false;
                while idx < tokens.len() && tokens[idx].starts_with('-') {
                    let arg = tokens[idx].as_str();
                    idx += 1;
                    if arg == "--" {
                        break;
                    }
                    if matches!(arg, "-p" | "--pid")
                        || (arg.starts_with('-') && !arg.starts_with("--") && arg[1..].contains('p'))
                    {
                        pid_mode = true;
                    }
                }
                // Consume mandatory mask/cpulist positional operand when launching a wrapped command.
                if !pid_mode && idx < tokens.len() {
                    idx += 1;
                }
            }
            "script" => {
                // BSD/macOS: `script [-adFkpqr] [-t time] <typescript> [command [arg ...]]`
                // Linux util-linux: `script [options] [<file>] [-- <command> [arg ...]]`
                //                   or `script [options] -c <cmd>|--command=<cmd> [<file>]`
                // Leave `-c`/`--command` forms intact so `extract_embedded_shell_commands` inspects
                // the embedded shell string (mirroring `flock`).
                let is_script_cmd_flag = |arg: &str| -> bool {
                    if arg == "-c" || arg == "--command" || arg.starts_with("--command=") {
                        return true;
                    }
                    if !arg.starts_with("--") && arg.starts_with('-') && arg.len() > 1 {
                        let bytes = &arg.as_bytes()[1..];
                        if let Some(pos) = bytes.iter().position(|&b| b == b'c') {
                            return bytes[..pos].iter().all(|b| b"adefFkpqr".contains(b));
                        }
                    }
                    false
                };
                let is_script_val_flag = |arg: &str| -> bool {
                    matches!(
                        arg,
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
                    ) || bundled_short_flag_consumes_next(arg, b"adefFkpqr", b"IOBTEom")
                };
                let mut scan = idx + 1;
                let mut has_command_flag = false;
                let mut saw_double_dash = false;
                while scan < tokens.len() && tokens[scan].starts_with('-') {
                    let arg = tokens[scan].as_str();
                    scan += 1;
                    if arg == "--" {
                        saw_double_dash = true;
                        break;
                    }
                    if is_script_cmd_flag(arg) {
                        has_command_flag = true;
                        break;
                    }
                    if is_script_val_flag(arg) && scan < tokens.len() {
                        scan += 1;
                    } else if bundled_short_flag_consumes_next(arg, b"adeFkpqr", b"t")
                        && scan + 2 <= tokens.len()
                    {
                        // On BSD/macOS `-t <seconds>` takes a separate value operand.
                        let next_tok = tokens[scan].as_str();
                        if next_tok.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
                            scan += 1;
                        }
                    }
                }
                if has_command_flag {
                    break;
                }
                if saw_double_dash {
                    // `script [options] -- <command> [arg ...]`: command starts directly after `--`.
                    if scan < tokens.len() {
                        idx = scan;
                    } else {
                        break;
                    }
                } else if scan + 1 < tokens.len() {
                    // `tokens[scan]` is `<typescript>`. Check for permuted util-linux options
                    // after `<typescript>` (`script /dev/null -c '<cmd>'` or `script /dev/null -- <cmd>`).
                    let mut after = scan + 1;
                    let mut after_double_dash = false;
                    while after < tokens.len() && tokens[after].starts_with('-') {
                        let arg = tokens[after].as_str();
                        after += 1;
                        if arg == "--" {
                            after_double_dash = true;
                            break;
                        }
                        if is_script_cmd_flag(arg) {
                            has_command_flag = true;
                            break;
                        }
                        if is_script_val_flag(arg) && after < tokens.len() {
                            after += 1;
                        }
                    }
                    if has_command_flag {
                        break;
                    }
                    if after_double_dash {
                        if after < tokens.len() {
                            idx = after;
                        } else {
                            break;
                        }
                    } else {
                        idx = scan + 1;
                    }
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    &tokens[idx..]
}

fn is_bare_redirection_operator(t: &str) -> bool {
    let trimmed = t.trim_start_matches(|c: char| c.is_ascii_digit());
    matches!(
        trimmed,
        "<" | ">"
            | ">>"
            | "<>"
            | ">|"
            | ">!"
            | ">>|"
            | ">>!"
            | ">&"
            | ">&|"
            | ">&!"
            | "&>"
            | "&>|"
            | "&>!"
            | "&>>"
            | "&>>|"
            | "&>>!"
            | "<<"
            | "<<-"
            | "<<<"
    )
}

fn is_redirection_token(t: &str) -> bool {
    if is_bare_redirection_operator(t) {
        return true;
    }
    let trimmed = t.trim_start_matches(|c: char| c.is_ascii_digit());
    trimmed.starts_with('<')
        || trimmed.starts_with('>')
        || trimmed.starts_with("&>")
}

pub(super) fn split_shell_segments_checked(input: &str) -> (Vec<String>, bool) {
    split_shell_segments_checked_for_platform(input, cfg!(windows))
}

pub(super) fn split_shell_segments_checked_for_platform(input: &str, windows_cmd: bool) -> (Vec<String>, bool) {
    let mut out = Vec::new();
    let mut depth_exceeded = false;
    split_shell_segments_into(input, 0, windows_cmd, &mut out, &mut depth_exceeded);
    if windows_cmd {
        // Also merge POSIX-parsed segments so POSIX line continuations (`r\\\nm -rf /`) and
        // Git-Bash/MSYS-style commands remain hard-denied on Windows without false-positiving on
        // legitimate `cmd.exe` trailing-backslash paths like `echo "C:\dir\"`.
        let mut posix_out = Vec::new();
        let mut _posix_depth = false;
        split_shell_segments_into(input, 0, false, &mut posix_out, &mut _posix_depth);
        for seg in posix_out {
            if !out.contains(&seg) {
                out.push(seg);
            }
        }
    }
    let mut extra = Vec::new();
    for seg in &out {
        if let Some(excised) = excise_non_path_param_expansions(seg)
            && excised != *seg
        {
            let (expanded_excised, overflow) = expand_unquoted_brace_words(&excised);
            if overflow {
                depth_exceeded = true;
            }
            if let Some(exp) = expanded_excised
                && exp != excised
            {
                extra.push(exp);
            }
            extra.push(excised);
        }
        let (expanded, overflow) = expand_unquoted_brace_words(seg);
        if overflow {
            depth_exceeded = true;
        }
        if let Some(exp) = expanded
            && exp != *seg
        {
            extra.push(exp);
        }
    }
    out.extend(extra);
    (out, depth_exceeded)
}

/// Expands unquoted Bash/Zsh brace-expansion words (e.g. `{rm,-rf,/}`, `{sudo,id}`, `rm {-rf,/}`,
/// `rm -{r,f} /`) into space-separated words so hard-deny, destructive-command, and path checks
/// see the expanded argv tokens. Quoted/escaped braces and `${...}` parameter expansions are left
/// untouched. Returns `(Some(expanded), false)` when any word expanded, or `(_, true)` when the
/// leading command word itself exceeded the brace-expansion cap (fail closed).
fn expand_unquoted_brace_words(seg: &str) -> (Option<String>, bool) {
    if !seg.contains('{') || !seg.contains('}') {
        return (None, false);
    }
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut word_index = 0usize;
    let mut total_expanded = 0usize;
    let mut changed = false;
    let mut command_overflow = false;

    while i < len {
        if bytes[i].is_ascii_whitespace() {
            let ws_start = i;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push_str(&seg[ws_start..i]);
            continue;
        }

        let word_start = i;
        let mut in_single = false;
        let mut in_ansi_single = false;
        let mut ansi_escaped = false;
        let mut in_double = false;
        let mut escaped = false;
        let mut has_unquoted_brace = false;

        while i < len {
            let b = bytes[i];
            if escaped {
                escaped = false;
                i += 1;
                continue;
            }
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
                if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_double = false;
                }
                i += 1;
                continue;
            }
            if b.is_ascii_whitespace() {
                break;
            }
            if b == b'\\' {
                escaped = true;
                i += 1;
                continue;
            }
            if b == b'$' && i + 1 < len && bytes[i + 1] == b'\'' {
                in_ansi_single = true;
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_single = true;
                i += 1;
                continue;
            }
            if b == b'"' {
                in_double = true;
                i += 1;
                continue;
            }
            if b == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                if let ScanParenResult::Closed(end_j) =
                    scan_dollar_brace_end(seg, i + 2, 0, false, None)
                {
                    i = end_j;
                    continue;
                }
                i += 2;
                continue;
            }
            if b == b'{' {
                has_unquoted_brace = true;
            }
            i += 1;
        }

        let word = &seg[word_start..i];
        if has_unquoted_brace && word != "{" {
            match expand_brace_candidates(word, 64, 4) {
                Some(cands) if cands.len() > 1 && total_expanded + cands.len() <= 256 => {
                    total_expanded += cands.len();
                    out.push_str(&cands.join(" "));
                    changed = true;
                }
                Some(_) => {
                    out.push_str(word);
                }
                None => {
                    if word_index == 0 {
                        command_overflow = true;
                    }
                    out.push_str(word);
                }
            }
        } else {
            out.push_str(word);
        }
        word_index += 1;
    }

    (changed.then_some(out), command_overflow)
}

/// Returns `true` when the remainder of the shell token following `/` at `slash_idx` contains at
/// least one literal non-`.`/non-`..`/non-glob path component (e.g. `${TMPDIR}/var`), rather than
/// resolving to `/` / `/*` / `/./` when the variable is unset.
fn has_literal_subpath_after_slash(seg: &str, slash_idx: usize, in_double: bool) -> bool {
    let bytes = seg.as_bytes();
    let mut k = slash_idx + 1;
    let mut esc = false;
    while k < bytes.len() {
        let b = bytes[k];
        if esc {
            esc = false;
            k += 1;
            continue;
        }
        if b == b'\\' {
            esc = true;
            k += 1;
            continue;
        }
        if in_double {
            if b == b'"' {
                break;
            }
        } else if b.is_ascii_whitespace() || matches!(b, b';' | b'|' | b'&' | b'<' | b'>') {
            break;
        }
        k += 1;
    }
    let rest = &seg[slash_idx + 1..k];
    rest.split('/').any(|comp| {
        let c = comp.trim_matches(['"', '\'']);
        !c.is_empty()
            && c != "."
            && c != ".."
            && !c.starts_with(['*', '?', '['])
            && !c.contains('$')
    })
}

/// Returns a copy of `seg` with unquoted/double-quoted `${...}` and `$var` parameter expansions
/// excised when they do not start a path prefix like `${TMPDIR}/...` or `$TMPDIR/...`. Prevents
/// unset parameter expansions (`r${x}m -rf /`, `su${x}do id`, `rm -${x}rf /`, `rm -rf /${x}`,
/// `rm -rf ${x}/`, `rm -rf $x/`, `rm -rf "$x/"`, `rm -rf $x/*`) from defeating hard-deny rules
/// without flagging safe `${TMPDIR}/var` or `$TMPDIR/var` paths.
fn excise_non_path_param_expansions(seg: &str) -> Option<String> {
    if !seg.contains('$') {
        return None;
    }
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_ansi_single = false;
    let mut ansi_escaped = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut changed = false;

    while i < len {
        let b = bytes[i];
        if escaped {
            let ch = seg[i..].chars().next()?;
            out.push(ch);
            escaped = false;
            i += ch.len_utf8();
            continue;
        }
        if in_ansi_single {
            let ch = seg[i..].chars().next()?;
            out.push(ch);
            if ansi_escaped {
                ansi_escaped = false;
            } else if b == b'\\' {
                ansi_escaped = true;
            } else if b == b'\'' {
                in_ansi_single = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            let ch = seg[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if b == b'\\' {
            escaped = true;
            out.push('\\');
            i += 1;
            continue;
        }
        if !in_double && b == b'$' && i + 1 < len && bytes[i + 1] == b'\'' {
            in_ansi_single = true;
            out.push_str("$'");
            i += 2;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = true;
            out.push('\'');
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = !in_double;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'$' && i + 1 < len {
            let param_end = if bytes[i + 1] == b'{' {
                match scan_dollar_brace_end(seg, i + 2, 0, in_double, None) {
                    ScanParenResult::Closed(end_j) => Some(end_j),
                    _ => None,
                }
            } else if bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_' {
                let mut end_j = i + 2;
                while end_j < len
                    && (bytes[end_j].is_ascii_alphanumeric() || bytes[end_j] == b'_')
                {
                    end_j += 1;
                }
                Some(end_j)
            } else if bytes[i + 1].is_ascii_digit()
                || matches!(bytes[i + 1], b'*' | b'@' | b'#' | b'?' | b'-' | b'$' | b'!')
            {
                Some(i + 2)
            } else {
                None
            };
            if let Some(end_j) = param_end {
                let at_token_start = i == 0
                    || bytes[i - 1].is_ascii_whitespace()
                    || (in_double
                        && i >= 1
                        && bytes[i - 1] == b'"'
                        && (i == 1 || bytes[i - 2].is_ascii_whitespace()));
                let followed_by_safe_subpath = (end_j < len
                    && bytes[end_j] == b'/'
                    && has_literal_subpath_after_slash(seg, end_j, in_double))
                    || (in_double
                        && end_j + 1 < len
                        && bytes[end_j] == b'"'
                        && bytes[end_j + 1] == b'/'
                        && has_literal_subpath_after_slash(seg, end_j + 1, false));
                if !(at_token_start && followed_by_safe_subpath) {
                    changed = true;
                    i = end_j;
                    continue;
                }
            }
        }
        let ch = seg[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}

/// Applies POSIX 2.6.3 backtick backslash-unescaping (`\$`, `` \` ``, `\\`, and inside double
/// quotes also `\"`).
fn unescape_backtick_body(raw: &str, in_double_quotes: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\'
            && let Some(&next) = chars.peek()
            && (matches!(next, '$' | '`' | '\\') || (in_double_quotes && next == '"'))
        {
            out.push(next);
            chars.next();
            continue;
        }
        out.push(ch);
    }
    out
}

/// Finds the byte index immediately past the closing unescaped backtick starting at `inner_start`.
pub(crate) fn scan_backtick_end(bytes: &[u8], inner_start: usize) -> Option<usize> {
    let len = bytes.len();
    let mut j = inner_start;
    let mut esc = false;
    while j < len {
        let cb = bytes[j];
        if esc {
            esc = false;
        } else if cb == b'\\' {
            esc = true;
        } else if cb == b'`' {
            return Some(j + 1);
        }
        j += 1;
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaseScanState {
    ExpectIn,
    InPattern,
    InBody,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CaseFrame {
    state: CaseScanState,
    base_paren_depth: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScanParenResult {
    Closed(usize),
    Unclosed,
    DepthExceeded,
}

struct ParsedHeredoc {
    delim: Vec<u8>,
    strip_tabs: bool,
    quoted: bool,
    owner_finished: bool,
    owner_is_shell: bool,
    in_pipeline: bool,
    owner_group_depth: usize,
    pipeline_group_depth: usize,
    can_pipe_from_group: bool,
}

/// Parses an unquoted/quoted heredoc delimiter right after `<<` (or `<<-`), returning
/// `(ParsedHeredoc, next_index)` when a non-empty delimiter is present.
fn parse_heredoc_delimiter(bytes: &[u8], after_lt_lt: usize) -> Option<(ParsedHeredoc, usize)> {
    let len = bytes.len();
    let mut k = after_lt_lt;
    let strip_tabs = if k < len && bytes[k] == b'-' {
        k += 1;
        true
    } else {
        false
    };
    while k < len && matches!(bytes[k], b' ' | b'\t') {
        k += 1;
    }
    let mut delim = Vec::new();
    let mut in_sq = false;
    let mut in_dq = false;
    let mut esc = false;
    let mut quoted = false;
    while k < len {
        let b = bytes[k];
        if esc {
            delim.push(b);
            esc = false;
            k += 1;
            continue;
        }
        if in_sq {
            if b == b'\'' {
                in_sq = false;
            } else {
                delim.push(b);
            }
            k += 1;
            continue;
        }
        if in_dq {
            if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_dq = false;
            } else {
                delim.push(b);
            }
            k += 1;
            continue;
        }
        match b {
            b'\\' => {
                esc = true;
                quoted = true;
            }
            b'\'' => {
                in_sq = true;
                quoted = true;
            }
            b'"' => {
                in_dq = true;
                quoted = true;
            }
            b' ' | b'\t' | b'\n' | b'\r' | b';' | b'|' | b'&' | b'(' | b')' | b'<' | b'>' => {
                break;
            }
            _ => delim.push(b),
        }
        k += 1;
    }
    (!delim.is_empty()).then_some((
        ParsedHeredoc {
            delim,
            strip_tabs,
            quoted,
            owner_finished: false,
            owner_is_shell: false,
            in_pipeline: false,
            owner_group_depth: 0,
            pipeline_group_depth: 0,
            can_pipe_from_group: false,
        },
        k,
    ))
}

struct ConsumedHeredoc {
    body_start: usize,
    body_end: usize,
    quoted: bool,
    owner_is_shell: bool,
    pipeline_continues: bool,
    pipeline_group_depth: usize,
}

/// Advances past any pending heredoc bodies immediately after consuming a newline at `pos`,
/// optionally recording consumed heredoc metadata and body byte ranges.
fn consume_heredoc_bodies(
    bytes: &[u8],
    mut pos: usize,
    pending: &mut Vec<ParsedHeredoc>,
    mut collected: Option<&mut Vec<ConsumedHeredoc>>,
) -> usize {
    let len = bytes.len();
    for hd in pending.drain(..) {
        let body_start = pos;
        let mut body_end = pos;
        while pos < len {
            let line_start = pos;
            while pos < len && !matches!(bytes[pos], b'\n' | b'\r') {
                pos += 1;
            }
            let line_end = pos;
            if pos < len && bytes[pos] == b'\r' {
                pos += 1;
            }
            if pos < len && bytes[pos] == b'\n' {
                pos += 1;
            }
            let mut slice = &bytes[line_start..line_end];
            if hd.strip_tabs {
                while slice.first() == Some(&b'\t') {
                    slice = &slice[1..];
                }
            }
            if slice == hd.delim.as_slice() {
                body_end = line_start;
                break;
            }
            body_end = pos;
        }
        if body_start < body_end
            && let Some(bodies) = collected.as_mut()
        {
            bodies.push(ConsumedHeredoc {
                body_start,
                body_end,
                quoted: hd.quoted,
                owner_is_shell: hd.owner_is_shell,
                pipeline_continues: hd.in_pipeline,
                pipeline_group_depth: hd.pipeline_group_depth,
            });
        }
    }
    pos
}

pub(super) fn tokens_invoke_shell(tokens: &[String]) -> bool {
    tokens_invoke_shell_depth(tokens, 0)
}

fn tokens_invoke_shell_depth(tokens: &[String], depth: usize) -> bool {
    if depth > 4 {
        return true;
    }
    let stripped = strip_env_and_wrappers(tokens);
    let Some(first) = stripped.first().map(String::as_str) else {
        return false;
    };
    let base = normalize_cmd_basename(first);
    if is_shell_binary_base(base.as_str()) || matches!(base.as_str(), "eval" | "source" | ".") {
        return true;
    }
    if let Some(xargs_idx) = xargs_command_start(stripped)
        && xargs_idx < stripped.len()
    {
        return tokens_invoke_shell_depth(&stripped[xargs_idx..], depth + 1);
    }
    for embedded in extract_embedded_shell_commands(stripped, &[]) {
        let (segments, depth_exceeded) = split_shell_segments_checked(&embedded);
        if depth_exceeded {
            return true;
        }
        for seg in segments {
            let embedded_tokens = shell_split_unquote_for_deny(&seg);
            if tokens_invoke_shell_depth(&embedded_tokens, depth + 1) {
                return true;
            }
        }
    }
    false
}

fn segment_invokes_shell(seg: &str) -> bool {
    let raw_tokens = shell_split_unquote_for_deny(seg);
    tokens_invoke_shell(&raw_tokens)
}

/// Returns `true` when a segment has no command tokens of its own (e.g. `" <<'EOF'"` or
/// `" <<< '...'"` attached after `)` or `}`) or starts with a compound-command closing keyword
/// (`fi`, `done`, `esac`). Used to detect heredocs and here-strings redirected into a compound
/// command whose body invokes a shell (e.g. `(sh) <<'EOF'`, `{ sh; } <<< '...'`,
/// `if true; then sh; fi <<'EOF'`).
fn segment_is_compound_closer(seg: Option<&str>) -> bool {
    let Some(s) = seg else {
        return true;
    };
    let raw_tokens = shell_split_unquote_for_deny(s);
    let stripped = strip_env_and_wrappers(&raw_tokens);
    stripped.is_empty() || matches!(stripped[0].as_str(), "fi" | "done" | "esac")
}

/// Scans an unquoted POSIX heredoc body for command substitutions (`$(...)` and `` `...` ``).
/// Inside an unquoted heredoc, single and double quotes are literal and only `\` escapes `$`,
/// `` ` ``, `\`, or newline.
fn extract_unquoted_heredoc_substitutions(
    body: &str,
    depth: usize,
    embedded: &mut Vec<String>,
    depth_exceeded: &mut bool,
) {
    let bytes = body.as_bytes();
    let len = bytes.len();
    let mut j = 0usize;
    while j < len {
        let b = bytes[j];
        if b == b'\\' {
            if j + 1 < len && bytes[j + 1] == b'\r' && j + 2 < len && bytes[j + 2] == b'\n' {
                j += 3;
            } else if j + 1 < len && matches!(bytes[j + 1], b'$' | b'`' | b'\\' | b'\n' | b'\r') {
                j += 2;
            } else {
                j += 1;
            }
            continue;
        }
        if b == b'$' && j + 1 < len && bytes[j + 1] == b'(' {
            let inner_start = j + 2;
            match scan_dollar_paren_end(body, inner_start, depth + 1) {
                ScanParenResult::Closed(end_j) => {
                    embedded.push(body[inner_start..end_j - 1].to_string());
                    j = end_j;
                    continue;
                }
                ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                    *depth_exceeded = true;
                    j += 2;
                    continue;
                }
            }
        } else if b == b'`' {
            let inner_start = j + 1;
            if let Some(end_j) = scan_backtick_end(bytes, inner_start) {
                embedded.push(unescape_backtick_body(&body[inner_start..end_j - 1], false));
                j = end_j;
                continue;
            }
        }
        j += 1;
    }
}

/// Scans a POSIX/Bash `${...}` parameter expansion starting at `inner_start` (just after `${`)
/// and returns the byte index immediately after the matching closing `}`. Handles nested `${...}`,
/// `"..."`, `'...'`, `$'...'`, `$"..."`, backslash escapes, `$(...)`, and `` `...` `` so inner
/// quotes cannot desynchronize outer double-quote tracking.
pub(crate) fn scan_dollar_brace_end(
    input: &str,
    inner_start: usize,
    depth: usize,
    in_outer_double: bool,
    mut embedded: Option<&mut Vec<String>>,
) -> ScanParenResult {
    if depth > 8 {
        return ScanParenResult::DepthExceeded;
    }
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut j = inner_start;
    let mut in_sq = false;
    let mut in_ansi_sq = false;
    let mut ansi_esc = false;
    let mut in_dq = false;
    let mut esc = false;

    while j < len {
        let cb = bytes[j];
        if esc {
            esc = false;
            j += 1;
            continue;
        }
        if in_ansi_sq {
            if ansi_esc {
                ansi_esc = false;
            } else if cb == b'\\' {
                ansi_esc = true;
            } else if cb == b'\'' {
                in_ansi_sq = false;
            }
            j += 1;
            continue;
        }
        if in_sq {
            if cb == b'\'' {
                in_sq = false;
            } else if in_outer_double {
                // Inside double-quoted `"${...}"`, single quotes do not suppress `$(...)`,
                // `` `...` ``, or nested `${...}` expansions in Bash/Zsh.
                if cb == b'$' && j + 1 < len && bytes[j + 1] == b'{' {
                    match scan_dollar_brace_end(
                        input,
                        j + 2,
                        depth + 1,
                        true,
                        embedded.as_deref_mut(),
                    ) {
                        ScanParenResult::Closed(next_j) => {
                            j = next_j;
                            continue;
                        }
                        other => return other,
                    }
                } else if cb == b'$' && j + 1 < len && bytes[j + 1] == b'(' {
                    let sub_start = j + 2;
                    match scan_dollar_paren_end(input, sub_start, depth + 1) {
                        ScanParenResult::Closed(next_j) => {
                            if let Some(emb) = embedded.as_mut() {
                                emb.push(input[sub_start..next_j - 1].to_string());
                            }
                            j = next_j;
                            continue;
                        }
                        other => return other,
                    }
                } else if cb == b'`' {
                    let sub_start = j + 1;
                    if let Some(next_j) = scan_backtick_end(bytes, sub_start) {
                        if let Some(emb) = embedded.as_mut() {
                            emb.push(unescape_backtick_body(&input[sub_start..next_j - 1], true));
                        }
                        j = next_j;
                        continue;
                    }
                    return ScanParenResult::Unclosed;
                }
            }
            j += 1;
            continue;
        }
        if in_dq {
            if cb == b'\\' {
                esc = true;
            } else if cb == b'"' {
                in_dq = false;
            } else if cb == b'$' && j + 1 < len && bytes[j + 1] == b'{' {
                match scan_dollar_brace_end(input, j + 2, depth + 1, true, embedded.as_deref_mut())
                {
                    ScanParenResult::Closed(next_j) => {
                        j = next_j;
                        continue;
                    }
                    other => return other,
                }
            } else if cb == b'$' && j + 1 < len && bytes[j + 1] == b'(' {
                let sub_start = j + 2;
                match scan_dollar_paren_end(input, sub_start, depth + 1) {
                    ScanParenResult::Closed(next_j) => {
                        if let Some(emb) = embedded.as_mut() {
                            emb.push(input[sub_start..next_j - 1].to_string());
                        }
                        j = next_j;
                        continue;
                    }
                    other => return other,
                }
            } else if cb == b'`' {
                let sub_start = j + 1;
                if let Some(next_j) = scan_backtick_end(bytes, sub_start) {
                    if let Some(emb) = embedded.as_mut() {
                        emb.push(unescape_backtick_body(&input[sub_start..next_j - 1], true));
                    }
                    j = next_j;
                    continue;
                }
                return ScanParenResult::Unclosed;
            }
            j += 1;
            continue;
        }

        if cb == b'\\' {
            esc = true;
            j += 1;
            continue;
        }
        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'\'' {
            in_ansi_sq = true;
            j += 2;
            continue;
        }
        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'"' {
            in_dq = true;
            j += 2;
            continue;
        }
        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'{' {
            match scan_dollar_brace_end(
                input,
                j + 2,
                depth + 1,
                in_outer_double,
                embedded.as_deref_mut(),
            ) {
                ScanParenResult::Closed(next_j) => {
                    j = next_j;
                    continue;
                }
                other => return other,
            }
        }
        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'(' {
            let sub_start = j + 2;
            match scan_dollar_paren_end(input, sub_start, depth + 1) {
                ScanParenResult::Closed(next_j) => {
                    if let Some(emb) = embedded.as_mut() {
                        emb.push(input[sub_start..next_j - 1].to_string());
                    }
                    j = next_j;
                    continue;
                }
                other => return other,
            }
        }
        if cb == b'`' {
            let sub_start = j + 1;
            if let Some(next_j) = scan_backtick_end(bytes, sub_start) {
                if let Some(emb) = embedded.as_mut() {
                    emb.push(unescape_backtick_body(
                        &input[sub_start..next_j - 1],
                        in_outer_double,
                    ));
                }
                j = next_j;
                continue;
            }
            return ScanParenResult::Unclosed;
        }
        match cb {
            b'\'' => in_sq = true,
            b'"' => in_dq = true,
            b'}' => return ScanParenResult::Closed(j + 1),
            _ => {}
        }
        j += 1;
    }
    ScanParenResult::Unclosed
}

/// Scans a POSIX `$(...)` body starting at `inner_start` (just after `$(`) and returns the byte
/// index immediately after the matching closing `)`. Handles nested `$(...)` inside double quotes,
/// `${...}` parameter expansions, nested backticks, comments, heredocs, and `case ... in <pat>) ... ;; esac`
/// pattern parens.
pub(crate) fn scan_dollar_paren_end(input: &str, inner_start: usize, depth: usize) -> ScanParenResult {
    if depth > 8 {
        return ScanParenResult::DepthExceeded;
    }
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut j = inner_start;
    let mut paren_depth = 1usize;
    let mut inner_sq = false;
    let mut inner_ansi_sq = false;
    let mut inner_ansi_esc = false;
    let mut inner_dq = false;
    let mut inner_esc = false;
    let mut at_cmd_pos = true;
    let mut at_word_start = true;
    let mut word_start: Option<usize> = None;
    let mut case_stack: Vec<CaseFrame> = Vec::new();
    let mut pending_heredocs: Vec<ParsedHeredoc> = Vec::new();

    let flush_word = |end: usize,
                      paren_depth: usize,
                      word_start: &mut Option<usize>,
                      at_cmd_pos: &mut bool,
                      case_stack: &mut Vec<CaseFrame>| {
        let Some(ws) = word_start.take() else {
            return;
        };
        let word = &bytes[ws..end];
        if *at_cmd_pos && word == b"case" {
            case_stack.push(CaseFrame {
                state: CaseScanState::ExpectIn,
                base_paren_depth: paren_depth,
            });
            *at_cmd_pos = false;
            return;
        }
        if let Some(top) = case_stack.last_mut() {
            match top.state {
                CaseScanState::ExpectIn => {
                    if word == b"in" {
                        top.state = CaseScanState::InPattern;
                        *at_cmd_pos = true;
                        return;
                    }
                }
                CaseScanState::InPattern => {
                    if word == b"esac" {
                        case_stack.pop();
                        *at_cmd_pos = false;
                        return;
                    }
                }
                CaseScanState::InBody => {
                    if *at_cmd_pos && word == b"esac" {
                        case_stack.pop();
                        *at_cmd_pos = false;
                        return;
                    }
                }
            }
        }
        *at_cmd_pos = *at_cmd_pos
            && matches!(
                word,
                b"then"
                    | b"do"
                    | b"else"
                    | b"elif"
                    | b"!"
                    | b"if"
                    | b"while"
                    | b"until"
                    | b"time"
                    | b"coproc"
            );
    };

    while j < len && paren_depth > 0 {
        let cb = bytes[j];
        if inner_esc {
            inner_esc = false;
            if !inner_dq {
                if cb == b'\r' && j + 1 < len && bytes[j + 1] == b'\n' {
                    // POSIX line continuation (`\<CRLF>`) is deleted before tokenization and
                    // preserves `at_word_start`.
                    j += 2;
                    continue;
                }
                if cb == b'\n' {
                    j += 1;
                    continue;
                }
                at_word_start = false;
            }
            j += 1;
            continue;
        }
        if inner_ansi_sq {
            if inner_ansi_esc {
                inner_ansi_esc = false;
            } else if cb == b'\\' {
                inner_ansi_esc = true;
            } else if cb == b'\'' {
                inner_ansi_sq = false;
            }
            j += 1;
            continue;
        }
        if inner_sq {
            if cb == b'\'' {
                inner_sq = false;
            }
            j += 1;
            continue;
        }
        if inner_dq {
            if cb == b'\\' {
                inner_esc = true;
            } else if cb == b'"' {
                inner_dq = false;
            } else if cb == b'$' && j + 1 < len && bytes[j + 1] == b'{' {
                match scan_dollar_brace_end(input, j + 2, depth + 1, true, None) {
                    ScanParenResult::Closed(next_j) => {
                        j = next_j;
                        continue;
                    }
                    other => return other,
                }
            } else if cb == b'$' && j + 1 < len && bytes[j + 1] == b'(' {
                match scan_dollar_paren_end(input, j + 2, depth + 1) {
                    ScanParenResult::Closed(next_j) => {
                        j = next_j;
                        continue;
                    }
                    other => return other,
                }
            } else if cb == b'`'
                && let Some(next_j) = scan_backtick_end(bytes, j + 1)
            {
                j = next_j;
                continue;
            }
            j += 1;
            continue;
        }

        if cb.is_ascii_alphanumeric() || matches!(cb, b'_' | b'!') {
            if word_start.is_none() {
                word_start = Some(j);
            }
            at_word_start = false;
            j += 1;
            continue;
        }
        flush_word(j, paren_depth, &mut word_start, &mut at_cmd_pos, &mut case_stack);

        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'\'' {
            inner_ansi_sq = true;
            at_cmd_pos = false;
            at_word_start = false;
            j += 2;
            continue;
        }
        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'"' {
            inner_dq = true;
            at_cmd_pos = false;
            at_word_start = false;
            j += 2;
            continue;
        }
        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'{' {
            match scan_dollar_brace_end(input, j + 2, depth + 1, false, None) {
                ScanParenResult::Closed(next_j) => {
                    at_cmd_pos = false;
                    at_word_start = false;
                    j = next_j;
                    continue;
                }
                other => return other,
            }
        }
        if cb == b'$' && j + 1 < len && bytes[j + 1] == b'(' {
            match scan_dollar_paren_end(input, j + 2, depth + 1) {
                ScanParenResult::Closed(next_j) => {
                    at_cmd_pos = false;
                    at_word_start = false;
                    j = next_j;
                    continue;
                }
                other => return other,
            }
        }
        if cb == b'`'
            && let Some(next_j) = scan_backtick_end(bytes, j + 1)
        {
            at_cmd_pos = false;
            at_word_start = false;
            j = next_j;
            continue;
        }
        if cb == b'<'
            && j + 2 < len
            && bytes[j + 1] == b'<'
            && bytes[j + 2] == b'<'
        {
            at_cmd_pos = false;
            at_word_start = false;
            j += 3;
            continue;
        }
        if cb == b'<'
            && j + 1 < len
            && bytes[j + 1] == b'<'
            && let Some((hd, next_j)) = parse_heredoc_delimiter(bytes, j + 2)
        {
            pending_heredocs.push(hd);
            at_cmd_pos = false;
            at_word_start = false;
            j = next_j;
            continue;
        }
        if cb == b'#' && at_word_start {
            while j < len && !matches!(bytes[j], b'\n' | b'\r') {
                j += 1;
            }
            continue;
        }
        match cb {
            b'\\' => {
                // Keep `at_word_start` intact until the escaped byte is inspected so `\<newline>`
                // line continuations preserve prior word-boundary state.
                inner_esc = true;
                at_cmd_pos = false;
            }
            b'\'' => {
                inner_sq = true;
                at_cmd_pos = false;
                at_word_start = false;
            }
            b'"' => {
                inner_dq = true;
                at_cmd_pos = false;
                at_word_start = false;
            }
            b'(' => {
                paren_depth += 1;
                if case_stack.last().map(|f| f.state) != Some(CaseScanState::InPattern) {
                    at_cmd_pos = true;
                }
                at_word_start = true;
            }
            b')' => {
                if let Some(top) = case_stack.last_mut()
                    && top.state == CaseScanState::InPattern
                    && paren_depth >= top.base_paren_depth
                {
                    if paren_depth > top.base_paren_depth {
                        paren_depth -= 1;
                    }
                    if paren_depth == top.base_paren_depth {
                        top.state = CaseScanState::InBody;
                        at_cmd_pos = true;
                    }
                } else {
                    paren_depth -= 1;
                }
                at_word_start = true;
            }
            b';' => {
                if let Some(top) = case_stack.last_mut()
                    && top.state == CaseScanState::InBody
                    && j + 1 < len
                    && matches!(bytes[j + 1], b';' | b'&')
                {
                    top.state = CaseScanState::InPattern;
                    j += 1;
                    if j + 1 < len && bytes[j] == b';' && bytes[j + 1] == b'&' {
                        j += 1;
                    }
                }
                at_cmd_pos = true;
                at_word_start = true;
            }
            b'\n' | b'\r' => {
                if !pending_heredocs.is_empty() {
                    if cb == b'\r' && j + 1 < len && bytes[j + 1] == b'\n' {
                        j += 2;
                    } else {
                        j += 1;
                    }
                    j = consume_heredoc_bodies(bytes, j, &mut pending_heredocs, None);
                    if case_stack.last().map(|f| f.state) != Some(CaseScanState::InPattern) {
                        at_cmd_pos = true;
                    }
                    at_word_start = true;
                    continue;
                }
                if case_stack.last().map(|f| f.state) != Some(CaseScanState::InPattern) {
                    at_cmd_pos = true;
                }
                at_word_start = true;
            }
            b'|' | b'&' => {
                if case_stack.last().map(|f| f.state) != Some(CaseScanState::InPattern) {
                    at_cmd_pos = true;
                }
                at_word_start = true;
            }
            b'{' | b'}' => {
                if case_stack.last().map(|f| f.state) != Some(CaseScanState::InPattern) {
                    at_cmd_pos = true;
                }
                at_word_start = false;
            }
            b'<' | b'>' => {
                at_cmd_pos = false;
                at_word_start = true;
            }
            _ if cb.is_ascii_whitespace() => {
                at_word_start = true;
            }
            _ => {
                at_cmd_pos = false;
                at_word_start = false;
            }
        }
        j += 1;
    }
    if paren_depth == 0 {
        ScanParenResult::Closed(j)
    } else {
        ScanParenResult::Unclosed
    }
}

fn split_shell_segments_into(
    input: &str,
    depth: usize,
    windows_cmd: bool,
    out: &mut Vec<String>,
    depth_exceeded: &mut bool,
) {
    split_shell_segments_into_inner(input, depth, windows_cmd, false, out, depth_exceeded);
}

fn split_shell_segments_into_inner(
    input: &str,
    depth: usize,
    windows_cmd: bool,
    parent_is_shell: bool,
    out: &mut Vec<String>,
    depth_exceeded: &mut bool,
) {
    if depth > 4 {
        *depth_exceeded = true;
        return;
    }
    let bytes = input.as_bytes();
    let len = bytes.len();
    let start_out_len = out.len();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    let mut in_single = false;
    let mut in_ansi_single = false;
    let mut ansi_escaped = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut at_word_start = true;
    let mut embedded: Vec<(String, bool)> = Vec::new();
    let mut pending_seg_embedded: Vec<String> = Vec::new();
    let mut pending_heredocs: Vec<ParsedHeredoc> = Vec::new();
    // Heredoc bodies (and piped here-strings) whose pipeline continues across a `|`
    // (`cat <<'EOF' |\n...\nEOF\nsh` or `cat <<< 'rm -rf /' | sh`), stored as
    // `(body, pipeline_group_depth)` until the pipeline completes.
    let mut pending_piped_heredocs: Vec<(String, usize)> = Vec::new();
    // Here-strings inside a `{ ...; }` or `( ... )` group that may still be piped into a shell
    // after the closing `}` or `)` (`{ cat <<< 'rm -rf /'; } | sh`).
    let mut pending_group_herestrings: Vec<(String, usize, bool)> = Vec::new();
    let mut seg_buf: Option<String> = None;
    let mut group_depth: usize = 0;

    let collect_seg_herestrings = |seg: Option<&str>,
                                   group_depth: usize,
                                   is_single_pipe: bool,
                                   closing_group: bool,
                                   pending_piped: &mut Vec<(String, usize)>,
                                   pending_group_hs: &mut Vec<(String, usize, bool)>,
                                   embedded: &mut Vec<(String, bool)>| {
        let Some(s) = seg else {
            return;
        };
        if !s.contains("<<<") {
            return;
        }
        let (_, herestrings) = shell_split_unquote_for_deny_with_herestrings(s);
        if herestrings.is_empty() {
            return;
        }
        if parent_is_shell {
            for hs in herestrings {
                embedded.push((hs, true));
            }
        } else if is_single_pipe {
            for hs in herestrings {
                pending_piped.push((hs, group_depth));
            }
        } else if closing_group || group_depth > 0 {
            for hs in herestrings {
                pending_group_hs.push((hs, group_depth, closing_group));
            }
        }
    };

    let emit_piped_heredocs_if_shell = |seg: Option<&str>,
                                        group_depth: usize,
                                        pending_piped: &mut Vec<(String, usize)>,
                                        embedded: &mut Vec<(String, bool)>| {
        if seg.is_some_and(segment_invokes_shell) {
            let mut idx = 0;
            while idx < pending_piped.len() {
                if group_depth >= pending_piped[idx].1 {
                    let (body, _) = pending_piped.remove(idx);
                    embedded.push((body, true));
                } else {
                    idx += 1;
                }
            }
        }
    };

    let push_slice = |slice: &str, out: &mut Vec<String>| {
        let trimmed = slice.trim();
        let trimmed = if trimmed.starts_with("$'")
            || trimmed.starts_with("$\"")
            || trimmed.starts_with("${")
        {
            trimmed
        } else {
            trimmed.trim_start_matches('$').trim()
        };
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    };
    let flush_segment = |seg_start: usize,
                         end: usize,
                         seg_buf: &mut Option<String>,
                         out: &mut Vec<String>,
                         pending_seg_embedded: &mut Vec<String>,
                         embedded: &mut Vec<(String, bool)>|
     -> bool {
        let before = out.len();
        if let Some(mut buf) = seg_buf.take() {
            buf.push_str(&input[seg_start..end]);
            push_slice(&buf, out);
        } else {
            push_slice(&input[seg_start..end], out);
        }
        let flushed = out.len() > before;
        if !pending_seg_embedded.is_empty() {
            let seg_is_shell = parent_is_shell
                || (flushed && out.last().map(String::as_str).is_some_and(segment_invokes_shell));
            for sub in pending_seg_embedded.drain(..) {
                embedded.push((sub, seg_is_shell));
            }
        }
        flushed
    };

    while i < len {
        let b = bytes[i];
        if escaped {
            escaped = false;
            if !in_double {
                if b == b'\r' && i + 1 < len && bytes[i + 1] == b'\n' {
                    // POSIX line continuation (`\<CRLF>`) is deleted before tokenization and
                    // preserves `at_word_start`.
                    i += 2;
                    continue;
                }
                if b == b'\n' {
                    i += 1;
                    continue;
                }
                at_word_start = false;
            }
            i += 1;
            continue;
        }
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
            if b == b'\\' && !windows_cmd {
                escaped = true;
                i += 1;
                continue;
            }
            if b == b'"' {
                in_double = false;
                i += 1;
                continue;
            }
            if windows_cmd && matches!(b, b'\n' | b'\r') {
                // `cmd.exe` terminates command lines on CR/LF even inside quotes.
                in_double = false;
                flush_segment(
                    seg_start,
                    i,
                    &mut seg_buf,
                    out,
                    &mut pending_seg_embedded,
                    &mut embedded,
                );
                at_word_start = true;
                i += 1;
                seg_start = i;
                continue;
            }
            // Track nested `${...}` parameter expansions inside double quotes so inner `"..."`
            // (e.g. `echo "${x:-"'"}" ; rm -rf /`) cannot close the outer double quote and
            // desynchronize quote state.
            if b == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                match scan_dollar_brace_end(
                    input,
                    i + 2,
                    depth + 1,
                    true,
                    Some(&mut pending_seg_embedded),
                ) {
                    ScanParenResult::Closed(end_j) => {
                        i = end_j;
                        continue;
                    }
                    ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                        *depth_exceeded = true;
                        break;
                    }
                }
            }
            // Double-quoted `$(...)` and `` `...` `` still execute embedded commands in POSIX shells.
            if b == b'$' && i + 1 < len && bytes[i + 1] == b'(' {
                let inner_start = i + 2;
                match scan_dollar_paren_end(input, inner_start, depth + 1) {
                    ScanParenResult::Closed(end_j) => {
                        pending_seg_embedded.push(input[inner_start..end_j - 1].to_string());
                        i = end_j;
                        continue;
                    }
                    ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                        *depth_exceeded = true;
                        break;
                    }
                }
            } else if b == b'`' {
                let inner_start = i + 1;
                if let Some(end_j) = scan_backtick_end(bytes, inner_start) {
                    pending_seg_embedded
                        .push(unescape_backtick_body(&input[inner_start..end_j - 1], true));
                    i = end_j;
                    continue;
                }
                *depth_exceeded = true;
                break;
            }
            i += 1;
            continue;
        }

        if b == b'$' && i + 1 < len && bytes[i + 1] == b'\'' {
            in_ansi_single = true;
            at_word_start = false;
            i += 2;
            continue;
        }
        if b == b'$' && i + 1 < len && bytes[i + 1] == b'"' {
            in_double = true;
            at_word_start = false;
            i += 2;
            continue;
        }
        if b == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
            match scan_dollar_brace_end(
                input,
                i + 2,
                depth + 1,
                false,
                Some(&mut pending_seg_embedded),
            ) {
                ScanParenResult::Closed(end_j) => {
                    at_word_start = false;
                    i = end_j;
                    continue;
                }
                ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                    *depth_exceeded = true;
                    break;
                }
            }
        }
        // Unquoted `$(...)` executes an embedded command while keeping the surrounding command
        // segment intact (prevents `rm $() -rf /` or `r$()m -rf /` from splitting around `$()`).
        if b == b'$' && i + 1 < len && bytes[i + 1] == b'(' {
            let inner_start = i + 2;
            match scan_dollar_paren_end(input, inner_start, depth + 1) {
                ScanParenResult::Closed(end_j) => {
                    pending_seg_embedded.push(input[inner_start..end_j - 1].to_string());
                    seg_buf
                        .get_or_insert_with(String::new)
                        .push_str(&input[seg_start..i]);
                    at_word_start = false;
                    i = end_j;
                    seg_start = end_j;
                    continue;
                }
                ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                    *depth_exceeded = true;
                    break;
                }
            }
        }

        // Unquoted `<(...)` (and word-start zsh `=(...)`) process substitutions feed their stdout
        // into the enclosing command segment; track them in `pending_seg_embedded` so a shell
        // receiver (`sh <(cat <<< ...)` / `bash <(cat <<'EOF' ...)`) propagates `parent_is_shell`.
        if (b == b'<' || (b == b'=' && at_word_start))
            && i + 1 < len
            && bytes[i + 1] == b'('
        {
            let inner_start = i + 2;
            match scan_dollar_paren_end(input, inner_start, depth + 1) {
                ScanParenResult::Closed(end_j) => {
                    pending_seg_embedded.push(input[inner_start..end_j - 1].to_string());
                    seg_buf
                        .get_or_insert_with(String::new)
                        .push_str(&input[seg_start..i]);
                    at_word_start = false;
                    i = end_j;
                    seg_start = end_j;
                    continue;
                }
                ScanParenResult::DepthExceeded | ScanParenResult::Unclosed => {
                    *depth_exceeded = true;
                    break;
                }
            }
        }

        // Preserve unquoted redirection operators containing `&`, `|`, or `!` (`>&`, `>&|`, `>&!`,
        // `<&`, `>|`, `>!`, `>>|`, `>>!`, `&>`, `&>|`, `&>!`, `&>>`, `&>>|`, `&>>!`) within the
        // current command segment so `shell_split_unquote_for_deny` can strip them cleanly instead
        // of tearing `2>&1 rm -rf /` or `&>|/dev/null sudo id` into bogus segments.
        if b == b'<' && i + 1 < len && bytes[i + 1] == b'&' {
            at_word_start = false;
            i += 2;
            continue;
        }
        if b == b'>' && i + 1 < len {
            let next = bytes[i + 1];
            if next == b'&' || next == b'>' {
                at_word_start = false;
                i += if i + 2 < len && matches!(bytes[i + 2], b'|' | b'!') {
                    3
                } else {
                    2
                };
                continue;
            }
            if next == b'|' || next == b'!' {
                at_word_start = false;
                i += 2;
                continue;
            }
        }
        if b == b'&' && i + 1 < len && bytes[i + 1] == b'>' {
            at_word_start = false;
            i += 2;
            if i < len && bytes[i] == b'>' {
                i += 1;
            }
            if i < len && matches!(bytes[i], b'|' | b'!') {
                i += 1;
            }
            continue;
        }

        // Skip here-string operator `<<<` as a unit so its trailing `<<` is never parsed as a
        // heredoc, and track `<<` / `<<-` heredoc delimiters so quotes/metacharacters inside
        // heredoc bodies cannot desynchronize quote state and hide subsequent commands.
        if b == b'<' && i + 2 < len && bytes[i + 1] == b'<' && bytes[i + 2] == b'<' {
            at_word_start = false;
            i += 3;
            continue;
        }
        if b == b'<'
            && i + 1 < len
            && bytes[i + 1] == b'<'
            && let Some((mut hd, next_i)) = parse_heredoc_delimiter(bytes, i + 2)
        {
            hd.owner_group_depth = group_depth;
            pending_heredocs.push(hd);
            at_word_start = false;
            i = next_i;
            continue;
        }

        // Unquoted `#` at a true word boundary starts a shell comment until the next newline.
        // Using `at_word_start` ensures `{#`, `a\ #`, `a\\\n#`, `$()#`, `` `true`# ``, and `"x"#`
        // keep `#` literal just like POSIX `sh`/`bash`/`zsh`.
        if b == b'#' && at_word_start {
            let flushed = flush_segment(
                seg_start,
                i,
                &mut seg_buf,
                out,
                &mut pending_seg_embedded,
                &mut embedded,
            );
            let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
            emit_piped_heredocs_if_shell(seg, group_depth, &mut pending_piped_heredocs, &mut embedded);
            if flushed {
                pending_piped_heredocs.retain(|(_, pipe_depth)| group_depth > *pipe_depth);
            }
            for hd in &mut pending_heredocs {
                if !hd.owner_finished {
                    if seg.is_some_and(segment_invokes_shell)
                        || (segment_is_compound_closer(seg)
                            && out[start_out_len..].iter().any(|p| segment_invokes_shell(p)))
                    {
                        hd.owner_is_shell = true;
                    }
                    hd.owner_finished = true;
                } else if hd.in_pipeline && flushed {
                    if seg.is_some_and(segment_invokes_shell) {
                        hd.owner_is_shell = true;
                    }
                    hd.in_pipeline = false;
                }
                hd.can_pipe_from_group = false;
            }
            while i < len && !matches!(bytes[i], b'\n' | b'\r') {
                i += 1;
            }
            seg_start = i;
            continue;
        }

        // Unquoted backticks execute embedded commands with POSIX `\$`, `` \` ``, `\\` unescaping
        // while keeping the surrounding command segment intact (prevents ``rm `` -rf /`` splits).
        if b == b'`'
            && let Some(end_j) = scan_backtick_end(bytes, i + 1)
        {
            pending_seg_embedded
                .push(unescape_backtick_body(&input[i + 1..end_j - 1], false));
            seg_buf
                .get_or_insert_with(String::new)
                .push_str(&input[seg_start..i]);
            at_word_start = false;
            i = end_j;
            seg_start = end_j;
            continue;
        }

        match b {
            b'\\' => {
                if !windows_cmd {
                    // Preserve `at_word_start` until the next byte is checked for `\<newline>`.
                    escaped = true;
                } else {
                    at_word_start = false;
                }
                i += 1;
            }
            b'\'' => {
                in_single = true;
                at_word_start = false;
                i += 1;
            }
            b'"' => {
                in_double = true;
                at_word_start = false;
                i += 1;
            }
            b'\n' | b'\r' => {
                let flushed = flush_segment(
                    seg_start,
                    i,
                    &mut seg_buf,
                    out,
                    &mut pending_seg_embedded,
                    &mut embedded,
                );
                let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
                emit_piped_heredocs_if_shell(
                    seg,
                    group_depth,
                    &mut pending_piped_heredocs,
                    &mut embedded,
                );
                if flushed {
                    pending_piped_heredocs.retain(|(_, pipe_depth)| group_depth > *pipe_depth);
                }
                for hd in &mut pending_heredocs {
                    if !hd.owner_finished {
                        if seg.is_some_and(segment_invokes_shell)
                            || (segment_is_compound_closer(seg)
                                && out[start_out_len..].iter().any(|p| segment_invokes_shell(p)))
                        {
                            hd.owner_is_shell = true;
                        }
                        hd.owner_finished = true;
                    } else if hd.in_pipeline && flushed {
                        if seg.is_some_and(segment_invokes_shell) {
                            hd.owner_is_shell = true;
                        }
                        hd.in_pipeline = false;
                    }
                    hd.can_pipe_from_group = false;
                }
                if b == b'\r' && i + 1 < len && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
                if !pending_heredocs.is_empty() {
                    let mut bodies = Vec::new();
                    i = consume_heredoc_bodies(
                        bytes,
                        i,
                        &mut pending_heredocs,
                        Some(&mut bodies),
                    );
                    for hd in bodies {
                        if hd.owner_is_shell || parent_is_shell {
                            embedded.push((input[hd.body_start..hd.body_end].to_string(), true));
                        } else {
                            if !hd.quoted {
                                let mut unquoted_subs = Vec::new();
                                extract_unquoted_heredoc_substitutions(
                                    &input[hd.body_start..hd.body_end],
                                    depth,
                                    &mut unquoted_subs,
                                    depth_exceeded,
                                );
                                for sub in unquoted_subs {
                                    embedded.push((sub, false));
                                }
                            }
                            if hd.pipeline_continues {
                                pending_piped_heredocs.push((
                                    input[hd.body_start..hd.body_end].to_string(),
                                    hd.pipeline_group_depth,
                                ));
                            }
                        }
                    }
                }
                at_word_start = true;
                seg_start = i;
            }
            b'{' => {
                // Only treat `{` as a shell command-group delimiter when it stands as a reserved
                // word (separated before and after by whitespace/control ops), so mid-word bash
                // brace expansions like `rm -rf /tmp/a/{,../../etc}` or `rm -rf {/,/tmp/x}` stay
                // intact as a single argument token for deny/tmp-target inspection.
                let prev_delim = i == seg_start
                    || bytes[i - 1].is_ascii_whitespace()
                    || matches!(
                        bytes[i - 1],
                        b';' | b'|' | b'&' | b'\n' | b'\r' | b'(' | b'{'
                    );
                let next_delim = i + 1 >= len
                    || bytes[i + 1].is_ascii_whitespace()
                    || matches!(bytes[i + 1], b';' | b'\n' | b'\r' | b'(' | b'{');
                if prev_delim && next_delim {
                    let flushed = flush_segment(
                        seg_start,
                        i,
                        &mut seg_buf,
                        out,
                        &mut pending_seg_embedded,
                        &mut embedded,
                    );
                    let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
                    emit_piped_heredocs_if_shell(
                        seg,
                        group_depth,
                        &mut pending_piped_heredocs,
                        &mut embedded,
                    );
                    for hd in &mut pending_heredocs {
                        if !hd.owner_finished {
                            if seg.is_some_and(segment_invokes_shell) {
                                hd.owner_is_shell = true;
                            }
                            hd.owner_finished = true;
                        } else if hd.in_pipeline && seg.is_some_and(segment_invokes_shell) {
                            hd.owner_is_shell = true;
                        }
                    }
                    group_depth = group_depth.saturating_add(1);
                    at_word_start = false;
                    i += 1;
                    seg_start = i;
                } else {
                    at_word_start = false;
                    i += 1;
                }
            }
            b'}' => {
                let prev_delim = i == seg_start
                    || bytes[i - 1].is_ascii_whitespace()
                    || matches!(bytes[i - 1], b';' | b'&' | b'\n' | b'\r' | b')' | b'}');
                let next_delim = i + 1 >= len
                    || bytes[i + 1].is_ascii_whitespace()
                    || matches!(
                        bytes[i + 1],
                        b';' | b'|' | b'&' | b'\n' | b'\r' | b')' | b'}'
                    );
                if prev_delim && next_delim {
                    let flushed = flush_segment(
                        seg_start,
                        i,
                        &mut seg_buf,
                        out,
                        &mut pending_seg_embedded,
                        &mut embedded,
                    );
                    let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
                    emit_piped_heredocs_if_shell(
                        seg,
                        group_depth,
                        &mut pending_piped_heredocs,
                        &mut embedded,
                    );
                    collect_seg_herestrings(
                        seg,
                        group_depth,
                        false,
                        true,
                        &mut pending_piped_heredocs,
                        &mut pending_group_herestrings,
                        &mut embedded,
                    );
                    group_depth = group_depth.saturating_sub(1);
                    pending_piped_heredocs.retain(|(_, pipe_depth)| group_depth >= *pipe_depth);
                    for (_, hs_depth, can_pipe) in &mut pending_group_herestrings {
                        if *hs_depth > group_depth {
                            *hs_depth = group_depth;
                            *can_pipe = true;
                        }
                    }
                    for hd in &mut pending_heredocs {
                        if !hd.owner_finished {
                            if seg.is_some_and(segment_invokes_shell) {
                                hd.owner_is_shell = true;
                            }
                            hd.owner_finished = true;
                        } else if hd.in_pipeline && seg.is_some_and(segment_invokes_shell) {
                            hd.owner_is_shell = true;
                        }
                        if hd.owner_group_depth > group_depth {
                            hd.owner_group_depth = group_depth;
                            hd.can_pipe_from_group = true;
                        }
                    }
                    at_word_start = false;
                    i += 1;
                    seg_start = i;
                } else {
                    at_word_start = false;
                    i += 1;
                }
            }
            b'(' => {
                let flushed = flush_segment(
                    seg_start,
                    i,
                    &mut seg_buf,
                    out,
                    &mut pending_seg_embedded,
                    &mut embedded,
                );
                let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
                emit_piped_heredocs_if_shell(
                    seg,
                    group_depth,
                    &mut pending_piped_heredocs,
                    &mut embedded,
                );
                for hd in &mut pending_heredocs {
                    if !hd.owner_finished {
                        if seg.is_some_and(segment_invokes_shell) {
                            hd.owner_is_shell = true;
                        }
                        hd.owner_finished = true;
                    } else if hd.in_pipeline && seg.is_some_and(segment_invokes_shell) {
                        hd.owner_is_shell = true;
                    }
                }
                group_depth = group_depth.saturating_add(1);
                at_word_start = true;
                i += 1;
                seg_start = i;
            }
            b')' => {
                let flushed = flush_segment(
                    seg_start,
                    i,
                    &mut seg_buf,
                    out,
                    &mut pending_seg_embedded,
                    &mut embedded,
                );
                let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
                emit_piped_heredocs_if_shell(
                    seg,
                    group_depth,
                    &mut pending_piped_heredocs,
                    &mut embedded,
                );
                collect_seg_herestrings(
                    seg,
                    group_depth,
                    false,
                    true,
                    &mut pending_piped_heredocs,
                    &mut pending_group_herestrings,
                    &mut embedded,
                );
                group_depth = group_depth.saturating_sub(1);
                pending_piped_heredocs.retain(|(_, pipe_depth)| group_depth >= *pipe_depth);
                for (_, hs_depth, can_pipe) in &mut pending_group_herestrings {
                    if *hs_depth > group_depth {
                        *hs_depth = group_depth;
                        *can_pipe = true;
                    }
                }
                for hd in &mut pending_heredocs {
                    if !hd.owner_finished {
                        if seg.is_some_and(segment_invokes_shell) {
                            hd.owner_is_shell = true;
                        }
                        hd.owner_finished = true;
                    } else if hd.in_pipeline && seg.is_some_and(segment_invokes_shell) {
                        hd.owner_is_shell = true;
                    }
                    if hd.owner_group_depth > group_depth {
                        hd.owner_group_depth = group_depth;
                        hd.can_pipe_from_group = true;
                    }
                }
                at_word_start = true;
                i += 1;
                seg_start = i;
            }
            b';' | b'|' | b'&' | b'`' => {
                let flushed = flush_segment(
                    seg_start,
                    i,
                    &mut seg_buf,
                    out,
                    &mut pending_seg_embedded,
                    &mut embedded,
                );
                let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
                let is_single_pipe = (b == b'|'
                    && bytes.get(i + 1) != Some(&b'|')
                    && (i == 0 || bytes[i - 1] != b'|'))
                    || (b == b'&'
                        && i > 0
                        && bytes[i - 1] == b'|'
                        && (i < 2 || bytes[i - 2] != b'|'));
                emit_piped_heredocs_if_shell(
                    seg,
                    group_depth,
                    &mut pending_piped_heredocs,
                    &mut embedded,
                );
                if is_single_pipe {
                    let mut idx = 0;
                    while idx < pending_group_herestrings.len() {
                        if pending_group_herestrings[idx].2
                            && pending_group_herestrings[idx].1 == group_depth
                        {
                            let (body, _, _) = pending_group_herestrings.remove(idx);
                            pending_piped_heredocs.push((body, group_depth));
                        } else {
                            idx += 1;
                        }
                    }
                } else {
                    pending_piped_heredocs.retain(|(_, pipe_depth)| group_depth > *pipe_depth);
                    pending_group_herestrings.retain(|(_, hs_depth, can_pipe)| {
                        !(*hs_depth >= group_depth && (*can_pipe || *hs_depth == group_depth))
                    });
                }
                collect_seg_herestrings(
                    seg,
                    group_depth,
                    is_single_pipe,
                    false,
                    &mut pending_piped_heredocs,
                    &mut pending_group_herestrings,
                    &mut embedded,
                );
                for hd in &mut pending_heredocs {
                    if !hd.owner_finished {
                        if seg.is_some_and(segment_invokes_shell)
                            || (segment_is_compound_closer(seg)
                                && out[start_out_len..].iter().any(|p| segment_invokes_shell(p)))
                        {
                            hd.owner_is_shell = true;
                        }
                        hd.owner_finished = true;
                        if is_single_pipe {
                            hd.in_pipeline = true;
                            hd.pipeline_group_depth = group_depth;
                        }
                    } else if hd.in_pipeline {
                        if seg.is_some_and(segment_invokes_shell) {
                            hd.owner_is_shell = true;
                        }
                        if !is_single_pipe && group_depth <= hd.pipeline_group_depth {
                            hd.in_pipeline = false;
                        }
                    } else if is_single_pipe
                        && hd.can_pipe_from_group
                        && group_depth == hd.owner_group_depth
                    {
                        hd.in_pipeline = true;
                        hd.pipeline_group_depth = group_depth;
                        hd.can_pipe_from_group = false;
                    }
                    if !is_single_pipe && group_depth <= hd.owner_group_depth {
                        hd.can_pipe_from_group = false;
                    }
                }
                at_word_start = true;
                i += 1;
                seg_start = i;
            }
            _ => {
                at_word_start = b.is_ascii_whitespace() || matches!(b, b'<' | b'>');
                i += 1;
            }
        }
    }
    let flushed = flush_segment(
        seg_start,
        len,
        &mut seg_buf,
        out,
        &mut pending_seg_embedded,
        &mut embedded,
    );
    let seg = flushed.then(|| out.last().map(String::as_str)).flatten();
    emit_piped_heredocs_if_shell(
        seg,
        group_depth,
        &mut pending_piped_heredocs,
        &mut embedded,
    );
    collect_seg_herestrings(
        seg,
        group_depth,
        false,
        false,
        &mut pending_piped_heredocs,
        &mut pending_group_herestrings,
        &mut embedded,
    );
    if in_single || in_ansi_single || in_double {
        *depth_exceeded = true;
    }
    // Compound-command here-strings such as `(sh) <<< 'rm -rf /'`, `{ sh; } <<< 'rm -rf /'`, or
    // `if true; then sh; fi <<< 'rm -rf /'` attach `<<<` to an empty or closer-keyword segment
    // (`fi`/`done`/`esac`) separate from the shell segment inside the compound body.
    if out[start_out_len..].iter().any(|s| segment_invokes_shell(s)) {
        for s in &out[start_out_len..] {
            if !s.contains("<<<") {
                continue;
            }
            let (raw_tokens, herestrings) = shell_split_unquote_for_deny_with_herestrings(s);
            if herestrings.is_empty() {
                continue;
            }
            let stripped = strip_env_and_wrappers(&raw_tokens);
            if stripped.is_empty() || matches!(stripped[0].as_str(), "fi" | "done" | "esac") {
                for hs in herestrings {
                    embedded.push((hs, true));
                }
            }
        }
    }
    for (sub, sub_in_shell) in &embedded {
        split_shell_segments_into_inner(
            sub,
            depth + 1,
            windows_cmd,
            *sub_in_shell,
            out,
            depth_exceeded,
        );
    }
}
