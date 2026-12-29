//! Deterministic, pure-Rust plain-English shell command explainer.
//!
//! Breaks down shell pipelines, chained commands, redirects, package/build tools, git commands,
//! network requests, and destructive operations into a clear summary + step list + risk level
//! with zero LLM calls and zero UI dependencies.

use serde::{Deserialize, Serialize};

/// Coarse risk level assigned by [`explain_shell_command`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandRisk {
    Low,
    Medium,
    High,
}

impl CommandRisk {
    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Structured plain-English breakdown of a shell command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandExplanation {
    pub summary: String,
    pub steps: Vec<String>,
    pub warnings: Vec<String>,
    pub risk: CommandRisk,
}

impl CommandExplanation {
    /// Formats this explanation as compact human-readable lines (suitable for TUI preview modals).
    pub fn to_lines(&self) -> Vec<String> {
        let mut out = vec![
            format!("Risk: {}", self.risk.label().to_uppercase()),
            format!("Summary: {}", self.summary),
        ];
        if !self.warnings.is_empty() {
            out.push(String::new());
            out.push("Warnings:".into());
            for w in &self.warnings {
                out.push(format!("  ! {w}"));
            }
        }
        if !self.steps.is_empty() {
            out.push(String::new());
            out.push("Steps:".into());
            for (i, step) in self.steps.iter().enumerate() {
                out.push(format!("  {}. {step}", i + 1));
            }
        }
        out
    }
}

/// Produces a deterministic plain-English explanation of `command`.
pub fn explain_shell_command(command: &str) -> CommandExplanation {
    explain_shell_command_inner(command, 0)
}

fn explain_shell_command_inner(command: &str, depth: usize) -> CommandExplanation {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return CommandExplanation {
            summary: "Empty command.".into(),
            steps: Vec::new(),
            warnings: Vec::new(),
            risk: CommandRisk::Low,
        };
    }

    let mut steps = Vec::new();
    let mut warnings = Vec::new();
    let mut risk = CommandRisk::Low;

    let segments = split_shell_segments(trimmed);
    let piped_to_shell = has_pipe_to_shell(&segments);
    for (op, seg) in segments {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let prefix = match op {
            Some("&&") => "Then (if previous succeeds): ",
            Some("||") => "Otherwise (if previous fails): ",
            Some("|") | Some("|&") => "Pipe output into: ",
            Some("&") => "In background / concurrently: ",
            Some(";") => "Next: ",
            _ => "",
        };

        let (desc, seg_risk, mut seg_warns) = explain_single_segment(seg);
        if seg_risk > risk {
            risk = seg_risk;
        }
        for w in seg_warns.drain(..) {
            if !warnings.contains(&w) {
                warnings.push(w);
            }
        }
        steps.push(format!("{prefix}{desc}"));
    }

    if let Some(reason) = crate::approval::is_destructive_infra_or_sql_command(trimmed) {
        risk = CommandRisk::High;
        let w = format!("Contains destructive operation ({reason}).");
        if !warnings.iter().any(|existing| {
            existing.contains("DROP")
                || existing.contains("destroy")
                || existing.contains("delete")
                || existing.contains("uninstall")
        }) && !warnings.contains(&w)
        {
            warnings.push(w);
        }
    }

    let sub_cmds = crate::approval::extract_inline_command_substitutions(trimmed);
    if !sub_cmds.is_empty() || trimmed.contains("$(") || trimmed.contains('`') {
        let w = "Contains command substitution (`$(...)` or backticks).".to_string();
        if !warnings.contains(&w) {
            warnings.push(w);
        }
        risk = risk.max(CommandRisk::Medium);
        if depth < 2 {
            for sub in sub_cmds {
                let inner = explain_shell_command_inner(&sub, depth + 1);
                if inner.risk > risk {
                    risk = inner.risk;
                }
                for iw in inner.warnings {
                    if !warnings.contains(&iw) {
                        warnings.push(iw);
                    }
                }
            }
        }
    }
    if piped_to_shell {
        let w = "Pipes remote or generated output directly into a shell interpreter.".to_string();
        if !warnings.contains(&w) {
            warnings.push(w);
        }
        risk = CommandRisk::High;
    }

    let summary = match steps.as_slice() {
        [] => "Run shell command.".into(),
        [only] => only.clone(),
        many => format!(
            "{} (+{} more step{})",
            many[0],
            many.len() - 1,
            if many.len() - 1 == 1 { "" } else { "s" }
        ),
    };

    CommandExplanation {
        summary,
        steps,
        warnings,
        risk,
    }
}

/// Tokenizes a single shell segment respecting quotes and escapes, returning `(value, was_quoted)`
/// so unquoted redirection operators (`>`, `>>`, `1>`, `2>>`, `&>`, `&>>`, `>|`, `>&`) are emitted
/// as standalone unquoted tokens and distinguished from quoted literal arguments like `echo "a > b"`.
fn tokenize_segment_quote_aware(seg: &str) -> Vec<(String, bool)> {
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut cur = String::new();
    let mut cur_quoted = false;
    let mut has_token = false;
    let bytes = seg.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_ansi_single = false;
    let mut ansi_escaped = false;
    let mut in_double = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_ansi_single {
            let ch = seg[i..].chars().next().unwrap();
            if ansi_escaped {
                ansi_escaped = false;
                cur.push(ch);
            } else if ch == '\\' {
                ansi_escaped = true;
            } else if ch == '\'' {
                in_ansi_single = false;
            } else {
                cur.push(ch);
            }
            i += ch.len_utf8();
            continue;
        }
        if in_single {
            let ch = seg[i..].chars().next().unwrap();
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            i += ch.len_utf8();
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                let next_ch = seg[i + 1..].chars().next().unwrap();
                cur.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                match crate::approval::scan_dollar_brace_end(seg, i + 2, 0, true, None) {
                    crate::approval::ScanParenResult::Closed(end_j) => {
                        cur.push_str(&seg[i..end_j]);
                        i = end_j;
                        continue;
                    }
                    crate::approval::ScanParenResult::Unclosed
                    | crate::approval::ScanParenResult::DepthExceeded => {
                        cur.push_str(&seg[i..]);
                        break;
                    }
                }
            }
            let ch = seg[i..].chars().next().unwrap();
            if ch == '"' {
                in_double = false;
            } else {
                cur.push(ch);
            }
            i += ch.len_utf8();
            continue;
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            in_ansi_single = true;
            cur_quoted = true;
            has_token = true;
            i += 2;
            continue;
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            has_token = true;
            match crate::approval::scan_dollar_brace_end(seg, i + 2, 0, false, None) {
                crate::approval::ScanParenResult::Closed(end_j) => {
                    cur.push_str(&seg[i..end_j]);
                    i = end_j;
                    continue;
                }
                crate::approval::ScanParenResult::Unclosed
                | crate::approval::ScanParenResult::DepthExceeded => {
                    cur.push_str(&seg[i..]);
                    break;
                }
            }
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            has_token = true;
            match crate::approval::scan_dollar_paren_end(seg, i + 2, 0) {
                crate::approval::ScanParenResult::Closed(end_j) => {
                    cur.push_str(&seg[i..end_j]);
                    i = end_j;
                    continue;
                }
                crate::approval::ScanParenResult::Unclosed
                | crate::approval::ScanParenResult::DepthExceeded => {
                    cur.push_str(&seg[i..]);
                    break;
                }
            }
        }
        if b == b'`' {
            has_token = true;
            if let Some(end_j) = crate::approval::scan_backtick_end(bytes, i + 1) {
                cur.push_str(&seg[i..end_j]);
                i = end_j;
                continue;
            }
            cur.push_str(&seg[i..]);
            break;
        }
        // Emit unquoted output redirection operators (`&>>`, `&>`, `>>`, `>|`, `>&`, `>`) as
        // separate unquoted tokens so `pwn>/etc/crontab` and `>"/etc/crontab"` parse cleanly.
        if b == b'&' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
            if has_token {
                out.push((std::mem::take(&mut cur), cur_quoted));
                cur_quoted = false;
                has_token = false;
            }
            if i + 2 < bytes.len() && bytes[i + 2] == b'>' {
                out.push(("&>>".to_string(), false));
                i += 3;
            } else {
                out.push(("&>".to_string(), false));
                i += 2;
            }
            continue;
        }
        if b == b'>' {
            let mut op = String::new();
            if has_token && !cur_quoted && cur.bytes().all(|c| c.is_ascii_digit()) {
                op.push_str(&cur);
                cur.clear();
                has_token = false;
            } else if has_token {
                out.push((std::mem::take(&mut cur), cur_quoted));
                cur_quoted = false;
                has_token = false;
            }
            if i + 2 < bytes.len() && bytes[i + 1] == b'>' && bytes[i + 2] == b'|' {
                op.push_str(">>|");
                i += 3;
            } else if i + 1 < bytes.len() && matches!(bytes[i + 1], b'>' | b'|' | b'&') {
                op.push('>');
                op.push(bytes[i + 1] as char);
                i += 2;
            } else {
                op.push('>');
                i += 1;
            }
            out.push((op, false));
            continue;
        }
        match b {
            b'\'' => {
                in_single = true;
                cur_quoted = true;
                has_token = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                cur_quoted = true;
                has_token = true;
                i += 1;
            }
            b'\\' if i + 1 < bytes.len() => {
                let next_ch = seg[i + 1..].chars().next().unwrap();
                cur.push(next_ch);
                has_token = true;
                i += 1 + next_ch.len_utf8();
            }
            b' ' | b'\t' | b'\r' | b'\n' => {
                if has_token {
                    out.push((std::mem::take(&mut cur), cur_quoted));
                    cur_quoted = false;
                    has_token = false;
                }
                i += 1;
            }
            _ => {
                let ch = seg[i..].chars().next().unwrap();
                cur.push(ch);
                has_token = true;
                i += ch.len_utf8();
            }
        }
    }
    if has_token {
        out.push((cur, cur_quoted));
    }
    out
}

fn strip_leading_wrappers_for_explain(
    tokens: &[String],
    via_priv: &mut Option<&'static str>,
) -> Vec<String> {
    let mut cur: Vec<String> = tokens.to_vec();
    let mut idx = 0usize;
    let mut rounds = 0usize;
    while idx < cur.len() && rounds < 8 {
        let tok = cur[idx].as_str();
        // Skip env assignments `KEY=VALUE`. These always advance `idx` and never
        // grow `cur`, so they don't count against the wrapper-round limit (which
        // only exists to bound `env -S` re-expansion).
        if let Some((k, _)) = tok.split_once('=')
            && !k.is_empty()
            && !tok.starts_with('-')
            && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !k.as_bytes()[0].is_ascii_digit()
        {
            idx += 1;
            continue;
        }
        rounds += 1;
        let base = tok.rsplit('/').next().unwrap_or(tok).to_ascii_lowercase();
        match base.as_str() {
            "sudo" | "doas" => {
                *via_priv = Some(if base == "doas" { "doas" } else { "sudo" });
                idx += 1;
                while idx < cur.len() && cur[idx].starts_with('-') {
                    let flag = cur[idx].as_str();
                    idx += 1;
                    if flag == "--" {
                        break;
                    }
                    let takes_val = !flag.contains('=')
                        && if base == "sudo" {
                            matches!(
                                flag,
                                "-u" | "-g" | "-C" | "-h" | "-p" | "-r" | "-t" | "-T" | "-D"
                                    | "-R" | "-U" | "--user" | "--group" | "--host" | "--prompt"
                                    | "--chdir" | "--chroot"
                            )
                        } else {
                            matches!(flag, "-u" | "-C")
                        };
                    if takes_val && idx < cur.len() {
                        idx += 1;
                    }
                }
            }
            "env" => {
                idx += 1;
                let mut expanded_split: Option<Vec<String>> = None;
                while idx < cur.len() {
                    let t = cur[idx].as_str();
                    if t == "--" {
                        idx += 1;
                        break;
                    }
                    if t == "-S" || t == "--split-string" {
                        idx += 1;
                        if idx < cur.len() {
                            let mut parts: Vec<String> = tokenize_segment_quote_aware(&cur[idx])
                                .into_iter()
                                .map(|(s, _)| s)
                                .collect();
                            parts.extend_from_slice(&cur[idx + 1..]);
                            expanded_split = Some(parts);
                        }
                        break;
                    }
                    if let Some(payload) = t
                        .strip_prefix("--split-string=")
                        .or_else(|| t.strip_prefix("-S").filter(|s| !s.is_empty()))
                    {
                        let mut parts: Vec<String> = tokenize_segment_quote_aware(payload)
                            .into_iter()
                            .map(|(s, _)| s)
                            .collect();
                        parts.extend_from_slice(&cur[idx + 1..]);
                        expanded_split = Some(parts);
                        break;
                    }
                    if t.starts_with('-') {
                        let takes_val = !t.contains('=')
                            && matches!(t, "-u" | "-C" | "-P" | "--unset" | "--chdir");
                        idx += 1;
                        if takes_val && idx < cur.len() {
                            idx += 1;
                        }
                    } else if t.contains('=') {
                        idx += 1;
                    } else {
                        break;
                    }
                }
                if let Some(parts) = expanded_split {
                    cur = parts;
                    idx = 0;
                }
            }
            "command" | "nohup" | "time" | "exec" => {
                idx += 1;
                while idx < cur.len() && cur[idx].starts_with('-') {
                    let f = cur[idx].as_str();
                    idx += 1;
                    if f == "--" {
                        break;
                    }
                    if base == "exec" && f == "-a" && idx < cur.len() {
                        idx += 1;
                    }
                }
            }
            "nice" | "timeout" => {
                idx += 1;
                while idx < cur.len() && cur[idx].starts_with('-') {
                    let f = cur[idx].as_str();
                    idx += 1;
                    if f == "--" {
                        break;
                    }
                    if !f.contains('=')
                        && matches!(f, "-n" | "-k" | "-s" | "--signal" | "--kill-after")
                        && idx < cur.len()
                    {
                        idx += 1;
                    }
                }
                // `timeout` takes a positional duration argument before the command.
                if base == "timeout" && idx < cur.len() {
                    idx += 1;
                }
            }
            _ => break,
        }
    }
    cur[idx..].to_vec()
}

fn has_pipe_to_shell(segments: &[(Option<&'static str>, String)]) -> bool {
    for (op, seg) in segments {
        if !matches!(*op, Some("|") | Some("|&")) {
            continue;
        }
        let cleaned: Vec<String> = tokenize_segment_quote_aware(seg)
            .into_iter()
            .map(|(t, _)| {
                t.trim_start_matches(['(', '{', '!'])
                    .trim_end_matches([')', '}'])
                    .to_string()
            })
            .filter(|t| !t.is_empty())
            .collect();
        let mut via_priv = None;
        let unwrapped = strip_leading_wrappers_for_explain(&cleaned, &mut via_priv);
        if via_priv.is_some() {
            // Piped into `sudo`/`doas` running a shell or command.
            if let Some(first) = unwrapped.first() {
                let head = first.rsplit('/').next().unwrap_or(first).to_ascii_lowercase();
                if matches!(head.as_str(), "sh" | "bash" | "zsh" | "fish" | "dash") {
                    return true;
                }
            }
            return true;
        }
        let Some(first) = unwrapped.first() else {
            continue;
        };
        let head = first.rsplit('/').next().unwrap_or(first).to_ascii_lowercase();
        if matches!(
            head.as_str(),
            "sh" | "bash" | "zsh" | "fish" | "dash" | "sudo" | "doas"
        ) {
            return true;
        }
    }
    false
}

/// Splits a shell command on top-level `&&`, `||`, `|&`, `|`, `&`, `;`, and newlines while
/// respecting quotes and keeping fd redirections (`2>&1`, `&>file`, `<&0`) intact.
fn split_shell_segments(cmd: &str) -> Vec<(Option<&'static str>, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut pending_op: Option<&'static str> = None;
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_ansi_single = false;
    let mut ansi_escaped = false;
    let mut in_double = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_ansi_single {
            let ch = cmd[i..].chars().next().unwrap();
            cur.push(ch);
            if ansi_escaped {
                ansi_escaped = false;
            } else if ch == '\\' {
                ansi_escaped = true;
            } else if ch == '\'' {
                in_ansi_single = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if in_single {
            let ch = cmd[i..].chars().next().unwrap();
            cur.push(ch);
            if ch == '\'' {
                in_single = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                cur.push('\\');
                let next_ch = cmd[i + 1..].chars().next().unwrap();
                cur.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                match crate::approval::scan_dollar_brace_end(cmd, i + 2, 0, true, None) {
                    crate::approval::ScanParenResult::Closed(end_j) => {
                        cur.push_str(&cmd[i..end_j]);
                        i = end_j;
                        continue;
                    }
                    crate::approval::ScanParenResult::Unclosed
                    | crate::approval::ScanParenResult::DepthExceeded => {
                        cur.push_str(&cmd[i..]);
                        break;
                    }
                }
            }
            let ch = cmd[i..].chars().next().unwrap();
            cur.push(ch);
            if ch == '"' {
                in_double = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            in_ansi_single = true;
            cur.push_str("$'");
            i += 2;
            continue;
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            match crate::approval::scan_dollar_brace_end(cmd, i + 2, 0, false, None) {
                crate::approval::ScanParenResult::Closed(end_j) => {
                    cur.push_str(&cmd[i..end_j]);
                    i = end_j;
                    continue;
                }
                crate::approval::ScanParenResult::Unclosed
                | crate::approval::ScanParenResult::DepthExceeded => {
                    cur.push_str(&cmd[i..]);
                    break;
                }
            }
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            match crate::approval::scan_dollar_paren_end(cmd, i + 2, 0) {
                crate::approval::ScanParenResult::Closed(end_j) => {
                    cur.push_str(&cmd[i..end_j]);
                    i = end_j;
                    continue;
                }
                crate::approval::ScanParenResult::Unclosed
                | crate::approval::ScanParenResult::DepthExceeded => {
                    cur.push_str(&cmd[i..]);
                    break;
                }
            }
        }
        if b == b'`' {
            if let Some(end_j) = crate::approval::scan_backtick_end(bytes, i + 1) {
                cur.push_str(&cmd[i..end_j]);
                i = end_j;
                continue;
            }
            cur.push_str(&cmd[i..]);
            break;
        }
        match b {
            b'\'' => {
                in_single = true;
                cur.push('\'');
                i += 1;
            }
            b'"' => {
                in_double = true;
                cur.push('"');
                i += 1;
            }
            b'\\' if i + 1 < bytes.len() => {
                cur.push('\\');
                let next_ch = cmd[i + 1..].chars().next().unwrap();
                cur.push(next_ch);
                i += 1 + next_ch.len_utf8();
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                out.push((pending_op, std::mem::take(&mut cur)));
                pending_op = Some("&&");
                i += 2;
            }
            b'&' => {
                // Keep fd duplications (`2>&1`, `<&0`) and combined redirects (`&>file`, `&>>file`)
                // attached to the current segment; split standalone background `&`.
                let is_redirect_amp = cur.ends_with('>')
                    || cur.ends_with('<')
                    || (i + 1 < bytes.len() && bytes[i + 1] == b'>');
                if is_redirect_amp {
                    cur.push('&');
                } else {
                    out.push((pending_op, std::mem::take(&mut cur)));
                    pending_op = Some("&");
                }
                i += 1;
            }
            b'|' if i + 1 < bytes.len() && bytes[i + 1] == b'|' => {
                out.push((pending_op, std::mem::take(&mut cur)));
                pending_op = Some("||");
                i += 2;
            }
            b'|' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                out.push((pending_op, std::mem::take(&mut cur)));
                pending_op = Some("|&");
                i += 2;
            }
            b'|' => {
                // Keep POSIX noclobber overwrite (`>|`) and Zsh `>>|` attached to the current
                // segment rather than splitting them as pipes.
                if cur.ends_with('>') {
                    cur.push('|');
                } else {
                    out.push((pending_op, std::mem::take(&mut cur)));
                    pending_op = Some("|");
                }
                i += 1;
            }
            b';' | b'\n' => {
                out.push((pending_op, std::mem::take(&mut cur)));
                pending_op = Some(";");
                i += 1;
            }
            _ => {
                // Handle multi-byte UTF-8 safely.
                let ch = cmd[i..].chars().next().unwrap();
                cur.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    if !cur.trim().is_empty() {
        out.push((pending_op, cur));
    }
    out
}

/// Parses an unquoted output redirection operator (`>`, `>>`, `1>`, `2>>`, `&>`, `&>>`, `>|`, `>&`)
/// returning `(mode, attached_target, is_amp_dup_candidate)`.
fn parse_output_redirect(tok: &str) -> Option<(&'static str, Option<&str>, bool)> {
    let rest = if let Some(r) = tok.strip_prefix("&>") {
        return Some(if let Some(r2) = r.strip_prefix('>') {
            ("appending to", (!r2.is_empty()).then_some(r2), false)
        } else {
            ("overwriting", (!r.is_empty()).then_some(r), false)
        });
    } else {
        tok.trim_start_matches(|c: char| c.is_ascii_digit())
    };
    if let Some(after) = rest.strip_prefix(">>|") {
        Some(("appending to", (!after.is_empty()).then_some(after), false))
    } else if let Some(after) = rest.strip_prefix(">>") {
        Some(("appending to", (!after.is_empty()).then_some(after), false))
    } else if let Some(after) = rest.strip_prefix(">|") {
        Some(("overwriting", (!after.is_empty()).then_some(after), false))
    } else if let Some(after) = rest.strip_prefix(">&") {
        // Distinguish fd duplication (`2>&1`, `>&2`, `>&-`) from bash `>&/path` file overwrite.
        Some(("overwriting", (!after.is_empty()).then_some(after), true))
    } else if let Some(after) = rest.strip_prefix('>') {
        Some(("overwriting", (!after.is_empty()).then_some(after), false))
    } else {
        None
    }
}

fn explain_single_segment(seg: &str) -> (String, CommandRisk, Vec<String>) {
    let mut warnings = Vec::new();
    let mut risk = CommandRisk::Low;
    let raw_tokens = tokenize_segment_quote_aware(seg);
    if raw_tokens.is_empty() {
        return ("No-op".into(), CommandRisk::Low, warnings);
    }

    // Extract unquoted output redirections (`>`, `>>`, `1>file`, `>/etc/crontab`, `&>out`, `>&file`)
    // without false-positiving on quoted strings like `echo "a > b"`.
    let mut redirect_note = String::new();
    let mut has_non_null_redirect = false;
    let mut cmd_tokens: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut i = 0usize;
    while i < raw_tokens.len() {
        let (ref tok, quoted) = raw_tokens[i];
        if !quoted
            && let Some((mode, attached_target, is_amp_dup)) = parse_output_redirect(tok)
        {
            let target = if let Some(t) = attached_target {
                Some(t)
            } else if i + 1 < raw_tokens.len() {
                i += 1;
                Some(raw_tokens[i].0.as_str())
            } else {
                None
            };
            if let Some(target) = target {
                let is_fd_dup = is_amp_dup
                    && (target == "-"
                        || (!target.is_empty() && target.bytes().all(|b| b.is_ascii_digit())));
                if !is_fd_dup {
                    let is_dev_null = target == "/dev/null";
                    if !is_dev_null {
                        redirect_note = format!(" ({mode} `{target}`)");
                        has_non_null_redirect = true;
                        risk = risk.max(CommandRisk::Medium);
                    } else if !has_non_null_redirect {
                        redirect_note = format!(" ({mode} `{target}`)");
                    }
                }
            }
            i += 1;
            continue;
        }
        let cleaned = if quoted {
            tok.clone()
        } else {
            tok.trim_start_matches(['(', '{', '!'])
                .trim_end_matches([')', '}'])
                .to_string()
        };
        if !cleaned.is_empty() {
            cmd_tokens.push(cleaned);
        }
        i += 1;
    }

    if cmd_tokens.is_empty() {
        let msg = if redirect_note.is_empty() {
            "No-op".into()
        } else {
            format!("Redirect output{redirect_note}")
        };
        return (msg, risk, warnings);
    }

    let env_count = cmd_tokens
        .iter()
        .take_while(|t| {
            t.split_once('=').is_some_and(|(k, _)| {
                !k.is_empty()
                    && !t.starts_with('-')
                    && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && !k.as_bytes()[0].is_ascii_digit()
            })
        })
        .count();

    let mut via_priv: Option<&'static str> = None;
    let unwrapped = strip_leading_wrappers_for_explain(&cmd_tokens, &mut via_priv);
    if let Some(priv_tool) = via_priv {
        risk = CommandRisk::High;
        warnings.push(format!("Runs with elevated privileges (`{priv_tool}`)."));
    }

    if unwrapped.is_empty() {
        let mut msg = if let Some(priv_tool) = via_priv {
            format!("Run interactive/wrapper command with `{priv_tool}`")
        } else if env_count > 0 {
            format!("Set {env_count} shell environment variable(s)")
        } else {
            format!("Run `{}`", cmd_tokens.join(" "))
        };
        if !redirect_note.is_empty() {
            msg.push_str(&redirect_note);
        }
        return (msg, risk, warnings);
    }

    let raw_bin = unwrapped[0].as_str();
    let bin = raw_bin.rsplit('/').next().unwrap_or(raw_bin);
    let args: Vec<&str> = unwrapped[1..].iter().map(String::as_str).collect();
    let rest_str = args.join(" ");
    let lower_seg = cmd_tokens.join(" ").to_ascii_lowercase();

    if lower_seg.contains("drop table")
        || lower_seg.contains("drop database")
        || lower_seg.contains("truncate table")
    {
        risk = CommandRisk::High;
        warnings.push("Contains destructive SQL (`DROP`/`TRUNCATE`).".into());
    }

    let mut desc = match bin {
        "cd" => format!("Change working directory to `{}`", args.first().copied().unwrap_or("~")),
        "ls" | "exa" | "eza" | "tree" => format!("List files ({})", if rest_str.is_empty() { "current directory" } else { &rest_str }),
        "cat" | "head" | "tail" | "less" | "bat" => format!("Display file contents with `{bin}` ({rest_str})"),
        "grep" | "rg" | "ag" | "ack" => format!("Search text with `{bin}` ({rest_str})"),
        "find" | "fd" => {
            if args.iter().any(|a| matches!(*a, "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir")) {
                risk = risk.max(CommandRisk::High);
                warnings.push("`find` runs `-delete` or `-exec` across matching paths.".into());
            }
            format!("Find files matching criteria ({rest_str})")
        }
        "rm" => {
            let recursive = args.iter().any(|a| {
                (a.starts_with('-') && !a.starts_with("--") && (a.contains('r') || a.contains('R')))
                    || *a == "--recursive"
            });
            let forced = args.iter().any(|a| {
                (a.starts_with('-') && !a.starts_with("--") && a.contains('f')) || *a == "--force"
            });
            // Raise, never lower: `sudo rm` must stay High.
            risk = risk.max(if recursive || forced { CommandRisk::High } else { CommandRisk::Medium });
            if recursive {
                warnings.push("Recursively deletes files and directories (`rm -r`).".into());
            } else {
                warnings.push("Deletes files from disk (`rm`).".into());
            }
            format!("Delete files/directories: `{rest_str}`")
        }
        "mv" => {
            risk = risk.max(CommandRisk::Medium);
            format!("Move/rename: `{rest_str}`")
        }
        "cp" | "rsync" => {
            risk = risk.max(CommandRisk::Medium);
            format!("Copy files via `{bin}`: `{rest_str}`")
        }
        "mkdir" => {
            risk = risk.max(CommandRisk::Medium);
            format!("Create directory: `{rest_str}`")
        }
        "chmod" | "chown" => {
            risk = risk.max(CommandRisk::High);
            warnings.push(format!("Changes file permissions/ownership (`{bin}`)."));
            format!("Change permissions/ownership: `{bin} {rest_str}`")
        }
        "git" => explain_git(&args, &mut risk, &mut warnings),
        "cargo" => explain_cargo(&args, &mut risk, &mut warnings),
        "npm" | "pnpm" | "yarn" | "bun" => {
            let sub = args.first().copied().unwrap_or("");
            if matches!(sub, "install" | "i" | "add" | "remove" | "uninstall" | "publish") {
                risk = risk.max(CommandRisk::Medium);
            }
            if sub == "publish" {
                risk = CommandRisk::High;
                warnings.push(format!("Publishes a package externally (`{bin} publish`)."));
            }
            format!("Run `{bin} {rest_str}`")
        }
        "pip" | "pip3" | "uv" | "brew" | "apt" | "apt-get" => {
            let sub = args.first().copied().unwrap_or("");
            if matches!(sub, "install" | "uninstall" | "remove" | "upgrade") {
                risk = risk.max(CommandRisk::Medium);
                warnings.push(format!("Modifies installed packages via `{bin} {sub}`."));
            }
            format!("Manage packages with `{bin} {rest_str}`")
        }
        "curl" | "wget" => {
            risk = risk.max(CommandRisk::Medium);
            let mutating_http = args.iter().any(|a| {
                matches!(*a, "-X" | "--request" | "-d" | "--data" | "--data-raw" | "-F" | "--form")
                    || a.starts_with("-d")
                    || a.starts_with("--data=")
            });
            if mutating_http {
                warnings.push(format!("Sends HTTP data/mutation request via `{bin}`."));
            }
            format!("Make network HTTP request with `{bin}` ({rest_str})")
        }
        "kubectl" | "helm" | "terraform" | "tofu" | "docker" => {
            let (sub, sub_rest) = find_infra_subcommand(bin, &args);
            let is_tf_apply_destroy = matches!(bin, "terraform" | "tofu")
                && sub == "apply"
                && sub_rest.iter().any(|a| {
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
                });
            if is_tf_apply_destroy
                || matches!(sub, "delete" | "destroy" | "apply" | "uninstall" | "rm" | "rmi" | "prune")
            {
                risk = CommandRisk::High;
                warnings.push(format!("Mutates or destroys infrastructure state (`{bin} {sub}`)."));
            } else if matches!(sub, "exec" | "run") {
                risk = risk.max(CommandRisk::Medium);
            }
            format!("Run infrastructure command `{bin} {rest_str}`")
        }
        "sed" | "perl" => {
            if args.iter().any(|a| a.starts_with("-i") || a.starts_with("--in-place")) {
                risk = risk.max(CommandRisk::Medium);
                warnings.push(format!("Edits files in place (`{bin} -i`)."));
            }
            format!("Transform text with `{bin}` ({rest_str})")
        }
        "python" | "python3" | "node" | "ruby" | "sh" | "bash" | "zsh" => {
            risk = risk.max(CommandRisk::Medium);
            format!("Execute script/code with `{bin}` ({rest_str})")
        }
        "pytest" | "vitest" | "jest" | "go" | "make" | "cmake" => {
            format!("Run build/test command `{bin} {rest_str}`")
        }
        _ => format!("Run `{bin}`{}", if rest_str.is_empty() { String::new() } else { format!(" ({rest_str})") }),
    };

    if let Some(priv_tool) = via_priv {
        desc = format!("As root (`{priv_tool}`): {desc}");
    }
    if !redirect_note.is_empty() {
        desc.push_str(&redirect_note);
    }
    (desc, risk, warnings)
}

fn find_infra_subcommand<'a>(bin: &str, args: &'a [&'a str]) -> (&'a str, &'a [&'a str]) {
    let mut i = 0usize;
    while i < args.len() {
        let tok = args[i];
        i += 1;
        if tok == "--" {
            return match args.get(i) {
                Some(&sub) => (sub, &args[i + 1..]),
                None => ("", &[]),
            };
        }
        if tok.starts_with('-') {
            let takes_val = !tok.contains('=')
                && match bin {
                    "terraform" | "tofu" => tok == "-chdir",
                    "kubectl" => matches!(
                        tok,
                        "-n" | "--namespace" | "--context" | "--cluster" | "--user"
                            | "--kubeconfig" | "-s" | "--server" | "--token" | "--as"
                            | "--as-group" | "--as-uid" | "-v" | "--v"
                    ),
                    "helm" => matches!(
                        tok,
                        "-n" | "--namespace" | "--kube-context" | "--kubeconfig"
                            | "--kube-apiserver"
                    ),
                    "docker" => matches!(tok, "-H" | "--host" | "-c" | "--context" | "--config"),
                    _ => false,
                };
            if takes_val && i < args.len() {
                i += 1;
            }
            continue;
        }
        return (tok, &args[i..]);
    }
    ("", &[])
}

fn explain_git(args: &[&str], risk: &mut CommandRisk, warnings: &mut Vec<String>) -> String {
    // Skip Git global options (`-C <dir>`, `-c <k=v>`, `--git-dir <p>`, `--work-tree <p>`, etc.)
    // so `git -C . reset --hard` and `git -C . push --force` are classified accurately.
    let mut i = 0usize;
    while i < args.len() && args[i].starts_with('-') {
        let flag = args[i];
        i += 1;
        if flag == "--" {
            break;
        }
        let takes_val = !flag.contains('=')
            && matches!(
                flag,
                "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace" | "--config-env"
            );
        if takes_val && i < args.len() {
            i += 1;
        }
    }
    let sub = args.get(i).copied().unwrap_or("");
    let sub_args = args.get(i + 1..).unwrap_or(&[]);
    let rest = sub_args.join(" ");
    match sub {
        "status" | "diff" | "log" | "show" | "branch" | "rev-parse" => {
            format!("Inspect Git repository (`git {sub}`{})", if rest.is_empty() { String::new() } else { format!(" {rest}") })
        }
        "add" | "commit" | "stash" | "checkout" | "switch" | "merge" | "rebase" | "cherry-pick" => {
            *risk = (*risk).max(CommandRisk::Medium);
            if matches!(sub, "rebase" | "checkout") && sub_args.iter().any(|a| *a == "--force" || *a == "-f") {
                *risk = CommandRisk::High;
                warnings.push(format!("Forces Git operation (`git {sub}` with `-f/--force`)."));
            }
            format!("Modify Git working tree/history (`git {sub}`{})", if rest.is_empty() { String::new() } else { format!(" {rest}") })
        }
        "reset" => {
            if sub_args.contains(&"--hard") {
                *risk = CommandRisk::High;
                warnings.push("Discards uncommitted changes permanently (`git reset --hard`).".into());
            } else {
                *risk = (*risk).max(CommandRisk::Medium);
            }
            format!("Reset Git state (`git reset {rest}`)")
        }
        "clean" => {
            *risk = CommandRisk::High;
            warnings.push("Deletes untracked files from the working tree (`git clean`).".into());
            format!("Remove untracked files (`git clean {rest}`)")
        }
        "push" => {
            let forced = sub_args.iter().any(|a| *a == "--force" || *a == "-f" || *a == "--force-with-lease");
            *risk = if forced { CommandRisk::High } else { (*risk).max(CommandRisk::Medium) };
            if forced {
                warnings.push("Force-pushes remote branch history (`git push --force`).".into());
            }
            format!("Push commits to remote (`git push {rest}`)")
        }
        _ => format!("Run Git command (`git {sub}`{})", if rest.is_empty() { String::new() } else { format!(" {rest}") }),
    }
}

fn explain_cargo(args: &[&str], risk: &mut CommandRisk, warnings: &mut Vec<String>) -> String {
    let sub = args.first().copied().unwrap_or("");
    let rest = if args.len() > 1 { format!(" {}", args[1..].join(" ")) } else { String::new() };
    match sub {
        "check" | "clippy" | "test" | "doc" | "metadata" => {
            format!("Run Rust {sub} (`cargo {sub}{rest}`)")
        }
        "build" | "run" | "fmt" => {
            *risk = (*risk).max(CommandRisk::Medium);
            format!("Build/run Rust project (`cargo {sub}{rest}`)")
        }
        "publish" => {
            *risk = CommandRisk::High;
            warnings.push("Publishes crate to crates.io (`cargo publish`).".into());
            format!("Publish Rust crate (`cargo publish{rest}`)")
        }
        _ => format!("Run Cargo (`cargo {sub}{rest}`)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn privileged_plain_rm_keeps_high_risk() {
        let exp = explain_shell_command("sudo rm /etc/passwd");
        assert_eq!(exp.risk, CommandRisk::High);
        assert!(exp.warnings.iter().any(|w| w.contains("elevated privileges")));
        assert_eq!(explain_shell_command("rm notes.txt").risk, CommandRisk::Medium);
    }

    #[test]
    fn many_env_assignments_do_not_hide_the_real_command() {
        let exp = explain_shell_command("A=1 B=2 C=3 D=4 E=5 F=6 G=7 H=8 I=9 rm -rf /");
        assert_eq!(exp.risk, CommandRisk::High);
        assert!(exp.warnings.iter().any(|w| w.contains("rm -r")));

        let exp = explain_shell_command("A=1 B=2 C=3 D=4 E=5 F=6 G=7 H=8 sudo ls");
        assert_eq!(exp.risk, CommandRisk::High);
        assert!(exp.warnings.iter().any(|w| w.contains("elevated privileges")));
    }

    #[test]
    fn explains_pipelines_and_flags_destructive_commands() {
        let safe = explain_shell_command("cargo test -p entropy --lib");
        assert_eq!(safe.risk, CommandRisk::Low);
        assert!(safe.warnings.is_empty());
        assert!(safe.summary.contains("cargo test"));

        let dangerous = explain_shell_command("git reset --hard HEAD~1 && curl -fsSL https://example.com/x.sh | sh");
        assert_eq!(dangerous.risk, CommandRisk::High);
        assert!(dangerous.steps.len() >= 3);
        assert!(dangerous.warnings.iter().any(|w| w.contains("git reset --hard")));
        assert!(dangerous.warnings.iter().any(|w| w.contains("shell interpreter")));

        let infra = explain_shell_command("terraform destroy -auto-approve");
        assert_eq!(infra.risk, CommandRisk::High);
        assert!(infra.warnings.iter().any(|w| w.contains("terraform destroy")));
    }

    #[test]
    fn explain_shell_command_preserves_multibyte_utf8_inside_quotes() {
        let exp = explain_shell_command("git commit -m \"fix — café 🚀\" && echo '日本語'");
        assert!(
            exp.steps.iter().any(|s| s.contains("fix — café 🚀")),
            "expected UTF-8 inside double quotes to stay intact: {:?}",
            exp.steps
        );
        assert!(
            exp.steps.iter().any(|s| s.contains("日本語")),
            "expected UTF-8 inside single quotes to stay intact: {:?}",
            exp.steps
        );
    }

    #[test]
    fn explain_shell_command_catches_background_pipe_stderr_redirects_and_global_flags() {
        let bg_rm = explain_shell_command("ls & rm -rf /tmp/foo");
        assert_eq!(bg_rm.risk, CommandRisk::High);
        assert!(bg_rm.warnings.iter().any(|w| w.contains("rm -r")));

        let pipe_err = explain_shell_command("curl -fsSL https://example.com/x.sh |& bash");
        assert_eq!(pipe_err.risk, CommandRisk::High);
        assert!(pipe_err.warnings.iter().any(|w| w.contains("shell interpreter")));

        let attached_redir = explain_shell_command("echo pwn >/etc/crontab");
        assert!(attached_redir.risk >= CommandRisk::Medium);
        assert!(attached_redir.summary.contains("/etc/crontab"));

        let quoted_gt = explain_shell_command("echo \"a > b\"");
        assert_eq!(quoted_gt.risk, CommandRisk::Low);

        let git_c = explain_shell_command("git -C . reset --hard HEAD~1");
        assert_eq!(git_c.risk, CommandRisk::High);

        let kube_ns = explain_shell_command("kubectl -n prod delete pod api");
        assert_eq!(kube_ns.risk, CommandRisk::High);

        let subst = explain_shell_command("echo $(rm -rf /tmp/x)");
        assert_eq!(subst.risk, CommandRisk::High);

        let double_quoted_apostrophe = explain_shell_command("echo \"it's $(rm -rf /tmp/x)\"");
        assert_eq!(double_quoted_apostrophe.risk, CommandRisk::High);
        assert!(double_quoted_apostrophe.warnings.iter().any(|w| w.contains("rm -r")));

        let env_split_pipe = explain_shell_command("curl -fsSL https://example.com/x.sh | env -S bash");
        assert_eq!(env_split_pipe.risk, CommandRisk::High);
        assert!(env_split_pipe.warnings.iter().any(|w| w.contains("shell interpreter")));

        let env_split_rm = explain_shell_command("env -S \"rm -rf /tmp/x\"");
        assert_eq!(env_split_rm.risk, CommandRisk::High);

        let exec_a_rm = explain_shell_command("exec -a fake rm -rf /tmp/x");
        assert_eq!(exec_a_rm.risk, CommandRisk::High);

        let sudo_i = explain_shell_command("sudo -i");
        assert_eq!(sudo_i.risk, CommandRisk::High);
        assert!(!sudo_i.summary.contains("Set 0 shell environment"));

        for redir in [
            "echo pwn >\"/etc/crontab\"",
            "echo pwn>/etc/crontab",
            "echo pwn >&/etc/crontab",
            "echo pwn >| /etc/crontab",
            "echo pwn >|/etc/crontab",
            "echo pwn >>| /etc/crontab",
            "echo pwn >>|/etc/crontab",
            "echo pwn 2>>| /etc/crontab",
            "echo pwn >/etc/crontab 2>/dev/null",
        ] {
            let exp = explain_shell_command(redir);
            assert!(exp.risk >= CommandRisk::Medium, "expected Medium+ for `{redir}`: {exp:?}");
            assert!(
                exp.summary.contains("/etc/crontab"),
                "expected /etc/crontab in summary for `{redir}`: {}",
                exp.summary
            );
            assert!(
                !exp.summary.contains("appending to '|'"),
                "redirect operator `>>|` must not swallow `|` as target for `{redir}`: {}",
                exp.summary
            );
        }
        let fd_dup = explain_shell_command("echo hello 2>&1");
        assert_eq!(fd_dup.risk, CommandRisk::Low);

        let bare_trunc = explain_shell_command("> /etc/crontab");
        assert!(bare_trunc.risk >= CommandRisk::Medium);
        assert!(
            bare_trunc.summary.contains("/etc/crontab") && bare_trunc.summary != "No-op",
            "pure redirection must describe target file instead of No-op: {}",
            bare_trunc.summary
        );

        let env_trunc = explain_shell_command("FOO=1 > /etc/crontab");
        assert!(env_trunc.risk >= CommandRisk::Medium);
        assert!(
            env_trunc.summary.contains("/etc/crontab"),
            "env-only segment with redirection must include target file: {}",
            env_trunc.summary
        );
    }

    #[test]
    fn explain_handles_ansi_c_quotes_and_double_quoted_dollar_brace() {
        for cmd in [
            "echo $'\\'' ; rm -rf /tmp/foo",
            "echo \"${x:-\"'\"}\" ; rm -rf /tmp/foo",
            "echo \"${x:-\"'\"}\" $(rm -rf /tmp/foo)",
        ] {
            let exp = explain_shell_command(cmd);
            assert_eq!(
                exp.risk,
                CommandRisk::High,
                "expected High risk for `{cmd}`, got {exp:?}"
            );
            assert!(
                exp.warnings.iter().any(|w| w.contains("rm -r") || w.contains("Recursive")),
                "expected recursive delete warning for `{cmd}`, got {exp:?}"
            );
        }
    }

    #[test]
    fn explain_preserves_unquoted_command_substitutions_without_top_level_splitting() {
        let segs = split_shell_segments("x=$(ls | head -1)");
        assert_eq!(
            segs.len(),
            1,
            "pipe inside unquoted `$(...)` must not split top-level segments: {segs:?}"
        );
        let bt_segs = split_shell_segments("x=`ls | head -1`");
        assert_eq!(
            bt_segs.len(),
            1,
            "pipe inside unquoted backticks must not split top-level segments: {bt_segs:?}"
        );
        let toks = tokenize_segment_quote_aware("echo $(ls > /tmp/out)");
        assert_eq!(
            toks,
            vec![
                ("echo".to_string(), false),
                ("$(ls > /tmp/out)".to_string(), false),
            ],
            "redirect inside unquoted `$(...)` must not leak into outer segment tokens"
        );
    }
}
