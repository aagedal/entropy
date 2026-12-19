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
            Some("|") => "Pipe output into: ",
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

    if trimmed.contains("$( ") || trimmed.contains("$(") || trimmed.contains('`') {
        warnings.push("Contains command substitution (`$(...)` or backticks).".into());
        risk = risk.max(CommandRisk::Medium);
    }
    if piped_to_shell {
        warnings.push("Pipes remote or generated output directly into a shell interpreter.".into());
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

fn has_pipe_to_shell(segments: &[(Option<&'static str>, String)]) -> bool {
    for (op, seg) in segments {
        if *op != Some("|") {
            continue;
        }
        let mut iter = seg
            .split_whitespace()
            .skip_while(|t| t.contains('=') && !t.starts_with('-'));
        let Some(first) = iter.next() else {
            continue;
        };
        let mut head = first.rsplit('/').next().unwrap_or(first).to_ascii_lowercase();
        if head == "env" {
            for tok in iter {
                if tok.starts_with('-') || tok.contains('=') {
                    continue;
                }
                head = tok.rsplit('/').next().unwrap_or(tok).to_ascii_lowercase();
                break;
            }
        }
        if matches!(
            head.as_str(),
            "sh" | "bash" | "zsh" | "fish" | "dash" | "sudo"
        ) {
            return true;
        }
    }
    false
}

/// Splits a shell command on top-level `&&`, `||`, `|`, `;`, and newlines while respecting quotes.
fn split_shell_segments(cmd: &str) -> Vec<(Option<&'static str>, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut pending_op: Option<&'static str> = None;
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while i < bytes.len() {
        let b = bytes[i];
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
            let ch = cmd[i..].chars().next().unwrap();
            cur.push(ch);
            if ch == '"' {
                in_double = false;
            }
            i += ch.len_utf8();
            continue;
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
            b'|' if i + 1 < bytes.len() && bytes[i + 1] == b'|' => {
                out.push((pending_op, std::mem::take(&mut cur)));
                pending_op = Some("||");
                i += 2;
            }
            b'|' => {
                out.push((pending_op, std::mem::take(&mut cur)));
                pending_op = Some("|");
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

fn explain_single_segment(seg: &str) -> (String, CommandRisk, Vec<String>) {
    let mut warnings = Vec::new();
    let mut risk = CommandRisk::Low;
    let tokens: Vec<&str> = seg.split_whitespace().collect();
    if tokens.is_empty() {
        return ("No-op".into(), CommandRisk::Low, warnings);
    }

    // Check output redirection (`>`, `>>`) outside quotes.
    let mut redirect_note = String::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if (*tok == ">" || *tok == ">>") && idx + 1 < tokens.len() {
            let target = tokens[idx + 1];
            let mode = if *tok == ">>" { "appending to" } else { "overwriting" };
            redirect_note = format!(" ({mode} `{target}`)");
            if !target.starts_with("/dev/null") {
                risk = risk.max(CommandRisk::Medium);
            }
        }
    }

    // Skip leading env assignments (`FOO=bar`) and note `sudo`.
    let mut idx = 0usize;
    let mut env_count = 0usize;
    while idx < tokens.len()
        && tokens[idx].contains('=')
        && !tokens[idx].starts_with('-')
        && tokens[idx].split_once('=').is_some_and(|(k, _)| {
            !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        })
    {
        env_count += 1;
        idx += 1;
    }

    let mut via_sudo = false;
    if idx < tokens.len() && tokens[idx] == "sudo" {
        via_sudo = true;
        risk = CommandRisk::High;
        warnings.push("Runs with elevated privileges (`sudo`).".into());
        idx += 1;
        while idx < tokens.len() && tokens[idx].starts_with('-') {
            let flag = tokens[idx];
            idx += 1;
            if flag == "--" {
                break;
            }
            if matches!(flag, "-u" | "-g" | "-C" | "-h" | "-p" | "-r" | "-t" | "-T" | "-D")
                && idx < tokens.len()
            {
                idx += 1;
            }
        }
    }

    if idx >= tokens.len() {
        return (
            format!("Set {env_count} shell environment variable(s)"),
            CommandRisk::Low,
            warnings,
        );
    }

    let raw_bin = tokens[idx];
    let bin = raw_bin.rsplit('/').next().unwrap_or(raw_bin);
    let args = &tokens[idx + 1..];
    let rest_str = args.join(" ");
    let lower_seg = seg.to_ascii_lowercase();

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
            if args.iter().any(|a| *a == "-delete" || *a == "-exec") {
                risk = risk.max(CommandRisk::High);
                warnings.push("`find` runs `-delete` or `-exec` across matching paths.".into());
            }
            format!("Find files matching criteria ({rest_str})")
        }
        "rm" => {
            let recursive = args.iter().any(|a| a.starts_with('-') && (a.contains('r') || a.contains('R')));
            let forced = args.iter().any(|a| a.starts_with('-') && a.contains('f'));
            risk = if recursive || forced { CommandRisk::High } else { CommandRisk::Medium };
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
        "git" => explain_git(args, &mut risk, &mut warnings),
        "cargo" => explain_cargo(args, &mut risk, &mut warnings),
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
            });
            if mutating_http {
                warnings.push(format!("Sends HTTP data/mutation request via `{bin}`."));
            }
            format!("Make network HTTP request with `{bin}` ({rest_str})")
        }
        "kubectl" | "helm" | "terraform" | "docker" => {
            let sub = args.first().copied().unwrap_or("");
            if matches!(sub, "delete" | "destroy" | "apply" | "uninstall" | "rm" | "rmi" | "prune") {
                risk = CommandRisk::High;
                warnings.push(format!("Mutates or destroys infrastructure state (`{bin} {sub}`)."));
            } else if matches!(sub, "exec" | "run") {
                risk = risk.max(CommandRisk::Medium);
            }
            format!("Run infrastructure command `{bin} {rest_str}`")
        }
        "sed" | "perl" => {
            if args.iter().any(|a| a.starts_with("-i")) {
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

    if via_sudo {
        desc = format!("As root (`sudo`): {desc}");
    }
    if !redirect_note.is_empty() {
        desc.push_str(&redirect_note);
    }
    (desc, risk, warnings)
}

fn explain_git(args: &[&str], risk: &mut CommandRisk, warnings: &mut Vec<String>) -> String {
    let sub = args.first().copied().unwrap_or("");
    let rest = if args.len() > 1 { args[1..].join(" ") } else { String::new() };
    match sub {
        "status" | "diff" | "log" | "show" | "branch" | "rev-parse" => {
            format!("Inspect Git repository (`git {sub}`{})", if rest.is_empty() { String::new() } else { format!(" {rest}") })
        }
        "add" | "commit" | "stash" | "checkout" | "switch" | "merge" | "rebase" | "cherry-pick" => {
            *risk = (*risk).max(CommandRisk::Medium);
            if matches!(sub, "rebase" | "checkout") && args.iter().any(|a| *a == "--force" || *a == "-f") {
                *risk = CommandRisk::High;
                warnings.push(format!("Forces Git operation (`git {sub}` with `-f/--force`)."));
            }
            format!("Modify Git working tree/history (`git {sub}`{})", if rest.is_empty() { String::new() } else { format!(" {rest}") })
        }
        "reset" => {
            if args.contains(&"--hard") {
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
            let forced = args.iter().any(|a| *a == "--force" || *a == "-f" || *a == "--force-with-lease");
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
}
