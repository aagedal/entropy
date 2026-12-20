//! Terminal Program Resume Protocol (OSC 7577) integration.
//!
//! When launched inside a terminal emulator that sets `OSC7577_TOKEN`, Entropy emits OSC 7577
//! sequences so the terminal can automatically reopen the active session after a restart or crash,
//! preserving workspace path, session ID, profile, mode, and sandbox flags.
//!
//! `OSC7577_TOKEN` is stripped from child tool processes (`LocalShellRunner` / `SandboxedShellRunner`)
//! so untrusted commands cannot forge terminal resume commands.

use std::io::{self, IsTerminal as _, Write as _};
use std::path::Path;

use entropy::SandboxMode;

/// Tracks the active terminal OSC 7577 resume token and last emitted command.
#[derive(Debug, Default)]
pub struct Osc7577Resume {
    token: Option<String>,
    last_command: Option<String>,
}

impl Osc7577Resume {
    /// Captures `OSC7577_TOKEN` from the environment if present and stdout is a TTY.
    pub fn from_env() -> Self {
        if !io::stdout().is_terminal() {
            return Self::default();
        }
        let token = std::env::var("OSC7577_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.chars().any(|c| c.is_control() || c == ';'));
        Self {
            token,
            last_command: None,
        }
    }

    pub fn is_active(&self) -> bool {
        self.token.is_some()
    }

    /// Emits an OSC 7577 update if the resume command changed since the last emission.
    pub fn update(&mut self, command: String) {
        let Some(ref token) = self.token else {
            return;
        };
        if self.last_command.as_deref() == Some(command.as_str()) {
            return;
        }
        let seq = format_osc7577(token, &command);
        let mut out = io::stdout();
        let _ = out.write_all(seq.as_bytes());
        let _ = out.flush();
        self.last_command = Some(command);
    }

    /// Clears the terminal's resume state on clean exit so a deliberate quit is not auto-reopened.
    pub fn clear(&mut self) {
        let Some(ref token) = self.token else {
            return;
        };
        if self.last_command.take().is_none() {
            return;
        }
        let seq = format_osc7577(token, "");
        let mut out = io::stdout();
        let _ = out.write_all(seq.as_bytes());
        let _ = out.flush();
    }
}

/// Formats an OSC 7577 Program Resume Protocol escape sequence (`ESC ] 7577 ; <token> ; <cmd> BEL`).
pub fn format_osc7577(token: &str, command: &str) -> String {
    let clean_cmd: String = command
        .chars()
        .filter(|&c| !c.is_control())
        .collect();
    format!("\x1b]7577;{token};{clean_cmd}\x07")
}

/// Builds a shell-safe `entropy --session ...` resume command for the active TUI session.
#[allow(clippy::too_many_arguments)]
pub fn build_resume_command(
    session_id: &str,
    workspace_root: &Path,
    chats_dir: Option<&Path>,
    profile: Option<&str>,
    plan_mode: bool,
    minimal_context: bool,
    sandbox: SandboxMode,
    persistent_shell: bool,
) -> String {
    let mut parts: Vec<String> = vec!["entropy".into()];
    if !session_id.trim().is_empty() {
        parts.push(format!("--session={}", shell_quote(session_id)));
    }
    if let Some(dir) = chats_dir {
        parts.push(format!("--chats-dir={}", shell_quote(&dir.to_string_lossy())));
    }
    if let Some(p) = profile.map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(format!("--profile={}", shell_quote(p)));
    }
    if plan_mode {
        parts.push("--plan".into());
    } else if minimal_context {
        parts.push("--minimal".into());
    }
    if sandbox.is_enabled() {
        parts.push(format!("--sandbox={}", sandbox.config_value()));
    }
    if persistent_shell {
        parts.push("--persistent-shell".into());
    }
    let ws = workspace_root.to_string_lossy();
    if ws.starts_with('-') {
        parts.push("--".into());
    }
    parts.push(shell_quote(&ws));
    parts.join(" ")
}

#[cfg(any(windows, test))]
fn shell_quote_windows(raw: &str) -> String {
    if !raw.is_empty()
        && raw.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '/' | '\\' | '.' | '-' | '_' | ':')
        })
    {
        raw.to_string()
    } else {
        // Neutralize embedded `"` alongside cmd.exe/PowerShell expansion characters (`%`, `!`, `$`,
        // `` ` ``) because neither `cmd.exe` nor PowerShell treats `\"` as an escaped quote inside
        // double-quoted strings; double trailing backslashes so Win32 `CommandLineToArgvW` does
        // not treat a trailing `\` as escaping the closing `"`.
        let mut out = String::with_capacity(raw.len() + 2);
        out.push('"');
        for ch in raw.chars() {
            match ch {
                '"' | '%' | '!' | '$' | '`' | '\r' | '\n' | '\0' => out.push('_'),
                other => out.push(other),
            }
        }
        let trailing_bs = out.bytes().skip(1).rev().take_while(|&b| b == b'\\').count();
        for _ in 0..trailing_bs {
            out.push('\\');
        }
        out.push('"');
        out
    }
}

fn shell_quote(raw: &str) -> String {
    #[cfg(windows)]
    {
        shell_quote_windows(raw)
    }
    #[cfg(not(windows))]
    {
        if !raw.is_empty()
            && raw
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':'))
        {
            raw.to_string()
        } else {
            format!("'{}'", raw.replace('\'', "'\\''"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_osc7577_sequence_and_strips_controls() {
        let seq = format_osc7577("tok123", "entropy --session abc\x1b[31m /tmp/repo");
        assert_eq!(seq, "\x1b]7577;tok123;entropy --session abc[31m /tmp/repo\x07");
        let clear = format_osc7577("tok123", "");
        assert_eq!(clear, "\x1b]7577;tok123;\x07");
    }

    #[test]
    fn builds_resume_command_preserving_session_and_flags() {
        let cmd = build_resume_command(
            "chat-42",
            Path::new("/Users/dev/my repo"),
            None,
            Some("claude"),
            true,
            false,
            SandboxMode::Workspace,
            true,
        );
        #[cfg(not(windows))]
        assert_eq!(
            cmd,
            "entropy --session=chat-42 --profile=claude --plan --sandbox=workspace --persistent-shell '/Users/dev/my repo'"
        );
        #[cfg(windows)]
        assert_eq!(
            cmd,
            "entropy --session=chat-42 --profile=claude --plan --sandbox=workspace --persistent-shell \"/Users/dev/my repo\""
        );

        let minimal_cmd = build_resume_command(
            "chat-43",
            Path::new("/tmp/repo"),
            None,
            None,
            false,
            true,
            SandboxMode::Workspace,
            false,
        );
        assert!(
            minimal_cmd.contains("--minimal") && !minimal_cmd.contains("--plan"),
            "{minimal_cmd}"
        );

        // Leading `-` profile and chats-dir values stay bound via `=` so clap never treats them as flags.
        let dash_cmd = build_resume_command(
            "chat-1",
            Path::new("-ws"),
            Some(Path::new("-chats")),
            Some("-local"),
            false,
            false,
            SandboxMode::Off,
            false,
        );
        assert!(dash_cmd.contains("--profile=-local"), "{dash_cmd}");
        assert!(dash_cmd.contains("--chats-dir=-chats"), "{dash_cmd}");
        assert!(dash_cmd.ends_with("-- -ws"), "{dash_cmd}");

        // Windows quoting must neutralize embedded `"` instead of emitting `\"` (which breaks out in cmd.exe/PowerShell).
        for evil in [r#"foo"&calc.exe&""#, r#"foo";calc.exe;""#] {
            let quoted = shell_quote_windows(evil);
            assert!(quoted.starts_with('"') && quoted.ends_with('"'), "{quoted}");
            assert!(
                !quoted[1..quoted.len() - 1].contains('"'),
                "embedded quote must be neutralized in Windows shell_quote: {quoted}"
            );
        }
        assert_eq!(shell_quote_windows(r"C:\my dir\"), r#""C:\my dir\\""#);
    }
}
