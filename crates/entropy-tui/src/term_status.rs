//! Terminal attention signals for the interactive TUI (`[terminal]` in `config.toml`).
//!
//! Reports turn status to the hosting terminal so users can leave Entropy in a background tab:
//!
//! - **`OSC 7501` program status** (`ESC ] 7501 ; state=<s>[:kind=<k>]:app=entropy[:msg=<b64>] ESC \`):
//!   `working`, `blocked` (`kind=permission|question`), `done`, `error`, `idle`, and `clear` on exit.
//!   Skipped inside tmux, which drops the sequence.
//! - **`OSC 9;4` progress**: indeterminate while a turn runs, paused while waiting on the user,
//!   error after a failed turn, cleared when idle, on `$EDITOR` suspend, and on exit/panic.
//! - **Desktop notifications** (`OSC 9`, `OSC 777;notify`, or `BEL`) when a turn finishes or an
//!   approval / `ask_user` question becomes pending while the terminal is unfocused, including
//!   parked background threads.
//! - **Window title** (`OSC 2`) reflecting status + project name, saved/restored with the XTWINOPS
//!   title stack (`CSI 22;0 t` / `CSI 23;0 t`).
//!
//! Every sequence is formatted by a pure function so it can be unit-tested; [`Tracker`] only emits
//! on transitions and records what it emitted in process-wide flags so [`emergency_reset`] can undo
//! it from the panic hook and terminal teardown paths.

use std::collections::HashMap;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use base64::Engine as _;
use entropy::{TerminalConfig, TerminalNotifications};

/// Why Entropy is waiting on the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitKind {
    /// Tool approval prompt.
    Permission,
    /// `ask_user` clarification card.
    Question,
}

/// Live activity of one thread, derived from app state each frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Working,
    Waiting(WaitKind),
}

/// Reported status of the foreground thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Idle,
    Working,
    Waiting(WaitKind),
    /// Turn finished and the user has not looked yet.
    Done,
    /// Turn failed and the user has not looked yet.
    Failed,
}

/// Concrete desktop notification transport (after resolving `auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotifyMethod {
    Osc9,
    Osc777,
    Bell,
    Off,
}

/// Effective, environment-resolved signal settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Signals {
    pub notify: NotifyMethod,
    pub title: bool,
    pub progress: bool,
    pub program_status: bool,
    pub tmux: bool,
}

impl Signals {
    /// Resolves `[terminal]` config against the environment (`env` is injectable for tests).
    pub fn resolve(
        cfg: &TerminalConfig,
        accessible: bool,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Self {
        let tmux = env("TMUX").is_some_and(|v| !v.is_empty());
        let notify = match cfg.notifications_method() {
            TerminalNotifications::Auto => detect_notify_method(env),
            TerminalNotifications::Osc9 => NotifyMethod::Osc9,
            TerminalNotifications::Osc777 => NotifyMethod::Osc777,
            TerminalNotifications::Bell => NotifyMethod::Bell,
            TerminalNotifications::Off => NotifyMethod::Off,
        };
        // An explicit `progress = true` wins; the default skips terminals known to misrender it.
        let progress = match cfg.progress {
            Some(on) => on,
            None => !accessible && progress_supported(env),
        };
        Self {
            notify,
            title: cfg.title_enabled(accessible),
            progress,
            // tmux drops OSC 7501 (tmux#5713), so don't bother emitting it there.
            program_status: cfg.program_status_enabled() && !tmux,
            tmux,
        }
    }
}

/// Picks a notification transport from terminal-identifying environment variables, falling back
/// to the bell. Also checks variables inherited through tmux (`TERM_PROGRAM=tmux`).
pub fn detect_notify_method(env: &dyn Fn(&str) -> Option<String>) -> NotifyMethod {
    let term_program = env("TERM_PROGRAM").unwrap_or_default();
    let term = env("TERM").unwrap_or_default();
    let has = |name: &str| env(name).is_some_and(|v| !v.is_empty());
    match term_program.as_str() {
        "iTerm.app" | "WezTerm" | "ghostty" => return NotifyMethod::Osc9,
        _ => {}
    }
    if term.contains("kitty")
        || has("KITTY_WINDOW_ID")
        || has("GHOSTTY_RESOURCES_DIR")
        || has("ITERM_SESSION_ID")
        || has("WEZTERM_PANE")
    {
        return NotifyMethod::Osc9;
    }
    if term.starts_with("foot") || term.contains("rxvt") {
        return NotifyMethod::Osc777;
    }
    NotifyMethod::Bell
}

/// iTerm2 before 3.6 shows `OSC 9;4` progress as a notification popup, so skip it there.
fn progress_supported(env: &dyn Fn(&str) -> Option<String>) -> bool {
    if env("TERM_PROGRAM").as_deref() != Some("iTerm.app") {
        return true;
    }
    let version = env("TERM_PROGRAM_VERSION").unwrap_or_default();
    let mut parts = version.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let major = parts.next().unwrap_or(0);
    let minor = parts.next().unwrap_or(0);
    (major, minor) >= (3, 6)
}

// ---------------------------------------------------------------------------------------------
// Pure sequence formatting
// ---------------------------------------------------------------------------------------------

/// XTWINOPS: push the current window title onto the terminal's title stack.
pub const TITLE_PUSH: &str = "\x1b[22;0t";
/// XTWINOPS: pop the saved window title.
pub const TITLE_POP: &str = "\x1b[23;0t";
/// `OSC 9;4` progress removal.
pub const PROGRESS_CLEAR: &str = "\x1b]9;4;0;0\x07";

/// Strips control/escape sequences, collapses to one line, and truncates to `max_chars`.
pub fn clean_text(raw: &str, max_chars: usize) -> String {
    let clean = crate::ui::format::sanitize_terminal_text(&raw.replace(['\n', '\r'], " "));
    let collapsed: String = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let mut out: String = collapsed
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    out.push('…');
    out
}

/// `OSC 2` window title (sanitized).
pub fn format_title(title: &str) -> String {
    format!("\x1b]2;{}\x07", clean_text(title, 120))
}

/// Status-decorated window title, e.g. `● entropy — my-repo`.
pub fn status_title(status: Status, project: &str) -> String {
    let glyph = match status {
        Status::Working => "● ",
        Status::Waiting(_) => "? ",
        Status::Done => "✓ ",
        Status::Failed => "✗ ",
        Status::Idle => "",
    };
    let project = project.trim();
    if project.is_empty() {
        format!("{glyph}entropy")
    } else {
        format!("{glyph}entropy — {project}")
    }
}

/// `OSC 9;4` progress for `status` (`3` indeterminate, `4` paused, `2` error, `0` clear).
pub fn format_progress(status: Status) -> &'static str {
    match status {
        Status::Working => "\x1b]9;4;3;0\x07",
        Status::Waiting(_) => "\x1b]9;4;4;100\x07",
        Status::Failed => "\x1b]9;4;2;100\x07",
        Status::Idle | Status::Done => PROGRESS_CLEAR,
    }
}

/// `OSC 7501` program status report. `msg` is sanitized and base64-encoded per the proposal.
pub fn format_program_status(status: Status, msg: Option<&str>) -> String {
    let state = match status {
        Status::Idle => "state=idle",
        Status::Working => "state=working",
        Status::Waiting(WaitKind::Permission) => "state=blocked:kind=permission",
        Status::Waiting(WaitKind::Question) => "state=blocked:kind=question",
        Status::Done => "state=done",
        Status::Failed => "state=error",
    };
    let mut seq = format!("\x1b]7501;{state}:app=entropy");
    if let Some(msg) = msg.map(|m| clean_text(m, 200)).filter(|m| !m.is_empty()) {
        seq.push_str(":msg=");
        seq.push_str(&base64::engine::general_purpose::STANDARD.encode(msg.as_bytes()));
    }
    seq.push_str("\x1b\\");
    seq
}

/// `OSC 7501` clear: drops every status this program reported.
pub fn format_program_status_clear() -> &'static str {
    "\x1b]7501;state=clear\x1b\\"
}

/// Desktop notification sequence for `method` (empty for [`NotifyMethod::Off`]).
pub fn format_notification(method: NotifyMethod, title: &str, body: &str) -> String {
    match method {
        NotifyMethod::Off => String::new(),
        NotifyMethod::Bell => "\x07".into(),
        NotifyMethod::Osc9 => {
            // `OSC 9 ; 4 ; …` is progress, so a body that starts with digits and `;` would be
            // misread; the title prefix guarantees it never does.
            let title = clean_text(title, 60);
            let body = clean_text(body, 160);
            let text = if title.is_empty() {
                body
            } else {
                format!("{title}: {body}")
            };
            let text = if text.starts_with(|c: char| c.is_ascii_digit()) {
                format!("Entropy: {text}")
            } else {
                text
            };
            format!("\x1b]9;{text}\x07")
        }
        NotifyMethod::Osc777 => {
            // `;` separates OSC 777 fields.
            let title = clean_text(title, 60).replace(';', ",");
            let body = clean_text(body, 160).replace(';', ",");
            format!("\x1b]777;notify;{title};{body}\x07")
        }
    }
}

/// Wraps `seq` in tmux DCS passthrough (needs `set -g allow-passthrough on` in tmux ≥ 3.3).
pub fn tmux_wrap(seq: &str) -> String {
    format!("\x1bPtmux;{}\x1b\\", seq.replace('\x1b', "\x1b\x1b"))
}

/// Sequences that undo every signal flagged as active.
pub fn format_reset(progress: bool, program_status: bool, title: bool, tmux: bool) -> String {
    let mut out = String::new();
    if progress {
        if tmux {
            out.push_str(&tmux_wrap(PROGRESS_CLEAR));
        } else {
            out.push_str(PROGRESS_CLEAR);
        }
    }
    if program_status {
        out.push_str(format_program_status_clear());
    }
    if title {
        // Blank first so terminals without a title stack fall back to their default title.
        out.push_str("\x1b]2;\x07");
        out.push_str(TITLE_POP);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Process-wide "what did we emit" flags for teardown / panic / suspend paths
// ---------------------------------------------------------------------------------------------

static PROGRESS_ACTIVE: AtomicBool = AtomicBool::new(false);
static STATUS_ACTIVE: AtomicBool = AtomicBool::new(false);
static TITLE_ACTIVE: AtomicBool = AtomicBool::new(false);
static IN_TMUX: AtomicBool = AtomicBool::new(false);
/// Set when progress was cleared behind the tracker's back (e.g. `$EDITOR` suspend).
static RESYNC: AtomicBool = AtomicBool::new(false);

/// Undoes every emitted signal (progress, program status, title). Safe to call repeatedly and
/// from the panic hook; writes nothing when no signal is active.
pub fn emergency_reset<W: Write + ?Sized>(out: &mut W) {
    let seq = format_reset(
        PROGRESS_ACTIVE.swap(false, Ordering::SeqCst),
        STATUS_ACTIVE.swap(false, Ordering::SeqCst),
        TITLE_ACTIVE.swap(false, Ordering::SeqCst),
        IN_TMUX.load(Ordering::SeqCst),
    );
    if !seq.is_empty() {
        let _ = out.write_all(seq.as_bytes());
        let _ = out.flush();
    }
}

/// Clears progress before handing the terminal to an external program (`$EDITOR`); the tracker
/// re-emits the current progress and title on its next update.
pub fn suspend_reset<W: Write + ?Sized>(out: &mut W) {
    if PROGRESS_ACTIVE.swap(false, Ordering::SeqCst) {
        let seq = format_reset(true, false, false, IN_TMUX.load(Ordering::SeqCst));
        let _ = out.write_all(seq.as_bytes());
        let _ = out.flush();
    }
    RESYNC.store(true, Ordering::SeqCst);
}

// ---------------------------------------------------------------------------------------------
// Transition tracker
// ---------------------------------------------------------------------------------------------

/// One parked background thread.
#[derive(Debug, Clone)]
pub struct ThreadSnapshot<'a> {
    pub id: &'a str,
    pub title: &'a str,
    pub phase: Phase,
    pub failed: bool,
}

/// App state relevant to attention signals, captured once per event-loop iteration.
#[derive(Debug, Clone)]
pub struct Snapshot<'a> {
    pub project: &'a str,
    pub chat_id: &'a str,
    pub chat_title: &'a str,
    pub phase: Phase,
    pub last_turn_failed: bool,
    pub focused: bool,
    pub accessible: bool,
    pub config: &'a TerminalConfig,
    pub background: Vec<ThreadSnapshot<'a>>,
}

/// Captures the attention-relevant parts of `state` (foreground + parked background threads).
pub fn snapshot(state: &crate::state::AppState, focused: bool) -> Snapshot<'_> {
    use crate::state::ThreadStatus;
    let phase = if state.pending_question.is_some() {
        Phase::Waiting(WaitKind::Question)
    } else if state.pending_approval.is_some() {
        Phase::Waiting(WaitKind::Permission)
    } else if state.busy {
        Phase::Working
    } else {
        Phase::Idle
    };
    let background = state
        .background_threads
        .iter()
        .map(|(id, bg)| ThreadSnapshot {
            id,
            title: &bg.chat.title,
            phase: match bg.status() {
                ThreadStatus::AskingInput if bg.pending_question.is_some() => {
                    Phase::Waiting(WaitKind::Question)
                }
                ThreadStatus::AskingInput => Phase::Waiting(WaitKind::Permission),
                ThreadStatus::Working => Phase::Working,
                ThreadStatus::Idle => Phase::Idle,
            },
            failed: bg.last_error.is_some(),
        })
        .collect();
    Snapshot {
        project: &state.project_name,
        chat_id: &state.chat.id,
        chat_title: &state.chat.title,
        phase,
        last_turn_failed: state.last_turn_failed,
        focused,
        accessible: state.accessible_mode,
        config: &state.config.terminal,
        background,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    Waiting(WaitKind),
    Finished,
    Failed,
}

fn event_body(thread: &str, event: Event) -> String {
    let thread = thread.trim();
    let thread = if thread.is_empty() { "Thread" } else { thread };
    let what = match event {
        Event::Waiting(WaitKind::Permission) => "approval needed",
        Event::Waiting(WaitKind::Question) => "question waiting for your answer",
        Event::Finished => "turn finished",
        Event::Failed => "turn failed",
    };
    format!("{thread}: {what}")
}

/// Attention event implied by a phase transition (`None` when nothing user-relevant happened).
fn transition_event(prev: Phase, next: Phase, failed: bool) -> Option<Event> {
    match (prev, next) {
        (Phase::Waiting(_), Phase::Waiting(_)) => None,
        (_, Phase::Waiting(kind)) => Some(Event::Waiting(kind)),
        (Phase::Working | Phase::Waiting(_), Phase::Idle) => Some(if failed {
            Event::Failed
        } else {
            Event::Finished
        }),
        _ => None,
    }
}

/// Emits terminal signals only on transitions.
#[derive(Debug)]
pub struct Tracker {
    env: fn(&str) -> Option<String>,
    config_key: Option<(TerminalConfig, bool)>,
    signals: Signals,
    fg_chat: Option<String>,
    fg_phase: Phase,
    status: Status,
    seen: bool,
    emitted_status: Status,
    emitted_progress: &'static str,
    emitted_title: Option<(Status, String)>,
    title_pushed: bool,
    background: HashMap<String, Phase>,
}

fn real_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

impl Default for Tracker {
    fn default() -> Self {
        Self::with_env(real_env)
    }
}

impl Tracker {
    /// Tracker with an injectable environment lookup (tests).
    pub fn with_env(env: fn(&str) -> Option<String>) -> Self {
        Self {
            env,
            config_key: None,
            signals: Signals {
                notify: NotifyMethod::Off,
                title: false,
                progress: false,
                program_status: false,
                tmux: false,
            },
            fg_chat: None,
            fg_phase: Phase::Idle,
            status: Status::Idle,
            seen: false,
            // Nothing is reported at startup until something actually happens.
            emitted_status: Status::Idle,
            emitted_progress: PROGRESS_CLEAR,
            emitted_title: None,
            title_pushed: false,
            background: HashMap::new(),
        }
    }

    /// Marks a finished/failed turn as seen (focus regained or a key was pressed).
    pub fn mark_seen(&mut self) {
        self.seen = true;
    }

    /// Computes the escape sequences implied by `snap` and records them as emitted.
    pub fn update(&mut self, snap: &Snapshot<'_>) -> String {
        let mut out = String::new();

        // (Re)resolve settings when config or accessibility changes; undo disabled signals.
        let key_changed = self
            .config_key
            .as_ref()
            .is_none_or(|(cfg, acc)| cfg != snap.config || *acc != snap.accessible);
        if key_changed {
            let next = Signals::resolve(snap.config, snap.accessible, &self.env);
            let undo_progress =
                self.signals.progress && !next.progress && self.emitted_progress != PROGRESS_CLEAR;
            let undo_status = self.signals.program_status
                && !next.program_status
                && self.emitted_status != Status::Idle;
            let undo_title = self.signals.title && !next.title && self.title_pushed;
            out.push_str(&format_reset(
                undo_progress,
                undo_status,
                undo_title,
                self.signals.tmux,
            ));
            if undo_progress {
                self.emitted_progress = PROGRESS_CLEAR;
                PROGRESS_ACTIVE.store(false, Ordering::SeqCst);
            }
            if undo_status {
                self.emitted_status = Status::Idle;
                STATUS_ACTIVE.store(false, Ordering::SeqCst);
            }
            if undo_title {
                self.title_pushed = false;
                self.emitted_title = None;
                TITLE_ACTIVE.store(false, Ordering::SeqCst);
            }
            IN_TMUX.store(next.tmux, Ordering::SeqCst);
            self.signals = next;
            self.config_key = Some((snap.config.clone(), snap.accessible));
        }
        if RESYNC.swap(false, Ordering::SeqCst) {
            self.emitted_progress = PROGRESS_CLEAR;
            self.emitted_title = None;
        }

        // Foreground status + attention events.
        let mut events: Vec<(String, Event)> = Vec::new();
        let same_chat = self.fg_chat.as_deref() == Some(snap.chat_id);
        let prev_phase = if same_chat {
            self.fg_phase
        } else {
            self.fg_chat = Some(snap.chat_id.to_string());
            self.status = Status::Idle;
            snap.phase
        };
        let fg_event = transition_event(prev_phase, snap.phase, snap.last_turn_failed);
        self.status = match (snap.phase, fg_event) {
            (Phase::Working, _) => Status::Working,
            (Phase::Waiting(kind), _) => Status::Waiting(kind),
            (Phase::Idle, Some(Event::Failed)) => Status::Failed,
            (Phase::Idle, Some(_)) => Status::Done,
            // A finished/failed turn stays reported until the user has seen it.
            (Phase::Idle, None) => match self.status {
                Status::Done | Status::Failed if !self.seen => self.status,
                _ => Status::Idle,
            },
        };
        self.seen = false;
        self.fg_phase = snap.phase;
        if let Some(ev) = fg_event {
            events.push((snap.chat_title.to_string(), ev));
        }

        // Background threads: first sighting (e.g. just parked) is silent.
        if snap.background.is_empty() {
            self.background.clear();
        } else {
            self.background
                .retain(|id, _| snap.background.iter().any(|t| t.id == id.as_str()));
            for t in &snap.background {
                if let Some(prev) = self.background.insert(t.id.to_string(), t.phase)
                    && let Some(ev) = transition_event(prev, t.phase, t.failed)
                {
                    events.push((t.title.to_string(), ev));
                }
            }
        }

        // Program status (OSC 7501).
        if self.signals.program_status && self.status != self.emitted_status {
            let msg = match self.status {
                Status::Waiting(kind) => Some(event_body(snap.chat_title, Event::Waiting(kind))),
                Status::Failed => Some(event_body(snap.chat_title, Event::Failed)),
                _ => None,
            };
            out.push_str(&format_program_status(self.status, msg.as_deref()));
            self.emitted_status = self.status;
            STATUS_ACTIVE.store(true, Ordering::SeqCst);
        }

        // Progress (OSC 9;4).
        if self.signals.progress {
            let progress = format_progress(self.status);
            if progress != self.emitted_progress {
                if self.signals.tmux {
                    out.push_str(&tmux_wrap(progress));
                } else {
                    out.push_str(progress);
                }
                self.emitted_progress = progress;
                PROGRESS_ACTIVE.store(progress != PROGRESS_CLEAR, Ordering::SeqCst);
            }
        }

        // Window title (OSC 2).
        if self.signals.title {
            let stale = self
                .emitted_title
                .as_ref()
                .is_none_or(|(st, proj)| *st != self.status || proj != snap.project);
            if stale {
                if !self.title_pushed {
                    out.push_str(TITLE_PUSH);
                    self.title_pushed = true;
                }
                out.push_str(&format_title(&status_title(self.status, snap.project)));
                self.emitted_title = Some((self.status, snap.project.to_string()));
                TITLE_ACTIVE.store(true, Ordering::SeqCst);
            }
        }

        // Desktop notification (only while unfocused; coalesced to one per update).
        if !snap.focused && self.signals.notify != NotifyMethod::Off && !events.is_empty() {
            let title = if snap.project.trim().is_empty() {
                "Entropy".to_string()
            } else {
                format!("Entropy — {}", snap.project.trim())
            };
            let body = match events.as_slice() {
                [(thread, ev)] => event_body(thread, *ev),
                many => format!("{} threads need your attention", many.len()),
            };
            let seq = format_notification(self.signals.notify, &title, &body);
            if self.signals.tmux && self.signals.notify != NotifyMethod::Bell {
                out.push_str(&tmux_wrap(&seq));
            } else {
                out.push_str(&seq);
            }
        }

        out
    }

    /// Writes [`Tracker::update`]'s output to `out` (no-op when nothing changed).
    pub fn emit<W: Write + ?Sized>(&mut self, out: &mut W, snap: &Snapshot<'_>) -> io::Result<()> {
        let seq = self.update(snap);
        if seq.is_empty() {
            return Ok(());
        }
        out.write_all(seq.as_bytes())?;
        out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_from(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn ghostty_env(name: &str) -> Option<String> {
        (name == "TERM_PROGRAM").then(|| "ghostty".to_string())
    }

    fn snap<'a>(cfg: &'a TerminalConfig, phase: Phase, focused: bool) -> Snapshot<'a> {
        Snapshot {
            project: "my-repo",
            chat_id: "chat-1",
            chat_title: "Fix login",
            phase,
            last_turn_failed: false,
            focused,
            accessible: false,
            config: cfg,
            background: Vec::new(),
        }
    }

    #[test]
    fn formats_program_status_reports() {
        assert_eq!(
            format_program_status(Status::Working, None),
            "\x1b]7501;state=working:app=entropy\x1b\\"
        );
        assert_eq!(
            format_program_status(Status::Waiting(WaitKind::Permission), Some("ok")),
            "\x1b]7501;state=blocked:kind=permission:app=entropy:msg=b2s=\x1b\\"
        );
        assert_eq!(
            format_program_status(Status::Waiting(WaitKind::Question), None),
            "\x1b]7501;state=blocked:kind=question:app=entropy\x1b\\"
        );
        assert_eq!(
            format_program_status(Status::Done, None),
            "\x1b]7501;state=done:app=entropy\x1b\\"
        );
        assert_eq!(
            format_program_status(Status::Failed, Some("\x1b[31m")),
            "\x1b]7501;state=error:app=entropy\x1b\\",
            "control-only messages are dropped"
        );
        assert_eq!(format_program_status_clear(), "\x1b]7501;state=clear\x1b\\");
    }

    #[test]
    fn formats_progress_title_and_notifications() {
        assert_eq!(format_progress(Status::Working), "\x1b]9;4;3;0\x07");
        assert_eq!(
            format_progress(Status::Waiting(WaitKind::Question)),
            "\x1b]9;4;4;100\x07"
        );
        assert_eq!(format_progress(Status::Failed), "\x1b]9;4;2;100\x07");
        assert_eq!(format_progress(Status::Done), PROGRESS_CLEAR);

        assert_eq!(status_title(Status::Working, "repo"), "● entropy — repo");
        assert_eq!(
            status_title(Status::Waiting(WaitKind::Permission), "repo"),
            "? entropy — repo"
        );
        assert_eq!(status_title(Status::Idle, " "), "entropy");
        assert_eq!(format_title("a\x07b\x1b]0;evil\x07c"), "\x1b]2;abc\x07");

        assert_eq!(
            format_notification(NotifyMethod::Osc9, "Entropy — r", "t: turn finished"),
            "\x1b]9;Entropy — r: t: turn finished\x07"
        );
        assert_eq!(
            format_notification(NotifyMethod::Osc9, "", "4;3 hi"),
            "\x1b]9;Entropy: 4;3 hi\x07",
            "OSC 9 text must never look like an OSC 9;4 progress command"
        );
        assert_eq!(
            format_notification(NotifyMethod::Osc777, "a;b", "c\nd;e\x1b[1m"),
            "\x1b]777;notify;a,b;c d,e\x07"
        );
        assert_eq!(format_notification(NotifyMethod::Bell, "x", "y"), "\x07");
        assert_eq!(format_notification(NotifyMethod::Off, "x", "y"), "");
        let long = "x".repeat(500);
        assert!(
            format_notification(NotifyMethod::Osc9, "", &long)
                .chars()
                .count()
                < 200
        );
    }

    #[test]
    fn tmux_wrap_and_reset_sequences() {
        assert_eq!(
            tmux_wrap("\x1b]9;4;0;0\x07"),
            "\x1bPtmux;\x1b\x1b]9;4;0;0\x07\x1b\\"
        );
        assert_eq!(format_reset(false, false, false, false), "");
        assert_eq!(
            format_reset(true, true, true, false),
            format!("{PROGRESS_CLEAR}\x1b]7501;state=clear\x1b\\\x1b]2;\x07{TITLE_POP}")
        );
        assert!(format_reset(true, false, false, true).starts_with("\x1bPtmux;"));
    }

    #[test]
    fn detects_notification_method_from_environment() {
        assert_eq!(
            detect_notify_method(&env_from(&[("TERM_PROGRAM", "iTerm.app")])),
            NotifyMethod::Osc9
        );
        assert_eq!(
            detect_notify_method(&env_from(&[("TERM", "xterm-kitty")])),
            NotifyMethod::Osc9
        );
        assert_eq!(
            detect_notify_method(&env_from(&[
                ("TERM_PROGRAM", "tmux"),
                ("GHOSTTY_RESOURCES_DIR", "/x")
            ])),
            NotifyMethod::Osc9
        );
        assert_eq!(
            detect_notify_method(&env_from(&[("TERM", "foot")])),
            NotifyMethod::Osc777
        );
        assert_eq!(
            detect_notify_method(&env_from(&[("TERM_PROGRAM", "Apple_Terminal")])),
            NotifyMethod::Bell
        );
        assert_eq!(detect_notify_method(&no_env), NotifyMethod::Bell);
    }

    #[test]
    fn resolves_signals_respecting_accessibility_tmux_and_old_iterm() {
        let cfg = TerminalConfig::default();
        let s = Signals::resolve(&cfg, false, &no_env);
        assert!(s.title && s.progress && s.program_status && !s.tmux);
        assert_eq!(s.notify, NotifyMethod::Bell);

        let acc = Signals::resolve(&cfg, true, &no_env);
        assert!(!acc.title && !acc.progress && acc.program_status);

        let tmux = Signals::resolve(&cfg, false, &env_from(&[("TMUX", "/tmp/tmux-1/default")]));
        assert!(tmux.tmux && !tmux.program_status);

        let old_iterm = env_from(&[
            ("TERM_PROGRAM", "iTerm.app"),
            ("TERM_PROGRAM_VERSION", "3.5.4"),
        ]);
        assert!(!Signals::resolve(&cfg, false, &old_iterm).progress);
        let new_iterm = env_from(&[
            ("TERM_PROGRAM", "iTerm.app"),
            ("TERM_PROGRAM_VERSION", "3.6.1"),
        ]);
        assert!(Signals::resolve(&cfg, false, &new_iterm).progress);

        let off = TerminalConfig {
            notifications: Some("off".into()),
            title: Some(false),
            progress: Some(false),
            program_status: Some(false),
        };
        let s = Signals::resolve(&off, false, &no_env);
        assert_eq!(s.notify, NotifyMethod::Off);
        assert!(!s.title && !s.progress && !s.program_status);
    }

    #[test]
    fn tracker_emits_only_on_transitions_and_notifies_when_unfocused() {
        let cfg = TerminalConfig::default();
        let mut t = Tracker::with_env(ghostty_env);

        // Startup: only the title is set (pushed first), no status/progress noise.
        let out = t.update(&snap(&cfg, Phase::Idle, true));
        assert_eq!(out, format!("{TITLE_PUSH}\x1b]2;entropy — my-repo\x07"));
        assert_eq!(t.update(&snap(&cfg, Phase::Idle, true)), "");

        let out = t.update(&snap(&cfg, Phase::Working, true));
        assert!(out.contains("state=working"), "{out:?}");
        assert!(out.contains("\x1b]9;4;3;0\x07"), "{out:?}");
        assert!(out.contains("● entropy — my-repo"), "{out:?}");
        assert!(!out.contains(TITLE_PUSH), "title is pushed only once");
        assert_eq!(t.update(&snap(&cfg, Phase::Working, true)), "", "no repeat");

        // Approval pending while unfocused → blocked + paused + notification.
        let out = t.update(&snap(&cfg, Phase::Waiting(WaitKind::Permission), false));
        assert!(out.contains("state=blocked:kind=permission"), "{out:?}");
        assert!(out.contains("\x1b]9;4;4;100\x07"), "{out:?}");
        assert!(
            out.contains("\x1b]9;Entropy — my-repo: Fix login: approval needed\x07"),
            "{out:?}"
        );

        // Finish while focused → done, progress cleared, no notification.
        let _ = t.update(&snap(&cfg, Phase::Working, true));
        let out = t.update(&snap(&cfg, Phase::Idle, true));
        assert!(out.contains("state=done"), "{out:?}");
        assert!(out.contains(PROGRESS_CLEAR), "{out:?}");
        assert!(out.contains("✓ entropy"), "{out:?}");
        assert!(!out.contains("\x1b]9;Entropy"), "{out:?}");

        // Seen → idle.
        t.mark_seen();
        let out = t.update(&snap(&cfg, Phase::Idle, true));
        assert!(out.contains("state=idle"), "{out:?}");
        assert!(out.contains("\x1b]2;entropy — my-repo\x07"), "{out:?}");
    }

    #[test]
    fn tracker_reports_failures_and_background_threads() {
        let cfg = TerminalConfig {
            notifications: Some("osc777".into()),
            ..TerminalConfig::default()
        };
        let mut t = Tracker::with_env(no_env);
        let _ = t.update(&snap(&cfg, Phase::Working, false));
        let mut s = snap(&cfg, Phase::Idle, false);
        s.last_turn_failed = true;
        let out = t.update(&s);
        assert!(out.contains("state=error"), "{out:?}");
        assert!(out.contains("\x1b]9;4;2;100\x07"), "{out:?}");
        assert!(out.contains("\x1b]777;notify;Entropy — my-repo;Fix login: turn failed\x07"));

        // Background thread first sighting is silent; Working → Idle notifies.
        let mut s = snap(&cfg, Phase::Idle, false);
        s.background = vec![ThreadSnapshot {
            id: "bg",
            title: "Refactor",
            phase: Phase::Working,
            failed: false,
        }];
        assert!(!t.update(&s).contains("777"));
        s.background[0].phase = Phase::Idle;
        let out = t.update(&s);
        assert!(out.contains("Refactor: turn finished"), "{out:?}");

        // Several simultaneous events coalesce into one notification.
        s.background = vec![
            ThreadSnapshot {
                id: "a",
                title: "A",
                phase: Phase::Working,
                failed: false,
            },
            ThreadSnapshot {
                id: "b",
                title: "B",
                phase: Phase::Working,
                failed: false,
            },
        ];
        let _ = t.update(&s);
        s.background[0].phase = Phase::Waiting(WaitKind::Question);
        s.background[1].phase = Phase::Idle;
        let out = t.update(&s);
        assert_eq!(out.matches("\x1b]777;").count(), 1, "{out:?}");
        assert!(out.contains("2 threads need your attention"), "{out:?}");
    }

    #[test]
    fn tracker_switching_chats_is_silent_and_disabling_undoes_signals() {
        let cfg = TerminalConfig::default();
        let mut t = Tracker::with_env(ghostty_env);
        let _ = t.update(&snap(&cfg, Phase::Working, false));
        // Switching to another (idle) chat must not claim the turn finished.
        let mut other = snap(&cfg, Phase::Idle, false);
        other.chat_id = "chat-2";
        let out = t.update(&other);
        assert!(!out.contains("\x1b]9;Entropy"), "{out:?}");
        assert!(out.contains("state=idle"), "{out:?}");

        let _ = t.update(&snap(&cfg, Phase::Working, true));
        let off = TerminalConfig {
            title: Some(false),
            progress: Some(false),
            program_status: Some(false),
            notifications: Some("off".into()),
        };
        let out = t.update(&snap(&off, Phase::Working, false));
        assert_eq!(
            out,
            format!("{PROGRESS_CLEAR}\x1b]7501;state=clear\x1b\\\x1b]2;\x07{TITLE_POP}")
        );
        assert_eq!(t.update(&snap(&off, Phase::Idle, false)), "");
    }
}
