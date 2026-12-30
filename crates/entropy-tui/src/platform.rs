//! OS and terminal platform integration: external `$VISUAL`/`$EDITOR` invocation with
//! fail-safe terminal suspend/restore, dragged-image attachment, and clipboard text/image glue.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use crossterm::event::{
    DisableBracketedPaste, DisableFocusChange, DisableMouseCapture, EnableBracketedPaste,
    EnableFocusChange, KeyboardEnhancementFlags, PopKeyboardEnhancementFlags,
    PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use entropy::{EntropyConfig, ImageAttachment, WorkspaceTrustStore};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::KBD_ENHANCED;
use crate::state::{AppState, TuiEvent};

/// Enables terminal mouse reporting for clicks, scroll wheel, and button-held drags
/// (`?1000h`, `?1002h`, `?1015h`, `?1006h`) without any-event hover tracking (`?1003h`),
/// preventing idle event-loop wakeups when the cursor merely passes over the terminal window.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EnableButtonMouseCapture;

impl crossterm::Command for EnableButtonMouseCapture {
    fn write_ansi(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        f.write_str("\x1b[?1000h\x1b[?1002h\x1b[?1015h\x1b[?1006h")
    }

    #[cfg(windows)]
    fn execute_winapi(&self) -> io::Result<()> {
        crossterm::Command::execute_winapi(&crossterm::event::EnableMouseCapture)
    }

    #[cfg(windows)]
    fn is_ansi_code_supported(&self) -> bool {
        crossterm::Command::is_ansi_code_supported(&crossterm::event::EnableMouseCapture)
    }
}

/// Terminal suspend/restore primitive operations used around external subprocesses (e.g. `$EDITOR`).
pub(crate) trait TerminalSuspendOps {
    fn pop_kbd(&mut self);
    fn disable_raw(&mut self) -> io::Result<()>;
    fn suspend_modes(&mut self, inline_mode: bool) -> io::Result<()>;
    fn enable_raw(&mut self) -> io::Result<()>;
    fn enter_alt(&mut self) -> io::Result<()>;
    fn enable_mouse(&mut self) -> io::Result<()>;
    fn enable_paste(&mut self) -> io::Result<()>;
    fn push_kbd(&mut self) -> io::Result<()>;
    fn clear_terminal(&mut self) -> io::Result<()>;
}

struct CrosstermSuspendOps<'a, W: io::Write>(&'a mut Terminal<CrosstermBackend<W>>);

impl<W: io::Write> TerminalSuspendOps for CrosstermSuspendOps<'_, W> {
    fn pop_kbd(&mut self) {
        let _ = execute!(self.0.backend_mut(), PopKeyboardEnhancementFlags);
    }

    fn disable_raw(&mut self) -> io::Result<()> {
        disable_raw_mode()
    }

    fn suspend_modes(&mut self, inline_mode: bool) -> io::Result<()> {
        crate::term_status::suspend_reset(self.0.backend_mut());
        let _ = execute!(self.0.backend_mut(), DisableFocusChange);
        if inline_mode {
            execute!(self.0.backend_mut(), DisableBracketedPaste)?;
        } else {
            execute!(
                self.0.backend_mut(),
                LeaveAlternateScreen,
                DisableMouseCapture,
                DisableBracketedPaste
            )?;
        }
        self.0.show_cursor()
    }

    fn enable_raw(&mut self) -> io::Result<()> {
        enable_raw_mode()
    }

    fn enter_alt(&mut self) -> io::Result<()> {
        execute!(self.0.backend_mut(), EnterAlternateScreen)
    }

    fn enable_mouse(&mut self) -> io::Result<()> {
        execute!(self.0.backend_mut(), EnableButtonMouseCapture)
    }

    fn enable_paste(&mut self) -> io::Result<()> {
        let _ = execute!(self.0.backend_mut(), EnableFocusChange);
        execute!(self.0.backend_mut(), EnableBracketedPaste)
    }

    fn push_kbd(&mut self) -> io::Result<()> {
        use std::sync::atomic::Ordering;
        execute!(
            self.0.backend_mut(),
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )?;
        KBD_ENHANCED.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn clear_terminal(&mut self) -> io::Result<()> {
        self.0.clear()
    }
}

/// Best-effort restoration of all TUI terminal modes after suspending for an external process.
/// Attempts every step without short-circuiting on `?` and returns the first error encountered
/// only after every restoration step has been attempted.
fn restore_after_suspend<O: TerminalSuspendOps>(
    ops: &mut O,
    inline_mode: bool,
    had_kbd: bool,
) -> io::Result<()> {
    let mut first_err: Option<io::Error> = None;
    let mut record = |res: io::Result<()>| {
        if let Err(err) = res
            && first_err.is_none()
        {
            first_err = Some(err);
        }
    };
    record(ops.enable_raw());
    if inline_mode {
        record(ops.enable_paste());
    } else {
        record(ops.enter_alt());
        record(ops.enable_mouse());
        record(ops.enable_paste());
    }
    if had_kbd {
        let _ = ops.push_kbd();
    }
    record(ops.clear_terminal());
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Suspends the terminal, invokes `run_cmd`, and always performs best-effort terminal restoration.
/// If suspend fails partway after `disable_raw()` succeeded, restores terminal modes before
/// propagating the suspend error.
pub(crate) fn run_with_terminal_suspend<O, F, T>(
    ops: &mut O,
    inline_mode: bool,
    had_kbd: bool,
    run_cmd: F,
) -> anyhow::Result<T>
where
    O: TerminalSuspendOps,
    F: FnOnce() -> T,
{
    if had_kbd {
        ops.pop_kbd();
    }
    if let Err(err) = ops.disable_raw() {
        if had_kbd {
            let _ = ops.push_kbd();
        }
        return Err(err.into());
    }
    if let Err(suspend_err) = ops.suspend_modes(inline_mode) {
        let _ = restore_after_suspend(ops, inline_mode, had_kbd);
        return Err(suspend_err.into());
    }
    let output = run_cmd();
    restore_after_suspend(ops, inline_mode, had_kbd)?;
    Ok(output)
}

/// Splits an `$VISUAL` / `$EDITOR` command string into `(program, args)`.
///
/// If the trimmed string directly matches an existing file path (e.g. an unquoted path with spaces
/// such as `C:\Program Files\Notepad++\notepad++.exe`), it is executed directly without splitting.
/// Otherwise, tokens are split respecting single and double quotes (with POSIX backslash escaping
/// on Unix and preserving Windows path backslashes outside `\"`).
pub(crate) fn resolve_editor_command(editor: &str) -> (String, Vec<String>) {
    let default_editor = if cfg!(windows) { "notepad" } else { "vi" };
    let trimmed = editor.trim();
    if trimmed.is_empty() {
        return (default_editor.into(), Vec::new());
    }
    if std::path::Path::new(trimmed).is_file() {
        return (trimmed.to_string(), Vec::new());
    }
    let mut parts = split_editor_args(trimmed, cfg!(windows));
    if parts.is_empty() || parts[0].trim().is_empty() {
        return (default_editor.into(), Vec::new());
    }
    let program = parts.remove(0);
    (program, parts)
}

pub(crate) fn split_editor_args(input: &str, windows: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                if let Some(&next) = chars.peek() {
                    if windows {
                        if next == '"' {
                            chars.next();
                            cur.push('"');
                        } else {
                            cur.push('\\');
                        }
                    } else if matches!(next, '"' | '\\' | '$' | '`') {
                        chars.next();
                        cur.push(next);
                    } else {
                        cur.push('\\');
                    }
                } else {
                    cur.push('\\');
                }
            } else {
                cur.push(ch);
            }
            continue;
        }

        if ch.is_whitespace() {
            if has_token {
                out.push(std::mem::take(&mut cur));
                has_token = false;
            }
        } else if ch == '\'' {
            in_single = true;
            has_token = true;
        } else if ch == '"' {
            in_double = true;
            has_token = true;
        } else if ch == '\\' {
            has_token = true;
            if let Some(&next) = chars.peek() {
                if windows {
                    if next == '"' {
                        chars.next();
                        cur.push('"');
                    } else {
                        cur.push('\\');
                    }
                } else {
                    chars.next();
                    cur.push(next);
                }
            } else {
                cur.push('\\');
            }
        } else {
            cur.push(ch);
            has_token = true;
        }
    }
    if has_token {
        out.push(cur);
    }
    out
}

/// Resolves `$VISUAL` / `$EDITOR`, suspends the TUI, runs the editor on `path`, and restores the TUI.
fn run_external_editor_on_path<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    inline_mode: bool,
    path: &std::path::Path,
) -> anyhow::Result<(String, io::Result<std::process::ExitStatus>)> {
    let editor = std::env::var("VISUAL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("EDITOR").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| {
            if cfg!(windows) {
                "notepad".into()
            } else {
                "vi".into()
            }
        });

    use std::sync::atomic::Ordering;
    let had_kbd = KBD_ENHANCED.swap(false, Ordering::SeqCst);
    let mut ops = CrosstermSuspendOps(terminal);
    let status = run_with_terminal_suspend(&mut ops, inline_mode, had_kbd, || {
        let (program, args) = resolve_editor_command(&editor);
        let mut cmd = std::process::Command::new(&program);
        for arg in &args {
            cmd.arg(arg);
        }
        cmd.arg(path);
        cmd.status()
    })?;

    Ok((editor, status))
}

/// Suspends the TUI to edit the current composer buffer in `$VISUAL` / `$EDITOR` (`Ctrl+G`).
pub(crate) fn open_external_editor<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
    let tmp_path = {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher as _, Hasher as _};
        use std::io::Write as _;
        use std::sync::atomic::{AtomicU64, Ordering};
        static EDITOR_SEQ: AtomicU64 = AtomicU64::new(1);
        let mut created: Option<(std::path::PathBuf, std::fs::File)> = None;
        let mut last_err: Option<std::io::Error> = None;
        for _ in 0..16 {
            let seq = EDITOR_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u64(seq);
            hasher.write_u32(std::process::id());
            let rand_hex = format!("{:016x}", hasher.finish());
            let p = std::env::temp_dir().join(format!(
                "entropy-prompt-{}-{seq}-{rand_hex}.md",
                std::process::id()
            ));
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                opts.mode(0o600);
            }
            match opts.open(&p) {
                Ok(f) => {
                    created = Some((p, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e.into()),
            }
        }
        let (p, mut f) = created.ok_or_else(|| {
            last_err.unwrap_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "couldn't create unique temporary editor file",
                )
            })
        })?;
        let expanded = state.composer.expanded_text();
        if let Err(e) = f.write_all(expanded.as_bytes()) {
            drop(f);
            let _ = std::fs::remove_file(&p);
            return Err(e.into());
        }
        p
    };

    let (editor, status) = match run_external_editor_on_path(terminal, state.inline_mode, &tmp_path) {
        Ok(res) => res,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
    };

    match status {
        Ok(st) if st.success() => {
            if let Ok(edited) = std::fs::read_to_string(&tmp_path) {
                let cleaned = edited
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .trim_end_matches('\n')
                    .to_string();
                state.composer.clear();
                state.composer.insert_str(&cleaned);
                state.on_composer_edited();
            }
        }
        Ok(st) => {
            state.push_notice(format!("Editor `{editor}` exited with {st}."), true);
        }
        Err(e) => {
            state.push_notice(format!("Couldn't launch `{editor}`: {e}"), true);
        }
    }
    let _ = std::fs::remove_file(&tmp_path);
    Ok(())
}

/// Suspends the TUI to edit `.entropy/MEMORY.md` directly in `$VISUAL` / `$EDITOR` (`/memory edit`).
pub(crate) fn open_memory_editor<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
    let path = entropy::project_memory_path(&state.workspace_root);
    let existed = path.exists();
    if !existed {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, "# Project Memory\n\n- ")?;
    }

    let (editor, status) = run_external_editor_on_path(terminal, state.inline_mode, &path)?;
    match status {
        Ok(st) if st.success() => {
            let raw = std::fs::read_to_string(&path).unwrap_or_default();
            let trimmed = raw.trim();
            if trimmed.is_empty() || (!existed && trimmed == "# Project Memory\n\n-") {
                let _ = std::fs::remove_file(&path);
                state.push_notice(
                    format!("{} is empty — removed (0 prompt tokens).", entropy::PROJECT_MEMORY_FILE),
                    false,
                );
            } else if let Some(loaded) = entropy::load_project_memory(&state.workspace_root) {
                let toks = entropy::context::estimate_value_tokens(&serde_json::Value::String(loaded));
                let char_count = trimmed.chars().count();
                let suffix = if char_count > entropy::MAX_MEMORY_CHARS {
                    format!(" — capped at {} chars", entropy::MAX_MEMORY_CHARS)
                } else {
                    String::new()
                };
                state.push_notice(
                    format!(
                        "Updated {} (~{toks} tok, {char_count} / {} chars{suffix}).",
                        entropy::PROJECT_MEMORY_FILE,
                        entropy::MAX_MEMORY_CHARS
                    ),
                    false,
                );
            }
        }
        Ok(st) => {
            state.push_notice(format!("Editor `{editor}` exited with {st}."), true);
        }
        Err(e) => {
            state.push_notice(format!("Couldn't launch `{editor}`: {e}"), true);
        }
    }
    Ok(())
}

/// Suspends the TUI to edit `~/.config/entropy/config.toml` directly in `$VISUAL` / `$EDITOR` (`/config edit`).
pub(crate) fn open_config_editor<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
    let Some(path) = EntropyConfig::global_path() else {
        anyhow::bail!("Couldn't determine home directory for config.toml.");
    };
    if !path.exists() {
        if let Some(parent) = path.parent() {
            #[cfg(unix)]
            let parent_missing = !parent.exists();
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            if parent_missing {
                use std::os::unix::fs::PermissionsExt as _;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        use std::io::Write as _;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(mut f) => {
                f.write_all(
                    b"# Entropy global configuration\n# approvals = \"commands\"\n# sandbox = \"off\"\n# reasoning_effort = \"auto\"\n",
                )?;
                f.flush()?;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
    }
    let (editor, status) = run_external_editor_on_path(terminal, state.inline_mode, &path)?;
    match status {
        Ok(st) if st.success() => {
            let trust_path = WorkspaceTrustStore::default_path();
            match state.reload_global_config_from(&path, trust_path.as_deref()) {
                Ok(msg) => state.push_notice(msg, false),
                Err(e) => state.push_notice(
                    format!("Saved {}, but TOML parse failed: {e}", path.display()),
                    true,
                ),
            }
        }
        Ok(st) => state.push_notice(format!("Editor `{editor}` exited with {st}."), true),
        Err(e) => state.push_notice(format!("Couldn't launch `{editor}`: {e}"), true),
    }
    Ok(())
}

/// Detects a single dragged-and-dropped local image path in a bracketed paste and attaches it
/// asynchronously off the UI thread (falling back to inserting the raw pasted text if the path is
/// not an existing valid image file).
pub(crate) fn try_attach_dropped_image(
    state: &mut AppState,
    pasted: &str,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> bool {
    let trimmed = pasted.trim();
    if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
        return false;
    }
    let unquoted = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .or_else(|| trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
        .unwrap_or(trimmed)
        .replace("\\ ", " ");
    let candidate = PathBuf::from(&unquoted);
    let ext = candidate
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if !matches!(ext.as_deref(), Some("png" | "jpg" | "jpeg" | "webp" | "gif")) {
        return false;
    }
    let max_dim = state.config.effective_image_max_dimension();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        let tx = tx.clone();
        let raw_pasted = pasted.to_string();
        handle.spawn_blocking(move || {
            let image = if candidate.is_file() {
                ImageAttachment::from_path_with_max_dim(&candidate, max_dim).ok()
            } else {
                None
            };
            let _ = tx.send(TuiEvent::DroppedImageLoaded {
                pasted: raw_pasted,
                image,
            });
        });
        return true;
    }
    if !candidate.is_file() {
        return false;
    }
    match ImageAttachment::from_path_with_max_dim(&candidate, max_dim) {
        Ok(img) => {
            if state.pending_images.len() >= entropy::MAX_IMAGES_PER_MESSAGE {
                state.set_warn_toast(format!(
                    "Maximum {} image attachments per message reached.",
                    entropy::MAX_IMAGES_PER_MESSAGE
                ));
                return true;
            }
            let label = img.name.clone();
            let detail = img.summary_detail();
            state.pending_images.push(img);
            state.push_notice(format!("Attached dropped image `{label}` ({detail})."), false);
            true
        }
        Err(_) => false,
    }
}

/// Reads a PNG image from the OS clipboard (`wl-paste`, `xclip`, `pngpaste`, or macOS `osascript`)
/// asynchronously off the TUI thread and delivers it via [`TuiEvent::ClipboardImageLoaded`] (`Ctrl+V`).
pub(crate) fn spawn_clipboard_image_attach(
    tx: &mpsc::UnboundedSender<TuiEvent>,
    max_dim: Option<u32>,
) {
    let tx = tx.clone();
    tokio::task::spawn_blocking(move || {
        let result = capture_clipboard_image(max_dim);
        let _ = tx.send(TuiEvent::ClipboardImageLoaded { result });
    });
}

fn capture_clipboard_image(max_dim: Option<u32>) -> Result<ImageAttachment, String> {
    const NO_IMAGE_MSG: &str = "No image found in clipboard (requires `wl-paste`, `xclip`, `pngpaste`, or macOS clipboard image).";
    #[cfg(target_os = "macos")]
    {
        let tmp = create_private_clipboard_temp_file()
            .map_err(|e| format!("Clipboard temp file error: {e}"))?;
        let captured = capture_macos_clipboard_png(&tmp);
        let result = if !captured {
            Err(NO_IMAGE_MSG.into())
        } else {
            ImageAttachment::from_path_with_max_dim(&tmp, max_dim)
                .map(|mut img| {
                    img.name = "clipboard.png".into();
                    img.path = None;
                    img
                })
                .map_err(|e| format!("Clipboard image error: {e:#}"))
        };
        let _ = std::fs::remove_file(&tmp);
        result
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let raw_cap = if max_dim.is_some() {
            entropy::attachments::MAX_RAW_IMAGE_INPUT_BYTES
        } else {
            entropy::attachments::MAX_IMAGE_BYTES
        };
        for (bin, args) in [
            ("wl-paste", &["--no-newline", "--type", "image/png"][..]),
            ("xclip", &["-selection", "clipboard", "-t", "image/png", "-o"][..]),
        ] {
            if let Some(bytes) = run_bounded_clipboard_cmd(
                bin,
                args,
                raw_cap + 1,
                std::time::Duration::from_secs(4),
            ) && !bytes.is_empty()
            {
                return ImageAttachment::from_bytes_with_max_dim("clipboard.png", &bytes, max_dim)
                    .map_err(|e| format!("Clipboard image error: {e:#}"));
            }
        }
        Err(NO_IMAGE_MSG.into())
    }
    #[cfg(not(unix))]
    {
        let _ = max_dim;
        Err(NO_IMAGE_MSG.into())
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn run_bounded_clipboard_cmd(
    bin: &str,
    args: &[&str],
    max_bytes: usize,
    timeout: std::time::Duration,
) -> Option<Vec<u8>> {
    use std::io::Read as _;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let limit = max_bytes as u64;
    let reader = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        let _ = stdout.take(limit).read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(
                    Duration::from_millis(15).min(deadline.saturating_duration_since(now)),
                );
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let bytes = reader.join().ok()?;
    if status.is_some_and(|st| st.success()) {
        Some(bytes)
    } else if bytes.len() >= max_bytes {
        // Return oversized buffer so caller reports the exact max-image-size error.
        Some(bytes)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn create_private_clipboard_temp_file() -> io::Result<std::path::PathBuf> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher as _, Hasher as _};
    use std::os::unix::fs::OpenOptionsExt as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CLIP_SEQ: AtomicU64 = AtomicU64::new(1);
    let mut last_err: Option<io::Error> = None;
    for _ in 0..16 {
        let seq = CLIP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(seq);
        hasher.write_u32(std::process::id());
        let rand_hex = format!("{:016x}", hasher.finish());
        let path = std::env::temp_dir().join(format!(
            "entropy-clip-{}-{seq}-{rand_hex}.png",
            std::process::id()
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true).mode(0o600);
        match opts.open(&path) {
            Ok(_) => return Ok(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last_err = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::AlreadyExists, "temp file collision")))
}

#[cfg(target_os = "macos")]
fn capture_macos_clipboard_png(dest: &std::path::Path) -> bool {
    use std::process::{Command, Stdio};

    if Command::new("pngpaste")
        .arg(dest)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
        && std::fs::metadata(dest).is_ok_and(|m| m.is_file() && m.len() > 0)
    {
        return true;
    }
    const SCRIPT: &str = "\
on run argv\n\
  set outPath to item 1 of argv\n\
  set f to missing value\n\
  try\n\
    set img to the clipboard as «class PNGf»\n\
    set f to open for access (POSIX file outPath) with write permission\n\
    set eof f to 0\n\
    write img to f\n\
    close access f\n\
    return \"ok\"\n\
  on error\n\
    if f is not missing value then\n\
      try\n\
        close access f\n\
      end try\n\
    end if\n\
    return \"err\"\n\
  end try\n\
end run";
    if let Ok(out) = Command::new("osascript")
        .args(["-e", SCRIPT, "--"])
        .arg(dest)
        .output()
        && out.status.success()
        && String::from_utf8_lossy(&out.stdout).trim() == "ok"
        && std::fs::metadata(dest).is_ok_and(|m| m.is_file() && m.len() > 0)
    {
        return true;
    }
    false
}

/// Copies the last non-empty assistant response to the clipboard (OSC 52 + OS clipboard tool).
pub(crate) fn copy_last_response(state: &mut AppState) {
    let Some(text) = state.last_assistant_response() else {
        state.push_notice("No assistant response to copy yet.", false);
        return;
    };
    copy_text_to_clipboard(state, "last response", &text);
}

pub(crate) fn copy_text_to_clipboard(state: &mut AppState, label: &str, text: &str) {
    // 1. Emit OSC 52 escape sequence for bounded payloads (works natively in Ghostty, Kitty,
    // WezTerm, iTerm2, SSH, tmux; cap at 64 KiB so giant payloads don't stall/truncate terminals).
    const MAX_OSC52_BYTES: usize = 64 * 1024;
    if text.len() <= MAX_OSC52_BYTES {
        let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
        let mut out = io::stdout();
        let _ = write!(out, "\x1b]52;c;{b64}\x07");
        let _ = out.flush();
    }

    // 2. Best-effort OS clipboard command on a detached thread so the TUI event loop never blocks
    // waiting on `pbcopy`/`wl-copy`/`xclip`/`xsel`.
    #[cfg(unix)]
    {
        let payload = text.to_string();
        let _ = std::thread::Builder::new()
            .name("entropy-clipboard".into())
            .spawn(move || {
                #[cfg(target_os = "macos")]
                {
                    if let Ok(mut child) = std::process::Command::new("pbcopy")
                        .stdin(std::process::Stdio::piped())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .spawn()
                    {
                        if let Some(mut stdin) = child.stdin.take() {
                            let _ = stdin.write_all(payload.as_bytes());
                        }
                        let _ = child.wait();
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    for (prog, args) in [
                        ("wl-copy", &[][..]),
                        ("xclip", &["-selection", "clipboard"][..]),
                        ("xsel", &["--clipboard", "--input"][..]),
                    ] {
                        if let Ok(mut child) = std::process::Command::new(prog)
                            .args(args)
                            .stdin(std::process::Stdio::piped())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .spawn()
                        {
                            if let Some(mut stdin) = child.stdin.take() {
                                let _ = stdin.write_all(payload.as_bytes());
                            }
                            if child.wait().is_ok_and(|s| s.success()) {
                                break;
                            }
                        }
                    }
                }
            });
    }

    #[cfg(windows)]
    {
        let payload = text.to_string();
        let _ = std::thread::Builder::new()
            .name("entropy-clipboard".into())
            .spawn(move || {
                if let Ok(mut child) = std::process::Command::new("clip.exe")
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(payload.as_bytes());
                    }
                    let _ = child.wait();
                }
            });
    }

    state.set_toast(format!(
        "Copied {label} ({} chars) to clipboard.",
        text.chars().count()
    ));
}

/// A linkable URL or workspace file reference extracted from a transcript line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OpenLinkTarget {
    Url(String),
    File {
        path: PathBuf,
        display: String,
        line: Option<usize>,
    },
}

fn trim_link_wrappers(raw: &str) -> &str {
    let mut s = raw.trim_start_matches(['(', '[', '<', '"', '\'', '`', '*']);
    loop {
        let trimmed = s.trim_end_matches(['.', ',', ';', '>', '"', '\'', '`', '*', '!', '?']);
        if trimmed.len() != s.len() {
            s = trimmed;
            continue;
        }
        // Only strip trailing `)` or `]` when unbalanced (preserves valid URLs like Wikipedia
        // `https://en.wikipedia.org/wiki/Rust_(programming_language)`).
        if let Some(without) = s.strip_suffix(')') {
            let opens = without.bytes().filter(|&b| b == b'(').count();
            let closes = without.bytes().filter(|&b| b == b')').count();
            if closes >= opens {
                s = without;
                continue;
            }
        }
        if let Some(without) = s.strip_suffix(']') {
            let opens = without.bytes().filter(|&b| b == b'[').count();
            let closes = without.bytes().filter(|&b| b == b']').count();
            if closes >= opens {
                s = without;
                continue;
            }
        }
        break;
    }
    s
}

/// Extracts a clickable/openable URL (`https://...`) or existing workspace file reference
/// (`path`, `path:line`, `path:line:col`, `path#line`, `path#start-end`, `@path#start-end`)
/// from a plain transcript line. When `target_col` is `Some(col)`, prefers the token whose
/// display-column span covers `col`, falling back to the first valid link on the line when
/// `target_col` is `None` (or no token directly covers `col` and `fallback_first` is true).
pub(crate) fn extract_link_from_line(
    line: &str,
    target_col: Option<usize>,
    workspace_root: &Path,
    fallback_first: bool,
) -> Option<OpenLinkTarget> {
    use unicode_width::UnicodeWidthStr as _;

    let canon_root = std::fs::canonicalize(workspace_root).ok();
    let mut candidates: Vec<(usize, usize, OpenLinkTarget)> = Vec::new();
    let bytes = line.as_bytes();
    let mut idx = 0usize;
    let mut col = 0usize;

    while idx < bytes.len() {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            let ch = line[idx..].chars().next().unwrap_or(' ');
            col += unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
            idx += ch.len_utf8();
        }
        if idx >= bytes.len() {
            break;
        }
        let start = idx;
        let start_col = col;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            let ch = line[idx..].chars().next().unwrap_or(' ');
            col += unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
            idx += ch.len_utf8();
        }
        let raw_tok = &line[start..idx];
        let trimmed = trim_link_wrappers(raw_tok);
        if trimmed.is_empty() {
            continue;
        }
        let end_col = start_col + raw_tok.width();

        // Markdown link `[label](target)` — peel out the `(target)` portion; let
        // `trim_link_wrappers` strip only the unmatched Markdown-closing `)` while preserving
        // balanced parentheses inside URLs (e.g. Wikipedia links).
        let inner = if let Some(pos) = trimmed.find("](") {
            &trimmed[pos + 2..]
        } else {
            trimmed
        };
        let inner = trim_link_wrappers(inner);
        if (inner.starts_with("https://") || inner.starts_with("http://"))
            && inner.len() > 10
            && !inner.chars().any(char::is_control)
        {
            candidates.push((start_col, end_col, OpenLinkTarget::Url(inner.to_string())));
            continue;
        }

        // Workspace file path (`@src/auth.rs#20-45`, `src/auth.rs:42:5`, `./Cargo.toml`).
        let cleaned = inner.strip_prefix('@').unwrap_or(inner);
        let (path_part, line_no) = split_path_and_line(cleaned);
        let rel = path_part.strip_prefix("./").unwrap_or(path_part);
        if rel.is_empty() || rel.contains('\0') {
            continue;
        }
        let candidate_path = if Path::new(rel).is_absolute() {
            PathBuf::from(rel)
        } else {
            workspace_root.join(rel)
        };
        if let Ok(canon) = std::fs::canonicalize(&candidate_path)
            && canon.is_file()
            && canon_root
                .as_ref()
                .is_some_and(|root| canon.starts_with(root))
        {
            let display = match line_no {
                Some(l) => format!("{rel}:{l}"),
                None => rel.to_string(),
            };
            candidates.push((
                start_col,
                end_col,
                OpenLinkTarget::File {
                    path: canon,
                    display,
                    line: line_no,
                },
            ));
        }
    }

    if let Some(c) = target_col {
        if let Some((_, _, hit)) = candidates.iter().find(|(s, e, _)| c >= *s && c <= *e) {
            return Some(hit.clone());
        }
        if !fallback_first {
            return None;
        }
    }
    candidates.into_iter().next().map(|(_, _, hit)| hit)
}

fn split_path_and_line(raw: &str) -> (&str, Option<usize>) {
    // Handle `#L20-L45`, `#20-45`, `#20`.
    if let Some((p, frag)) = raw.rsplit_once('#') {
        let first = frag.split('-').next().unwrap_or(frag);
        let digits = first
            .strip_prefix('L')
            .or_else(|| first.strip_prefix('l'))
            .unwrap_or(first);
        if !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = digits.parse::<usize>()
            && n >= 1
        {
            return (p, Some(n));
        }
    }
    // Handle `path:line:col` and `path:line`.
    if let Some((prefix, last)) = raw.rsplit_once(':')
        && !last.is_empty()
        && last.bytes().all(|b| b.is_ascii_digit())
        && let Ok(last_n) = last.parse::<usize>()
    {
        if let Some((path_only, mid)) = prefix.rsplit_once(':')
            && !mid.is_empty()
            && mid.bytes().all(|b| b.is_ascii_digit())
            && let Ok(mid_n) = mid.parse::<usize>()
            && mid_n >= 1
        {
            return (path_only, Some(mid_n));
        }
        if last_n >= 1 {
            return (prefix, Some(last_n));
        }
    }
    (raw, None)
}

/// Extensions that OS default openers (`open`, `xdg-open`, `rundll32 ... FileProtocolHandler`)
/// can execute as programs, scripts, or launchers instead of opening in a text editor.
pub(crate) fn is_unsafe_os_open_target(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    let unsafe_ext = matches!(
        ext.as_deref(),
        Some(
            "command"
                | "terminal"
                | "tool"
                | "app"
                | "workflow"
                | "scpt"
                | "scptd"
                | "applescript"
                | "webloc"
                | "inetloc"
                | "desktop"
                | "bat"
                | "cmd"
                | "exe"
                | "com"
                | "vbs"
                | "vbe"
                | "js"
                | "jse"
                | "wsf"
                | "wsh"
                | "ps1"
                | "psm1"
                | "lnk"
                | "url"
                | "msi"
                | "scr"
                | "pif"
                | "reg"
                | "hta"
                | "jar"
                | "pkg"
                | "dmg"
        )
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        unsafe_ext
            || std::fs::metadata(path).is_ok_and(|meta| (meta.permissions().mode() & 0o111) != 0)
    }
    #[cfg(not(unix))]
    {
        unsafe_ext
    }
}

/// Opens a validated URL or workspace file path in the user's browser, GUI editor, or OS default
/// application on a detached thread so the TUI event loop never blocks.
pub(crate) fn open_link_target(state: &mut AppState, target: OpenLinkTarget) {
    match target {
        OpenLinkTarget::Url(url) => {
            let label = url.clone();
            let _ = std::thread::Builder::new()
                .name("entropy-open-url".into())
                .spawn(move || {
                    #[cfg(target_os = "macos")]
                    {
                        let _ = std::process::Command::new("open")
                            .arg(&url)
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status();
                    }
                    #[cfg(all(unix, not(target_os = "macos")))]
                    {
                        let _ = std::process::Command::new("xdg-open")
                            .arg(&url)
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status();
                    }
                    #[cfg(windows)]
                    {
                        // Avoid `cmd /C start` where `&`, `|`, `^`, `%` in URL query strings act
                        // as shell metacharacters (breaking query params and risking injection).
                        let _ = std::process::Command::new("rundll32.exe")
                            .args(["url.dll,FileProtocolHandler", &url])
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status();
                    }
                });
            state.set_info_toast(format!("Opened {label}"));
        }
        OpenLinkTarget::File {
            path,
            display,
            line,
        } => {
            let editor = std::env::var("VISUAL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| {
                    std::env::var("EDITOR")
                        .ok()
                        .filter(|v| !v.trim().is_empty())
                })
                .unwrap_or_default();
            let (editor_program, editor_args) = if editor.trim().is_empty() {
                (String::new(), Vec::new())
            } else {
                resolve_editor_command(&editor)
            };
            let editor_bin = editor_program
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let editor_stem = editor_bin
                .strip_suffix(".exe")
                .or_else(|| editor_bin.strip_suffix(".cmd"))
                .or_else(|| editor_bin.strip_suffix(".bat"))
                .unwrap_or(&editor_bin)
                .to_string();
            let has_gui_editor = matches!(
                editor_stem.as_str(),
                "code" | "code-insiders" | "cursor" | "zed" | "subl" | "windsurf"
            );
            if !has_gui_editor && is_unsafe_os_open_target(&path) {
                state.set_warn_toast(format!(
                    "Refused to open executable/launcher `{display}` via OS default opener; set $VISUAL/$EDITOR"
                ));
                return;
            }
            let _ = std::thread::Builder::new()
                .name("entropy-open-file".into())
                .spawn(move || {
                    // Prefer GUI editors with direct `:line` jump support when configured.
                    if has_gui_editor {
                        let target_arg = match line {
                            Some(l) => format!("{}:{l}", path.display()),
                            None => path.display().to_string(),
                        };
                        let mut cmd = std::process::Command::new(&editor_program);
                        if !editor_args.is_empty() {
                            cmd.args(&editor_args);
                        }
                        if matches!(
                            editor_stem.as_str(),
                            "code" | "code-insiders" | "cursor" | "windsurf"
                        ) && !editor_args.iter().any(|a| a == "--goto" || a == "-g")
                        {
                            cmd.arg("--goto");
                        }
                        if cmd
                            .arg(target_arg)
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status()
                            .is_ok_and(|s| s.success())
                        {
                            return;
                        }
                    }
                    if is_unsafe_os_open_target(&path) {
                        return;
                    }
                    #[cfg(target_os = "macos")]
                    {
                        // `-t` forces opening in the default text editor rather than executing
                        // LaunchServices handlers.
                        let _ = std::process::Command::new("open")
                            .args(["-t"])
                            .arg(&path)
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status();
                    }
                    #[cfg(all(unix, not(target_os = "macos")))]
                    {
                        let _ = std::process::Command::new("xdg-open")
                            .arg(&path)
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status();
                    }
                    #[cfg(windows)]
                    {
                        let _ = std::process::Command::new("rundll32.exe")
                            .args(["url.dll,FileProtocolHandler", &path.display().to_string()])
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status();
                    }
                });
            state.set_info_toast(format!("Opened {display}"));
        }
    }
}

#[cfg(test)]
mod link_opener_tests {
    use super::*;

    #[test]
    fn blocks_executable_and_launcher_extensions_for_os_open() {
        for name in [
            "helper.command",
            "setup.bat",
            "run.cmd",
            "install.ps1",
            "evil.vbs",
            "launch.desktop",
            "bookmark.webloc",
            "shortcut.url",
            "app.exe",
        ] {
            assert!(
                is_unsafe_os_open_target(Path::new(name)),
                "expected `{name}` to be blocked"
            );
        }
        assert!(!is_unsafe_os_open_target(Path::new("src/main.rs")));
        assert!(!is_unsafe_os_open_target(Path::new("README.md")));
    }

    #[test]
    fn extract_link_fails_closed_when_workspace_root_missing() {
        let missing_root = Path::new("/nonexistent/entropy-test-workspace-root-xyz");
        let line = "[etc](/etc/hosts)";
        assert!(
            extract_link_from_line(line, None, missing_root, true).is_none(),
            "missing workspace root must fail closed and not open arbitrary host paths"
        );
    }

    #[test]
    fn extract_link_preserves_balanced_parentheses_in_markdown_urls() {
        let root = std::env::temp_dir();
        let line = "See [Rust](https://en.wikipedia.org/wiki/Rust_(programming_language)) for details.";
        assert_eq!(
            extract_link_from_line(line, None, &root, true),
            Some(OpenLinkTarget::Url(
                "https://en.wikipedia.org/wiki/Rust_(programming_language)".into()
            ))
        );
        // Trailing sentence punctuation after the Markdown link must still be stripped cleanly.
        let line_punct = "([Rust](https://en.wikipedia.org/wiki/Rust_(programming_language))).";
        assert_eq!(
            extract_link_from_line(line_punct, None, &root, true),
            Some(OpenLinkTarget::Url(
                "https://en.wikipedia.org/wiki/Rust_(programming_language)".into()
            ))
        );
    }
}

