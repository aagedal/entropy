//! Terminal keyboard input handling, modal overlay navigation, and slash-command action dispatch.

mod actions;
mod mouse;
mod overlay_keys;
mod vim_copy;

#[cfg(test)]
pub(crate) use actions::parse_mcp_prompt_cli_args;
#[cfg(test)]
pub(crate) use mouse::handle_overlay_mouse_scroll;
pub(crate) use actions::{
    dispatch_action, parse_review_overrides, start_background_compact_task, start_compact_task,
};
pub(crate) use mouse::handle_mouse_event;
pub(crate) use overlay_keys::handle_overlay_paste;

use std::sync::atomic::Ordering;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tokio::sync::mpsc;
use unicode_segmentation::UnicodeSegmentation as _;

use crate::state::{AppState, Overlay, TuiEvent};
use crate::{spawn_quick_shell, submit_user_message};

use actions::{extract_last_user_prompt_text, spawn_worktrees_refresh};
use overlay_keys::handle_overlay_key;
use vim_copy::handle_vim_copy_mode_key;

/// Effects returned by key/command handlers that need direct terminal access.
pub(crate) enum LoopEffect {
    None,
    OpenEditor,
    EditMemory,
    EditConfig,
    PasteClipboardImage,
    RawScrollback,
    CopyLastResponse,
    CopyText { label: String, text: String },
    OpenLink(crate::platform::OpenLinkTarget),
    StopBackgroundProcess(String),
    BackgroundForegroundCommand,
}


/// Effects returned by mouse handlers that need terminal/clipboard access.
pub(crate) enum MouseEffect {
    None,
    Redraw,
    CopyText { label: String, text: String },
    CopyScreenSelection,
    OpenLink(crate::platform::OpenLinkTarget),
}

/// Cross-platform Alt/Option shortcuts, including macOS terminals that send composed Unicode
/// characters (`π`, `µ`, `®`) or Emacs word-jump chords (`Alt+B` / `Alt+F`) instead of raw Alt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AltShortcut {
    Provider,
    Model,
    RawScrollback,
    CopyPicker,
    VimCopy,
    StashDraft,
    Threads,
    WordLeft,
    WordRight,
    DeleteWordBack,
    DeleteWordForward,
    FollowUpEnter,
}

#[cfg(test)]
pub(crate) fn match_alt_shortcut(key: KeyEvent) -> Option<AltShortcut> {
    match_alt_shortcut_with(key, cfg!(target_os = "macos"))
}

pub(crate) fn match_alt_shortcut_with(
    key: KeyEvent,
    macos_option_chars: bool,
) -> Option<AltShortcut> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }

    // Non-Alt function-key fallbacks that never collide with Unicode symbols or remote Mac Option keys.
    if !key.modifiers.contains(KeyModifiers::ALT) {
        match key.code {
            KeyCode::F(2) => return Some(AltShortcut::Provider),
            KeyCode::F(3) => return Some(AltShortcut::Model),
            KeyCode::F(4) => return Some(AltShortcut::RawScrollback),
            KeyCode::F(5) => return Some(AltShortcut::CopyPicker),
            KeyCode::F(8) => return Some(AltShortcut::VimCopy),
            KeyCode::F(9) => return Some(AltShortcut::Threads),
            _ => {}
        }
    }

    if key.modifiers.contains(KeyModifiers::ALT) {
        match key.code {
            KeyCode::Char('p' | 'P') => return Some(AltShortcut::Provider),
            KeyCode::Char('m' | 'M') => return Some(AltShortcut::Model),
            KeyCode::Char('r' | 'R') => return Some(AltShortcut::RawScrollback),
            KeyCode::Char('c' | 'C') => return Some(AltShortcut::CopyPicker),
            KeyCode::Char('v' | 'V') => return Some(AltShortcut::VimCopy),
            KeyCode::Char('s' | 'S') => return Some(AltShortcut::StashDraft),
            KeyCode::Char('t' | 'T') => return Some(AltShortcut::Threads),
            KeyCode::Left | KeyCode::Char('b' | 'B') => return Some(AltShortcut::WordLeft),
            KeyCode::Right | KeyCode::Char('f' | 'F') => return Some(AltShortcut::WordRight),
            KeyCode::Char('d' | 'D') => return Some(AltShortcut::DeleteWordForward),
            KeyCode::Backspace => return Some(AltShortcut::DeleteWordBack),
            KeyCode::Enter => return Some(AltShortcut::FollowUpEnter),
            _ => {}
        }
    }

    // Default macOS terminals (without "Use Option as Meta") translate Opt+P -> `π`,
    // Opt+M -> `µ` (US/most layouts) or `’` (Nordic layouts: Norwegian/Swedish/Danish/Finnish),
    // Opt+R -> `®`, Opt+T -> `†`, Opt+B -> `∫`, Opt+F -> `ƒ`, and Opt+D -> `∂` with no ALT flag.
    // Enabled by default on macOS and opt-in (`macos_option_shortcuts = true`) elsewhere so
    // Linux/Windows users can still type `µ`/`®`/`’` via AltGr unless they opt in for Mac remote
    // sessions. Pasted prose containing `’` arrives via bracketed paste (`Event::Paste`) and
    // never triggers shortcuts.
    // Note: do NOT match `ç` (French/Portuguese/Turkish) or `ß` (German/Austrian QWERTZ primary
    // letter key), as users legitimately type them directly in prose (use `Alt+S` or `/stash` for
    // draft stashing, and `Alt+C` / `F5` / `/copy` for copy picker).
    if macos_option_chars {
        match key.code {
            KeyCode::Char('π' | '∏') => return Some(AltShortcut::Provider),
            KeyCode::Char('µ' | 'μ' | '’') => return Some(AltShortcut::Model),
            KeyCode::Char('®') => return Some(AltShortcut::RawScrollback),
            KeyCode::Char('†') => return Some(AltShortcut::Threads),
            KeyCode::Char('∫') => return Some(AltShortcut::WordLeft),
            KeyCode::Char('ƒ') => return Some(AltShortcut::WordRight),
            KeyCode::Char('∂') => return Some(AltShortcut::DeleteWordForward),
            _ => {}
        }
    }

    None
}

#[inline]
fn is_windows_altgr_mods(mods: KeyModifiers, is_windows: bool) -> bool {
    is_windows && mods.contains(KeyModifiers::CONTROL | KeyModifiers::ALT)
}

#[inline]
fn is_windows_altgr(mods: KeyModifiers) -> bool {
    is_windows_altgr_mods(mods, cfg!(windows))
}

#[inline]
fn is_ctrl_shortcut(mods: KeyModifiers) -> bool {
    mods.contains(KeyModifiers::CONTROL) && !is_windows_altgr(mods)
}

#[inline]
fn is_text_char_modifiers(mods: KeyModifiers) -> bool {
    !mods.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) || is_windows_altgr(mods)
}

pub(crate) fn handle_key_event(
    state: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    // Global quit shortcut.
    if is_ctrl_shortcut(key.modifiers) && key.code == KeyCode::Char('q') {
        state.should_quit = true;
        return LoopEffect::None;
    }

    // Ctrl+C: close overlays/search/feedback first; stop running turn if busy; clear non-empty
    // composer draft if idle; otherwise require double-tap within ~1.6s to quit.
    if is_ctrl_shortcut(key.modifiers) && key.code == KeyCode::Char('c') {
        if let Some(prev_overlay) = state.overlay.take() {
            match prev_overlay {
                Overlay::Themes {
                    original_theme,
                    original_palette,
                    ..
                } => {
                    crate::ui::apply_live_theme(original_theme, original_palette);
                }
                Overlay::ThemeEditor(editor) => {
                    editor.revert_live();
                }
                Overlay::Diff { .. } => {
                    state.diff_cache.borrow_mut().clear();
                }
                Overlay::Search { .. } => {
                    state.search_seq = state.search_seq.wrapping_add(1);
                    state
                        .search_cancel_gen
                        .store(state.search_seq, Ordering::Release);
                }
                Overlay::TrustWorkspace => {
                    state.decline_workspace_trust();
                }
                _ => {}
            }
            state.overlay_scroll = 0;
            state.confirm_delete_session = None;
            state.pending_minimal_save = None;
            state.screen_selection = None;
            state.last_ctrl_c_at = None;
            return LoopEffect::None;
        }
        if state.transcript_search.is_some() {
            state.close_transcript_search();
            state.last_ctrl_c_at = None;
            return LoopEffect::None;
        }
        if state.approval_feedback.is_some() {
            state.cancel_approval_feedback();
            state.last_ctrl_c_at = None;
            return LoopEffect::None;
        }
        if state.busy {
            state.queued_compact = None;
            let restored_queued = if let Some(queued) = state.queued_prompt.take() {
                if !queued.text.is_empty() {
                    if state.composer.text.is_empty() {
                        state.composer.insert_str(&queued.text);
                    } else {
                        let existing = state.composer.expanded_text();
                        let merged = format!("{}\n{}", queued.text, existing);
                        state.composer.clear();
                        state.composer.insert_str(&merged);
                    }
                    state.on_composer_edited();
                }
                if !queued.images.is_empty() {
                    let mut merged_images = queued.images;
                    merged_images.append(&mut state.pending_images);
                    state.pending_images = merged_images;
                }
                true
            } else {
                false
            };
            state.sessions.stop(&state.chat.id);
            if restored_queued {
                state.push_notice(
                    "Stopping current turn and restored queued prompt to composer…",
                    false,
                );
            } else {
                state.push_notice("Stopping current turn…", false);
            }
            return LoopEffect::None;
        }
        if let Some(sel) = state.transcript_selection.take()
            && !sel.is_empty()
        {
            state.transcript_copy_mode = None;
            state.last_ctrl_c_at = None;
            if let Some(text) = crate::ui::extract_transcript_selection(state, sel) {
                return LoopEffect::CopyText {
                    label: "selection".into(),
                    text,
                };
            }
            return LoopEffect::None;
        }
        if state.transcript_copy_mode.take().is_some() {
            state.last_ctrl_c_at = None;
            return LoopEffect::None;
        }
        if state.pending_approval.is_none() && !state.composer.text.is_empty() {
            let kept = state.composer.clear_recoverable();
            state.on_composer_edited();
            state.last_ctrl_c_at = None;
            state.set_info_toast(if kept {
                "Draft cleared — ↑ to restore · Ctrl+C twice to quit."
            } else {
                "Cleared prompt draft. Press Ctrl+C twice to quit."
            });
            return LoopEffect::None;
        }
        if let Some(prev) = state.last_ctrl_c_at
            && prev.elapsed() < std::time::Duration::from_millis(1_600)
        {
            state.should_quit = true;
            return LoopEffect::None;
        }
        state.last_ctrl_c_at = Some(std::time::Instant::now());
        state.set_warn_toast("Press Ctrl+C again (or Ctrl+Q) to quit.");
        return LoopEffect::None;
    }

    // Overlay navigation takes precedence.
    if state.overlay.is_some() {
        return handle_overlay_key(state, key, tx);
    }

    // Pending `ask_user` structured clarification card takes precedence over approvals/copy/composer,
    // except `Opt+T` / `Alt+T` still lets the user jump to the Threads overview when not editing custom text.
    if state.pending_question.is_some() {
        let editing_custom = state
            .pending_question
            .as_ref()
            .is_some_and(|q| q.editing_custom);
        if !editing_custom
            && match_alt_shortcut_with(key, state.config.macos_option_shortcuts_enabled())
                == Some(AltShortcut::Threads)
        {
            state.open_threads_overlay();
            return LoopEffect::None;
        }
        return handle_pending_question_key(state, key);
    }

    // Pending approval prompt takes precedence over Vim copy mode and typing, so a sudden tool
    // approval during copy mode is never hijacked by `y`/`v`/`n`. Ignore modified chords
    // (e.g. `Ctrl+A` for Agents overlay or `Alt+P` for Providers) so they never accidentally
    // trigger `[a]` Auto-Allow All or `[p]` Allow Prefix. Explicit `y` is required (not `Enter`)
    // so mid-turn steering keypresses never accidentally approve a sudden tool call.
    if state.pending_approval.is_some() {
        // Inline denial-feedback entry: capture user guidance before denying so the model never
        // races ahead with its next step before reading the denial reason.
        if state.approval_feedback.is_some() {
            match key.code {
                KeyCode::Esc => {
                    state.cancel_approval_feedback();
                }
                KeyCode::Enter => {
                    state.submit_approval_feedback();
                }
                KeyCode::Backspace => {
                    if let Some(buf) = state.approval_feedback.as_mut() {
                        pop_grapheme(buf);
                    }
                }
                KeyCode::Char('u') if is_ctrl_shortcut(key.modifiers) => {
                    if let Some(buf) = state.approval_feedback.as_mut() {
                        buf.clear();
                    }
                }
                KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                    if let Some(buf) = state.approval_feedback.as_mut() {
                        buf.push(ch);
                    }
                }
                _ => {}
            }
            return LoopEffect::None;
        }
        if state.approval_feedback.is_none()
            && match_alt_shortcut_with(key, state.config.macos_option_shortcuts_enabled())
                == Some(AltShortcut::Threads)
        {
            state.open_threads_overlay();
            return LoopEffect::None;
        }
        if is_ctrl_shortcut(key.modifiers) {
            match key.code {
                KeyCode::Char('u') => state.scroll_up(10),
                KeyCode::Char('d') => state.scroll_down(10),
                _ => {}
            }
            return LoopEffect::None;
        }
        if !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) {
            let is_sandbox_retry = state
                .pending_approval
                .as_ref()
                .is_some_and(crate::state::PendingApproval::is_sandbox_retry);
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    state.answer_approval(true, false);
                }
                KeyCode::Char('p') if !is_sandbox_retry => {
                    state.answer_approval_allow_prefix();
                }
                KeyCode::Char('P') if !is_sandbox_retry => {
                    state.answer_approval_allow_prefix_persist();
                }
                KeyCode::Char('v') | KeyCode::Char('V') => {
                    state.open_approval_full_view();
                }
                KeyCode::Char('?') => {
                    state.open_approval_explain();
                }
                KeyCode::Char('a') | KeyCode::Char('A') if !is_sandbox_retry => {
                    state.answer_approval(true, true);
                }
                KeyCode::Char('f') | KeyCode::Char('F') => {
                    state.start_approval_feedback();
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    state.answer_approval(false, false);
                }
                KeyCode::Up => state.scroll_up(3),
                KeyCode::Down => state.scroll_down(3),
                KeyCode::PageUp => state.scroll_up(10),
                KeyCode::PageDown => state.scroll_down(10),
                _ => {}
            }
        }
        return LoopEffect::None;
    }

    // Keyboard-only Vim transcript copy & link-open mode (`Alt+V` / `F8` / `/vim`).
    // Evaluated AFTER `pending_question` and `pending_approval` so sudden approvals or
    // clarification prompts are never hijacked by `y`/`v`/`n`.
    if state.transcript_copy_mode.is_some() {
        return handle_vim_copy_mode_key(state, key);
    }

    // In-transcript search bar (`Ctrl+F`) captures typing and match navigation until `Esc`.
    if state.transcript_search.is_some() {
        match key.code {
            KeyCode::Esc => {
                state.close_transcript_search();
            }
            KeyCode::Char('f') if is_ctrl_shortcut(key.modifiers) => {
                state.jump_transcript_search(1);
            }
            KeyCode::Enter if key.modifiers.contains(KeyModifiers::SHIFT) => {
                state.jump_transcript_search(-1);
            }
            KeyCode::Enter | KeyCode::Down => {
                state.jump_transcript_search(1);
            }
            KeyCode::Up => {
                state.jump_transcript_search(-1);
            }
            KeyCode::PageUp => state.scroll_up(10),
            KeyCode::PageDown => state.scroll_down(10),
            KeyCode::Backspace => {
                if let Some(search) = state.transcript_search.as_mut() {
                    pop_grapheme(&mut search.query);
                    search.current = 0;
                    search.pending_jump.set(true);
                    if !search.query.trim().is_empty() {
                        state.auto_follow = false;
                    }
                }
            }
            KeyCode::Char('u') if is_ctrl_shortcut(key.modifiers) => {
                if let Some(search) = state.transcript_search.as_mut() {
                    search.query.clear();
                    search.current = 0;
                    search.pending_jump.set(false);
                }
            }
            KeyCode::Char('w') if is_ctrl_shortcut(key.modifiers) => {
                if let Some(search) = state.transcript_search.as_mut() {
                    pop_filter_word(&mut search.query);
                    search.current = 0;
                    search.pending_jump.set(true);
                    if !search.query.trim().is_empty() {
                        state.auto_follow = false;
                    }
                }
            }
            KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                if let Some(search) = state.transcript_search.as_mut() {
                    search.query.push(ch);
                    search.current = 0;
                    search.pending_jump.set(true);
                    if !search.query.trim().is_empty() {
                        state.auto_follow = false;
                    }
                }
            }
            _ => {}
        }
        return LoopEffect::None;
    }

    // Alt / macOS Option / F2-F4 shortcuts when composer is focused.
    let macos_opt_chars = state.config.macos_option_shortcuts_enabled();
    if let Some(shortcut) = match_alt_shortcut_with(key, macos_opt_chars) {
        match shortcut {
            AltShortcut::RawScrollback => return LoopEffect::RawScrollback,
            AltShortcut::CopyPicker => {
                state.open_copy_overlay(None);
                return LoopEffect::None;
            }
            AltShortcut::VimCopy => {
                state.enter_transcript_copy_mode();
                return LoopEffect::None;
            }
            AltShortcut::StashDraft => {
                state.stash_or_pop_composer(false);
                return LoopEffect::None;
            }
            AltShortcut::Threads => {
                state.open_threads_overlay();
                return LoopEffect::None;
            }
            AltShortcut::Provider => {
                state.open_providers_overlay();
                return LoopEffect::None;
            }
            AltShortcut::Model => {
                let action = state.open_models_overlay();
                return dispatch_action(state, action, tx);
            }
            AltShortcut::WordLeft => {
                state.composer.move_word_left();
                return LoopEffect::None;
            }
            AltShortcut::WordRight => {
                state.composer.move_word_right();
                return LoopEffect::None;
            }
            AltShortcut::DeleteWordBack => {
                state.composer.delete_word_back();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            AltShortcut::DeleteWordForward => {
                state.composer.delete_word_forward();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            AltShortcut::FollowUpEnter if state.busy => {
                let text = state.composer.expanded_text().trim().to_string();
                if !text.is_empty() || !state.pending_images.is_empty() {
                    let images = std::mem::take(&mut state.pending_images);
                    if state.queue_follow_up_with_images(&text, &images) {
                        if !text.is_empty() {
                            let _ = state.composer.take_and_record();
                            state.on_composer_edited();
                        }
                    } else {
                        state.pending_images = images;
                        state.push_notice(
                            "Cannot queue a follow-up right now (e.g. compaction in progress) — your draft was kept in the composer.",
                            false,
                        );
                    }
                }
                return LoopEffect::None;
            }
            AltShortcut::FollowUpEnter => {
                state.composer.insert_char('\n');
                state.on_composer_edited();
                return LoopEffect::None;
            }
        }
    }

    // Global Ctrl shortcuts when composer is focused.
    if is_ctrl_shortcut(key.modifiers) {
        match key.code {
            // "Send now": `Ctrl+Enter` (kitty keyboard protocol terminals only — legacy terminals
            // send a plain `Enter`) with `Ctrl+X` as the universal fallback. While busy it stops
            // the turn and sends queued follow-ups + the draft as one message; idle it submits.
            KeyCode::Enter | KeyCode::Char('x') => {
                if state.send_now() {
                    return LoopEffect::None;
                }
                return handle_key_event(
                    state,
                    KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
                    tx,
                );
            }
            KeyCode::Char('a') => {
                if state.composer.text.is_empty() {
                    state.open_agents_overlay();
                } else {
                    state.composer.move_home();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('b') => {
                state.open_commands_overlay();
                return LoopEffect::None;
            }
            KeyCode::Char('f') => {
                state.open_transcript_search();
                return LoopEffect::None;
            }
            KeyCode::Char('g') => {
                return LoopEffect::OpenEditor;
            }
            KeyCode::Backspace => {
                state.composer.delete_word_back();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            KeyCode::Delete => {
                state.composer.delete_word_forward();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            KeyCode::Char('j') => {
                state.composer.insert_char('\n');
                state.on_composer_edited();
                return LoopEffect::None;
            }
            KeyCode::Char('k') => {
                state.composer.kill_to_end();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            KeyCode::Char('o') => {
                return LoopEffect::CopyLastResponse;
            }
            KeyCode::Char('t') => {
                state.show_thinking = !state.show_thinking;
                state.transcript_selection = None;
                return LoopEffect::None;
            }
            KeyCode::Char('e') => {
                if state.composer.text.is_empty() {
                    state.expand_tools = !state.expand_tools;
                    state.transcript_selection = None;
                } else {
                    state.composer.move_end();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('s') => {
                state.open_sessions_overlay();
                spawn_worktrees_refresh(state, tx);
                return LoopEffect::None;
            }
            KeyCode::Char('r') if !(state.vim_composer_enabled && state.composer_vim_normal) => {
                if state.composer.history.is_empty() {
                    state.set_toast("No prompt history yet.");
                } else {
                    state.overlay = Some(Overlay::HistorySearch {
                        query: String::new(),
                        selected: 0,
                    });
                }
                return LoopEffect::None;
            }
            KeyCode::Char('u') => {
                if state.composer.text.is_empty() {
                    state.scroll_up(10);
                } else {
                    state.composer.kill_to_start();
                    state.on_composer_edited();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('d') => {
                if state.composer.text.is_empty() {
                    state.scroll_down(10);
                } else {
                    state.composer.delete();
                    state.on_composer_edited();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('z') | KeyCode::Char('_') => {
                if state.composer.undo() {
                    state.on_composer_edited();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('y') => {
                if state.composer.redo() {
                    state.on_composer_edited();
                }
                return LoopEffect::None;
            }
            KeyCode::Left => {
                state.composer.move_word_left();
                return LoopEffect::None;
            }
            KeyCode::Right => {
                state.composer.move_word_right();
                return LoopEffect::None;
            }
            KeyCode::Up => {
                state.jump_prev_user_message();
                return LoopEffect::None;
            }
            KeyCode::Down => {
                state.jump_next_user_message();
                return LoopEffect::None;
            }
            KeyCode::Char('p') => {
                if state.move_slash_selection(-1) {
                    state.slash_navigated = true;
                    return LoopEffect::None;
                }
                if state.move_at_selection(-1) {
                    return LoopEffect::None;
                }
            }
            KeyCode::Char('n') => {
                if state.move_slash_selection(1) {
                    state.slash_navigated = true;
                    return LoopEffect::None;
                }
                if state.move_at_selection(1) {
                    return LoopEffect::None;
                }
            }
            KeyCode::Char('w') => {
                state.composer.delete_word_back();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            KeyCode::Char('v') => {
                return LoopEffect::PasteClipboardImage;
            }
            _ => {}
        }
    }

    let has_slash_suggestions = state.has_slash_suggestions();
    let has_at_suggestions = !has_slash_suggestions && state.has_at_suggestions();

    // Opt-in modal Vim composer Normal mode (`/vim` or `vim_composer = true`).
    if state.vim_composer_enabled && state.composer_vim_normal {
        let pending_d = state.composer_vim_pending_d;
        state.composer_vim_pending_d = false;
        match key.code {
            KeyCode::Char('r') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                if state.composer.redo() {
                    state.on_composer_edited();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('h') | KeyCode::Left => {
                state.composer.move_left();
                return LoopEffect::None;
            }
            KeyCode::Char('l') | KeyCode::Right => {
                state.composer.move_right();
                return LoopEffect::None;
            }
            KeyCode::Char('k') => {
                state.composer.move_visual_up(state.composer_width.get());
                return LoopEffect::None;
            }
            KeyCode::Up if !key.modifiers.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) => {
                state.composer.move_visual_up(state.composer_width.get());
                return LoopEffect::None;
            }
            KeyCode::Char('j') => {
                state.composer.move_visual_down(state.composer_width.get());
                return LoopEffect::None;
            }
            KeyCode::Down if !key.modifiers.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) => {
                state.composer.move_visual_down(state.composer_width.get());
                return LoopEffect::None;
            }
            KeyCode::Char('w') => {
                if pending_d {
                    state.composer.delete_word_forward();
                    state.on_composer_edited();
                } else {
                    state.composer.move_word_right();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('b') => {
                state.composer.move_word_left();
                return LoopEffect::None;
            }
            KeyCode::Char('0') | KeyCode::Home => {
                state.composer.move_home();
                return LoopEffect::None;
            }
            KeyCode::Char('$') | KeyCode::End => {
                state.composer.move_end();
                return LoopEffect::None;
            }
            KeyCode::Char('x') => {
                state.composer.delete();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            KeyCode::Char('d') => {
                if pending_d {
                    if state.composer.delete_current_line() {
                        state.on_composer_edited();
                    }
                } else {
                    state.composer_vim_pending_d = true;
                }
                return LoopEffect::None;
            }
            KeyCode::Char('u') => {
                if state.composer.undo() {
                    state.on_composer_edited();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('i') => {
                state.composer_vim_normal = false;
                return LoopEffect::None;
            }
            KeyCode::Char('I') => {
                state.composer.move_home();
                state.composer_vim_normal = false;
                return LoopEffect::None;
            }
            KeyCode::Char('a') => {
                state.composer.move_right();
                state.composer_vim_normal = false;
                return LoopEffect::None;
            }
            KeyCode::Char('A') => {
                state.composer.move_end();
                state.composer_vim_normal = false;
                return LoopEffect::None;
            }
            KeyCode::Char('o') => {
                state.composer.move_end();
                state.composer.insert_char('\n');
                state.on_composer_edited();
                state.composer_vim_normal = false;
                return LoopEffect::None;
            }
            KeyCode::BackTab
            | KeyCode::PageUp
            | KeyCode::PageDown
            | KeyCode::F(1)
            | KeyCode::F(6)
            | KeyCode::F(7) => {
                // Fall through to global navigation/mode/overlay bindings below.
            }
            KeyCode::Up | KeyCode::Down => {
                // Modified Up/Down (`Shift`/`Alt`) falls through to transcript scrolling /
                // user-message jumps / popping queued prompts below.
            }
            KeyCode::Char('?')
                if state.composer.text.is_empty()
                    && !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                // Fall through to open Shortcuts overlay below.
            }
            KeyCode::Enter => {
                state.composer_vim_normal = false;
                // Fall through to normal Enter submission below.
            }
            KeyCode::Esc => {
                if pending_d {
                    state.last_esc_at = None;
                    return LoopEffect::None;
                }
                // In Vim Normal mode, never wipe out the composer draft on `Esc`; allow
                // cancelling busy turns / queued prompts or double-Esc rewind when idle.
                if state.busy
                    || has_slash_suggestions
                    || has_at_suggestions
                    || state.queued_prompt.is_some()
                    || state
                        .transcript_selection
                        .is_some_and(|sel| !sel.is_empty())
                {
                    // Fall through to normal Esc cancellation below.
                } else {
                    if let Some(prev) = state.last_esc_at
                        && prev.elapsed() <= std::time::Duration::from_millis(800)
                    {
                        state.last_esc_at = None;
                        state.open_rewind_overlay();
                    } else {
                        state.last_esc_at = Some(std::time::Instant::now());
                    }
                    return LoopEffect::None;
                }
            }
            _ => return LoopEffect::None,
        }
    }

    match key.code {
        KeyCode::Esc => {
            if has_slash_suggestions {
                state.slash_dismissed = true;
                state.last_esc_at = None;
            } else if has_at_suggestions {
                state.at_dismissed = true;
                state.last_esc_at = None;
            } else if state
                .transcript_selection
                .is_some_and(|sel| !sel.is_empty())
            {
                state.transcript_selection = None;
                state.last_esc_at = None;
            } else if let Some(queued) = state.queued_prompt.take() {
                if !queued.text.is_empty() {
                    if state.composer.text.is_empty() {
                        state.composer.insert_str(&queued.text);
                    } else {
                        let existing = state.composer.expanded_text();
                        let merged = format!("{}\n{}", queued.text, existing);
                        state.composer.clear();
                        state.composer.insert_str(&merged);
                    }
                    state.on_composer_edited();
                }
                if !queued.images.is_empty() {
                    let mut merged_images = queued.images;
                    merged_images.append(&mut state.pending_images);
                    state.pending_images = merged_images;
                }
                state.push_notice("Cancelled queued prompt and restored draft to composer.", false);
                state.last_esc_at = None;
            } else if state.busy {
                state.queued_compact = None;
                state.sessions.stop(&state.chat.id);
                let restored = if state.composer.text.is_empty()
                    && state.busy_label.is_none()
                    && !state.turn_may_have_mutated_files
                {
                    extract_last_user_prompt_text(&state.chat).inspect(|prompt| {
                        state.composer.insert_str(prompt);
                        state.on_composer_edited();
                    }).is_some()
                } else {
                    false
                };
                if restored {
                    state.push_notice(
                        "Stopping current turn & restored your last prompt to the composer for editing.",
                        false,
                    );
                } else {
                    state.push_notice("Stopping current turn…", false);
                }
                state.last_esc_at = None;
            } else if state.vim_composer_enabled && !state.composer_vim_normal {
                state.composer_vim_normal = true;
                state.composer_vim_pending_d = false;
                state.last_esc_at = None;
            } else if !state.composer.text.is_empty() {
                if state.composer.clear_recoverable() {
                    state.set_info_toast("Draft cleared — ↑ to restore");
                }
                state.on_composer_edited();
                state.last_esc_at = None;
            } else {
                // `Esc Esc` double-tap opens the rewind/fork overlay.
                if let Some(prev) = state.last_esc_at
                    && prev.elapsed() <= std::time::Duration::from_millis(800)
                {
                    state.last_esc_at = None;
                    state.open_rewind_overlay();
                } else {
                    state.last_esc_at = Some(std::time::Instant::now());
                }
            }
        }
        KeyCode::Tab if has_slash_suggestions => {
            state.apply_slash_suggestion();
            state.slash_navigated = false;
        }
        KeyCode::Tab if has_at_suggestions => {
            state.apply_at_suggestion();
        }
        KeyCode::BackTab if has_slash_suggestions => {
            if state.move_slash_selection(-1) {
                state.slash_navigated = true;
            }
        }
        KeyCode::BackTab if has_at_suggestions => {
            state.move_at_selection(-1);
        }
        KeyCode::BackTab => {
            let action = state.toggle_plan_mode();
            return dispatch_action(state, action, tx);
        }
        KeyCode::PageUp => {
            if key.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) {
                state.jump_prev_user_message();
            } else {
                state.scroll_up(10);
            }
        }
        KeyCode::PageDown => {
            if key.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) {
                state.jump_next_user_message();
            } else {
                state.scroll_down(10);
            }
        }
        KeyCode::Home if is_ctrl_shortcut(key.modifiers) || state.composer.text.is_empty() => {
            state.scroll_to_top();
        }
        KeyCode::End if is_ctrl_shortcut(key.modifiers) || state.composer.text.is_empty() => {
            state.scroll_to_bottom();
        }
        KeyCode::Enter
            if key.modifiers.contains(KeyModifiers::SHIFT)
                || key.modifiers.contains(KeyModifiers::ALT) =>
        {
            state.composer.insert_char('\n');
            state.on_composer_edited();
        }
        KeyCode::Enter => {
            state.last_esc_at = None;
            if has_at_suggestions {
                state.apply_at_suggestion();
                return LoopEffect::None;
            }
            // Universal backslash-Enter newline continuation fallback for terminals without Kitty
            // keyboard protocol (where Shift+Enter sends plain Enter).
            if !has_slash_suggestions
                && state.composer.cursor > 0
                && state.composer.text[..state.composer.cursor].ends_with('\\')
            {
                state.composer.backspace();
                state.composer.insert_char('\n');
                state.on_composer_edited();
                return LoopEffect::None;
            }
            if has_slash_suggestions {
                let raw_text = state.composer.text.clone();
                let current_trimmed = raw_text.trim();
                let has_whitespace_after_cmd = raw_text
                    .strip_prefix('/')
                    .is_some_and(|s| s.contains(char::is_whitespace));
                let has_explicit_args = current_trimmed.contains(char::is_whitespace);
                let is_exact_cmd =
                    !has_whitespace_after_cmd && state.is_exact_slash_command(current_trimmed);
                let (items_len, chosen) = state.with_slash_suggestions(|items| {
                    let chosen = items
                        .get(state.slash_selected.min(items.len().saturating_sub(1)))
                        .cloned();
                    (items.len(), chosen)
                });
                if let Some(chosen) = chosen {
                    let chosen_trimmed = chosen.insert.trim();
                    let current_lower = current_trimmed.to_ascii_lowercase();
                    let chosen_lower = chosen_trimmed.to_ascii_lowercase();
                    let prefix_matches = chosen_lower.starts_with(&current_lower);
                    let adds_extra_arg = prefix_matches
                        && chosen_lower.len() > current_lower.len()
                        && chosen_lower.as_bytes()[current_lower.len()].is_ascii_whitespace();
                    let is_freeform_arg_cmd = current_lower.starts_with("/review ")
                        || current_lower == "/cd"
                        || current_lower.starts_with("/cd ");
                    let navigated = state.slash_navigated || state.slash_selected > 0;
                    // Apply the highlighted suggestion when the user explicitly navigated with arrows,
                    // is completing a bare command or trailing-space sub-argument, or typed an
                    // unambiguous single-token prefix (e.g. `/model qwen` -> `/model qwen3-coder`).
                    // Never silently append an extra sub-argument (`/think summary` -> `... auto`),
                    // rewrite free-form `/review <ref>` arguments, or hijack `/cd` / `/cd <dir>/`
                    // into a child directory or `..` on Enter.
                    let should_apply = if navigated {
                        true
                    } else if is_exact_cmd || is_freeform_arg_cmd {
                        false
                    } else if has_explicit_args {
                        prefix_matches && !adds_extra_arg && items_len == 1
                    } else {
                        true
                    };
                    if should_apply {
                        if chosen.needs_more_input && current_trimmed != chosen_trimmed {
                            state.apply_slash_suggestion();
                            state.slash_navigated = false;
                            return LoopEffect::None;
                        }
                        if current_trimmed != chosen_trimmed {
                            state.composer.text = chosen_trimmed.to_string();
                            state.composer.cursor = state.composer.text.len();
                            state.composer.bump_text_gen();
                        }
                    }
                }
            }
            let input = state.composer.take_and_record();
            state.on_composer_edited();
            if input.is_empty() && state.pending_images.is_empty() {
                return LoopEffect::None;
            }
            if let Some(shell_cmd) = input.strip_prefix('!') {
                if state.busy {
                    state.push_notice(
                        "Wait for the active turn to finish before running `!` shell commands.",
                        true,
                    );
                    return LoopEffect::None;
                }
                let cmd = shell_cmd.trim().to_string();
                if cmd.is_empty() {
                    state.push_notice("Usage: `!<command>` runs a local shell command directly.", false);
                } else if !state.capabilities.bash {
                    state.push_notice("Shell execution is disabled (`--no-bash`).", true);
                } else {
                    spawn_quick_shell(
                        &state.workspace_root,
                        state.workspace_seq,
                        state.sandbox,
                        state.config.sandbox_writable_paths.clone(),
                        entropy::collect_config_secret_env_vars(&state.config),
                        state.config.permissions.path_boundary_rules(),
                        state.ssh_target.clone(),
                        cmd,
                        tx,
                    );
                }
                return LoopEffect::None;
            }
            if input.starts_with('/') {
                let action = state.handle_slash_command(&input);
                return dispatch_action(state, action, tx);
            } else {
                submit_user_message(state, input, tx);
            }
        }
        KeyCode::Backspace => {
            state.composer.backspace();
            state.on_composer_edited();
        }
        KeyCode::Delete => {
            state.composer.delete();
            state.on_composer_edited();
        }
        KeyCode::Left => state.composer.move_left(),
        KeyCode::Right => {
            let single_row = state
                .composer
                .with_wrapped_layout(state.composer_width.get().max(1), |rows, _| rows.len() == 1);
            if !(single_row && state.composer.accept_history_ghost()) {
                state.composer.move_right();
            } else {
                state.on_composer_edited();
            }
        }
        KeyCode::Home => state.composer.move_home(),
        KeyCode::End => {
            let single_row = state
                .composer
                .with_wrapped_layout(state.composer_width.get().max(1), |rows, _| rows.len() == 1);
            if !(single_row && state.composer.accept_history_ghost()) {
                state.composer.move_end();
            } else {
                state.on_composer_edited();
            }
        }
        KeyCode::Up => {
            if has_slash_suggestions {
                if state.move_slash_selection(-1) {
                    state.slash_navigated = true;
                }
            } else if has_at_suggestions {
                state.move_at_selection(-1);
            } else if key.modifiers.contains(KeyModifiers::ALT) {
                if !state.pop_queued_into_composer() {
                    state.jump_prev_user_message();
                }
            } else if key.modifiers.contains(KeyModifiers::SHIFT) {
                state.scroll_up(3);
            } else if state.composer.restore_cleared_draft() {
                state.on_composer_edited();
                state.set_toast("Restored cleared draft.");
            } else if state.composer.history_idx.is_some()
                || !state.composer.move_visual_up(state.composer_width.get())
            {
                state.composer.history_prev();
                state.slash_dismissed = true;
                state.at_dismissed = true;
            }
        }
        KeyCode::Down => {
            if has_slash_suggestions {
                if state.move_slash_selection(1) {
                    state.slash_navigated = true;
                }
            } else if has_at_suggestions {
                state.move_at_selection(1);
            } else if key.modifiers.contains(KeyModifiers::ALT) {
                state.jump_next_user_message();
            } else if key.modifiers.contains(KeyModifiers::SHIFT) {
                state.scroll_down(3);
            } else if state.composer.history_idx.is_some()
                || !state.composer.move_visual_down(state.composer_width.get())
            {
                state.composer.history_next();
                state.slash_dismissed = true;
                state.at_dismissed = true;
            }
        }
        KeyCode::F(1) => {
            state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
        }
        KeyCode::F(6) => {
            state.open_commands_overlay();
        }
        KeyCode::F(7) => {
            state.sidebar_hidden = !state.sidebar_hidden;
            state.transcript_selection = None;
            state.set_toast(if state.sidebar_hidden {
                "Docked sidebars hidden (F7 to restore)."
            } else {
                "Docked sidebars visible."
            });
        }
        KeyCode::Char('?')
            if state.composer.text.is_empty()
                && !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            state.last_esc_at = None;
            state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
        }
        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
            state.last_esc_at = None;
            state.composer.insert_char(ch);
            state.on_composer_edited();
        }
        _ => {}
    }
    LoopEffect::None
}

fn advance_or_submit_pending_question(state: &mut AppState) {
    let next_unanswered = state.pending_question.as_ref().and_then(|q| {
        let len = q.questions.len();
        if len <= 1 {
            return None;
        }
        (1..=len)
            .map(|off| (q.current_q + off) % len)
            .find(|&idx| !q.question_has_answer(idx))
    });
    if let Some(next_idx) = next_unanswered {
        if let Some(q) = state.pending_question.as_mut() {
            q.current_q = next_idx;
            q.option_cursor = 0;
        }
    } else if state
        .pending_question
        .as_ref()
        .is_some_and(|q| (0..q.questions.len()).all(|i| q.question_has_answer(i)))
    {
        state.submit_pending_question();
    }
}

fn handle_pending_question_key(state: &mut AppState, key: KeyEvent) -> LoopEffect {
    let Some(q) = state.pending_question.as_mut() else {
        return LoopEffect::None;
    };
    if q.editing_custom {
        match key.code {
            KeyCode::Esc => {
                q.editing_custom = false;
            }
            KeyCode::Enter => {
                q.editing_custom = false;
                let has_custom = q
                    .custom_answers
                    .get(q.current_q)
                    .is_some_and(|s| !s.trim().is_empty());
                if has_custom
                    && q.active_question().is_some_and(|item| !item.multi_select)
                    && let Some(sel) = q.selections.get_mut(q.current_q)
                {
                    sel.clear();
                }
                advance_or_submit_pending_question(state);
            }
            KeyCode::Backspace => {
                if let Some(buf) = q.custom_answers.get_mut(q.current_q) {
                    pop_grapheme(buf);
                }
            }
            KeyCode::Char('u') if is_ctrl_shortcut(key.modifiers) => {
                if let Some(buf) = q.custom_answers.get_mut(q.current_q) {
                    buf.clear();
                }
            }
            KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                if let Some(buf) = q.custom_answers.get_mut(q.current_q) {
                    buf.push(ch);
                }
            }
            _ => {}
        }
        return LoopEffect::None;
    }

    let opt_count = q.option_count_with_other();
    let multi = q.active_question().is_some_and(|item| item.multi_select);
    let no_ctrl_alt = !key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);

    match key.code {
        KeyCode::Esc => {
            state.skip_pending_question();
        }
        KeyCode::Tab | KeyCode::Right if q.questions.len() > 1 => {
            q.current_q = (q.current_q + 1) % q.questions.len();
            q.option_cursor = 0;
        }
        KeyCode::BackTab | KeyCode::Left if q.questions.len() > 1 => {
            q.current_q = if q.current_q == 0 {
                q.questions.len() - 1
            } else {
                q.current_q - 1
            };
            q.option_cursor = 0;
        }
        KeyCode::Up | KeyCode::Char('k') if no_ctrl_alt => {
            if opt_count > 0 {
                q.option_cursor = if q.option_cursor == 0 {
                    opt_count - 1
                } else {
                    q.option_cursor - 1
                };
            }
        }
        KeyCode::Down | KeyCode::Char('j') if no_ctrl_alt => {
            if opt_count > 0 {
                q.option_cursor = (q.option_cursor + 1) % opt_count;
            }
        }
        KeyCode::Char(' ') if no_ctrl_alt => {
            if q.is_on_other() {
                q.editing_custom = true;
            } else if let Some(sel) = q.selections.get_mut(q.current_q) {
                let idx = q.option_cursor;
                if multi {
                    if let Some(pos) = sel.iter().position(|&x| x == idx) {
                        sel.remove(pos);
                    } else {
                        sel.push(idx);
                        sel.sort_unstable();
                    }
                } else {
                    sel.clear();
                    sel.push(idx);
                    if let Some(custom) = q.custom_answers.get_mut(q.current_q) {
                        custom.clear();
                    }
                }
            }
        }
        KeyCode::Char(d @ '1'..='6') if no_ctrl_alt => {
            let idx = (d as u8 - b'1') as usize;
            let raw_opts = q.active_question().map_or(0, |item| item.options.len());
            if idx < raw_opts {
                q.option_cursor = idx;
                if let Some(sel) = q.selections.get_mut(q.current_q) {
                    if multi {
                        if let Some(pos) = sel.iter().position(|&x| x == idx) {
                            sel.remove(pos);
                        } else {
                            sel.push(idx);
                            sel.sort_unstable();
                        }
                    } else {
                        sel.clear();
                        sel.push(idx);
                        if let Some(custom) = q.custom_answers.get_mut(q.current_q) {
                            custom.clear();
                        }
                        advance_or_submit_pending_question(state);
                    }
                }
            }
        }
        KeyCode::Enter => {
            if q.is_on_other() {
                q.editing_custom = true;
            } else {
                if !multi {
                    if let Some(sel) = q.selections.get_mut(q.current_q) {
                        sel.clear();
                        sel.push(q.option_cursor);
                    }
                    if let Some(custom) = q.custom_answers.get_mut(q.current_q) {
                        custom.clear();
                    }
                } else if !q.question_has_answer(q.current_q)
                    && let Some(sel) = q.selections.get_mut(q.current_q)
                {
                    sel.push(q.option_cursor);
                }
                advance_or_submit_pending_question(state);
            }
        }
        _ => {}
    }
    LoopEffect::None
}

/// Pops the last extended Unicode grapheme cluster from `s` so multi-codepoint emoji / ZWJ /
/// combining sequences delete atomically in search, filter, and feedback inputs.
pub(crate) fn pop_grapheme(s: &mut String) {
    if let Some((idx, _)) = s.grapheme_indices(true).next_back() {
        s.truncate(idx);
    }
}

fn pop_filter_word(filter: &mut String) {
    while filter
        .graphemes(true)
        .next_back()
        .is_some_and(|g| g.chars().all(char::is_whitespace))
    {
        pop_grapheme(filter);
    }
    while filter
        .graphemes(true)
        .next_back()
        .is_some_and(|g| !g.chars().all(char::is_whitespace))
    {
        pop_grapheme(filter);
    }
}
