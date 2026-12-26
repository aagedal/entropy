//! Terminal keyboard input handling, modal overlay navigation, and slash-command action dispatch.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crossterm::event::{
    KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use entropy::{compact_chat_with_config, git, handoff_chat};
use tokio::sync::mpsc;
use unicode_segmentation::UnicodeSegmentation as _;

use crate::connect::{ConnectionSpec, resolve_connection_spec};
use crate::state::{
    AgentDetailView, AppState, CommandAction, CommandDetailView, Overlay, ScreenSelection,
    SelectionMode, SelectionPoint, TranscriptSelection, TuiEvent, filtered_models,
    filtered_providers,
};
use crate::{
    resume_interrupted_turn, spawn_git_probe, spawn_model_refresh, spawn_quick_shell,
    submit_user_message,
};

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
            KeyCode::Left | KeyCode::Char('b' | 'B') => return Some(AltShortcut::WordLeft),
            KeyCode::Right | KeyCode::Char('f' | 'F') => return Some(AltShortcut::WordRight),
            KeyCode::Char('d' | 'D') => return Some(AltShortcut::DeleteWordForward),
            KeyCode::Backspace => return Some(AltShortcut::DeleteWordBack),
            KeyCode::Enter => return Some(AltShortcut::FollowUpEnter),
            _ => {}
        }
    }

    // Default macOS terminals (without "Use Option as Meta") translate Opt+P -> `π`,
    // Opt+M -> `µ`, Opt+R -> `®`, Opt+B -> `∫`, Opt+F -> `ƒ`, and Opt+D -> `∂` with no ALT flag.
    // Enabled by default on macOS and opt-in (`macos_option_shortcuts = true`) elsewhere so
    // Linux/Windows users can still type `µ`/`®` via AltGr unless they opt in for Mac remote sessions.
    // Note: do NOT match `’` (curly apostrophe), `ç` (French/Portuguese/Turkish), or `ß`
    // (German/Austrian QWERTZ primary letter key), as users legitimately type/paste them in prose
    // (use `Alt+S` or `/stash` for draft stashing, and `Alt+C` / `F5` / `/copy` for copy picker).
    if macos_option_chars {
        match key.code {
            KeyCode::Char('π' | '∏') => return Some(AltShortcut::Provider),
            KeyCode::Char('µ' | 'μ') => return Some(AltShortcut::Model),
            KeyCode::Char('®') => return Some(AltShortcut::RawScrollback),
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
            state.composer.clear();
            state.on_composer_edited();
            state.last_ctrl_c_at = None;
            state.set_info_toast("Cleared prompt draft. Press Ctrl+C twice to quit.");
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

    // Pending `ask_user` structured clarification card takes precedence over approvals/copy/composer.
    if state.pending_question.is_some() {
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
                if !text.is_empty() {
                    if state.queue_follow_up(&text) {
                        let _ = state.composer.take_and_record();
                        state.on_composer_edited();
                    } else {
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
            KeyCode::Char('r') => {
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
            } else if !state.composer.text.is_empty() {
                state.composer.clear();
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
        KeyCode::Right => state.composer.move_right(),
        KeyCode::Home => state.composer.move_home(),
        KeyCode::End => state.composer.move_end(),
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

fn handle_overlay_key(
    state: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    let Some(mut overlay) = state.overlay.take() else {
        return LoopEffect::None;
    };
    state.screen_selection = None;

    // Handle `Esc` carefully: inside Diff opened from Agents return to Agents; inside AgentDetailView
    // return to list; inside filterable modals clear filter first.
    if key.code == KeyCode::Esc {
        match &mut overlay {
            Overlay::Diff { return_to, .. } => {
                state.diff_cache.borrow_mut().clear();
                if let Some(prev) = return_to.take() {
                    state.overlay = Some(*prev);
                } else {
                    state.overlay_scroll = 0;
                }
                return LoopEffect::None;
            }
            Overlay::Agents { selected, detail } if detail.is_some() => {
                if let Some(view) = detail.take() {
                    *selected = view
                        .resolve_index(&state.subagent_order)
                        .unwrap_or(*selected)
                        .min(state.subagent_order.len().saturating_sub(1));
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Commands { selected, detail }
                if detail.as_ref().is_some_and(|v| v.return_to_list) =>
            {
                if let Some(view) = detail.take() {
                    let items = state.command_summaries();
                    *selected = items
                        .iter()
                        .position(|i| i.id == view.id)
                        .unwrap_or(0);
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Skills { detail_scroll, .. } if detail_scroll.is_some() => {
                *detail_scroll = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Providers {
                endpoint_editor, ..
            } if endpoint_editor.is_some() => {
                let return_to_picker = endpoint_editor
                    .as_ref()
                    .is_some_and(|e| e.return_to_picker);
                *endpoint_editor = None;
                if return_to_picker {
                    state.overlay = Some(overlay);
                }
                return LoopEffect::None;
            }
            Overlay::Sessions { .. } if state.confirm_delete_session.is_some() => {
                state.confirm_delete_session = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Mcp(mcp) if mcp.add_form.is_some() => {
                mcp.add_form = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Mcp(mcp) if mcp.detail.is_some() => {
                if let Some(detail) = mcp.detail.as_mut() {
                    if detail.filtering {
                        detail.filtering = false;
                    } else if !detail.filter.is_empty() {
                        detail.filter.clear();
                        detail.selected_tool = 0;
                    } else {
                        mcp.detail = None;
                    }
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Mcp(mcp) if mcp.confirm_delete.is_some() => {
                mcp.confirm_delete = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Providers {
                confirm_delete_profile,
                ..
            } if confirm_delete_profile.is_some() => {
                *confirm_delete_profile = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Providers { api_key_prompt, .. } if api_key_prompt.is_some() => {
                *api_key_prompt = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Stats { cost_prompt, .. } if cost_prompt.is_some() => {
                *cost_prompt = None;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Models { filter, selected, .. }
            | Overlay::Sessions { filter, selected, .. }
            | Overlay::Providers { filter, selected, .. }
            | Overlay::Copy { filter, selected, .. }
                if !filter.is_empty() =>
            {
                filter.clear();
                *selected = 0;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::Search {
                query,
                hits,
                selected,
                searching,
            } if !query.is_empty() => {
                query.clear();
                hits.clear();
                *selected = 0;
                *searching = false;
                state.search_seq = state.search_seq.wrapping_add(1);
                state
                    .search_cancel_gen
                    .store(state.search_seq, Ordering::Release);
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::HistorySearch { query, selected } if !query.is_empty() => {
                query.clear();
                *selected = 0;
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }
            Overlay::TrustWorkspace => {
                state.overlay_scroll = 0;
                state.screen_selection = None;
                state.decline_workspace_trust();
                return LoopEffect::None;
            }
            Overlay::Themes {
                original_theme,
                original_palette,
                ..
            } => {
                crate::ui::apply_live_theme(original_theme.clone(), *original_palette);
                state.overlay_scroll = 0;
                state.screen_selection = None;
                return LoopEffect::None;
            }
            Overlay::ThemeEditor(editor) => {
                match editor.handle_key(key) {
                    crate::ui::ThemeEditorOutcome::Continue => {
                        state.overlay = Some(overlay);
                    }
                    crate::ui::ThemeEditorOutcome::Cancel { return_to_picker } => {
                        state.overlay_scroll = 0;
                        state.screen_selection = None;
                        if return_to_picker {
                            state.open_themes_overlay();
                        }
                    }
                    crate::ui::ThemeEditorOutcome::Saved { slug, label } => {
                        let _ = state.commit_theme_selection(&slug);
                        state.set_toast(format!("Saved & applied theme `{label}` (`{slug}`)."));
                        state.overlay_scroll = 0;
                        state.screen_selection = None;
                    }
                }
                return LoopEffect::None;
            }
            Overlay::Search { .. } => {
                state.search_seq = state.search_seq.wrapping_add(1);
                state
                    .search_cancel_gen
                    .store(state.search_seq, Ordering::Release);
                state.overlay_scroll = 0;
                state.screen_selection = None;
                return LoopEffect::None;
            }
            _ => {
                state.confirm_delete_session = None;
                state.overlay_scroll = 0;
                state.screen_selection = None;
                return LoopEffect::None;
            }
        }
    }

    let no_ctrl_alt = !key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);

    match &mut overlay {
        Overlay::Help => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Up => {
                    state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    state.overlay_scroll = state.overlay_scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => state.overlay_scroll = 0,
                KeyCode::Char('G') if no_ctrl_alt => state.overlay_scroll = max_scroll,
                KeyCode::Enter => {
                    state.overlay_scroll = 0;
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    state.overlay_scroll = 0;
                    return LoopEffect::None;
                }
                KeyCode::F(1) => {
                    state.overlay_scroll = 0;
                    state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
                    return LoopEffect::None;
                }
                KeyCode::Char('?') if no_ctrl_alt => {
                    state.overlay_scroll = 0;
                    state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Mcp(mcp) => {
            if let Some(form) = mcp.add_form.as_mut() {
                // Inline "Add MCP Server" form.
                if is_ctrl_shortcut(key.modifiers) && key.code == KeyCode::Char('s') {
                    let form_clone = form.clone();
                    match state.add_mcp_server_from_form(&form_clone, false) {
                        Ok(added_name) => {
                            mcp.draft_enabled.insert(added_name.clone(), true);
                            mcp.draft_trust_ro.insert(added_name.clone(), false);
                            mcp.draft_disabled_tools.entry(added_name.clone()).or_default();
                            let names = state.mcp_overlay_server_names();
                            if let Some(pos) = names.iter().position(|n| n == &added_name) {
                                mcp.selected = pos;
                            }
                            mcp.add_form = None;
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        Err(err) => {
                            form.error = Some(err);
                        }
                    }
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                }
                match key.code {
                    KeyCode::Tab | KeyCode::Down => {
                        form.field = (form.field + 1) % form.field_count();
                        form.error = None;
                    }
                    KeyCode::BackTab | KeyCode::Up => {
                        let n = form.field_count();
                        form.field = if form.field == 0 { n - 1 } else { form.field - 1 };
                        form.error = None;
                    }
                    KeyCode::Char(' ') | KeyCode::Left | KeyCode::Right if form.field == 1 => {
                        form.is_http = !form.is_http;
                        if form.field >= form.field_count() {
                            form.field = 0;
                        }
                        form.error = None;
                    }
                    KeyCode::Char('h' | 'l') if form.field == 1 && no_ctrl_alt => {
                        form.is_http = !form.is_http;
                        form.error = None;
                    }
                    KeyCode::Enter => {
                        let form_clone = form.clone();
                        match state.add_mcp_server_from_form(&form_clone, true) {
                            Ok(added_name) => {
                                mcp.draft_enabled.insert(added_name.clone(), true);
                                mcp.draft_trust_ro.insert(added_name.clone(), false);
                                mcp.draft_disabled_tools.entry(added_name.clone()).or_default();
                                let names = state.mcp_overlay_server_names();
                                if let Some(pos) = names.iter().position(|n| n == &added_name) {
                                    mcp.selected = pos;
                                }
                                mcp.add_form = None;
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            Err(err) => {
                                form.error = Some(err);
                            }
                        }
                    }
                    KeyCode::Backspace => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            pop_grapheme(buf);
                            form.error = None;
                        }
                    }
                    KeyCode::Char('u') if is_ctrl_shortcut(key.modifiers) => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            buf.clear();
                            form.error = None;
                        }
                    }
                    KeyCode::Char('w') if is_ctrl_shortcut(key.modifiers) => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            pop_filter_word(buf);
                            form.error = None;
                        }
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        let target_buf = match form.field {
                            0 => Some(&mut form.name),
                            2 => Some(&mut form.target),
                            3 if form.is_http => Some(&mut form.bearer_token_env),
                            _ => None,
                        };
                        if let Some(buf) = target_buf {
                            buf.push(ch);
                            form.error = None;
                        }
                    }
                    _ => {}
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }

            // Server detail & per-tool inspector view inside `/mcp`.
            if mcp.detail.is_some() {
                let server_name = mcp.detail.as_ref().unwrap().server_name.clone();
                let is_filtering = mcp.detail.as_ref().unwrap().filtering;
                if is_filtering {
                    if let Some(detail) = mcp.detail.as_mut() {
                        match key.code {
                            KeyCode::Enter | KeyCode::Down | KeyCode::Up => {
                                detail.filtering = false;
                            }
                            KeyCode::Backspace => {
                                pop_grapheme(&mut detail.filter);
                                detail.selected_tool = 0;
                            }
                            KeyCode::Char('u') if is_ctrl_shortcut(key.modifiers) => {
                                detail.filter.clear();
                                detail.selected_tool = 0;
                            }
                            KeyCode::Char('w') if is_ctrl_shortcut(key.modifiers) => {
                                pop_filter_word(&mut detail.filter);
                                detail.selected_tool = 0;
                            }
                            KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                                detail.filter.push(ch);
                                detail.selected_tool = 0;
                            }
                            _ => {}
                        }
                    }
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                }

                let cur_sub_tab = mcp.detail.as_ref().unwrap().sub_tab;
                let cur_filter = mcp.detail.as_ref().unwrap().filter.clone();
                let filtered_tools = if cur_sub_tab == 0 {
                    state.mcp_filtered_server_tools(&server_name, &cur_filter)
                } else {
                    Vec::new()
                };
                let tool_total = filtered_tools.len();
                if let Some(detail) = mcp.detail.as_mut()
                    && detail.selected_tool >= tool_total
                    && tool_total > 0
                {
                    detail.selected_tool = tool_total - 1;
                }

                if no_ctrl_alt {
                    match key.code {
                        KeyCode::Char('q' | 'Q') | KeyCode::Backspace => {
                            mcp.detail = None;
                        }
                        KeyCode::Char('1') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = 0;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Char('2') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = 1;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Char('3') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = 2;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = (d.sub_tab + 1) % 3;
                                d.scroll = 0;
                            }
                        }
                        KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.sub_tab = if d.sub_tab == 0 { 2 } else { d.sub_tab - 1 };
                                d.scroll = 0;
                            }
                        }
                        KeyCode::Char('/') if cur_sub_tab == 0 => {
                            if let Some(d) = mcp.detail.as_mut() {
                                d.filtering = true;
                            }
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                if d.sub_tab == 0 {
                                    if tool_total > 0 {
                                        d.selected_tool = if d.selected_tool == 0 {
                                            tool_total - 1
                                        } else {
                                            d.selected_tool - 1
                                        };
                                    }
                                } else {
                                    let max_scroll = state.overlay_max_scroll.get();
                                    d.scroll = d.scroll.min(max_scroll).saturating_sub(1);
                                }
                            }
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            if let Some(d) = mcp.detail.as_mut() {
                                if d.sub_tab == 0 {
                                    if tool_total > 0 {
                                        d.selected_tool = if d.selected_tool + 1 >= tool_total {
                                            0
                                        } else {
                                            d.selected_tool + 1
                                        };
                                    }
                                } else {
                                    let max_scroll = state.overlay_max_scroll.get();
                                    d.scroll = d.scroll.saturating_add(1).min(max_scroll);
                                }
                            }
                        }
                        KeyCode::PageUp if cur_sub_tab != 0 => {
                            if let Some(d) = mcp.detail.as_mut() {
                                let max_scroll = state.overlay_max_scroll.get();
                                d.scroll = d.scroll.min(max_scroll).saturating_sub(10);
                            }
                        }
                        KeyCode::PageDown if cur_sub_tab != 0 => {
                            if let Some(d) = mcp.detail.as_mut() {
                                let max_scroll = state.overlay_max_scroll.get();
                                d.scroll = d.scroll.saturating_add(10).min(max_scroll);
                            }
                        }
                        KeyCode::Char(' ') if cur_sub_tab == 0 => {
                            if let Some(d) = mcp.detail.as_ref()
                                && let Some(tool) = filtered_tools.get(d.selected_tool)
                            {
                                if !state.config.mcp.contains_key(&server_name) {
                                    state.set_warn_toast("Server is not editable in active config.");
                                } else {
                                    let set = mcp
                                        .draft_disabled_tools
                                        .entry(server_name.clone())
                                        .or_default();
                                    let already_disabled = set.remove(&tool.remote_name)
                                        | set.remove(&tool.qualified_name);
                                    if !already_disabled {
                                        set.insert(tool.remote_name.clone());
                                    }
                                }
                            }
                        }
                        KeyCode::Char('a' | 'A') if cur_sub_tab == 0 => {
                            if !state.config.mcp.contains_key(&server_name) {
                                state.set_warn_toast("Server is not editable in active config.");
                            } else if !filtered_tools.is_empty() {
                                let set = mcp
                                    .draft_disabled_tools
                                    .entry(server_name.clone())
                                    .or_default();
                                for tool in &filtered_tools {
                                    set.remove(&tool.remote_name);
                                    set.remove(&tool.qualified_name);
                                }
                                state.set_info_toast(format!(
                                    "Enabled {} tool(s) on `{server_name}` (Enter to apply · s to save).",
                                    filtered_tools.len()
                                ));
                            }
                        }
                        KeyCode::Char('n' | 'N') if cur_sub_tab == 0 => {
                            if !state.config.mcp.contains_key(&server_name) {
                                state.set_warn_toast("Server is not editable in active config.");
                            } else if !filtered_tools.is_empty() {
                                let set = mcp
                                    .draft_disabled_tools
                                    .entry(server_name.clone())
                                    .or_default();
                                for tool in &filtered_tools {
                                    set.insert(tool.remote_name.clone());
                                }
                                state.set_info_toast(format!(
                                    "Disabled {} tool(s) on `{server_name}` (Enter to apply · s to save).",
                                    filtered_tools.len()
                                ));
                            }
                        }
                        KeyCode::Char('t' | 'T') => {
                            if let Some(cfg) = state.config.mcp.get(&server_name) {
                                let cur = mcp
                                    .draft_trust_ro
                                    .get(&server_name)
                                    .copied()
                                    .unwrap_or(cfg.trust_readonly_hints);
                                mcp.draft_trust_ro.insert(server_name.clone(), !cur);
                            }
                        }
                        KeyCode::Char('r' | 'R') => {
                            if state.mcp_draft_has_changes(mcp) {
                                let _ = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    false,
                                );
                            }
                            crate::spawn_mcp_connect_with_pending(state, tx);
                            state.set_info_toast("Reconnecting MCP servers…");
                        }
                        KeyCode::Char('o' | 'O') => {
                            if state.config.mcp.get(&server_name).is_some_and(|c| c.is_http()) {
                                state.overlay_scroll = 0;
                                state.push_notice(
                                    format!(
                                        "Starting OAuth 2.0 PKCE login for MCP server `{server_name}`…"
                                    ),
                                    false,
                                );
                                return dispatch_action(
                                    state,
                                    CommandAction::McpAuth {
                                        server: server_name,
                                    },
                                    tx,
                                );
                            } else {
                                state.set_warn_toast(format!(
                                    "`{server_name}` is a stdio server (OAuth applies to HTTP servers only)."
                                ));
                            }
                        }
                        KeyCode::Enter => {
                            if state.mcp_draft_has_changes(mcp) {
                                let reconnect = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    false,
                                );
                                if reconnect {
                                    crate::spawn_mcp_connect_with_pending(state, tx);
                                }
                            }
                            mcp.detail = None;
                        }
                        KeyCode::Char('s' | 'S') => {
                            if state.mcp_draft_has_changes(mcp) {
                                let reconnect = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    true,
                                );
                                if reconnect {
                                    crate::spawn_mcp_connect_with_pending(state, tx);
                                }
                                mcp.detail = None;
                            } else {
                                state.set_info_toast("No pending MCP changes to save.");
                            }
                        }
                        _ => {}
                    }
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }

            let server_names = state.mcp_overlay_server_names();
            let total = server_names.len();
            if mcp.selected >= total && total > 0 {
                mcp.selected = total - 1;
            }
            let selected_name = server_names.get(mcp.selected).cloned();

            // `Ctrl+D` deletes the selected server (two-press confirm, matching `/provider`).
            if is_ctrl_shortcut(key.modifiers) && key.code == KeyCode::Char('d') && mcp.tab == 0 {
                if let Some(name) = selected_name.as_deref() {
                    if !state.config.mcp.contains_key(name) {
                        state.set_warn_toast(format!("`{name}` is not editable in config."));
                    } else if mcp.confirm_delete.as_deref() == Some(name) {
                        mcp.confirm_delete = None;
                        match state.remove_mcp_server(name) {
                            Ok(()) => {
                                mcp.draft_enabled.remove(name);
                                mcp.draft_trust_ro.remove(name);
                                mcp.draft_disabled_tools.remove(name);
                                let new_len = state.mcp_overlay_server_names().len();
                                if mcp.selected >= new_len && new_len > 0 {
                                    mcp.selected = new_len - 1;
                                }
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            Err(err) => state.set_warn_toast(err),
                        }
                    } else {
                        mcp.confirm_delete = Some(name.to_string());
                        state.set_warn_toast(format!(
                            "Press x or Ctrl+D again to remove MCP server `{name}` (Esc cancels)."
                        ));
                    }
                }
                state.overlay = Some(overlay);
                return LoopEffect::None;
            }

            if no_ctrl_alt {
                match key.code {
                    KeyCode::Char('1') => {
                        mcp.tab = 0;
                        mcp.confirm_delete = None;
                        state.overlay_scroll = 0;
                    }
                    KeyCode::Char('2') => {
                        mcp.tab = 1;
                        mcp.confirm_delete = None;
                        state.overlay_scroll = 0;
                    }
                    KeyCode::Tab | KeyCode::BackTab => {
                        mcp.tab = if mcp.tab == 0 { 1 } else { 0 };
                        mcp.confirm_delete = None;
                        state.overlay_scroll = 0;
                    }
                    KeyCode::Left | KeyCode::Char('h') => {
                        if mcp.tab != 0 {
                            mcp.tab = 0;
                            mcp.confirm_delete = None;
                            state.overlay_scroll = 0;
                        }
                    }
                    KeyCode::Right | KeyCode::Char('l' | 'd' | 'D' | 'i' | 'I') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name {
                            mcp.detail = Some(crate::state::McpServerDetailView {
                                server_name: name,
                                ..Default::default()
                            });
                        }
                    }
                    KeyCode::Char('e' | 'E') => {
                        state.overlay_scroll = 0;
                        return LoopEffect::EditConfig;
                    }
                    KeyCode::Char('q' | 'Q') => {
                        state.overlay_scroll = 0;
                        return LoopEffect::None;
                    }
                    KeyCode::Char('a' | 'A') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        mcp.add_form = Some(crate::state::McpAddForm::new());
                    }
                    KeyCode::Char('m' | 'M') if mcp.tab == 0 => {
                        if state.enable_global_mcp_tool() {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                    }
                    KeyCode::Char('r' | 'R') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if state.mcp_draft_has_changes(mcp) {
                            let _ = state.apply_mcp_draft(
                                &mcp.draft_enabled,
                                &mcp.draft_trust_ro,
                                &mcp.draft_disabled_tools,
                                false,
                            );
                        }
                        crate::spawn_mcp_connect_with_pending(state, tx);
                        state.set_info_toast("Reconnecting MCP servers…");
                    }
                    KeyCode::Char('o' | 'O') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name {
                            if state.config.mcp.get(&name).is_some_and(|c| c.is_http()) {
                                state.overlay_scroll = 0;
                                state.push_notice(
                                    format!("Starting OAuth 2.0 PKCE login for MCP server `{name}`…"),
                                    false,
                                );
                                return dispatch_action(
                                    state,
                                    CommandAction::McpAuth { server: name },
                                    tx,
                                );
                            } else {
                                state.set_warn_toast(format!(
                                    "`{name}` is a stdio server (OAuth applies to HTTP servers only)."
                                ));
                            }
                        }
                    }
                    KeyCode::Char('x' | 'X') | KeyCode::Delete if mcp.tab == 0 => {
                        if let Some(name) = selected_name.as_deref() {
                            if !state.config.mcp.contains_key(name) {
                                state.set_warn_toast(format!("`{name}` is not editable in config."));
                            } else if mcp.confirm_delete.as_deref() == Some(name) {
                                mcp.confirm_delete = None;
                                match state.remove_mcp_server(name) {
                                    Ok(()) => {
                                        mcp.draft_enabled.remove(name);
                                        mcp.draft_trust_ro.remove(name);
                                        mcp.draft_disabled_tools.remove(name);
                                        let new_len = state.mcp_overlay_server_names().len();
                                        if mcp.selected >= new_len && new_len > 0 {
                                            mcp.selected = new_len - 1;
                                        }
                                        crate::spawn_mcp_connect_with_pending(state, tx);
                                    }
                                    Err(err) => state.set_warn_toast(err),
                                }
                            } else {
                                mcp.confirm_delete = Some(name.to_string());
                                state.set_warn_toast(format!(
                                    "Press x again to remove MCP server `{name}` (Esc cancels)."
                                ));
                            }
                        }
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        mcp.confirm_delete = None;
                        if mcp.tab == 0 {
                            if total > 0 {
                                mcp.selected = if mcp.selected == 0 {
                                    total - 1
                                } else {
                                    mcp.selected - 1
                                };
                            }
                        } else {
                            let max_scroll = state.overlay_max_scroll.get();
                            state.overlay_scroll =
                                state.overlay_scroll.min(max_scroll).saturating_sub(1);
                        }
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        mcp.confirm_delete = None;
                        if mcp.tab == 0 {
                            if total > 0 {
                                mcp.selected = if mcp.selected + 1 >= total {
                                    0
                                } else {
                                    mcp.selected + 1
                                };
                            }
                        } else {
                            let max_scroll = state.overlay_max_scroll.get();
                            state.overlay_scroll =
                                state.overlay_scroll.saturating_add(1).min(max_scroll);
                        }
                    }
                    KeyCode::PageUp if mcp.tab == 1 => {
                        let max_scroll = state.overlay_max_scroll.get();
                        state.overlay_scroll =
                            state.overlay_scroll.min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown if mcp.tab == 1 => {
                        let max_scroll = state.overlay_max_scroll.get();
                        state.overlay_scroll =
                            state.overlay_scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Char(' ') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name {
                            if let Some(cfg) = state.config.mcp.get(&name) {
                                let cur = mcp
                                    .draft_enabled
                                    .get(&name)
                                    .copied()
                                    .unwrap_or(cfg.enabled);
                                mcp.draft_enabled.insert(name, !cur);
                            } else {
                                state.set_warn_toast("Server is not in active config.");
                            }
                        }
                    }
                    KeyCode::Char('t' | 'T') if mcp.tab == 0 => {
                        mcp.confirm_delete = None;
                        if let Some(name) = selected_name
                            && let Some(cfg) = state.config.mcp.get(&name)
                        {
                            let cur = mcp
                                .draft_trust_ro
                                .get(&name)
                                .copied()
                                .unwrap_or(cfg.trust_readonly_hints);
                            mcp.draft_trust_ro.insert(name, !cur);
                        }
                    }
                    KeyCode::Enter => {
                        if mcp.tab == 0 {
                            if state.mcp_draft_has_changes(mcp) {
                                let reconnect = state.apply_mcp_draft(
                                    &mcp.draft_enabled,
                                    &mcp.draft_trust_ro,
                                    &mcp.draft_disabled_tools,
                                    false,
                                );
                                if reconnect {
                                    crate::spawn_mcp_connect_with_pending(state, tx);
                                }
                                state.overlay_scroll = 0;
                                return LoopEffect::None;
                            }
                            if let Some(name) = selected_name {
                                mcp.detail = Some(crate::state::McpServerDetailView {
                                    server_name: name,
                                    ..Default::default()
                                });
                                state.overlay = Some(overlay);
                                return LoopEffect::None;
                            }
                        }
                        state.overlay_scroll = 0;
                        return LoopEffect::None;
                    }
                    KeyCode::Char('s' | 'S') if mcp.tab == 0 => {
                        if state.mcp_draft_has_changes(mcp) {
                            let reconnect = state.apply_mcp_draft(
                                &mcp.draft_enabled,
                                &mcp.draft_trust_ro,
                                &mcp.draft_disabled_tools,
                                true,
                            );
                            if reconnect {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            state.overlay_scroll = 0;
                            return LoopEffect::None;
                        } else {
                            state.set_info_toast("No pending MCP changes to save.");
                        }
                    }
                    _ => {}
                }
            }
        }
        Overlay::TrustWorkspace => {
            let max_scroll = state.overlay_max_scroll.get();
            if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::PageUp => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Char('y') | KeyCode::Char('Y') => {
                        state.overlay_scroll = 0;
                        let action = state.approve_workspace_trust(true);
                        return dispatch_action(state, action, tx);
                    }
                    KeyCode::Char('o') | KeyCode::Char('O') => {
                        state.overlay_scroll = 0;
                        let action = state.approve_workspace_trust(false);
                        return dispatch_action(state, action, tx);
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Char('q') => {
                        state.overlay_scroll = 0;
                        state.decline_workspace_trust();
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Tools { draft, selected } => {
            use entropy::{ToolId, ToolPreset};
            let total = ToolId::ALL.len();
            if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        *selected = if *selected == 0 {
                            total.saturating_sub(1)
                        } else {
                            *selected - 1
                        };
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        *selected = if *selected + 1 >= total {
                            0
                        } else {
                            *selected + 1
                        };
                    }
                    KeyCode::Char(' ') => {
                        if let Some(&id) = ToolId::ALL.get(*selected) {
                            let hard_locked = match id {
                                ToolId::Write | ToolId::Edit | ToolId::ApplyPatch => {
                                    !state.build_capabilities.edits
                                }
                                ToolId::Bash => !state.build_capabilities.bash,
                                ToolId::Subagent | ToolId::Swarm => {
                                    !state.build_capabilities.subagents
                                }
                                _ => false,
                            };
                            if hard_locked {
                                state.set_warn_toast(format!(
                                    "`{}` is disabled by CLI capability flags.",
                                    id.as_str()
                                ));
                            } else {
                                let now_on = draft.toggle(id);
                                if id == ToolId::Swarm && now_on && !draft.subagent {
                                    draft.subagent = true;
                                }
                            }
                        }
                    }
                    KeyCode::Char('1') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::Default);
                    }
                    KeyCode::Char('2') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::Lean);
                    }
                    KeyCode::Char('3') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::Minimal);
                    }
                    KeyCode::Char('4') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::ReadOnly);
                    }
                    KeyCode::Char('5') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::ChatOnly);
                    }
                    KeyCode::Char('6') => {
                        *draft = entropy::ToolSet::from_preset(ToolPreset::All);
                    }
                    KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
                        let next_preset = match draft.matching_preset() {
                            Some(ToolPreset::Default) => ToolPreset::Lean,
                            Some(ToolPreset::Lean) => ToolPreset::Minimal,
                            Some(ToolPreset::Minimal) => ToolPreset::ReadOnly,
                            Some(ToolPreset::ReadOnly) => ToolPreset::ChatOnly,
                            Some(ToolPreset::ChatOnly) => ToolPreset::All,
                            Some(ToolPreset::All) | None => ToolPreset::Default,
                        };
                        *draft = entropy::ToolSet::from_preset(next_preset);
                    }
                    KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => {
                        let prev_preset = match draft.matching_preset() {
                            Some(ToolPreset::Default) | None => ToolPreset::All,
                            Some(ToolPreset::Lean) => ToolPreset::Default,
                            Some(ToolPreset::Minimal) => ToolPreset::Lean,
                            Some(ToolPreset::ReadOnly) => ToolPreset::Minimal,
                            Some(ToolPreset::ChatOnly) => ToolPreset::ReadOnly,
                            Some(ToolPreset::All) => ToolPreset::ChatOnly,
                        };
                        *draft = entropy::ToolSet::from_preset(prev_preset);
                    }
                    KeyCode::Enter => {
                        let next = *draft;
                        let reconnect = state.apply_toolset_with_confirm(
                            next,
                            crate::state::ToolSaveTarget::SessionOnly,
                        );
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('m') | KeyCode::Char('M') => {
                        if state.connection.model.trim().is_empty() {
                            state.set_warn_toast("No active model selected.");
                        } else {
                            let next = *draft;
                            let reconnect = state.apply_toolset_with_confirm(
                                next,
                                crate::state::ToolSaveTarget::Model,
                            );
                            if reconnect {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Char('s') | KeyCode::Char('S') => {
                        let next = *draft;
                        let reconnect = state.apply_toolset_with_confirm(
                            next,
                            crate::state::ToolSaveTarget::Global,
                        );
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('p') | KeyCode::Char('P') => {
                        if state
                            .connection
                            .profile
                            .as_deref()
                            .is_none_or(|s| s.trim().is_empty())
                        {
                            state.set_warn_toast("No named profile active.");
                        } else {
                            let next = *draft;
                            let reconnect = state.apply_toolset_with_confirm(
                                next,
                                crate::state::ToolSaveTarget::Profile,
                            );
                            if reconnect {
                                crate::spawn_mcp_connect_with_pending(state, tx);
                            }
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Char('q') => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            } else if key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('s') | KeyCode::Char('S'))
            {
                let next = *draft;
                let reconnect = state
                    .apply_toolset_with_confirm(next, crate::state::ToolSaveTarget::Global);
                if reconnect {
                    crate::spawn_mcp_connect_with_pending(state, tx);
                }
                return LoopEffect::None;
            }
        }
        Overlay::WebToolsConfirm {
            pending_toolset,
            save_target,
            offline_sandbox,
        } => {
            let max_scroll = state.overlay_max_scroll.get();
            if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') if !*offline_sandbox => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Up => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::Char('s') | KeyCode::Char('S') if !*offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect = state.confirm_web_tools(true, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') if *offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect = state.confirm_web_tools(true, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('y') | KeyCode::Char('Y') if !*offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect =
                            state.confirm_web_tools(false, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('k') | KeyCode::Char('K') if *offline_sandbox => {
                        state.overlay_scroll = 0;
                        let reconnect =
                            state.confirm_web_tools(false, *pending_toolset, *save_target);
                        if reconnect {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('q') => {
                        state.overlay_scroll = 0;
                        state.push_notice("Cancelled web tool change.", false);
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::MinimalConfirm => {
            let max_scroll = state.overlay_max_scroll.get();
            if no_ctrl_alt {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::PageUp => {
                        state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown => {
                        state.overlay_scroll = state.overlay_scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Char('y') | KeyCode::Char('Y') => {
                        state.overlay_scroll = 0;
                        state.enable_minimal_context(false);
                        if state.minimal_context
                            && (state.mcp_manager.is_some() || state.mcp_pending.is_some())
                        {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('s') | KeyCode::Char('S') => {
                        state.overlay_scroll = 0;
                        state.enable_minimal_context(true);
                        if state.minimal_context
                            && (state.mcp_manager.is_some() || state.mcp_pending.is_some())
                        {
                            crate::spawn_mcp_connect_with_pending(state, tx);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Char('q') => {
                        state.overlay_scroll = 0;
                        state.push_notice("Cancelled — staying in standard mode.", false);
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Shortcuts { scroll } => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                KeyCode::Enter | KeyCode::F(1) => {
                    return LoopEffect::None;
                }
                KeyCode::Char('q' | '?') if no_ctrl_alt => {
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Entropy {
            anim_tick,
            remaining,
            fullscreen,
            paused,
        } => match key.code {
            KeyCode::Char(' ') if no_ctrl_alt => {
                if *remaining == Some(0) {
                    *anim_tick = 0;
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                    *paused = false;
                } else {
                    *paused = !*paused;
                }
            }
            KeyCode::Char('r' | 'R') if no_ctrl_alt => {
                *anim_tick = 0;
                *paused = false;
                if remaining.is_some() {
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                }
            }
            KeyCode::Enter => {
                *anim_tick = 0;
                *paused = false;
                if remaining.is_some() {
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                }
            }
            KeyCode::Char('f' | 'F') if no_ctrl_alt => {
                *fullscreen = !*fullscreen;
                *paused = false;
                if *fullscreen {
                    *remaining = None;
                } else {
                    *anim_tick = 0;
                    *remaining = Some(crate::ui::entropy_3d::LOOP_TICKS);
                }
            }
            KeyCode::Char('q' | 'Q') if no_ctrl_alt => {
                return LoopEffect::None;
            }
            _ => {}
        },
        Overlay::Stats {
            summary,
            selected,
            cost_prompt,
        } => {
            if let Some(prompt) = cost_prompt.as_mut() {
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('u') => {
                            prompt.input.clear();
                            prompt.error = None;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(&mut prompt.input);
                            prompt.error = None;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Backspace => {
                            pop_grapheme(&mut prompt.input);
                            prompt.error = None;
                        }
                        KeyCode::Enter => {
                            let model_name = prompt.model.clone();
                            let raw_input = prompt.input.clone();
                            match entropy::parse_custom_pricing_input(&raw_input) {
                                Ok(parsed_rate) => {
                                    state.set_custom_model_pricing(&model_name, parsed_rate);
                                    let refreshed = state.build_usage_stats_summary();
                                    let new_idx = refreshed
                                        .models
                                        .iter()
                                        .position(|m| m.record.model == model_name)
                                        .unwrap_or(0);
                                    **summary = refreshed;
                                    *selected = new_idx;
                                    *cost_prompt = None;
                                    if let Some(rate) = parsed_rate {
                                        state.set_toast(format!(
                                            "Saved rate for `{model_name}`: ${:.4} in / ${:.4} out per 1M.",
                                            rate.input_per_mtok, rate.output_per_mtok
                                        ));
                                    } else {
                                        state.set_info_toast(format!(
                                            "Cleared custom rate for `{model_name}`."
                                        ));
                                    }
                                }
                                Err(err) => {
                                    prompt.error = Some(err);
                                }
                            }
                        }
                        KeyCode::Char(c) if no_ctrl_alt && !c.is_control() => {
                            prompt.input.push(c);
                            prompt.error = None;
                        }
                        _ => {}
                    }
                }
            } else {
                let len = summary.models.len();
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if len > 0 => {
                        *selected = (*selected + 1).min(len - 1);
                    }
                    KeyCode::Char('j') if no_ctrl_alt && len > 0 => {
                        *selected = (*selected + 1).min(len - 1);
                    }
                    KeyCode::PageUp => {
                        *selected = selected.saturating_sub(8);
                    }
                    KeyCode::PageDown if len > 0 => {
                        *selected = (*selected + 8).min(len - 1);
                    }
                    KeyCode::Home => {
                        *selected = 0;
                    }
                    KeyCode::Char('g') if no_ctrl_alt => {
                        *selected = 0;
                    }
                    KeyCode::End if len > 0 => {
                        *selected = len - 1;
                    }
                    KeyCode::Char('G') if no_ctrl_alt && len > 0 => {
                        *selected = len - 1;
                    }
                    KeyCode::Char('c' | 'C') if no_ctrl_alt && len > 0 => {
                        let idx = (*selected).min(len - 1);
                        let item = &summary.models[idx];
                        let prefill = entropy::lookup_custom_pricing(
                            &state.config.model_pricing,
                            &item.record.model,
                        )
                        .map(|p| {
                            if (p.input_per_mtok - p.output_per_mtok).abs() < 1e-9 {
                                format!("{}", p.input_per_mtok)
                            } else {
                                format!("{} / {}", p.input_per_mtok, p.output_per_mtok)
                            }
                        })
                        .unwrap_or_default();
                        *cost_prompt = Some(crate::state::StatsCostPrompt {
                            model: item.record.model.clone(),
                            is_local: item.record.is_local,
                            input: prefill,
                            error: None,
                        });
                    }
                    KeyCode::Char('e' | 'E') if no_ctrl_alt => {
                        match state.export_usage_stats(
                            summary,
                            entropy::StatsExportFormat::Json,
                            None,
                        ) {
                            Ok(dest) => {
                                state.set_toast(format!("Exported JSON stats to {}", dest.display()));
                            }
                            Err(err) => {
                                state.set_error_toast(format!("JSON export failed: {err}"));
                            }
                        }
                    }
                    KeyCode::Char('v' | 'V') if no_ctrl_alt => {
                        match state.export_usage_stats(
                            summary,
                            entropy::StatsExportFormat::Csv,
                            None,
                        ) {
                            Ok(dest) => {
                                state.set_toast(format!("Exported CSV stats to {}", dest.display()));
                            }
                            Err(err) => {
                                state.set_error_toast(format!("CSV export failed: {err}"));
                            }
                        }
                    }
                    KeyCode::Char('r' | 'R') if no_ctrl_alt => {
                        spawn_stats_refresh(state, tx);
                        state.set_toast("Refreshing token stats…");
                    }
                    KeyCode::Char('q' | 'Q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Commands { selected, detail } => {
            // `Ctrl+B` or `F6` cleanly toggles the Commands overlay closed.
            if (is_ctrl_shortcut(key.modifiers) && key.code == KeyCode::Char('b'))
                || key.code == KeyCode::F(6)
            {
                return LoopEffect::None;
            }
            let items = state.command_summaries();
            let total = items.len();
            let no_ctrl_alt = !key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
            if let Some(view) = detail.as_mut() {
                if total == 0 {
                    *detail = None;
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                }
                let idx = items
                    .iter()
                    .position(|i| i.id == view.id)
                    .unwrap_or(0);
                let max_scroll = state.overlay_max_scroll.get();
                let cur_scroll = if view.follow {
                    max_scroll
                } else {
                    view.scroll.min(max_scroll)
                };
                let macos_opt_chars = state.config.macos_option_shortcuts_enabled();
                if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordLeft)
                ) || matches!(key.code, KeyCode::Char('[') | KeyCode::Left | KeyCode::BackTab)
                {
                    if total > 1 {
                        let next_idx = if idx == 0 { total - 1 } else { idx - 1 };
                        view.id = items[next_idx].id.clone();
                        view.scroll = 0;
                        view.follow = true;
                        view.unified_scroll = false;
                        *selected = next_idx;
                    }
                } else if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordRight)
                ) || matches!(key.code, KeyCode::Char(']') | KeyCode::Right | KeyCode::Tab)
                {
                    if total > 1 {
                        let next_idx = (idx + 1) % total;
                        view.id = items[next_idx].id.clone();
                        view.scroll = 0;
                        view.follow = true;
                        view.unified_scroll = false;
                        *selected = next_idx;
                    }
                } else {
                    match key.code {
                        KeyCode::Char(c @ '1'..='9') if no_ctrl_alt => {
                            let target = (c as usize) - ('1' as usize);
                            if target < total && target != idx {
                                view.id = items[target].id.clone();
                                view.scroll = 0;
                                view.follow = true;
                                view.unified_scroll = false;
                                *selected = target;
                            }
                        }
                        KeyCode::Up => {
                            view.follow = false;
                            view.scroll = cur_scroll.saturating_sub(1);
                        }
                        KeyCode::Char('k') if no_ctrl_alt => {
                            view.follow = false;
                            view.scroll = cur_scroll.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            let next = cur_scroll.saturating_add(1).min(max_scroll);
                            view.scroll = next;
                            if next >= max_scroll {
                                view.follow = true;
                            }
                        }
                        KeyCode::Char('j') if no_ctrl_alt => {
                            let next = cur_scroll.saturating_add(1).min(max_scroll);
                            view.scroll = next;
                            if next >= max_scroll {
                                view.follow = true;
                            }
                        }
                        KeyCode::PageUp => {
                            view.follow = false;
                            view.scroll = cur_scroll.saturating_sub(12);
                        }
                        KeyCode::PageDown => {
                            let next = cur_scroll.saturating_add(12).min(max_scroll);
                            view.scroll = next;
                            if next >= max_scroll {
                                view.follow = true;
                            }
                        }
                        KeyCode::Home => {
                            view.follow = false;
                            view.scroll = 0;
                        }
                        KeyCode::Char('g') if no_ctrl_alt => {
                            view.follow = false;
                            view.scroll = 0;
                        }
                        KeyCode::End => {
                            view.follow = true;
                            view.scroll = max_scroll;
                        }
                        KeyCode::Char('G') if no_ctrl_alt => {
                            view.follow = true;
                            view.scroll = max_scroll;
                        }
                        KeyCode::Char('f') if no_ctrl_alt => {
                            view.unified_scroll = !view.unified_scroll;
                            view.scroll = 0;
                            view.follow = !view.unified_scroll;
                        }
                        KeyCode::Backspace => {
                            *selected = idx;
                            *detail = None;
                        }
                        KeyCode::Char('l') if no_ctrl_alt => {
                            *selected = idx;
                            *detail = None;
                        }
                        KeyCode::Char('c') if no_ctrl_alt => {
                            let text = items[idx].command.clone();
                            state.overlay = Some(overlay);
                            return LoopEffect::CopyText {
                                label: "command".into(),
                                text,
                            };
                        }
                        KeyCode::Char('C') if no_ctrl_alt => {
                            let text = state.command_output_for_id(&items[idx].id, usize::MAX);
                            state.overlay = Some(overlay);
                            if text.trim().is_empty() {
                                state.set_toast("No command output to copy yet.");
                                return LoopEffect::None;
                            }
                            return LoopEffect::CopyText {
                                label: "command output".into(),
                                text,
                            };
                        }
                        KeyCode::Char('b') if no_ctrl_alt => {
                            if items[idx].bg_id.is_none() && items[idx].is_ongoing() {
                                state.overlay = Some(overlay);
                                return LoopEffect::BackgroundForegroundCommand;
                            }
                        }
                        KeyCode::Char('x') if no_ctrl_alt => {
                            if let Some(bg_id) = items[idx].bg_id.clone()
                                && items[idx].is_ongoing()
                            {
                                state.overlay = Some(overlay);
                                return LoopEffect::StopBackgroundProcess(bg_id);
                            }
                        }
                        KeyCode::Char('q') if no_ctrl_alt => {
                            return LoopEffect::None;
                        }
                        _ => {}
                    }
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if total > 0 => {
                        *selected = (*selected + 1).min(total - 1);
                    }
                    KeyCode::Char('j') if no_ctrl_alt && total > 0 => {
                        *selected = (*selected + 1).min(total - 1);
                    }
                    KeyCode::Enter | KeyCode::Right if total > 0 => {
                        let idx = (*selected).min(total - 1);
                        *detail = Some(CommandDetailView {
                            id: items[idx].id.clone(),
                            scroll: 0,
                            follow: true,
                            unified_scroll: false,
                            return_to_list: true,
                        });
                    }
                    KeyCode::Char(' ') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        *detail = Some(CommandDetailView {
                            id: items[idx].id.clone(),
                            scroll: 0,
                            follow: true,
                            unified_scroll: false,
                            return_to_list: true,
                        });
                    }
                    KeyCode::Char('c') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        let text = items[idx].command.clone();
                        state.overlay = Some(overlay);
                        return LoopEffect::CopyText {
                            label: "command".into(),
                            text,
                        };
                    }
                    KeyCode::Char('C') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        let text = state.command_output_for_id(&items[idx].id, usize::MAX);
                        state.overlay = Some(overlay);
                        if text.trim().is_empty() {
                            state.set_toast("No command output to copy yet.");
                            return LoopEffect::None;
                        }
                        return LoopEffect::CopyText {
                            label: "command output".into(),
                            text,
                        };
                    }
                    KeyCode::Char('b') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        if items[idx].bg_id.is_none() && items[idx].is_ongoing() {
                            state.overlay = Some(overlay);
                            return LoopEffect::BackgroundForegroundCommand;
                        }
                    }
                    KeyCode::Char('x') if no_ctrl_alt && total > 0 => {
                        let idx = (*selected).min(total - 1);
                        if let Some(bg_id) = items[idx].bg_id.clone()
                            && items[idx].is_ongoing()
                        {
                            state.overlay = Some(overlay);
                            return LoopEffect::StopBackgroundProcess(bg_id);
                        }
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Agents { selected, detail } => {
            let total = state.subagent_order.len();
            if let Some(view) = detail.as_mut() {
                let Some(idx) = view.resolve_index(&state.subagent_order) else {
                    *detail = None;
                    state.overlay = Some(overlay);
                    return LoopEffect::None;
                };
                let step_count = state
                    .active_subagents
                    .get(&view.id)
                    .map_or(0, |s| s.steps.len());

                // `Alt+←` / `Alt+→` (macOS `Opt+←` / `Opt+→`, or `[` / `]`) cycles between sibling sub-agents.
                let macos_opt_chars = state.config.macos_option_shortcuts_enabled();
                if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordLeft)
                ) || key.code == KeyCode::Char('[')
                {
                    if total > 1 {
                        let next_idx = if idx == 0 { total - 1 } else { idx - 1 };
                        view.id = state.subagent_order[next_idx].clone();
                        *selected = next_idx;
                        view.scroll = 0;
                        view.focused_step = 0;
                        view.expanded_steps.clear();
                    }
                } else if matches!(
                    match_alt_shortcut_with(key, macos_opt_chars),
                    Some(AltShortcut::WordRight)
                ) || key.code == KeyCode::Char(']')
                {
                    if total > 1 {
                        let next_idx = (idx + 1) % total;
                        view.id = state.subagent_order[next_idx].clone();
                        *selected = next_idx;
                        view.scroll = 0;
                        view.focused_step = 0;
                        view.expanded_steps.clear();
                    }
                } else {
                    let max_scroll = state.overlay_max_scroll.get();
                    let no_ctrl_alt = !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
                    match key.code {
                        KeyCode::Up => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(1);
                        }
                        KeyCode::Char('k') if no_ctrl_alt => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(1);
                        }
                        KeyCode::Down => {
                            view.scroll = view.scroll.saturating_add(1).min(max_scroll);
                        }
                        KeyCode::Char('j') if no_ctrl_alt => {
                            view.scroll = view.scroll.saturating_add(1).min(max_scroll);
                        }
                        KeyCode::PageUp => {
                            view.scroll = view.scroll.min(max_scroll).saturating_sub(12);
                        }
                        KeyCode::PageDown => {
                            view.scroll = view.scroll.saturating_add(12).min(max_scroll);
                        }
                        KeyCode::Tab => {
                            if step_count > 0 {
                                view.focused_step = (view.focused_step + 1) % step_count;
                            }
                        }
                        KeyCode::Char('n') if no_ctrl_alt => {
                            if step_count > 0 {
                                view.focused_step = (view.focused_step + 1) % step_count;
                            }
                        }
                        KeyCode::BackTab => {
                            if step_count > 0 {
                                view.focused_step = if view.focused_step == 0 {
                                    step_count - 1
                                } else {
                                    view.focused_step - 1
                                };
                            }
                        }
                        KeyCode::Char('p') if no_ctrl_alt => {
                            if step_count > 0 {
                                view.focused_step = if view.focused_step == 0 {
                                    step_count - 1
                                } else {
                                    view.focused_step - 1
                                };
                            }
                        }
                        KeyCode::Enter => {
                            if step_count > 0 {
                                let target = view.focused_step.min(step_count - 1);
                                if !view.expanded_steps.remove(&target) {
                                    view.expanded_steps.insert(target);
                                }
                            }
                        }
                        KeyCode::Char('e' | ' ') if no_ctrl_alt => {
                            if step_count > 0 {
                                let target = view.focused_step.min(step_count - 1);
                                if !view.expanded_steps.remove(&target) {
                                    view.expanded_steps.insert(target);
                                }
                            }
                        }
                        KeyCode::Char('g') if no_ctrl_alt => {
                            view.scroll = 0;
                        }
                        KeyCode::Char('G') if no_ctrl_alt => {
                            view.scroll = max_scroll;
                        }
                        KeyCode::Char('a') if no_ctrl_alt => {
                            view.expand_all = !view.expand_all;
                        }
                        KeyCode::Char('d') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && let Some(sub) = state.active_subagents.get(&sub_id)
                                && let Some(patch_path) = sub
                                    .patch_path
                                    .clone()
                                    .filter(|p| entropy::is_worktree_patch_file(p))
                            {
                                const MAX_PATCH_VIEW_BYTES: u64 = 2 * 1024 * 1024;
                                let read_res = match std::fs::metadata(&patch_path) {
                                    Ok(meta) if meta.len() > MAX_PATCH_VIEW_BYTES => Err(
                                        std::io::Error::new(
                                            std::io::ErrorKind::InvalidData,
                                            format!(
                                                "patch file exceeds {} MiB preview cap",
                                                MAX_PATCH_VIEW_BYTES / (1024 * 1024)
                                            ),
                                        ),
                                    ),
                                    Ok(_) => std::fs::read_to_string(&patch_path),
                                    Err(e) => Err(e),
                                };
                                match read_res {
                                    Ok(diff) if !diff.trim().is_empty() => {
                                        let title = format!("Worktree patch: {}", sub.title);
                                        let lines: Vec<String> =
                                            diff.lines().map(str::to_string).collect();
                                        state.open_diff_overlay(
                                            title,
                                            lines,
                                            false,
                                            Some(Box::new(overlay)),
                                        );
                                        return LoopEffect::None;
                                    }
                                    Ok(_) => {
                                        state.push_notice("Worktree patch file is empty.", true);
                                    }
                                    Err(e) => {
                                        state.push_notice(
                                            format!("Couldn't read patch file: {e}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                        KeyCode::Char('y') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && let Some(sub) = state.active_subagents.get_mut(&sub_id)
                                && let Some(patch_path) = sub
                                    .patch_path
                                    .clone()
                                    .filter(|p| entropy::is_worktree_patch_file(p))
                                && sub.patch_status.is_none()
                            {
                                if !state.capabilities.edits {
                                    state.push_notice(
                                        "Cannot apply worktree patch while edits are disabled (Plan / `--no-edits` mode).",
                                        true,
                                    );
                                } else if state.busy {
                                    state.push_notice(
                                        "Wait for the current turn to finish before applying a worktree patch.",
                                        true,
                                    );
                                } else if !patch_path.is_file() {
                                    sub.patch_exists = false;
                                    state.push_notice(
                                        format!(
                                            "Patch file no longer exists on disk: {}",
                                            patch_path.display()
                                        ),
                                        true,
                                    );
                                } else {
                                    sub.patch_status = Some("applying…".into());
                                    let root = state.workspace_root.clone();
                                    let ws_seq = state.workspace_seq;
                                    let chat_id = state.chat.id.clone();
                                    let path_rules =
                                        state.config.permissions.path_boundary_rules();
                                    let tx = tx.clone();
                                    tokio::spawn(async move {
                                        let res = git::apply_patch_file_with_rules(
                                            &root,
                                            &patch_path,
                                            false,
                                            Some(&path_rules),
                                        )
                                        .await
                                        .map_err(|e| format!("{e:#}"));
                                        let _ = tx.send(TuiEvent::PatchApplied {
                                            workspace_seq: ws_seq,
                                            chat_id,
                                            subagent_id: sub_id,
                                            result: res,
                                        });
                                    });
                                }
                            }
                        }
                        KeyCode::Char('D') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && let Some(sub) = state.active_subagents.get_mut(&sub_id)
                                && let Some(patch_path) = sub.patch_path.clone()
                                && !matches!(
                                    sub.patch_status.as_deref(),
                                    Some("discarded") | Some("applying…")
                                )
                            {
                                let title = sub.title.clone();
                                match entropy::discard_worktree_patch(&patch_path) {
                                    Ok(_) => {
                                        sub.patch_exists = false;
                                        sub.patch_status = Some("discarded".into());
                                        state.push_notice(
                                            format!("Discarded worktree patch for `{title}`."),
                                            false,
                                        );
                                    }
                                    Err(e) => {
                                        state.push_notice(
                                            format!("Refused to discard patch for `{title}`: {e}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                        KeyCode::Char('x') if no_ctrl_alt => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && (state
                                    .sessions
                                    .cancel_subagent_for_chat(&state.chat.id, &sub_id)
                                    || state.sessions.cancel_subagent(&sub_id))
                            {
                                state.push_notice("Cancelling selected sub-agent…", false);
                            }
                        }
                        KeyCode::Char('X') if no_ctrl_alt => {
                            cancel_all_active_subagents(state);
                        }
                        KeyCode::Char('q') if no_ctrl_alt => {
                            return LoopEffect::None;
                        }
                        _ => {}
                    }
                }
            } else {
                let no_ctrl_alt = !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if total > 0 {
                            *selected = (*selected + 1).min(total - 1);
                        }
                    }
                    KeyCode::Char('j') if no_ctrl_alt => {
                        if total > 0 {
                            *selected = (*selected + 1).min(total - 1);
                        }
                    }
                    KeyCode::Enter => {
                        if total > 0 {
                            let idx = (*selected).min(total - 1);
                            let id = state.subagent_order[idx].clone();
                            *detail = Some(AgentDetailView {
                                id,
                                scroll: 0,
                                expanded_steps: HashSet::new(),
                                focused_step: 0,
                                expand_all: false,
                            });
                        }
                    }
                    KeyCode::Char('x') if no_ctrl_alt => {
                        if total > 0 {
                            let idx = (*selected).min(total - 1);
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && (state
                                    .sessions
                                    .cancel_subagent_for_chat(&state.chat.id, &sub_id)
                                    || state.sessions.cancel_subagent(&sub_id))
                            {
                                state.push_notice("Cancelling selected sub-agent…", false);
                            }
                        }
                    }
                    KeyCode::Char('X') if no_ctrl_alt => {
                        cancel_all_active_subagents(state);
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Diff { title, lines, scroll, split_pane, return_to, .. } => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(15);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(15).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                KeyCode::Char('s') if no_ctrl_alt => {
                    *split_pane = !*split_pane;
                }
                KeyCode::Char('c') if no_ctrl_alt => {
                    let effect = LoopEffect::CopyText {
                        label: title.clone(),
                        text: lines.join("\n"),
                    };
                    state.overlay = Some(overlay);
                    return effect;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    state.diff_cache.borrow_mut().clear();
                    if let Some(prev) = return_to.take() {
                        state.overlay = Some(*prev);
                    }
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Context { breakdown, scroll } => {
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Esc | KeyCode::Enter => {
                    state.overlay = None;
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    state.overlay = None;
                    return LoopEffect::None;
                }
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                KeyCode::Char('r') if no_ctrl_alt => {
                    **breakdown = state.compute_context_breakdown();
                    *scroll = 0;
                }
                KeyCode::Char('[' | '-') if no_ctrl_alt => {
                    let (_, msg) = state.step_context_window(false);
                    state.set_toast(msg);
                    **breakdown = state.compute_context_breakdown();
                }
                KeyCode::Char(']' | '+' | '=') if no_ctrl_alt => {
                    let (_, msg) = state.step_context_window(true);
                    state.set_toast(msg);
                    **breakdown = state.compute_context_breakdown();
                }
                KeyCode::Char('a') if no_ctrl_alt => {
                    let (_, msg) = state.apply_context_window_override(None);
                    state.set_toast(msg);
                    **breakdown = state.compute_context_breakdown();
                }
                KeyCode::Char('s') if no_ctrl_alt => {
                    state.overlay = Some(Overlay::Status { tab: 1, scroll: 0 });
                    return LoopEffect::None;
                }
                KeyCode::Char('c') if no_ctrl_alt => {
                    state.overlay = None;
                    let action = state.handle_slash_command("/compact");
                    return dispatch_action(state, action, tx);
                }
                _ => {}
            }
        }
        Overlay::Status { tab, scroll } => {
            const STATUS_TABS: usize = 4;
            let max_scroll = state.overlay_max_scroll.get();
            match key.code {
                KeyCode::Tab | KeyCode::Right => {
                    *tab = (*tab + 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::Char('l') if no_ctrl_alt => {
                    *tab = (*tab + 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::BackTab | KeyCode::Left => {
                    *tab = (*tab + STATUS_TABS - 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::Char('h') if no_ctrl_alt => {
                    *tab = (*tab + STATUS_TABS - 1) % STATUS_TABS;
                    *scroll = 0;
                }
                KeyCode::Char('1') if no_ctrl_alt => {
                    *tab = 0;
                    *scroll = 0;
                }
                KeyCode::Char('2') if no_ctrl_alt => {
                    *tab = 1;
                    *scroll = 0;
                }
                KeyCode::Char('3') if no_ctrl_alt => {
                    *tab = 2;
                    *scroll = 0;
                }
                KeyCode::Char('4') if no_ctrl_alt => {
                    *tab = 3;
                    *scroll = 0;
                }
                KeyCode::Up => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                }
                KeyCode::Down => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    *scroll = scroll.saturating_add(1).min(max_scroll);
                }
                KeyCode::PageUp => {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(10).min(max_scroll);
                }
                KeyCode::Char('g') if no_ctrl_alt => {
                    *scroll = 0;
                }
                KeyCode::Char('G') if no_ctrl_alt => {
                    *scroll = max_scroll;
                }
                // Direct quick-jump actions from `/status` so users can change common settings in one keystroke.
                KeyCode::Char('p') if no_ctrl_alt => {
                    state.open_providers_overlay();
                    return LoopEffect::None;
                }
                KeyCode::Char('m') if no_ctrl_alt => {
                    let action = state.open_models_overlay();
                    return dispatch_action(state, action, tx);
                }
                KeyCode::Char('t') if no_ctrl_alt => {
                    state.open_themes_overlay();
                    return LoopEffect::None;
                }
                KeyCode::Char('e') if no_ctrl_alt => {
                    return LoopEffect::EditConfig;
                }
                KeyCode::Enter => {
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Rewind { turns, selected } => {
            match key.code {
                KeyCode::Up => {
                    *selected = selected.saturating_sub(1);
                }
                KeyCode::Char('k') if no_ctrl_alt => {
                    *selected = selected.saturating_sub(1);
                }
                KeyCode::Down => {
                    if !turns.is_empty() {
                        *selected = (*selected + 1).min(turns.len() - 1);
                    }
                }
                KeyCode::Char('j') if no_ctrl_alt => {
                    if !turns.is_empty() {
                        *selected = (*selected + 1).min(turns.len() - 1);
                    }
                }
                KeyCode::Enter => {
                    if let Some(turn) = turns.get(*selected).cloned() {
                        state.rewind_to_turn(turn.message_index, false, true);
                    }
                    return LoopEffect::None;
                }
                KeyCode::Char('r') if no_ctrl_alt => {
                    if let Some(turn) = turns.get(*selected).cloned() {
                        state.rewind_to_turn(turn.message_index, true, true);
                        spawn_git_probe(&state.workspace_root, state.workspace_seq, tx);
                    }
                    return LoopEffect::None;
                }
                KeyCode::Char('f') if no_ctrl_alt => {
                    if let Some(turn) = turns.get(*selected).cloned() {
                        state.rewind_to_turn(turn.message_index, false, false);
                    }
                    return LoopEffect::None;
                }
                KeyCode::Char('q') if no_ctrl_alt => {
                    return LoopEffect::None;
                }
                _ => {}
            }
        }
        Overlay::Sessions {
            items,
            filter,
            selected,
            worktrees,
            show_worktrees,
        } => {
            if *show_worktrees {
                let q = filter.trim().to_ascii_lowercase();
                let filtered_wt: Vec<usize> = worktrees
                    .iter()
                    .enumerate()
                    .filter(|(_, wt)| {
                        q.is_empty()
                            || wt
                                .branch
                                .as_deref()
                                .is_some_and(|b| b.to_ascii_lowercase().contains(&q))
                            || wt.path.to_string_lossy().to_ascii_lowercase().contains(&q)
                            || wt
                                .latest_session
                                .as_ref()
                                .is_some_and(|s| s.title.to_ascii_lowercase().contains(&q))
                    })
                    .map(|(i, _)| i)
                    .collect();
                let filtered_len = filtered_wt.len();
                state.confirm_delete_session = None;
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('p') => *selected = selected.saturating_sub(1),
                        KeyCode::Char('u') => {
                            filter.clear();
                            *selected = 0;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(filter);
                            *selected = 0;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Tab | KeyCode::BackTab => {
                            *show_worktrees = false;
                            *selected = 0;
                        }
                        KeyCode::Up => *selected = selected.saturating_sub(1),
                        KeyCode::Down => {
                            if filtered_len > 0 {
                                *selected = (*selected + 1).min(filtered_len - 1);
                            }
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(filter);
                            *selected = 0;
                        }
                        KeyCode::Enter => {
                            if let Some(&wt_idx) =
                                filtered_wt.get((*selected).min(filtered_len.saturating_sub(1)))
                                && let Some(wt) = worktrees.get(wt_idx).cloned()
                            {
                                if wt.is_current {
                                    return LoopEffect::None;
                                }
                                let action = state.change_workspace(&wt.path.to_string_lossy());
                                if matches!(action, CommandAction::WorkspaceChanged { .. })
                                    && let Some(ref latest) = wt.latest_session
                                {
                                    state.switch_to_session(&latest.id);
                                }
                                return dispatch_action(state, action, tx);
                            }
                            return LoopEffect::None;
                        }
                        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                            filter.push(ch);
                            *selected = 0;
                        }
                        _ => {}
                    }
                }
            } else {
                state.session_tree_cache.borrow_mut().ensure(items, filter);
                let filtered_len = state.session_tree_cache.borrow().rows.len();
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('n') => {
                            state.confirm_delete_session = None;
                            state.start_new_chat();
                            return LoopEffect::None;
                        }
                        KeyCode::Char('d') => {
                            let chosen = {
                                let cache = state.session_tree_cache.borrow();
                                cache
                                    .rows
                                    .get((*selected).min(filtered_len.saturating_sub(1)))
                                    .and_then(|row| items.get(row.item_idx))
                                    .cloned()
                            };
                            if let Some(item) = chosen {
                                if state.confirm_delete_session.as_deref() == Some(item.id.as_str()) {
                                    state.confirm_delete_session = None;
                                    state.sessions.stop_and_delete(&item.id);
                                    let _ = state.store.delete(&state.project_id, &item.id);
                                    if item.id == state.chat.id {
                                        state.start_new_chat();
                                    }
                                    *items = state.store.list(&state.project_id);
                                    state.session_tree_cache.borrow_mut().valid = false;
                                    state.session_tree_cache.borrow_mut().ensure(items, filter);
                                    let new_len = state.session_tree_cache.borrow().rows.len();
                                    if *selected >= new_len {
                                        *selected = new_len.saturating_sub(1);
                                    }
                                    state.set_toast(format!("Deleted session `{}`.", item.title));
                                } else {
                                    state.confirm_delete_session = Some(item.id.clone());
                                }
                            }
                        }
                        KeyCode::Char('p') => {
                            state.confirm_delete_session = None;
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Char('u') => {
                            state.confirm_delete_session = None;
                            filter.clear();
                            *selected = 0;
                        }
                        KeyCode::Char('w') => {
                            state.confirm_delete_session = None;
                            pop_filter_word(filter);
                            *selected = 0;
                        }
                        _ => {
                            state.confirm_delete_session = None;
                        }
                    }
                } else {
                    state.confirm_delete_session = None;
                    match key.code {
                        KeyCode::Tab | KeyCode::BackTab if worktrees.len() > 1 => {
                            *show_worktrees = true;
                            filter.clear();
                            *selected = worktrees
                                .iter()
                                .position(|w| w.is_current)
                                .unwrap_or(0);
                        }
                        KeyCode::Up => {
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            if filtered_len > 0 {
                                *selected = (*selected + 1).min(filtered_len - 1);
                            }
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(filter);
                            *selected = 0;
                        }
                        KeyCode::Enter => {
                            let chosen = {
                                let cache = state.session_tree_cache.borrow();
                                cache
                                    .rows
                                    .get((*selected).min(filtered_len.saturating_sub(1)))
                                    .and_then(|row| items.get(row.item_idx))
                                    .map(|c| c.id.clone())
                            };
                            if let Some(id) = chosen {
                                state.switch_to_session(&id);
                            }
                            return LoopEffect::None;
                        }
                        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                            filter.push(ch);
                            *selected = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
        Overlay::Search {
            query,
            hits,
            selected,
            searching,
        } => {
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') => {
                        if !hits.is_empty() {
                            *selected = (*selected + 1).min(hits.len() - 1);
                        }
                    }
                    KeyCode::Char('u') => {
                        query.clear();
                        hits.clear();
                        *selected = 0;
                        *searching = false;
                        state.search_seq = state.search_seq.wrapping_add(1);
                        state
                            .search_cancel_gen
                            .store(state.search_seq, Ordering::Release);
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if !hits.is_empty() {
                            *selected = (*selected + 1).min(hits.len() - 1);
                        }
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(query);
                        *selected = 0;
                        if query.trim().is_empty() {
                            hits.clear();
                            *searching = false;
                            state.search_seq = state.search_seq.wrapping_add(1);
                            state
                                .search_cancel_gen
                                .store(state.search_seq, Ordering::Release);
                        } else {
                            *searching = true;
                            spawn_session_search(state, query.clone(), tx, true);
                        }
                    }
                    KeyCode::Enter => {
                        if let Some(hit) = hits.get((*selected).min(hits.len().saturating_sub(1))) {
                            let id = hit.chat_id.clone();
                            state.switch_to_session(&id);
                            return LoopEffect::None;
                        }
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        query.push(ch);
                        *selected = 0;
                        *searching = true;
                        spawn_session_search(state, query.clone(), tx, true);
                    }
                    _ => {}
                }
            }
        }
        Overlay::HistorySearch { query, selected } => {
            let match_indices = state.cached_history_search_indices(query);
            let len = match_indices.len();
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('r') | KeyCode::Char('n') if len > 0 => {
                        *selected = (*selected + 1) % len;
                    }
                    KeyCode::Char('p') if len > 0 => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('u') => {
                        query.clear();
                        *selected = 0;
                    }
                    KeyCode::Char('w') => {
                        pop_filter_word(query);
                        *selected = 0;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if len > 0 => {
                        *selected = (*selected + 1).min(len - 1);
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(query);
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        if let Some(&hist_idx) = match_indices.get((*selected).min(len.saturating_sub(1))) {
                            let chosen = state.composer.history[hist_idx].clone();
                            state.composer.clear();
                            state.composer.insert_str(&chosen);
                            state.on_composer_edited();
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        query.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Models { items, filter, selected, loading, error } => {
            match match_alt_shortcut_with(key, state.config.macos_option_shortcuts_enabled()) {
                Some(AltShortcut::Provider) => {
                    state.open_providers_overlay();
                    return LoopEffect::None;
                }
                Some(AltShortcut::Model) => {
                    state.overlay = None;
                    return LoopEffect::None;
                }
                _ => {}
            }
            let filtered_len = filtered_models(items, filter).len();
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('r') => {
                        *loading = true;
                        *error = None;
                        spawn_model_refresh(state, tx);
                    }
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    KeyCode::Char('u') => {
                        filter.clear();
                        *selected = 0;
                    }
                    KeyCode::Char('w') => {
                        pop_filter_word(filter);
                        *selected = 0;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if filtered_len > 0 {
                            *selected = (*selected + 1).min(filtered_len - 1);
                        }
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(filter);
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = filtered_models(items, filter)
                            .get((*selected).min(filtered_len.saturating_sub(1)))
                            .map(|m| (*m).clone());
                        if let Some(model) = chosen {
                            state.select_model(model);
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        filter.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Providers {
            items,
            filter,
            selected,
            api_key_prompt,
            endpoint_editor,
            confirm_delete_profile,
        } => {
            if let Some(editor) = endpoint_editor.as_mut() {
                match editor.handle_key(key) {
                    crate::ui::EndpointEditorOutcome::Continue => {}
                    crate::ui::EndpointEditorOutcome::Cancel { return_to_picker } => {
                        *endpoint_editor = None;
                        if return_to_picker {
                            *items = state.provider_options();
                            state.overlay = Some(overlay);
                        }
                        return LoopEffect::None;
                    }
                    crate::ui::EndpointEditorOutcome::TestConnection(req) => {
                        state.endpoint_probe_seq = state.endpoint_probe_seq.wrapping_add(1);
                        let seq = state.endpoint_probe_seq;
                        editor.probe = crate::ui::EndpointProbeState::Probing { seq };
                        state.overlay = Some(overlay);
                        return dispatch_action(
                            state,
                            CommandAction::ProbeEndpoint { seq, request: req },
                            tx,
                        );
                    }
                    crate::ui::EndpointEditorOutcome::Save {
                        original_name,
                        name,
                        profile,
                    } => {
                        let action_verb = if original_name.is_some() {
                            "Updated"
                        } else {
                            "Added"
                        };
                        match state.save_custom_endpoint_profile(
                            original_name.as_deref(),
                            name.clone(),
                            *profile,
                        ) {
                            Ok(()) => {
                                let spec = ConnectionSpec::from_provider_target(
                                    &state.config,
                                    &crate::state::ProviderTarget::Profile(name.clone()),
                                )
                                .with_stream_idle_timeout_override(
                                    state.cli_overrides.stream_idle_timeout_secs,
                                );
                                state.connection.connecting = true;
                                state.pin_after_connect = false;
                                state.persist_after_connect = true;
                                state.persist_api_key_after_connect = false;
                                state.push_notice(
                                    format!(
                                        "{action_verb} custom endpoint profile `{name}` — connecting…"
                                    ),
                                    false,
                                );
                                return dispatch_action(state, CommandAction::Connect(spec), tx);
                            }
                            Err(err) => {
                                editor.error = Some(format!("Couldn't save config: {err}"));
                            }
                        }
                    }
                }
            } else if let Some(prompt) = api_key_prompt.as_mut() {
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('u') => {
                            prompt.input.clear();
                            prompt.error = None;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(&mut prompt.input);
                            prompt.error = None;
                        }
                        KeyCode::Char('r') => {
                            prompt.reveal = !prompt.reveal;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Tab | KeyCode::BackTab => {
                            prompt.save_to_global = !prompt.save_to_global;
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(&mut prompt.input);
                            prompt.error = None;
                        }
                        KeyCode::Enter => {
                            let key_val = prompt.input.trim().to_string();
                            if key_val.is_empty() {
                                prompt.error = Some(
                                    "Paste or type an API key, or press Esc to go back.".into(),
                                );
                            } else {
                                let opt = prompt.option.clone();
                                let save_to_global = prompt.save_to_global;
                                let mut spec =
                                    ConnectionSpec::from_provider_target(&state.config, &opt.kind)
                                        .with_stream_idle_timeout_override(
                                            state.cli_overrides.stream_idle_timeout_secs,
                                        );
                                spec.api_key = Some(key_val);
                                state.connection.connecting = true;
                                state.pin_after_connect = false;
                                state.persist_after_connect = true;
                                state.persist_api_key_after_connect = save_to_global;
                                state.push_notice(
                                    format!("Connecting to {}…", opt.label),
                                    false,
                                );
                                return dispatch_action(state, CommandAction::Connect(spec), tx);
                            }
                        }
                        KeyCode::Char(ch)
                            if is_text_char_modifiers(key.modifiers) && !ch.is_whitespace() =>
                        {
                            prompt.input.push(ch);
                            prompt.error = None;
                        }
                        _ => {}
                    }
                }
            } else {
                match match_alt_shortcut_with(key, state.config.macos_option_shortcuts_enabled()) {
                    Some(AltShortcut::Model) => {
                        let action = state.open_models_overlay();
                        return dispatch_action(state, action, tx);
                    }
                    Some(AltShortcut::Provider) => {
                        state.overlay = None;
                        return LoopEffect::None;
                    }
                    _ => {}
                }
                let filtered_len = filtered_providers(items, filter).len();
                let is_ctrl_d = is_ctrl_shortcut(key.modifiers)
                    && matches!(key.code, KeyCode::Char('d'));
                if !is_ctrl_d {
                    *confirm_delete_profile = None;
                }
                if is_ctrl_shortcut(key.modifiers) {
                    match key.code {
                        KeyCode::Char('p') => {
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Char('n') if filtered_len > 0 => {
                            *selected = (*selected + 1).min(filtered_len - 1);
                        }
                        KeyCode::Char('u') => {
                            filter.clear();
                            *selected = 0;
                        }
                        KeyCode::Char('w') => {
                            pop_filter_word(filter);
                            *selected = 0;
                        }
                        KeyCode::Char('a') => {
                            let existing_names: Vec<String> =
                                state.config.profiles.keys().cloned().collect();
                            *endpoint_editor = Some(Box::new(
                                crate::ui::CustomEndpointEditor::new_empty(existing_names, true),
                            ));
                        }
                        KeyCode::Char('e') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen {
                                let existing_names: Vec<String> =
                                    state.config.profiles.keys().cloned().collect();
                                match opt.kind {
                                    crate::state::ProviderTarget::Profile(name) => {
                                        if let Some(prof) =
                                            state.config.profiles.get(&name).cloned()
                                        {
                                            let project_only =
                                                state.is_profile_project_only(&name);
                                            *endpoint_editor = Some(Box::new(
                                                crate::ui::CustomEndpointEditor::from_profile(
                                                    &name,
                                                    &prof,
                                                    existing_names,
                                                    project_only,
                                                    true,
                                                ),
                                            ));
                                        }
                                    }
                                    crate::state::ProviderTarget::Preset(id) => {
                                        if let Some(preset) = entropy::find_provider_preset(id) {
                                            *endpoint_editor = Some(Box::new(
                                                crate::ui::CustomEndpointEditor::from_preset(
                                                    preset,
                                                    existing_names,
                                                    true,
                                                ),
                                            ));
                                        }
                                    }
                                    crate::state::ProviderTarget::AddCustom
                                    | crate::state::ProviderTarget::AutoLocal => {
                                        *endpoint_editor = Some(Box::new(
                                            crate::ui::CustomEndpointEditor::new_empty(
                                                existing_names,
                                                true,
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                        KeyCode::Char('d') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen
                                && let crate::state::ProviderTarget::Profile(name) = opt.kind
                            {
                                if confirm_delete_profile.as_deref() == Some(name.as_str()) {
                                    *confirm_delete_profile = None;
                                    match state.delete_custom_endpoint_profile(&name) {
                                        Ok(true) => {
                                            *items = state.provider_options();
                                            let new_len = filtered_providers(items, filter).len();
                                            if *selected >= new_len {
                                                *selected = new_len.saturating_sub(1);
                                            }
                                            state.set_toast(format!(
                                                "Deleted endpoint profile `{name}`."
                                            ));
                                        }
                                        Ok(false) => {
                                            state.set_toast(format!(
                                                "`{name}` is defined in .entropy/config.toml (edit it there)."
                                            ));
                                        }
                                        Err(err) => {
                                            state.set_toast(format!(
                                                "Couldn't delete `{name}`: {err}"
                                            ));
                                        }
                                    }
                                } else {
                                    *confirm_delete_profile = Some(name);
                                }
                            }
                        }
                        KeyCode::Char('k') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen
                                && !matches!(
                                    opt.kind,
                                    crate::state::ProviderTarget::AutoLocal
                                        | crate::state::ProviderTarget::AddCustom
                                )
                                && opt.category != "Local"
                            {
                                let spec = ConnectionSpec::from_provider_target(
                                    &state.config,
                                    &opt.kind,
                                );
                                *api_key_prompt = Some(crate::state::ProviderApiKeyPrompt {
                                    env_var: spec.api_key_env,
                                    option: opt,
                                    input: String::new(),
                                    save_to_global: false,
                                    reveal: false,
                                    error: None,
                                });
                            }
                        }
                        KeyCode::Char('s') => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen {
                                if matches!(
                                    opt.kind,
                                    crate::state::ProviderTarget::AutoLocal
                                        | crate::state::ProviderTarget::AddCustom
                                ) {
                                    state.push_notice(
                                        "Auto-detect local servers cannot be pinned directly — pick a specific server preset or connect first and run `/config project`.",
                                        true,
                                    );
                                    return LoopEffect::None;
                                }
                                if state.pending_trust.is_some()
                                    || state.workspace_trust.is_untrusted()
                                {
                                    state.push_notice(
                                        "Workspace has untrusted settings in `.entropy/config.toml`; run `/trust` to review and approve before pinning project config.",
                                        true,
                                    );
                                    return LoopEffect::None;
                                }
                                let mut spec =
                                    ConnectionSpec::from_provider_target(&state.config, &opt.kind)
                                        .with_stream_idle_timeout_override(
                                            state.cli_overrides.stream_idle_timeout_secs,
                                        );
                                if spec.api_key.as_deref().is_none_or(|k| k.trim().is_empty())
                                    && opt.is_active
                                    && !state.connection.api_key.trim().is_empty()
                                {
                                    spec.api_key = Some(state.connection.api_key.clone());
                                }
                                state.connection.connecting = true;
                                state.pin_after_connect = true;
                                state.persist_after_connect = false;
                                state.persist_api_key_after_connect = false;
                                state.push_notice(
                                    format!("Switching to {} and pinning project config…", opt.label),
                                    false,
                                );
                                return dispatch_action(state, CommandAction::Connect(spec), tx);
                            }
                            return LoopEffect::None;
                        }
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Up => {
                            *selected = selected.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            if filtered_len > 0 {
                                *selected = (*selected + 1).min(filtered_len - 1);
                            }
                        }
                        KeyCode::Backspace => {
                            pop_grapheme(filter);
                            *selected = 0;
                        }
                        KeyCode::Enter => {
                            let chosen = filtered_providers(items, filter)
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|p| (*p).clone());
                            if let Some(opt) = chosen {
                                if matches!(opt.kind, crate::state::ProviderTarget::AddCustom) {
                                    let existing_names: Vec<String> =
                                        state.config.profiles.keys().cloned().collect();
                                    *endpoint_editor = Some(Box::new(
                                        crate::ui::CustomEndpointEditor::new_empty(
                                            existing_names,
                                            true,
                                        ),
                                    ));
                                } else {
                                    let mut spec = ConnectionSpec::from_provider_target(
                                        &state.config,
                                        &opt.kind,
                                    )
                                    .with_stream_idle_timeout_override(
                                        state.cli_overrides.stream_idle_timeout_secs,
                                    );
                                    if spec.api_key.as_deref().is_none_or(|k| k.trim().is_empty())
                                        && opt.is_active
                                        && !state.connection.api_key.trim().is_empty()
                                    {
                                        spec.api_key = Some(state.connection.api_key.clone());
                                    }
                                    let missing_key = !opt.key_ready
                                        && spec
                                            .api_key
                                            .as_deref()
                                            .is_none_or(|k| k.trim().is_empty());
                                    if missing_key {
                                        *api_key_prompt = Some(crate::state::ProviderApiKeyPrompt {
                                            env_var: spec.api_key_env,
                                            option: opt,
                                            input: String::new(),
                                            save_to_global: false,
                                            reveal: false,
                                            error: None,
                                        });
                                    } else {
                                        state.connection.connecting = true;
                                        state.pin_after_connect = false;
                                        state.persist_after_connect = true;
                                        state.persist_api_key_after_connect = false;
                                        state.push_notice(
                                            format!("Switching to {}…", opt.label),
                                            false,
                                        );
                                        return dispatch_action(
                                            state,
                                            CommandAction::Connect(spec),
                                            tx,
                                        );
                                    }
                                }
                            } else {
                                return LoopEffect::None;
                            }
                        }
                        KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                            filter.push(ch);
                            *selected = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
        Overlay::Skills {
            items,
            selected,
            detail_scroll,
        } => {
            if let Some(scroll) = detail_scroll.as_mut() {
                let max_scroll = state.overlay_max_scroll.get();
                match key.code {
                    KeyCode::Up => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(1);
                    }
                    KeyCode::Down => {
                        *scroll = scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::Char('j') if no_ctrl_alt => {
                        *scroll = scroll.saturating_add(1).min(max_scroll);
                    }
                    KeyCode::PageUp => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::Char('b') if no_ctrl_alt => {
                        *scroll = (*scroll).min(max_scroll).saturating_sub(10);
                    }
                    KeyCode::PageDown => {
                        *scroll = scroll.saturating_add(10).min(max_scroll);
                    }
                    KeyCode::Home => {
                        *scroll = 0;
                    }
                    KeyCode::End => {
                        *scroll = max_scroll;
                    }
                    KeyCode::Char('g') if no_ctrl_alt => {
                        *scroll = 0;
                    }
                    KeyCode::Char('G') if no_ctrl_alt => {
                        *scroll = max_scroll;
                    }
                    KeyCode::Char('[') if no_ctrl_alt && items.len() > 1 => {
                        *selected = if *selected == 0 {
                            items.len() - 1
                        } else {
                            *selected - 1
                        };
                        *scroll = 0;
                    }
                    KeyCode::Char(']') if no_ctrl_alt && items.len() > 1 => {
                        *selected = (*selected + 1) % items.len();
                        *scroll = 0;
                    }
                    KeyCode::Left | KeyCode::Backspace => {
                        *detail_scroll = None;
                    }
                    KeyCode::Char('h' | ' ' | 'q') if no_ctrl_alt => {
                        *detail_scroll = None;
                    }
                    KeyCode::Enter => {
                        if let Some(skill) = items.get(*selected).cloned() {
                            state.composer.clear();
                            state.composer.insert_str(&format!("/{} ", skill.name));
                            state.on_composer_edited();
                        }
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('k') if no_ctrl_alt => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if !items.is_empty() {
                            *selected = (*selected + 1).min(items.len() - 1);
                        }
                    }
                    KeyCode::Char('j') if no_ctrl_alt => {
                        if !items.is_empty() {
                            *selected = (*selected + 1).min(items.len() - 1);
                        }
                    }
                    KeyCode::Right => {
                        if !items.is_empty() {
                            *detail_scroll = Some(0);
                        }
                    }
                    KeyCode::Char(' ' | 'l') if no_ctrl_alt => {
                        if !items.is_empty() {
                            *detail_scroll = Some(0);
                        }
                    }
                    KeyCode::Enter => {
                        if let Some(skill) = items.get(*selected).cloned() {
                            state.composer.clear();
                            state.composer.insert_str(&format!("/{} ", skill.name));
                            state.on_composer_edited();
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
        }
        Overlay::ThemeEditor(editor) => {
            match editor.handle_key(key) {
                crate::ui::ThemeEditorOutcome::Continue => {}
                crate::ui::ThemeEditorOutcome::Cancel { return_to_picker } => {
                    state.overlay_scroll = 0;
                    state.screen_selection = None;
                    if return_to_picker {
                        state.open_themes_overlay();
                    }
                    return LoopEffect::None;
                }
                crate::ui::ThemeEditorOutcome::Saved { slug, label } => {
                    let _ = state.commit_theme_selection(&slug);
                    state.set_toast(format!("Saved & applied theme `{label}` (`{slug}`)."));
                    state.overlay_scroll = 0;
                    state.screen_selection = None;
                    return LoopEffect::None;
                }
            }
        }
        Overlay::Themes {
            selected,
            original_theme,
            original_palette,
        } => {
            let entries = crate::ui::all_theme_entries();
            let total = entries.len();
            let mut moved = false;
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('p') if total > 0 => {
                        *selected = (*selected + total - 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('n') if total > 0 => {
                        *selected = (*selected + 1) % total;
                        moved = true;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up if total > 0 => {
                        *selected = (*selected + total - 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('k') if no_ctrl_alt && total > 0 => {
                        *selected = (*selected + total - 1) % total;
                        moved = true;
                    }
                    KeyCode::Down if total > 0 => {
                        *selected = (*selected + 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('j') if no_ctrl_alt && total > 0 => {
                        *selected = (*selected + 1) % total;
                        moved = true;
                    }
                    KeyCode::Char('n') if no_ctrl_alt => {
                        let base_entry = entries
                            .get((*selected).min(total.saturating_sub(1)))
                            .cloned()
                            .unwrap_or_else(|| entries[0].clone());
                        let orig = (std::sync::Arc::from(original_theme.as_str()), *original_palette);
                        let editor =
                            crate::ui::ThemeEditorState::from_entry(&base_entry, false, orig, true);
                        state.overlay = Some(Overlay::ThemeEditor(Box::new(editor)));
                        return LoopEffect::None;
                    }
                    KeyCode::Char('e') if no_ctrl_alt => {
                        let base_entry = entries
                            .get((*selected).min(total.saturating_sub(1)))
                            .cloned()
                            .unwrap_or_else(|| entries[0].clone());
                        let orig = (std::sync::Arc::from(original_theme.as_str()), *original_palette);
                        let editor = crate::ui::ThemeEditorState::from_entry(
                            &base_entry,
                            base_entry.is_custom,
                            orig,
                            true,
                        );
                        state.overlay = Some(Overlay::ThemeEditor(Box::new(editor)));
                        return LoopEffect::None;
                    }
                    KeyCode::Char('d') if no_ctrl_alt => {
                        if let Some(entry) = entries.get((*selected).min(total.saturating_sub(1))) {
                            if !entry.is_custom {
                                state.set_warn_toast("Built-in presets cannot be deleted (press `e` to fork & edit).");
                            } else {
                                match crate::ui::delete_custom_theme(&entry.name) {
                                    Ok(()) => {
                                        let next_entries = crate::ui::all_theme_entries();
                                        let next_len = next_entries.len();
                                        if *selected >= next_len {
                                            *selected = next_len.saturating_sub(1);
                                        }
                                        if original_theme.eq_ignore_ascii_case(&entry.name) {
                                            *original_theme = "dark".into();
                                            *original_palette = crate::ui::Theme::dark_truecolor();
                                            let _ = state.commit_theme_selection("dark");
                                        }
                                        if let Some(next_sel) = next_entries.get(*selected) {
                                            crate::ui::apply_live_theme(
                                                next_sel.name.clone(),
                                                next_sel.palette,
                                            );
                                        }
                                        state.set_toast(format!(
                                            "Deleted custom theme `{}`.",
                                            entry.name
                                        ));
                                    }
                                    Err(err) => state.push_notice(err, true),
                                }
                            }
                        }
                    }
                    KeyCode::Enter => {
                        if let Some(entry) = entries.get((*selected).min(total.saturating_sub(1))) {
                            match state.commit_theme_selection(&entry.name) {
                                Ok(applied) => {
                                    state.set_toast(format!(
                                        "Theme switched to {} (`{applied}`).",
                                        entry.label
                                    ));
                                }
                                Err(err) => state.push_notice(err, true),
                            }
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char('q') if no_ctrl_alt => {
                        crate::ui::apply_live_theme(original_theme.clone(), *original_palette);
                        return LoopEffect::None;
                    }
                    _ => {}
                }
            }
            if moved && let Some(entry) = entries.get(*selected) {
                crate::ui::apply_live_theme(entry.name.clone(), entry.palette);
            }
        }
        Overlay::Copy {
            items,
            tab,
            filter,
            selected,
        } => {
            if matches!(
                match_alt_shortcut_with(key, state.config.macos_option_shortcuts_enabled()),
                Some(AltShortcut::CopyPicker)
            ) {
                state.screen_selection = None;
                return LoopEffect::None;
            }
            let filtered_len = state
                .copy_filter_cache
                .borrow_mut()
                .ensure(items, *tab, filter)
                .len();
            if is_ctrl_shortcut(key.modifiers) {
                match key.code {
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    KeyCode::Char('u') => {
                        filter.clear();
                        *selected = 0;
                    }
                    KeyCode::Char('w') => {
                        pop_filter_word(filter);
                        *selected = 0;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Tab => {
                        *tab = tab.next();
                        *selected = 0;
                    }
                    KeyCode::BackTab => {
                        *tab = tab.prev();
                        *selected = 0;
                    }
                    KeyCode::Right if filter.is_empty() => {
                        *tab = tab.next();
                        *selected = 0;
                    }
                    KeyCode::Left if filter.is_empty() => {
                        *tab = tab.prev();
                        *selected = 0;
                    }
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    KeyCode::PageUp => {
                        *selected = selected.saturating_sub(6);
                    }
                    KeyCode::PageDown if filtered_len > 0 => {
                        *selected = (*selected + 6).min(filtered_len - 1);
                    }
                    KeyCode::Backspace => {
                        pop_grapheme(filter);
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = {
                            let mut cache = state.copy_filter_cache.borrow_mut();
                            let indices = cache.ensure(items, *tab, filter);
                            indices
                                .get((*selected).min(filtered_len.saturating_sub(1)))
                                .map(|&idx| {
                                    let item = &items[idx];
                                    (
                                        item.kind.toast_label(&item.badge),
                                        item.content.clone(),
                                    )
                                })
                        };
                        state.screen_selection = None;
                        if let Some((label, text)) = chosen {
                            return LoopEffect::CopyText { label, text };
                        }
                        return LoopEffect::None;
                    }
                    KeyCode::Char(ch) if is_text_char_modifiers(key.modifiers) => {
                        filter.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
    }

    state.overlay = Some(overlay);
    LoopEffect::None
}

/// Routes mouse-wheel scrolling to the active modal overlay instead of the background transcript.
pub(crate) fn handle_overlay_mouse_scroll(state: &mut AppState, up: bool) {
    let max_scroll = state.overlay_max_scroll.get();
    let command_total = if matches!(state.overlay, Some(Overlay::Commands { detail: None, .. })) {
        state.command_summaries().len()
    } else {
        0
    };
    let mcp_total = if matches!(state.overlay, Some(Overlay::Mcp(_))) {
        state.mcp_overlay_server_names().len()
    } else {
        0
    };
    let mcp_detail_tool_total = if let Some(Overlay::Mcp(mcp)) = &state.overlay
        && let Some(detail) = &mcp.detail
        && detail.sub_tab == 0
    {
        state
            .mcp_filtered_server_tools(&detail.server_name, &detail.filter)
            .len()
    } else {
        0
    };
    let Some(overlay) = state.overlay.as_mut() else {
        return;
    };
    state.screen_selection = None;
    let step = 3usize;
    match overlay {
        Overlay::Help
        | Overlay::TrustWorkspace
        | Overlay::MinimalConfirm
        | Overlay::WebToolsConfirm { .. } => {
            if up {
                state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(step);
            } else {
                state.overlay_scroll = state.overlay_scroll.saturating_add(step).min(max_scroll);
            }
        }
        Overlay::Mcp(mcp) => {
            if mcp.add_form.is_some() {
                return;
            }
            if let Some(detail) = mcp.detail.as_mut() {
                if detail.sub_tab == 0 {
                    if up {
                        detail.selected_tool = detail.selected_tool.saturating_sub(1);
                    } else if mcp_detail_tool_total > 0 {
                        detail.selected_tool = (detail.selected_tool + 1).min(mcp_detail_tool_total - 1);
                    }
                } else if up {
                    detail.scroll = detail.scroll.min(max_scroll).saturating_sub(step);
                } else {
                    detail.scroll = detail.scroll.saturating_add(step).min(max_scroll);
                }
                return;
            }
            if mcp.tab == 0 {
                if up {
                    mcp.selected = mcp.selected.saturating_sub(1);
                } else if mcp_total > 0 {
                    mcp.selected = (mcp.selected + 1).min(mcp_total - 1);
                }
            } else if up {
                state.overlay_scroll = state.overlay_scroll.min(max_scroll).saturating_sub(step);
            } else {
                state.overlay_scroll = state.overlay_scroll.saturating_add(step).min(max_scroll);
            }
        }
        Overlay::Tools { selected, .. } => {
            let len = entropy::ToolId::ALL.len();
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Entropy { .. } => {}
        Overlay::Stats {
            summary,
            selected,
            cost_prompt,
        } => {
            if cost_prompt.is_none() {
                let len = summary.models.len();
                if up {
                    *selected = selected.saturating_sub(1);
                } else if len > 0 {
                    *selected = (*selected + 1).min(len - 1);
                }
            }
        }
        Overlay::Shortcuts { scroll }
        | Overlay::Diff { scroll, .. }
        | Overlay::Status { scroll, .. }
        | Overlay::Context { scroll, .. } => {
            if up {
                *scroll = (*scroll).min(max_scroll).saturating_sub(step);
            } else {
                *scroll = scroll.saturating_add(step).min(max_scroll);
            }
        }
        Overlay::Agents { selected, detail } => {
            if let Some(view) = detail.as_mut() {
                if up {
                    view.scroll = view.scroll.min(max_scroll).saturating_sub(step);
                } else {
                    view.scroll = view.scroll.saturating_add(step).min(max_scroll);
                }
            } else {
                let total = state.subagent_order.len();
                if up {
                    *selected = selected.saturating_sub(1);
                } else if total > 0 {
                    *selected = (*selected + 1).min(total - 1);
                }
            }
        }
        Overlay::Commands { selected, detail } => {
            if let Some(view) = detail.as_mut() {
                let cur = if view.follow {
                    max_scroll
                } else {
                    view.scroll.min(max_scroll)
                };
                if up {
                    view.follow = false;
                    view.scroll = cur.saturating_sub(step);
                } else {
                    let next = cur.saturating_add(step).min(max_scroll);
                    view.scroll = next;
                    if next >= max_scroll {
                        view.follow = true;
                    }
                }
            } else {
                let total = command_total;
                if up {
                    *selected = selected.saturating_sub(1);
                } else if total > 0 {
                    *selected = (*selected + 1).min(total - 1);
                }
            }
        }
        Overlay::Rewind { turns, selected } => {
            if up {
                *selected = selected.saturating_sub(1);
            } else if !turns.is_empty() {
                *selected = (*selected + 1).min(turns.len() - 1);
            }
        }
        Overlay::Skills {
            items,
            selected,
            detail_scroll,
        } => {
            if let Some(scroll) = detail_scroll.as_mut() {
                if up {
                    *scroll = (*scroll).min(max_scroll).saturating_sub(step);
                } else {
                    *scroll = scroll.saturating_add(step).min(max_scroll);
                }
            } else if up {
                *selected = selected.saturating_sub(1);
            } else if !items.is_empty() {
                *selected = (*selected + 1).min(items.len() - 1);
            }
        }
        Overlay::ThemeEditor(editor) => {
            editor.handle_mouse_scroll(!up);
        }
        Overlay::Themes { selected, .. } => {
            let entries = crate::ui::all_theme_entries();
            let total = entries.len();
            if total > 0 {
                if up {
                    *selected = (*selected + total - 1) % total;
                } else {
                    *selected = (*selected + 1) % total;
                }
                if let Some(entry) = entries.get(*selected) {
                    crate::ui::apply_live_theme(entry.name.clone(), entry.palette);
                }
            }
        }
        Overlay::Sessions {
            items,
            filter,
            selected,
            worktrees,
            show_worktrees,
        } => {
            state.confirm_delete_session = None;
            let len = if *show_worktrees {
                worktrees.len()
            } else {
                state.session_tree_cache.borrow_mut().ensure(items, filter);
                state.session_tree_cache.borrow().rows.len()
            };
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Models { items, filter, selected, .. } => {
            let len = filtered_models(items, filter).len();
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Providers {
            items,
            filter,
            selected,
            confirm_delete_profile,
            api_key_prompt,
            endpoint_editor,
            ..
        } => {
            if api_key_prompt.is_none() && endpoint_editor.is_none() {
                *confirm_delete_profile = None;
                let len = filtered_providers(items, filter).len();
                if up {
                    *selected = selected.saturating_sub(1);
                } else if len > 0 {
                    *selected = (*selected + 1).min(len - 1);
                }
            }
        }
        Overlay::Search { hits, selected, .. } => {
            if up {
                *selected = selected.saturating_sub(1);
            } else if !hits.is_empty() {
                *selected = (*selected + 1).min(hits.len() - 1);
            }
        }
        Overlay::HistorySearch { query, selected } => {
            let hist_len = state.composer.history.len();
            let hist_last = state.composer.history.last().map(String::as_str).unwrap_or("");
            let cache = state.history_search_cache.borrow();
            let len = if cache.valid
                && cache.history_len == hist_len
                && cache.history_last == hist_last
                && cache.query == *query
            {
                cache.match_indices.len()
            } else {
                drop(cache);
                state.composer.filtered_history(query).len()
            };
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
        Overlay::Copy {
            items,
            tab,
            filter,
            selected,
        } => {
            let len = state
                .copy_filter_cache
                .borrow_mut()
                .ensure(items, *tab, filter)
                .len();
            if up {
                *selected = selected.saturating_sub(1);
            } else if len > 0 {
                *selected = (*selected + 1).min(len - 1);
            }
        }
    }
}

/// Converts a terminal screen coordinate `(col, row)` to a transcript `SelectionPoint`,
/// clamping to the current rendered transcript viewport bounds.
fn screen_to_transcript_point(state: &AppState, col: u16, row: u16) -> Option<SelectionPoint> {
    let vp = state.transcript_viewport.get();
    let total = state.transcript_total_lines.get();
    if vp.width == 0 || vp.height == 0 || total == 0 {
        return None;
    }
    let text_w = state.transcript_text_width.get().max(1);
    let scroll_top = state.current_transcript_scroll_top();
    let rel_row = row
        .saturating_sub(vp.y)
        .min(vp.height.saturating_sub(1)) as usize;
    let abs_line = scroll_top.saturating_add(rel_row).min(total - 1);
    let rel_col = if row < vp.y {
        0
    } else if row >= vp.y.saturating_add(vp.height) {
        text_w as usize
    } else {
        col.saturating_sub(vp.x).min(text_w) as usize
    };
    Some(SelectionPoint {
        line: abs_line,
        col: rel_col,
    })
}

/// Updates an active transcript drag selection (char, word, or line granularity) so backward
/// drags always preserve the originally double/triple-clicked anchor unit.
fn update_drag_selection(
    state: &AppState,
    sel: TranscriptSelection,
    pt: SelectionPoint,
) -> TranscriptSelection {
    let mut next = sel;
    match sel.mode {
        SelectionMode::Char => {
            next.head = pt;
        }
        SelectionMode::Word(anchor_start, anchor_end) => {
            if let Some((ws, we)) = crate::ui::select_transcript_word(state, pt) {
                if pt < anchor_start {
                    next.anchor = anchor_end;
                    next.head = ws;
                } else {
                    next.anchor = anchor_start;
                    next.head = we.max(anchor_end);
                }
            } else if pt < anchor_start {
                next.anchor = anchor_end;
                next.head = pt;
            } else {
                next.anchor = anchor_start;
                next.head = pt.max(anchor_end);
            }
        }
        SelectionMode::Line(anchor_start, anchor_end) => {
            if let Some((ls, le)) = crate::ui::select_transcript_line(state, pt.line) {
                if pt.line < anchor_start.line {
                    next.anchor = anchor_end;
                    next.head = ls;
                } else {
                    next.anchor = anchor_start;
                    next.head = le.max(anchor_end);
                }
            } else if pt.line < anchor_start.line {
                next.anchor = anchor_end;
                next.head = pt;
            } else {
                next.anchor = anchor_start;
                next.head = pt.max(anchor_end);
            }
        }
    }
    next
}

/// Handles all terminal mouse events: scroll wheel, left-button drag selection in the transcript
/// (with double-click word, triple-click logical line, and edge auto-scroll), and screen-buffer
/// drag selection while a modal overlay is open.
pub(crate) fn handle_mouse_event(state: &mut AppState, mouse: MouseEvent) -> MouseEffect {
    match mouse.kind {
        MouseEventKind::ScrollUp => {
            if state.overlay.is_some() {
                handle_overlay_mouse_scroll(state, true);
            } else {
                state.scroll_up(3);
                if let Some(sel) = state.transcript_selection
                    && sel.dragging
                    && let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row)
                {
                    state.transcript_selection = Some(update_drag_selection(state, sel, pt));
                }
            }
            MouseEffect::Redraw
        }
        MouseEventKind::ScrollDown => {
            if state.overlay.is_some() {
                handle_overlay_mouse_scroll(state, false);
            } else {
                state.scroll_down(3);
                if let Some(sel) = state.transcript_selection
                    && sel.dragging
                    && let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row)
                {
                    state.transcript_selection = Some(update_drag_selection(state, sel, pt));
                }
            }
            MouseEffect::Redraw
        }
        MouseEventKind::Down(MouseButton::Left) => {
            if state.overlay.is_some() {
                state.transcript_selection = None;
                state.screen_selection = Some(ScreenSelection {
                    anchor: (mouse.column, mouse.row),
                    head: (mouse.column, mouse.row),
                    dragging: true,
                });
                return MouseEffect::Redraw;
            }
            state.screen_selection = None;
            // Clicking inside the docked right-hand Sub-agents sidebar opens the clicked
            // sub-agent's detail inspector (or the `/agents` list on empty sidebar space).
            let sb = state.subagent_sidebar_rect.get();
            if sb.width > 0
                && sb.height > 0
                && mouse.column >= sb.x
                && mouse.column < sb.x.saturating_add(sb.width)
                && mouse.row >= sb.y
                && mouse.row < sb.y.saturating_add(sb.height)
            {
                state.exit_transcript_copy_mode();
                let clicked_idx = state
                    .subagent_sidebar_rows
                    .borrow()
                    .iter()
                    .find(|&&(y0, y1, _)| mouse.row >= y0 && mouse.row < y1)
                    .map(|&(_, _, idx)| idx);
                if let Some(idx) = clicked_idx {
                    state.open_agent_detail(idx);
                } else {
                    state.open_agents_overlay();
                }
                return MouseEffect::Redraw;
            }
            // Clicking the narrow-screen compact sub-agent status pill opens `/agents`.
            let pill = state.subagent_pill_rect.get();
            if pill.width > 0
                && pill.height > 0
                && mouse.column >= pill.x
                && mouse.column < pill.x.saturating_add(pill.width)
                && mouse.row >= pill.y
                && mouse.row < pill.y.saturating_add(pill.height)
            {
                state.exit_transcript_copy_mode();
                state.open_agents_overlay();
                return MouseEffect::Redraw;
            }
            // Clicking inside the docked right-hand Commands sidebar opens the clicked command's
            // expanded detail view (or `/commands` on empty sidebar space).
            let cmd_sb = state.command_sidebar_rect.get();
            if cmd_sb.width > 0
                && cmd_sb.height > 0
                && mouse.column >= cmd_sb.x
                && mouse.column < cmd_sb.x.saturating_add(cmd_sb.width)
                && mouse.row >= cmd_sb.y
                && mouse.row < cmd_sb.y.saturating_add(cmd_sb.height)
            {
                state.exit_transcript_copy_mode();
                let clicked_id = state
                    .command_sidebar_rows
                    .borrow()
                    .iter()
                    .find(|(y0, y1, _)| mouse.row >= *y0 && mouse.row < *y1)
                    .map(|(_, _, id)| id.clone());
                if let Some(id) = clicked_id {
                    state.open_command_detail(id, false);
                } else {
                    state.open_commands_overlay();
                }
                return MouseEffect::Redraw;
            }
            // Clicking the narrow-screen compact ongoing-commands pill opens `/commands`.
            let cmd_pill = state.command_pill_rect.get();
            if cmd_pill.width > 0
                && cmd_pill.height > 0
                && mouse.column >= cmd_pill.x
                && mouse.column < cmd_pill.x.saturating_add(cmd_pill.width)
                && mouse.row >= cmd_pill.y
                && mouse.row < cmd_pill.y.saturating_add(cmd_pill.height)
            {
                state.transcript_selection = None;
                state.open_commands_overlay();
                return MouseEffect::Redraw;
            }
            let vp = state.transcript_viewport.get();
            let inside_transcript = mouse.column >= vp.x
                && mouse.column < vp.x.saturating_add(state.transcript_text_width.get())
                && mouse.row >= vp.y
                && mouse.row < vp.y.saturating_add(vp.height);
            if !inside_transcript {
                if state.transcript_selection.take().is_some() {
                    return MouseEffect::Redraw;
                }
                return MouseEffect::None;
            }
            let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row) else {
                state.transcript_selection = None;
                return MouseEffect::None;
            };
            if mouse
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::SUPER | KeyModifiers::ALT)
                && let Some(line_text) = crate::ui::extract_transcript_line(state, pt.line)
                && let Some(target) = crate::platform::extract_link_from_line(
                    &line_text,
                    Some(pt.col),
                    &state.workspace_root,
                    false,
                )
            {
                state.exit_transcript_copy_mode();
                return MouseEffect::OpenLink(target);
            }
            if state.transcript_copy_mode.is_some() {
                state.exit_transcript_copy_mode();
            }
            let clicks = state.register_mouse_click(mouse.column, mouse.row);
            match clicks {
                2 => {
                    if let Some((start, end)) = crate::ui::select_transcript_word(state, pt) {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: start,
                            head: end,
                            dragging: true,
                            mode: SelectionMode::Word(start, end),
                        });
                    } else {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: pt,
                            head: pt,
                            dragging: true,
                            mode: SelectionMode::Char,
                        });
                    }
                }
                3 => {
                    if let Some((start, end)) = crate::ui::select_transcript_line(state, pt.line) {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: start,
                            head: end,
                            dragging: true,
                            mode: SelectionMode::Line(start, end),
                        });
                    } else {
                        state.transcript_selection = Some(TranscriptSelection {
                            anchor: pt,
                            head: pt,
                            dragging: true,
                            mode: SelectionMode::Char,
                        });
                    }
                }
                _ => {
                    state.transcript_selection = Some(TranscriptSelection {
                        anchor: pt,
                        head: pt,
                        dragging: true,
                        mode: SelectionMode::Char,
                    });
                }
            }
            MouseEffect::Redraw
        }
        MouseEventKind::Drag(MouseButton::Left) => {
            if state.overlay.is_some() {
                if let Some(sel) = state.screen_selection.as_mut()
                    && sel.dragging
                {
                    sel.head = (mouse.column, mouse.row);
                    return MouseEffect::Redraw;
                }
                return MouseEffect::None;
            }
            let Some(sel) = state.transcript_selection else {
                return MouseEffect::None;
            };
            if !sel.dragging {
                return MouseEffect::None;
            }
            let vp = state.transcript_viewport.get();
            if vp.height > 0 {
                if mouse.row < vp.y {
                    state.scroll_up(1);
                } else if mouse.row >= vp.y.saturating_add(vp.height) {
                    state.scroll_down(1);
                }
            }
            if let Some(pt) = screen_to_transcript_point(state, mouse.column, mouse.row) {
                state.transcript_selection = Some(update_drag_selection(state, sel, pt));
                return MouseEffect::Redraw;
            }
            MouseEffect::None
        }
        MouseEventKind::Up(MouseButton::Left) => {
            if state.overlay.is_some() {
                if let Some(mut sel) = state.screen_selection
                    && sel.dragging
                {
                    sel.dragging = false;
                    if sel.is_empty() {
                        state.screen_selection = None;
                        return MouseEffect::Redraw;
                    }
                    state.screen_selection = Some(sel);
                    return MouseEffect::CopyScreenSelection;
                }
                return MouseEffect::None;
            }
            if let Some(mut sel) = state.transcript_selection
                && sel.dragging
            {
                sel.dragging = false;
                if sel.is_empty() {
                    state.transcript_selection = None;
                    let hit = state
                        .transcript_hit_rows
                        .borrow()
                        .iter()
                        .find(|(row, _)| *row == mouse.row)
                        .map(|(_, action)| action.clone());
                    if let Some(action) = hit {
                        match action {
                            crate::state::TranscriptRowAction::ToggleTurnFold(turn_idx) => {
                                state.toggle_turn_fold(turn_idx);
                            }
                            crate::state::TranscriptRowAction::ToggleToolExpand(call_id) => {
                                state.toggle_tool_call_expanded(&call_id);
                            }
                        }
                    }
                    return MouseEffect::Redraw;
                }
                state.transcript_selection = Some(sel);
                if let Some(text) = crate::ui::extract_transcript_selection(state, sel) {
                    return MouseEffect::CopyText {
                        label: "selection".into(),
                        text,
                    };
                }
                return MouseEffect::Redraw;
            }
            MouseEffect::None
        }
        _ => MouseEffect::None,
    }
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

/// Routes bracketed-paste text into filterable/searchable overlays instead of silently dropping it.
pub(crate) fn handle_overlay_paste(
    state: &mut AppState,
    pasted: &str,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> bool {
    let clean = crate::ui::format::sanitize_terminal_text(pasted);
    let single = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if single.is_empty() {
        return false;
    }
    let Some(mut overlay) = state.overlay.take() else {
        return false;
    };
    let handled = match &mut overlay {
        Overlay::Providers {
            endpoint_editor: Some(editor),
            ..
        } => editor.handle_paste(pasted),
        Overlay::Providers {
            api_key_prompt: Some(prompt),
            ..
        } => {
            let key_chars: String = clean.chars().filter(|c| !c.is_whitespace()).collect();
            if key_chars.is_empty() {
                false
            } else {
                prompt.input.push_str(&key_chars);
                prompt.error = None;
                true
            }
        }
        Overlay::Stats {
            cost_prompt: Some(prompt),
            ..
        } => {
            prompt.input.push_str(&single);
            prompt.error = None;
            true
        }
        Overlay::Sessions { filter, selected, .. } => {
            state.confirm_delete_session = None;
            filter.push_str(&single);
            *selected = 0;
            true
        }
        Overlay::Providers {
            filter,
            selected,
            confirm_delete_profile,
            api_key_prompt: None,
            endpoint_editor: None,
            ..
        } => {
            *confirm_delete_profile = None;
            filter.push_str(&single);
            *selected = 0;
            true
        }
        Overlay::Models { filter, selected, .. }
        | Overlay::Copy { filter, selected, .. } => {
            filter.push_str(&single);
            *selected = 0;
            true
        }
        Overlay::Search {
            query,
            selected,
            searching,
            ..
        } => {
            query.push_str(&single);
            *selected = 0;
            *searching = true;
            spawn_session_search(state, query.clone(), tx, false);
            true
        }
        Overlay::ThemeEditor(editor) => editor.handle_paste(&single),
        Overlay::HistorySearch { query, selected } => {
            query.push_str(&single);
            *selected = 0;
            true
        }
        _ => false,
    };
    state.overlay = Some(overlay);
    handled
}

pub(crate) fn dispatch_action(
    state: &mut AppState,
    action: CommandAction,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    match action {
        CommandAction::None => {}
        CommandAction::Quit => state.should_quit = true,
        CommandAction::CopyLastResponse => return LoopEffect::CopyLastResponse,
        CommandAction::CopyText { label, text } => return LoopEffect::CopyText { label, text },
        CommandAction::EditMemory => return LoopEffect::EditMemory,
        CommandAction::EditConfig => return LoopEffect::EditConfig,
        CommandAction::RefreshGit => {
            spawn_git_probe(&state.workspace_root, state.workspace_seq, tx);
        }
        CommandAction::SendPrompt(prompt) => submit_user_message(state, prompt, tx),
        CommandAction::ContinueTurn => resume_interrupted_turn(state, tx),
        CommandAction::RefreshModels => spawn_model_refresh(state, tx),
        CommandAction::ProbeEndpoint { seq, request } => {
            let tx = tx.clone();
            tokio::spawn(async move {
                let timeout = if entropy::is_local_url(&request.base_url) {
                    std::time::Duration::from_secs(3)
                } else {
                    std::time::Duration::from_secs(6)
                };
                let result = entropy::models::fetch_models_for_wire_with_headers_and_timeout(
                    &request.base_url,
                    &request.api_key,
                    Some(request.wire),
                    &request.headers,
                    timeout,
                )
                .await
                .map(|models| {
                    let detected_ctx = models.iter().find_map(|m| m.context_window);
                    let ids: Vec<String> = models.into_iter().map(|m| m.id).collect();
                    (ids, detected_ctx)
                })
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::EndpointProbed { seq, result });
            });
        }
        CommandAction::Connect(spec) => {
            state.connect_seq = state.connect_seq.wrapping_add(1);
            state.models_seq = state.models_seq.wrapping_add(1);
            let seq = state.connect_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let conn = resolve_connection_spec(spec).await;
                let _ = tx.send(TuiEvent::Connected {
                    seq,
                    connection: conn,
                });
            });
        }
        CommandAction::ConnectAndMcpReconnect(spec) => {
            crate::spawn_mcp_connect_with_pending(state, tx);
            state.connect_seq = state.connect_seq.wrapping_add(1);
            state.models_seq = state.models_seq.wrapping_add(1);
            let seq = state.connect_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let conn = resolve_connection_spec(spec).await;
                let _ = tx.send(TuiEvent::Connected {
                    seq,
                    connection: conn,
                });
            });
        }
        CommandAction::GitDiff { args } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let title = if args.is_empty() {
                "git diff HEAD".to_string()
            } else {
                format!("git diff {}", args.join(" "))
            };
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = git::working_diff(&root, &args)
                    .await
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::DiffLoaded {
                    seq: ws_seq,
                    title,
                    result: res,
                });
            });
        }
        CommandAction::TurnDiff { index } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let checkpoints = state.checkpoints.clone();
            let path_rules = state.config.permissions.path_boundary_rules();
            let label = checkpoints
                .get(index)
                .map(|c| c.label.clone())
                .unwrap_or_else(|| format!("turn {}", index + 1));
            let title = format!("turn {} diff ({label})", index + 1);
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = tokio::task::spawn_blocking(move || {
                    entropy::diff_turn_at(&checkpoints, index, &root, &path_rules)
                        .map(|td| {
                            if td.is_empty() {
                                String::new()
                            } else {
                                td.diff
                            }
                        })
                        .map_err(|e| format!("{e:#}"))
                })
                .await
                .unwrap_or_else(|e| Err(format!("turn diff task failed: {e}")));
                let _ = tx.send(TuiEvent::DiffLoaded {
                    seq: ws_seq,
                    title,
                    result: res,
                });
            });
        }
        CommandAction::LoadWorktrees => {
            spawn_worktrees_refresh(state, tx);
        }
        CommandAction::LoadStats => {
            spawn_stats_refresh(state, tx);
        }
        CommandAction::Review { args } => {
            let root = state.workspace_root.clone();
            let project_name = state.project_name.clone();
            let project_id = state.project_id.clone();
            let chat_id = state.chat.id.clone();
            let store = state.store.clone();
            let mut endpoint = state.connection.endpoint_for_config(&state.config);
            let (review_args, eff_ov, sum_ov, verb_ov) = parse_review_overrides(&args);
            if let Some(eff) = eff_ov {
                endpoint.reasoning_effort = eff;
            }
            if let Some(sum) = sum_ov {
                endpoint.reasoning_summary = sum;
            }
            if let Some(verb) = verb_ov {
                endpoint.text_verbosity = verb;
            }
            let args = review_args;
            let sessions = state.sessions.clone();
            let user_intent = entropy::extract_user_only_intent(&state.chat);
            let lsp = if state.capabilities.bash && !state.sandbox.is_enabled() {
                state.lsp_manager.clone()
            } else {
                None
            };
            let profile = entropy::RuntimeProfile::detect(&endpoint);
            let sub_budget =
                entropy::SubagentBudget::for_profile(&profile, entropy::SubagentMode::ReadOnly)
                    .with_overrides(
                        state.config.subagent.max_steps,
                        state.config.subagent.max_tokens,
                        state.config.subagent.max_duration_secs,
                    );
            let path_rules = state.config.permissions.path_boundary_rules();
            let sub_caps = entropy::SubagentCapabilities {
                rules: state.config.permissions.clone(),
                secret_env_vars: entropy::collect_config_secret_env_vars(&state.config),
                direct_secrets: entropy::collect_config_direct_secrets(&state.config),
                ..Default::default()
            };
            let tx = tx.clone();
            tokio::spawn(async move {
                let (review_diff, focus) =
                    match git::collect_review_diff_with_rules(&root, &args, &path_rules).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = tx.send(TuiEvent::ReviewFinished {
                            chat_id,
                            label: "diff".into(),
                            result: Err(format!("{e:#}")),
                        });
                        return;
                    }
                };
                let label = review_diff.label.clone();
                static REVIEW_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let call_id = format!(
                    "review_{}",
                    REVIEW_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                let max_diff_chars = (endpoint.context_window.saturating_mul(2)).clamp(12_000, 32_000) as usize;
                let req = entropy::build_review_request_with_intent(
                    &call_id,
                    &review_diff,
                    focus.as_deref(),
                    user_intent.as_deref(),
                    max_diff_chars,
                );
                let (_parent_tx, parent_cancel) = tokio::sync::watch::channel(false);
                let sub_cancel = sessions.register_subagent_cancel_for_chat(&chat_id, &req.id);
                struct ReviewTaskGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    req_id: String,
                    chat_id: String,
                    label: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for ReviewTaskGuard {
                    fn drop(&mut self) {
                        self.sessions
                            .unregister_subagent_cancel_for_chat(&self.chat_id, &self.req_id);
                        if let Some(tx) = self.tx.take() {
                            let _ = tx.send(TuiEvent::ReviewFinished {
                                chat_id: self.chat_id.clone(),
                                label: self.label.clone(),
                                result: Err("internal error: review task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = ReviewTaskGuard {
                    sessions: sessions.clone(),
                    req_id: req.id.clone(),
                    chat_id: chat_id.clone(),
                    label: label.clone(),
                    tx: Some(tx.clone()),
                };
                let observer = crate::state::TuiSubagentObserver { tx: tx.clone() };
                let persistence = entropy::SubagentPersistence { store, project_id };
                let folders = vec![entropy::WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let output = entropy::run_subagent_loop_with_capabilities(
                    &project_name,
                    &chat_id,
                    &folders,
                    &endpoint,
                    &endpoint.model,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    Some(&observer),
                    Some(&persistence),
                    sub_budget,
                    lsp,
                    sub_caps,
                )
                .await;
                guard.tx = None;
                drop(guard);
                let result = if let Some(err) = output.strip_prefix("Sub-agent error:") {
                    Err(err.trim().to_string())
                } else {
                    Ok(output)
                };
                let _ = tx.send(TuiEvent::ReviewFinished {
                    chat_id,
                    label,
                    result,
                });
            });
        }
        CommandAction::SideChat { question } => {
            let endpoint = state.connection.endpoint_for_config(&state.config);
            let masker = crate::build_secret_masker(&state.config, &endpoint);
            let chat_snapshot = state.chat.clone();
            let chat_id = state.chat.id.clone();
            let workspace_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = entropy::side_chat_reply_with_masker(
                    &endpoint,
                    &chat_snapshot,
                    &[],
                    &question,
                    Some(&masker),
                )
                .await
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::SideChatFinished {
                    chat_id,
                    workspace_seq,
                    question,
                    result: res,
                });
            });
        }
        CommandAction::RunMcpPrompt {
            server,
            name,
            raw_args,
        } => {
            let Some(mcp) = state.mcp_manager.clone() else {
                state.push_notice(
                    format!("MCP server `{server}` is not connected."),
                    true,
                );
                return LoopEffect::None;
            };
            let prompt_info = mcp
                .prompts()
                .iter()
                .find(|p| p.server == server && p.name == name)
                .cloned();
            let parsed_args = parse_mcp_prompt_cli_args(&raw_args, prompt_info.as_ref());
            let label = format!("{server}:{name}");
            let mcp_seq = state.mcp_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = mcp
                    .get_prompt(Some(&server), &name, parsed_args)
                    .await
                    .map(|msgs| {
                        msgs.into_iter()
                            .filter(|m| !m.content.trim().is_empty())
                            .map(|m| {
                                if m.role.eq_ignore_ascii_case("user") {
                                    m.content
                                } else {
                                    format!("[{}]\n{}", m.role, m.content)
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("\n\n")
                    })
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::McpPromptResolved {
                    seq: mcp_seq,
                    label,
                    result: res,
                });
            });
        }
        CommandAction::Oracle { question } => {
            let root = state.workspace_root.clone();
            let project_name = state.project_name.clone();
            let project_id = state.project_id.clone();
            let chat_id = state.chat.id.clone();
            let store = state.store.clone();
            let parent_endpoint = state.connection.endpoint_for_config(&state.config);
            let endpoint = state
                .config
                .resolve_oracle_endpoint(&parent_endpoint)
                .unwrap_or_else(|| {
                    let mut ep = parent_endpoint.clone();
                    ep.reasoning_effort = entropy::ReasoningEffort::High;
                    ep
                });
            let model_label = endpoint.model.clone();
            let sessions = state.sessions.clone();
            let lsp = if state.capabilities.bash && !state.sandbox.is_enabled() {
                state.lsp_manager.clone()
            } else {
                None
            };
            let context_summary = if !state.chat.messages.is_empty() || state.chat.compaction.is_some() {
                let s = entropy::context::fallback_extractive_summary(
                    &state.chat,
                    state.chat.messages.len(),
                );
                (!s.trim().is_empty()).then(|| entropy::clip(&s, 4_000))
            } else {
                None
            };
            let profile = entropy::RuntimeProfile::detect(&endpoint);
            let sub_budget =
                entropy::SubagentBudget::for_profile(&profile, entropy::SubagentMode::ReadOnly)
                    .with_overrides(
                        state.config.oracle.max_steps.or(Some(8)),
                        state.config.subagent.max_tokens,
                        state.config.subagent.max_duration_secs,
                    );
            let max_steps = state.config.oracle.max_steps;
            let sub_caps = entropy::SubagentCapabilities {
                rules: state.config.permissions.clone(),
                secret_env_vars: entropy::collect_config_secret_env_vars(&state.config),
                direct_secrets: entropy::collect_config_direct_secrets(&state.config),
                ..Default::default()
            };
            let tx = tx.clone();
            tokio::spawn(async move {
                static ORACLE_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let call_id = format!(
                    "oracle_{}",
                    ORACLE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                let req = entropy::build_oracle_request(
                    &call_id,
                    &question,
                    context_summary.as_deref(),
                    max_steps,
                );
                let (_parent_tx, parent_cancel) = tokio::sync::watch::channel(false);
                let sub_cancel = sessions.register_subagent_cancel_for_chat(&chat_id, &req.id);
                struct OracleTaskGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    req_id: String,
                    chat_id: String,
                    question: String,
                    model_label: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for OracleTaskGuard {
                    fn drop(&mut self) {
                        self.sessions
                            .unregister_subagent_cancel_for_chat(&self.chat_id, &self.req_id);
                        if let Some(tx) = self.tx.take() {
                            let _ = tx.send(TuiEvent::OracleFinished {
                                chat_id: self.chat_id.clone(),
                                question: self.question.clone(),
                                model_label: self.model_label.clone(),
                                result: Err("internal error: oracle task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = OracleTaskGuard {
                    sessions: sessions.clone(),
                    req_id: req.id.clone(),
                    chat_id: chat_id.clone(),
                    question: question.clone(),
                    model_label: model_label.clone(),
                    tx: Some(tx.clone()),
                };
                let observer = crate::state::TuiSubagentObserver { tx: tx.clone() };
                let persistence = entropy::SubagentPersistence { store, project_id };
                let folders = vec![entropy::WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let output = entropy::run_subagent_loop_with_capabilities(
                    &project_name,
                    &chat_id,
                    &folders,
                    &endpoint,
                    &model_label,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    Some(&observer),
                    Some(&persistence),
                    sub_budget,
                    lsp,
                    sub_caps,
                )
                .await;
                guard.tx = None;
                drop(guard);
                let result = if let Some(err) = output.strip_prefix("Sub-agent error:") {
                    Err(err.trim().to_string())
                } else {
                    Ok(output)
                };
                let _ = tx.send(TuiEvent::OracleFinished {
                    chat_id,
                    question,
                    model_label,
                    result,
                });
            });
        }
        CommandAction::RunCustomAgent { agent, task } => {
            let root = state.workspace_root.clone();
            let project_name = state.project_name.clone();
            let project_id = state.project_id.clone();
            let chat_id = state.chat.id.clone();
            let store = state.store.clone();
            let parent_endpoint = state.connection.endpoint_for_config(&state.config);
            let endpoint = state
                .config
                .resolve_profile_endpoint(
                    agent.profile.as_deref(),
                    agent.model.as_deref(),
                    None,
                    &parent_endpoint,
                )
                .unwrap_or_else(|| parent_endpoint.clone());
            let model_label = endpoint.model.clone();
            let sessions = state.sessions.clone();
            let lsp = if state.capabilities.bash && !state.sandbox.is_enabled() {
                state.lsp_manager.clone()
            } else {
                None
            };
            let runner: Option<std::sync::Arc<dyn entropy::CommandRunner>> =
                if state.capabilities.bash {
                    let extra_paths: Vec<std::path::PathBuf> = state
                        .config
                        .sandbox_writable_paths
                        .iter()
                        .filter_map(|raw| entropy::expand_sandbox_path(raw, &root))
                        .collect();
                    let secret_vars = entropy::collect_config_secret_env_vars(&state.config);
                    if state.sandbox.is_enabled() {
                        Some(std::sync::Arc::new(
                            entropy::SandboxedShellRunner::new(&root, state.sandbox)
                                .with_extra_writable_paths(extra_paths)
                                .with_stripped_env(secret_vars)
                                .with_path_rules(state.config.permissions.path_boundary_rules()),
                        ))
                    } else {
                        Some(std::sync::Arc::new(
                            entropy::LocalShellRunner::new(&root).with_stripped_env(secret_vars),
                        ))
                    }
                } else {
                    None
                };
            let extra_sandbox_paths: Vec<std::path::PathBuf> = state
                .config
                .sandbox_writable_paths
                .iter()
                .filter_map(|raw| entropy::expand_sandbox_path(raw, &root))
                .collect();
            let secret_env_vars = entropy::collect_config_secret_env_vars(&state.config);
            let direct_secrets = entropy::collect_config_direct_secrets(&state.config);
            let mut sub_rules = state.config.permissions.clone();
            sub_rules.allow_trusted_verify =
                state.is_workspace_trusted() || state.sandbox.is_enabled();
            sub_rules.sandbox_enforces_path_rules = state.sandbox.is_enabled();
            let sub_caps = entropy::SubagentCapabilities {
                runner,
                sandbox: state.sandbox,
                sandbox_writable_paths: extra_sandbox_paths,
                allow_worktree: state.capabilities.edits && agent.mode == entropy::SubagentMode::Worktree,
                rules: sub_rules,
                secret_env_vars,
                direct_secrets,
                max_depth: state.config.subagent.max_depth.unwrap_or(1),
            };
            let profile = entropy::RuntimeProfile::detect(&endpoint);
            let sub_budget = entropy::SubagentBudget::for_profile(&profile, agent.mode)
                .with_overrides(
                    agent.max_steps.or(state.config.subagent.max_steps),
                    state.config.subagent.max_tokens,
                    state.config.subagent.max_duration_secs,
                );
            let tx = tx.clone();
            tokio::spawn(async move {
                static AGENT_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let call_id = format!(
                    "agent_{}_{}",
                    agent.name,
                    AGENT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                let req = entropy::build_custom_agent_request(&call_id, &agent, &task);
                let (_parent_tx, parent_cancel) = tokio::sync::watch::channel(false);
                let sub_cancel = sessions.register_subagent_cancel_for_chat(&chat_id, &req.id);
                struct CustomAgentGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    req_id: String,
                    chat_id: String,
                    agent_name: String,
                    task: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for CustomAgentGuard {
                    fn drop(&mut self) {
                        self.sessions
                            .unregister_subagent_cancel_for_chat(&self.chat_id, &self.req_id);
                        if let Some(tx) = self.tx.take() {
                            let _ = tx.send(TuiEvent::CustomAgentFinished {
                                chat_id: self.chat_id.clone(),
                                agent_name: self.agent_name.clone(),
                                task: self.task.clone(),
                                result: Err("internal error: custom agent task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = CustomAgentGuard {
                    sessions: sessions.clone(),
                    req_id: req.id.clone(),
                    chat_id: chat_id.clone(),
                    agent_name: agent.name.clone(),
                    task: task.clone(),
                    tx: Some(tx.clone()),
                };
                let observer = crate::state::TuiSubagentObserver { tx: tx.clone() };
                let persistence = entropy::SubagentPersistence { store, project_id };
                let folders = vec![entropy::WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let output = entropy::run_subagent_loop_with_capabilities(
                    &project_name,
                    &chat_id,
                    &folders,
                    &endpoint,
                    &model_label,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    Some(&observer),
                    Some(&persistence),
                    sub_budget,
                    lsp,
                    sub_caps,
                )
                .await;
                guard.tx = None;
                drop(guard);
                let result = if let Some(err) = output.strip_prefix("Sub-agent error:") {
                    Err(err.trim().to_string())
                } else {
                    Ok(output)
                };
                let _ = tx.send(TuiEvent::CustomAgentFinished {
                    chat_id,
                    agent_name: agent.name,
                    task,
                    result,
                });
            });
        }
        CommandAction::GitStatus => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let summary = git::status_summary(&root).await;
                let _ = tx.send(TuiEvent::GitUpdated {
                    seq: ws_seq,
                    summary: summary.clone(),
                });
                let Some(st) = summary else {
                    let _ = tx.send(TuiEvent::GitActionFinished {
                        seq: ws_seq,
                        message: "This workspace is not a Git repository.".into(),
                        is_error: true,
                    });
                    return;
                };
                let files = git::status_short(&root).await.unwrap_or_default();
                let pr = git::current_pr(&root).await;
                let mut lines = vec![format!("Branch: {}", st.badge())];
                if let Some(pr) = pr {
                    lines.push(format!("PR #{}: {} ({}) — {}", pr.number, pr.title, pr.state, pr.url));
                }
                if files.is_empty() {
                    lines.push("Working tree clean.".into());
                } else {
                    lines.push(format!("Changes ({}):", files.len()));
                    for f in files.iter().take(15) {
                        lines.push(format!("  {f}"));
                    }
                    if files.len() > 15 {
                        lines.push(format!("  … and {} more", files.len() - 15));
                    }
                }
                let _ = tx.send(TuiEvent::GitActionFinished {
                    seq: ws_seq,
                    message: lines.join("\n"),
                    is_error: false,
                });
            });
        }
        CommandAction::GitCommit { message, stage_all } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let endpoint = state.connection.is_ready().then(|| state.connection.endpoint());
            let commit_path_rules = state.config.permissions.path_boundary_rules();
            let commit_masker = endpoint
                .as_ref()
                .map(|ep| crate::build_secret_masker(&state.config, ep));
            let tx = tx.clone();
            tokio::spawn(async move {
                let effective_stage_all = match stage_all {
                    Some(flag) => flag,
                    None => !git::has_staged_changes(&root).await,
                };
                match message {
                    None => {
                        let Some(ep) = endpoint else {
                            let _ = tx.send(TuiEvent::GitActionFinished {
                                seq: ws_seq,
                                message: "No model connected to draft a commit message. Pass one explicitly: `/commit <message>`.".into(),
                                is_error: true,
                            });
                            return;
                        };
                        match git::generate_commit_message_for_scope_with_rules(
                            &ep,
                            &root,
                            !effective_stage_all,
                            &commit_path_rules,
                            commit_masker.as_ref(),
                        )
                        .await
                        {
                            Ok(drafted) => {
                                let _ = tx.send(TuiEvent::CommitDraftReady {
                                    seq: ws_seq,
                                    message: drafted,
                                    stage_all: effective_stage_all,
                                });
                            }
                            Err(e) => {
                                let _ = tx.send(TuiEvent::GitActionFinished {
                                    seq: ws_seq,
                                    message: format!("{e:#}"),
                                    is_error: true,
                                });
                            }
                        }
                    }
                    Some(msg) => match git::commit(&root, &msg, effective_stage_all).await {
                        Ok(res) => {
                            let _ = tx.send(TuiEvent::GitUpdated {
                                seq: ws_seq,
                                summary: git::status_summary(&root).await,
                            });
                            let _ = tx.send(TuiEvent::GitActionFinished {
                                seq: ws_seq,
                                message: format!("Committed {}: {}", res.hash, res.summary),
                                is_error: false,
                            });
                        }
                        Err(e) => {
                            let _ = tx.send(TuiEvent::GitActionFinished {
                                seq: ws_seq,
                                message: format!("{e:#}"),
                                is_error: true,
                            });
                        }
                    },
                }
            });
        }
        CommandAction::GitPush => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                match git::push(&root).await {
                    Ok(res) => {
                        let _ = tx.send(TuiEvent::GitUpdated {
                            seq: ws_seq,
                            summary: git::status_summary(&root).await,
                        });
                        let upstream_note = if res.set_upstream {
                            format!(" (set upstream to {}/{})", res.remote, res.branch)
                        } else {
                            String::new()
                        };
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!("Pushed `{}` to `{}`{upstream_note}.", res.branch, res.remote),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!("{e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::GitPr { title, draft } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let endpoint = state.connection.is_ready().then(|| state.connection.endpoint());
            let pr_path_rules = state.config.permissions.path_boundary_rules();
            let pr_masker = endpoint
                .as_ref()
                .map(|ep| crate::build_secret_masker(&state.config, ep));
            let tx = tx.clone();
            tokio::spawn(async move {
                if let Some(existing) = git::current_pr(&root).await {
                    let _ = tx.send(TuiEvent::GitActionFinished {
                        seq: ws_seq,
                        message: format!(
                            "PR #{} already open ({}): {} — {}",
                            existing.number, existing.state, existing.title, existing.url
                        ),
                        is_error: false,
                    });
                    return;
                }
                let pr_draft = git::generate_pr_draft_with_rules(
                    endpoint.as_ref(),
                    &root,
                    &pr_path_rules,
                    pr_masker.as_ref(),
                )
                .await;
                let final_title = title.unwrap_or(pr_draft.title);
                match git::create_pr(&root, &final_title, &pr_draft.body, draft).await {
                    Ok(pr) => {
                        let _ = tx.send(TuiEvent::GitUpdated {
                            seq: ws_seq,
                            summary: git::status_summary(&root).await,
                        });
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!(
                                "Opened PR #{} ({}): {} — {}",
                                pr.number, pr.state, pr.title, pr.url
                            ),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!("{e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::Compact { focus } => {
            start_compact_task(state, focus, tx);
        }
        CommandAction::Handoff { goal } => {
            let store = state.store.clone();
            let endpoint = state.connection.endpoint();
            let source_chat = state.chat.clone();
            let source_chat_id = source_chat.id.clone();
            let sessions = state.sessions.clone();
            let (mut stopped, _steer_rx, _follow_up_rx) =
                match sessions.begin_turn(&source_chat_id, &state.project_id) {
                    Ok(t) => t,
                    Err(e) => {
                        state.push_notice(format!("Cannot hand off right now: {e:#}"), true);
                        return LoopEffect::None;
                    }
                };
            state.busy = true;
            state.busy_label = Some("handing off…".into());
            state.turn_started_at = Some(std::time::Instant::now());
            state.compact_seq = state.compact_seq.wrapping_add(1);
            let seq = state.compact_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                struct HandoffTaskGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    seq: u64,
                    chat_id: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for HandoffTaskGuard {
                    fn drop(&mut self) {
                        if let Some(tx) = self.tx.take() {
                            self.sessions.end_turn(&self.chat_id);
                            let _ = tx.send(TuiEvent::HandoffFinished {
                                seq: self.seq,
                                source_chat_id: self.chat_id.clone(),
                                result: Err("internal error: handoff task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = HandoffTaskGuard {
                    sessions: sessions.clone(),
                    seq,
                    chat_id: source_chat_id.clone(),
                    tx: Some(tx.clone()),
                };
                let res = tokio::select! {
                    r = handoff_chat(&store, &endpoint, &source_chat, &goal) => {
                        r.map(Box::new).map_err(|e| format!("{e:#}"))
                    }
                    _ = stopped.wait_for(|s| *s) => Err("Handoff cancelled.".into()),
                };
                sessions.end_turn(&source_chat_id);
                guard.tx = None;
                let _ = tx.send(TuiEvent::HandoffFinished {
                    seq,
                    source_chat_id,
                    result: res,
                });
            });
        }
        CommandAction::LearnMemory { focus } => {
            let endpoint = state.connection.endpoint();
            let masker = crate::build_secret_masker(&state.config, &endpoint);
            let chat = state.chat.clone();
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = entropy::distill_project_memory_with_masker(
                    &endpoint,
                    &chat,
                    &root,
                    focus.as_deref(),
                    Some(&masker),
                )
                .await
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::LearnMemoryFinished {
                    seq: ws_seq,
                    result: res,
                });
            });
        }
        CommandAction::ImportSkills { options } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let home_dir = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf());
            let endpoint = state
                .connection
                .is_ready()
                .then(|| state.connection.endpoint());
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = entropy::execute_skill_import(options, root, home_dir, None, endpoint).await;
                let _ = tx.send(TuiEvent::SkillImportFinished {
                    seq: ws_seq,
                    result: res,
                });
            });
        }
        CommandAction::McpAuth { server } => {
            let Some(srv_cfg) = state.config.mcp.get(&server).cloned() else {
                state.push_notice(format!("Unknown MCP server `{server}`."), true);
                return LoopEffect::None;
            };
            let ws_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let tx_url = tx.clone();
                let srv_for_url = server.clone();
                let on_url = move |url: &str| {
                    let _ = tx_url.send(TuiEvent::Notice {
                        message: format!(
                            "Open this URL in your browser to authorize MCP `{srv_for_url}`:\n  {url}"
                        ),
                        is_error: false,
                    });
                };
                match entropy::authorize_mcp_oauth(&server, &srv_cfg, None, true, Some(&on_url)).await {
                    Ok(outcome) => {
                        let _ = tx.send(TuiEvent::Notice {
                            message: format!(
                                "Authorized MCP `{}` (saved to {}). Reconnecting MCP servers…",
                                outcome.server_name,
                                outcome.store_path.display()
                            ),
                            is_error: false,
                        });
                        // Defer `mcp_seq` bump + reconnect to the main TUI loop so `minimal_context`,
                        // `mcp_pending`, and workspace changes stay consistent (and a failed OAuth
                        // attempt never drops an in-flight startup `McpReady`).
                        let _ = tx.send(TuiEvent::McpAuthSucceeded { seq: ws_seq });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::Notice {
                            message: format!("MCP OAuth failed for `{server}`: {e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::McpReconnect => {
            crate::spawn_mcp_connect_with_pending(state, tx);
        }
        CommandAction::ApplyWorkspaceTrust {
            reconnect_mcp,
            connect,
        } => {
            if reconnect_mcp {
                crate::spawn_mcp_connect_with_pending(state, tx);
            }
            if let Some(spec) = connect {
                state.connection.connecting = true;
                state.pin_after_connect = false;
                state.persist_after_connect = false;
                state.persist_api_key_after_connect = false;
                state.connect_seq = state.connect_seq.wrapping_add(1);
                state.models_seq = state.models_seq.wrapping_add(1);
                let connect_seq = state.connect_seq;
                let tx = tx.clone();
                tokio::spawn(async move {
                    let conn = resolve_connection_spec(spec).await;
                    let _ = tx.send(TuiEvent::Connected {
                        seq: connect_seq,
                        connection: conn,
                    });
                });
            }
        }
        CommandAction::WorkspaceChanged {
            reconnect_mcp,
            connect,
        } => {
            let ws_seq = state.workspace_seq;
            let root = state.workspace_root.clone();
            let trusted = state.is_workspace_trusted();
            {
                let root_sk = root.clone();
                let tx_sk = tx.clone();
                tokio::task::spawn_blocking(move || {
                    let global_dirs = entropy::skills::default_global_dirs();
                    let discovered =
                        entropy::skills::discover_in_with_trust(Some(&root_sk), &global_dirs, trusted);
                    let _ = tx_sk.send(TuiEvent::SkillsLoaded {
                        seq: ws_seq,
                        skills: discovered,
                    });
                });
            }
            {
                let root_idx = root.clone();
                let path_rules = state.config.permissions.path_boundary_rules();
                let tx_idx = tx.clone();
                tokio::task::spawn_blocking(move || {
                    let indexed =
                        entropy::files::index_workspace_files_with_rules(&root_idx, &path_rules);
                    let _ = tx_idx.send(TuiEvent::FilesIndexed {
                        seq: ws_seq,
                        files: indexed,
                    });
                });
            }
            spawn_git_probe(&root, ws_seq, tx);
            if reconnect_mcp {
                crate::spawn_mcp_connect_with_pending(state, tx);
            }
            if let Some(spec) = connect {
                state.connection.connecting = true;
                state.pin_after_connect = false;
                state.persist_after_connect = false;
                state.persist_api_key_after_connect = false;
                state.connect_seq = state.connect_seq.wrapping_add(1);
                state.models_seq = state.models_seq.wrapping_add(1);
                let connect_seq = state.connect_seq;
                let tx = tx.clone();
                tokio::spawn(async move {
                    let conn = resolve_connection_spec(spec).await;
                    let _ = tx.send(TuiEvent::Connected {
                        seq: connect_seq,
                        connection: conn,
                    });
                });
            }
        }
        CommandAction::SearchSessions { query } => {
            spawn_session_search(state, query, tx, false);
        }
        CommandAction::CheckUpdate => {
            let tx = tx.clone();
            tokio::spawn(async move {
                struct CheckUpdateDropGuard {
                    tx: mpsc::UnboundedSender<TuiEvent>,
                    done: bool,
                }
                impl Drop for CheckUpdateDropGuard {
                    fn drop(&mut self) {
                        if !self.done {
                            let _ = self.tx.send(TuiEvent::UpdateCheckFinished {
                                result: Err("internal error: update check task panicked".into()),
                                silent: false,
                            });
                        }
                    }
                }
                let mut guard = CheckUpdateDropGuard {
                    tx: tx.clone(),
                    done: false,
                };
                let result = entropy::check_for_update(true)
                    .await
                    .map_err(|e| format!("{e:#}"));
                guard.done = true;
                let _ = tx.send(TuiEvent::UpdateCheckFinished {
                    result,
                    silent: false,
                });
            });
        }
        CommandAction::PerformUpdate(options) => {
            let tx = tx.clone();
            let tx_prog = tx.clone();
            tokio::spawn(async move {
                struct PerformUpdateDropGuard {
                    tx: mpsc::UnboundedSender<TuiEvent>,
                    done: bool,
                }
                impl Drop for PerformUpdateDropGuard {
                    fn drop(&mut self) {
                        if !self.done {
                            let _ = self.tx.send(TuiEvent::UpdateInstallFinished {
                                result: Err("internal error: update install task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = PerformUpdateDropGuard {
                    tx: tx.clone(),
                    done: false,
                };
                let result = entropy::perform_update_with_progress(&options, move |progress| {
                    let _ = tx_prog.send(TuiEvent::UpdateProgress(progress));
                })
                .await
                .map_err(|e| format!("{e:#}"));
                guard.done = true;
                let _ = tx.send(TuiEvent::UpdateInstallFinished { result });
            });
        }
    }
    LoopEffect::None
}

/// Offloads full-text chat search onto Tokio's blocking thread pool with debouncing (~120ms for
/// interactive typing) and generation-based cancellation so superseded keystrokes never saturate
/// Tokio's blocking pool or deliver stale results.
fn spawn_session_search(
    state: &mut AppState,
    query: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
    debounce: bool,
) {
    state.search_seq = state.search_seq.wrapping_add(1);
    let seq = state.search_seq;
    let cancel_gen = state.search_cancel_gen.clone();
    cancel_gen.store(seq, Ordering::Release);
    let store = state.store.clone();
    let project_id = state.project_id.clone();
    let tx = tx.clone();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            if debounce {
                tokio::time::sleep(Duration::from_millis(120)).await;
                if cancel_gen.load(Ordering::Acquire) != seq {
                    return;
                }
            }
            let cancel_for_blocking = cancel_gen.clone();
            let q_for_blocking = query.clone();
            let res = tokio::task::spawn_blocking(move || {
                if cancel_for_blocking.load(Ordering::Acquire) != seq {
                    return None;
                }
                let hits = store.search(&project_id, &q_for_blocking, 30);
                if cancel_for_blocking.load(Ordering::Acquire) != seq {
                    return None;
                }
                Some(hits)
            })
            .await;
            if let Ok(Some(hits)) = res
                && cancel_gen.load(Ordering::Acquire) == seq
            {
                let _ = tx.send(TuiEvent::SearchResults { seq, query, hits });
            }
        });
    }
}

/// Extracts the most recent non-empty user message text from `chat` for `Esc`-to-edit recovery
/// when interrupting a turn that has not yet mutated files.
fn extract_last_user_prompt_text(chat: &entropy::Chat) -> Option<String> {
    for msg in chat.messages.iter().rev() {
        if msg["role"].as_str() != Some("user") {
            continue;
        }
        let text = match &msg["content"] {
            serde_json::Value::String(s) => s.trim().to_string(),
            serde_json::Value::Array(parts) => parts
                .iter()
                .filter(|p| {
                    !p.get("entropy_meta")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false)
                        && !p
                            .get("superviser_meta")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                })
                .filter_map(|p| {
                    (p["type"].as_str() == Some("text"))
                        .then(|| p["text"].as_str())
                        .flatten()
                })
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string(),
            _ => String::new(),
        };
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

/// Parses CLI arguments passed to `/<server>:<prompt> [args]` into a JSON object matching the
/// prompt's declared arguments (`key=value` pairs, JSON object, or positional mapping to the first
/// declared argument).
pub(crate) fn parse_mcp_prompt_cli_args(
    raw: &str,
    info: Option<&entropy::McpPromptInfo>,
) -> serde_json::Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return serde_json::json!({});
    }
    if trimmed.starts_with('{')
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
        && v.is_object()
    {
        return v;
    }
    let mut map = serde_json::Map::new();
    let mut positional: Vec<String> = Vec::new();
    let mut all_kv = true;
    for tok in split_mcp_prompt_tokens(trimmed) {
        if let Some((k, v)) = tok.split_once('=')
            && !k.is_empty()
            && k.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            let cleaned = v
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                .unwrap_or(v);
            map.insert(k.to_string(), serde_json::Value::String(cleaned.to_string()));
        } else {
            all_kv = false;
            positional.push(tok);
        }
    }
    if all_kv && !map.is_empty() {
        return serde_json::Value::Object(map);
    }
    if let Some(info) = info
        && !info.arguments.is_empty()
    {
        if map.is_empty() {
            // Single positional string goes to the first declared argument (or first required).
            let target = info
                .arguments
                .iter()
                .find(|a| a.required)
                .unwrap_or(&info.arguments[0]);
            map.insert(
                target.name.clone(),
                serde_json::Value::String(trimmed.to_string()),
            );
        } else if !positional.is_empty()
            && let Some(target) = info.arguments.iter().find(|a| !map.contains_key(&a.name))
        {
            map.insert(
                target.name.clone(),
                serde_json::Value::String(positional.join(" ")),
            );
        }
    }
    serde_json::Value::Object(map)
}

/// Splits CLI-style MCP prompt arguments on whitespace while preserving single- and double-quoted
/// substrings (e.g. `query="hello world" limit=5` -> `["query=\"hello world\"", "limit=5"]`).
fn split_mcp_prompt_tokens(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for ch in input.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quote != Some('\'') {
            escaped = true;
            continue;
        }
        if let Some(q) = in_quote {
            cur.push(ch);
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_quote = Some(ch);
                cur.push(ch);
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if escaped {
        cur.push('\\');
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Spawns an asynchronous `/compact` task for the active chat, guarded by `SessionManager` and
/// `compact_seq` cancellation/staleness protection.
pub(crate) fn start_compact_task(
    state: &mut AppState,
    focus: Option<String>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let store = state.store.clone();
    let endpoint = state.connection.endpoint();
    let compaction_cfg = state.config.compaction.clone();
    let mut chat = state.chat.clone();
    let chat_id = chat.id.clone();
    let sessions = state.sessions.clone();
    let (mut stopped, _steer_rx, _follow_up_rx) =
        match sessions.begin_turn(&chat_id, &state.project_id) {
            Ok(t) => t,
            Err(e) => {
                state.push_notice(format!("Cannot compact right now: {e:#}"), true);
                return;
            }
        };
    state.busy = true;
    state.busy_label = Some("compacting…".into());
    state.turn_started_at = Some(std::time::Instant::now());
    state.compact_seq = state.compact_seq.wrapping_add(1);
    let seq = state.compact_seq;
    let tx = tx.clone();
    tokio::spawn(async move {
        struct CompactTaskGuard {
            sessions: std::sync::Arc<entropy::SessionManager>,
            seq: u64,
            chat_id: String,
            tx: Option<mpsc::UnboundedSender<TuiEvent>>,
        }
        impl Drop for CompactTaskGuard {
            fn drop(&mut self) {
                if let Some(tx) = self.tx.take() {
                    self.sessions.end_turn(&self.chat_id);
                    let _ = tx.send(TuiEvent::CompactFinished {
                        seq: self.seq,
                        chat_id: self.chat_id.clone(),
                        result: Err("internal error: compaction task panicked".into()),
                    });
                }
            }
        }
        let mut guard = CompactTaskGuard {
            sessions: sessions.clone(),
            seq,
            chat_id: chat_id.clone(),
            tx: Some(tx.clone()),
        };
        let compaction_cfg = compaction_cfg.clone();
        let res = tokio::select! {
            r = compact_chat_with_config(&store, &endpoint, &mut chat, 4, focus.as_deref(), &compaction_cfg) => {
                r.map_err(|e| format!("{e:#}"))
            }
            _ = stopped.wait_for(|s| *s) => Err("Compaction cancelled.".into()),
        };
        sessions.end_turn(&chat_id);
        guard.tx = None;
        let _ = tx.send(TuiEvent::CompactFinished {
            seq,
            chat_id,
            result: res,
        });
    });
}

/// Cancels all running sub-agents belonging to the active chat (falling back to any unscoped
/// active sub-agent IDs tracked in `state.subagent_order`) without stopping the parent turn.
fn cancel_all_active_subagents(state: &mut AppState) {
    let mut cancelled = state.sessions.cancel_all_subagents_for_chat(&state.chat.id);
    for sub_id in &state.subagent_order {
        if state
            .active_subagents
            .get(sub_id)
            .is_some_and(|s| s.is_running())
            && state.sessions.cancel_subagent_for_chat(&state.chat.id, sub_id)
        {
            // Already signalled by `cancel_all_subagents_for_chat` above if chat-scoped; only
            // fall back for legacy unscoped keys below.
            continue;
        }
        if state
            .active_subagents
            .get(sub_id)
            .is_some_and(|s| s.is_running())
            && state.sessions.cancel_subagent(sub_id)
        {
            cancelled += 1;
        }
    }
    if cancelled > 0 {
        let noun = if cancelled == 1 {
            "sub-agent"
        } else {
            "sub-agents"
        };
        state.push_notice(format!("Cancelling {cancelled} running {noun}…"), false);
    } else {
        state.push_notice("No running sub-agents to cancel.", false);
    }
}

/// Parses optional inline reasoning/verbosity override flags from `/review` arguments:
/// `--effort=<val>` / `--think=<val>`, `--summary=<val>` / `--reasoning-summary=<val>`,
/// and `--verbosity=<val>`. Unrecognized tokens remain in the returned review target/focus string.
pub(crate) fn parse_review_overrides(
    raw: &str,
) -> (
    String,
    Option<entropy::ReasoningEffort>,
    Option<entropy::ReasoningSummary>,
    Option<entropy::TextVerbosity>,
) {
    let mut effort = None;
    let mut summary = None;
    let mut verbosity = None;
    let mut kept: Vec<&str> = Vec::new();
    let mut iter = raw.split_whitespace().peekable();
    while let Some(tok) = iter.next() {
        if let Some(val) = tok
            .strip_prefix("--effort=")
            .or_else(|| tok.strip_prefix("--think="))
            && let Some(parsed) = entropy::ReasoningEffort::parse(val)
        {
            effort = Some(parsed);
            continue;
        }
        if matches!(tok, "--effort" | "--think")
            && let Some(&next) = iter.peek()
            && let Some(parsed) = entropy::ReasoningEffort::parse(next)
        {
            iter.next();
            effort = Some(parsed);
            continue;
        }
        if let Some(val) = tok
            .strip_prefix("--summary=")
            .or_else(|| tok.strip_prefix("--reasoning-summary="))
            && let Some(parsed) = entropy::ReasoningSummary::parse(val)
        {
            summary = Some(parsed);
            continue;
        }
        if matches!(tok, "--summary" | "--reasoning-summary")
            && let Some(&next) = iter.peek()
            && let Some(parsed) = entropy::ReasoningSummary::parse(next)
        {
            iter.next();
            summary = Some(parsed);
            continue;
        }
        if let Some(val) = tok.strip_prefix("--verbosity=")
            && let Some(parsed) = entropy::TextVerbosity::parse(val)
        {
            verbosity = Some(parsed);
            continue;
        }
        if tok == "--verbosity"
            && let Some(&next) = iter.peek()
            && let Some(parsed) = entropy::TextVerbosity::parse(next)
        {
            iter.next();
            verbosity = Some(parsed);
            continue;
        }
        kept.push(tok);
    }
    (kept.join(" "), effort, summary, verbosity)
}

/// Handles Vim-style keyboard navigation, visual selection (`v`/`V`), yank (`y`), and
/// link/file opening (`Enter`/`o`) inside the transcript viewport.
fn handle_vim_copy_mode_key(state: &mut AppState, key: KeyEvent) -> LoopEffect {
    use crate::state::VimVisualKind;
    use unicode_width::UnicodeWidthStr as _;

    let Some(mut mode) = state.transcript_copy_mode else {
        return LoopEffect::None;
    };
    let total = state.transcript_total_lines.get();
    if total == 0 {
        state.exit_transcript_copy_mode();
        return LoopEffect::None;
    }
    let half_page = (state.transcript_viewport.get().height as usize / 2).max(1);
    let max_line = total.saturating_sub(1);

    let line_width = |state: &AppState, abs_line: usize| -> usize {
        crate::ui::extract_transcript_line(state, abs_line)
            .map(|s| s.width())
            .unwrap_or(0)
    };
    let clamp_col = |state: &AppState, line: usize, col: usize| -> usize {
        let w = line_width(state, line);
        if w == 0 {
            0
        } else {
            col.min(w - 1)
        }
    };

    if is_ctrl_shortcut(key.modifiers) {
        match key.code {
            KeyCode::Char('d') => {
                mode.cursor.line = mode.cursor.line.saturating_add(half_page).min(max_line);
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            KeyCode::Char('u') => {
                mode.cursor.line = mode.cursor.line.saturating_sub(half_page);
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            KeyCode::Char('f') => {
                mode.cursor.line = mode
                    .cursor
                    .line
                    .saturating_add(half_page.saturating_mul(2))
                    .min(max_line);
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            KeyCode::Char('b') => {
                mode.cursor.line = mode
                    .cursor
                    .line
                    .saturating_sub(half_page.saturating_mul(2));
                mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
            }
            _ => {}
        }
        state.transcript_copy_mode = Some(mode);
        state.sync_copy_mode_selection();
        return LoopEffect::None;
    }

    match key.code {
        KeyCode::Esc => {
            if mode.visual != VimVisualKind::None {
                mode.visual = VimVisualKind::None;
                state.transcript_copy_mode = Some(mode);
                state.sync_copy_mode_selection();
            } else {
                state.exit_transcript_copy_mode();
            }
            return LoopEffect::None;
        }
        KeyCode::Char('q') => {
            state.exit_transcript_copy_mode();
            return LoopEffect::None;
        }
        KeyCode::Char('j') | KeyCode::Down => {
            mode.cursor.line = mode.cursor.line.saturating_add(1).min(max_line);
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::Char('k') | KeyCode::Up => {
            mode.cursor.line = mode.cursor.line.saturating_sub(1);
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::Char('h') | KeyCode::Left => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                mode.cursor.col = prev_grapheme_col(&line_text, mode.cursor.col);
            } else {
                mode.cursor.col = mode.cursor.col.saturating_sub(1);
            }
        }
        KeyCode::Char('l') | KeyCode::Right => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                mode.cursor.col = next_grapheme_col(&line_text, mode.cursor.col);
            }
        }
        KeyCode::Char('0') | KeyCode::Home => {
            mode.cursor.col = 0;
        }
        KeyCode::Char('$') | KeyCode::End => {
            mode.cursor.col = line_width(state, mode.cursor.line).saturating_sub(1);
        }
        KeyCode::Char('g') => {
            mode.cursor.line = 0;
            mode.cursor.col = 0;
        }
        KeyCode::Char('G') => {
            mode.cursor.line = max_line;
            mode.cursor.col = 0;
        }
        KeyCode::Char('{' | '[') => {
            state.copy_mode_jump_user_message(false);
            return LoopEffect::None;
        }
        KeyCode::Char('}' | ']') => {
            state.copy_mode_jump_user_message(true);
            return LoopEffect::None;
        }
        KeyCode::PageDown => {
            mode.cursor.line = mode
                .cursor
                .line
                .saturating_add(half_page.saturating_mul(2))
                .min(max_line);
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::PageUp => {
            mode.cursor.line = mode
                .cursor
                .line
                .saturating_sub(half_page.saturating_mul(2));
            mode.cursor.col = clamp_col(state, mode.cursor.line, mode.cursor.col);
        }
        KeyCode::Char('w') => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                let next_col = next_word_col(&line_text, mode.cursor.col);
                mode.cursor.col = next_col;
            }
        }
        KeyCode::Char('b') => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line) {
                let prev_col = prev_word_col(&line_text, mode.cursor.col);
                mode.cursor.col = prev_col;
            }
        }
        KeyCode::Char('v') => {
            if mode.visual == VimVisualKind::Char {
                mode.visual = VimVisualKind::None;
            } else {
                mode.visual = VimVisualKind::Char;
                mode.anchor = mode.cursor;
            }
        }
        KeyCode::Char('V') => {
            if mode.visual == VimVisualKind::Line {
                mode.visual = VimVisualKind::None;
            } else {
                mode.visual = VimVisualKind::Line;
                mode.anchor = mode.cursor;
            }
        }
        KeyCode::Char('y') => {
            let copied = if let Some(sel) = mode.selection() {
                crate::ui::extract_transcript_selection(state, sel)
            } else {
                crate::ui::extract_transcript_line(state, mode.cursor.line)
                    .map(|s| s.trim_end().to_string())
                    .filter(|s| !s.is_empty())
            };
            state.exit_transcript_copy_mode();
            if let Some(text) = copied {
                return LoopEffect::CopyText {
                    label: "transcript selection".into(),
                    text,
                };
            }
            state.set_info_toast("Nothing to copy on this line.");
            return LoopEffect::None;
        }
        KeyCode::Enter | KeyCode::Char('o') => {
            if let Some(line_text) = crate::ui::extract_transcript_line(state, mode.cursor.line)
                && let Some(target) = crate::platform::extract_link_from_line(
                    &line_text,
                    Some(mode.cursor.col),
                    &state.workspace_root,
                    true,
                )
            {
                return LoopEffect::OpenLink(target);
            }
            state.set_info_toast("No file path or URL found on this line.");
            return LoopEffect::None;
        }
        _ => {}
    }

    state.transcript_copy_mode = Some(mode);
    state.sync_copy_mode_selection();
    LoopEffect::None
}

fn next_word_col(line: &str, cur_col: usize) -> usize {
    use unicode_width::UnicodeWidthChar as _;
    let mut cols: Vec<(usize, bool)> = Vec::new();
    let mut c = 0usize;
    for ch in line.chars() {
        let w = ch.width().unwrap_or(0);
        cols.push((c, ch.is_whitespace()));
        c += w;
    }
    if cols.is_empty() {
        return 0;
    }
    let idx = cols.partition_point(|(col, _)| *col <= cur_col).saturating_sub(1);
    let mut i = idx;
    // Skip current non-whitespace run, then skip whitespace run.
    while i < cols.len() && !cols[i].1 {
        i += 1;
    }
    while i < cols.len() && cols[i].1 {
        i += 1;
    }
    cols.get(i)
        .or_else(|| cols.last())
        .map_or(cur_col, |(col, _)| *col)
}

fn prev_word_col(line: &str, cur_col: usize) -> usize {
    use unicode_width::UnicodeWidthChar as _;
    let mut cols: Vec<(usize, bool)> = Vec::new();
    let mut c = 0usize;
    for ch in line.chars() {
        let w = ch.width().unwrap_or(0);
        cols.push((c, ch.is_whitespace()));
        c += w;
    }
    if cols.is_empty() || cur_col == 0 {
        return 0;
    }
    let mut i = cols.partition_point(|(col, _)| *col < cur_col);
    while i > 0 && cols[i - 1].1 {
        i -= 1;
    }
    while i > 0 && !cols[i - 1].1 {
        i -= 1;
    }
    cols.get(i).map_or(0, |(col, _)| *col)
}

fn next_grapheme_col(line: &str, cur_col: usize) -> usize {
    use unicode_segmentation::UnicodeSegmentation as _;
    use unicode_width::UnicodeWidthStr as _;
    let mut col = 0usize;
    let mut last_start = 0usize;
    for g in line.graphemes(true) {
        let gw = g.width();
        if gw == 0 {
            continue;
        }
        if col > cur_col {
            return col;
        }
        last_start = col;
        col += gw;
    }
    last_start
}

fn prev_grapheme_col(line: &str, cur_col: usize) -> usize {
    use unicode_segmentation::UnicodeSegmentation as _;
    use unicode_width::UnicodeWidthStr as _;
    if cur_col == 0 {
        return 0;
    }
    let mut col = 0usize;
    let mut prev_start = 0usize;
    for g in line.graphemes(true) {
        let gw = g.width();
        if gw == 0 {
            continue;
        }
        if col >= cur_col {
            return prev_start;
        }
        prev_start = col;
        col += gw;
    }
    prev_start
}

fn spawn_worktrees_refresh(state: &AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let root = state.workspace_root.clone();
    let store = state.store.clone();
    let seq = state.workspace_seq;
    let tx = tx.clone();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let worktrees = tokio::task::spawn_blocking(move || {
                entropy::list_git_worktrees(&root)
                    .into_iter()
                    .map(|wt| {
                        let wt_pid = entropy::project_id_for_path(&wt.path);
                        let wt_sessions = store.list(&wt_pid);
                        let session_count = wt_sessions.len();
                        let latest_session = wt_sessions.into_iter().next();
                        crate::state::WorktreeSessionEntry {
                            path: wt.path,
                            branch: wt.branch,
                            head_short: wt.head_short,
                            is_current: wt.is_current,
                            session_count,
                            latest_session,
                        }
                    })
                    .collect()
            })
            .await
            .unwrap_or_default();
            let _ = tx.send(TuiEvent::WorktreesLoaded { seq, worktrees });
        });
    }
}

fn spawn_stats_refresh(state: &AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let store = state.store.clone();
    let pricing = state.config.model_pricing.clone();
    let tx = tx.clone();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let summary = tokio::task::spawn_blocking(move || {
                let usage_store = entropy::UsageStore::for_chat_store(&store);
                let ledger = usage_store.load_or_backfill(&store);
                entropy::UsageStatsSummary::build(&ledger, &pricing)
            })
            .await
            .unwrap_or_default();
            let _ = tx.send(TuiEvent::StatsLoaded {
                summary: Box::new(summary),
            });
        });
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
                if q.current_q + 1 < q.questions.len() {
                    q.current_q += 1;
                    q.option_cursor = 0;
                } else {
                    state.submit_pending_question();
                }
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
                        if q.current_q + 1 < q.questions.len() {
                            q.current_q += 1;
                            q.option_cursor = 0;
                        } else {
                            state.submit_pending_question();
                        }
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
                if q.current_q + 1 < q.questions.len() {
                    q.current_q += 1;
                    q.option_cursor = 0;
                } else {
                    state.submit_pending_question();
                }
            }
        }
        _ => {}
    }
    LoopEffect::None
}


