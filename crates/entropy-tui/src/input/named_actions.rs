//! Named action registry shared by keybindings and the fuzzy command palette (`Ctrl+P`).
//!
//! Every row has a stable snake_case `id` (e.g. `toggle_plan_mode`, `open_model_picker`) so a
//! future user-remappable keybindings feature can refer to the same actions. Key handlers in
//! `input/mod.rs` call the same handler functions as the palette, so both paths stay identical.

use tokio::sync::mpsc;

use crate::state::{AppState, TuiEvent};
use crate::ui::{ALT_C_LABEL, ALT_M_LABEL, ALT_P_LABEL, ALT_R_LABEL, ALT_T_LABEL};

use super::LoopEffect;
use super::actions::{dispatch_action, spawn_worktrees_refresh};

/// Handler invoked when a named action runs (from its keybinding or the command palette).
pub(crate) type ActionHandler = fn(&mut AppState, &mpsc::UnboundedSender<TuiEvent>) -> LoopEffect;

/// One named, keybindable action.
pub(crate) struct NamedAction {
    /// Stable identifier (never rename: reserved for user keybinding remaps).
    pub id: &'static str,
    /// Short human label shown in the palette.
    pub label: &'static str,
    /// One-line description shown in the palette footer / description column.
    pub detail: &'static str,
    /// Default key chords (display form), e.g. `["Ctrl+B", "F6"]`.
    pub keys: &'static [&'static str],
    /// Equivalent no-argument slash command (its palette row is folded into this action).
    pub slash: Option<&'static str>,
    /// Extra search synonyms (not displayed).
    pub keywords: &'static str,
    pub handler: ActionHandler,
}

impl NamedAction {
    /// Keybinding display joined with ` / ` (empty when unbound).
    pub(crate) fn keys_display(&self) -> String {
        self.keys.join(" / ")
    }
}

/// Looks up a named action by its stable id.
pub(crate) fn named_action(id: &str) -> Option<&'static NamedAction> {
    NAMED_ACTIONS.iter().find(|a| a.id == id)
}

/// The single table of named actions surfaced by the command palette.
pub(crate) const NAMED_ACTIONS: &[NamedAction] = &[
    NamedAction {
        id: "toggle_plan_mode",
        label: "Toggle Plan / Build mode",
        detail: "Switch between read-only Plan mode and Build mode",
        keys: &["Shift+Tab"],
        slash: Some("plan"),
        keywords: "build read-only mode",
        handler: toggle_plan_mode,
    },
    NamedAction {
        id: "open_provider_picker",
        label: "Switch provider / profile",
        detail: "Pick a local server, cloud API provider, or saved profile; manage custom endpoints",
        keys: &[ALT_P_LABEL, "F2"],
        slash: Some("provider"),
        keywords: "backend endpoint connect profile",
        handler: open_provider_picker,
    },
    NamedAction {
        id: "open_model_picker",
        label: "Switch model",
        detail: "Filter and switch the active model",
        keys: &[ALT_M_LABEL, "F3"],
        slash: Some("model"),
        keywords: "models llm",
        handler: open_model_picker,
    },
    NamedAction {
        id: "toggle_thinking",
        label: "Toggle reasoning / thinking blocks",
        detail: "Collapse or expand model reasoning blocks in the transcript",
        keys: &["Ctrl+T"],
        slash: Some("thinking"),
        keywords: "reasoning show hide",
        handler: toggle_thinking,
    },
    NamedAction {
        id: "toggle_tool_cards",
        label: "Expand / collapse tool cards",
        detail: "Toggle compact vs. full tool output in the transcript",
        keys: &["Ctrl+E"],
        slash: None,
        keywords: "tools output expand collapse",
        handler: toggle_tool_cards,
    },
    NamedAction {
        id: "open_subagents",
        label: "Open sub-agents monitor",
        detail: "Inspect, cancel, or review/apply sub-agent worktree patches",
        keys: &["Ctrl+A"],
        slash: Some("agents"),
        keywords: "subagents agents patches",
        handler: open_subagents,
    },
    NamedAction {
        id: "open_commands_view",
        label: "Open bash commands view",
        detail: "Expand ongoing & recent bash commands with live output",
        keys: &["Ctrl+B", "F6"],
        slash: Some("commands"),
        keywords: "bash shell background jobs output",
        handler: open_commands_view,
    },
    NamedAction {
        id: "toggle_sidebar",
        label: "Collapse / restore docked sidebars",
        detail: "Hide or show the right-hand Sub-agents & Commands sidebars",
        keys: &["F7"],
        slash: Some("sidebar"),
        keywords: "sidebar panel dock",
        handler: toggle_sidebar,
    },
    NamedAction {
        id: "open_sessions",
        label: "Browse sessions",
        detail: "Open the hierarchical sessions tree (resume, delete, worktrees)",
        keys: &["Ctrl+S"],
        slash: Some("sessions"),
        keywords: "resume history chats",
        handler: open_sessions,
    },
    NamedAction {
        id: "open_threads",
        label: "Threads overview",
        detail: "Switch, close, or archive open threads",
        keys: &[ALT_T_LABEL, "F9"],
        slash: Some("threads"),
        keywords: "tabs threads",
        handler: open_threads,
    },
    NamedAction {
        id: "open_transcript_search",
        label: "Search in transcript",
        detail: "Find text in the current conversation (Enter / Shift+Enter to jump)",
        keys: &["Ctrl+F"],
        slash: None,
        keywords: "find search",
        handler: open_transcript_search,
    },
    NamedAction {
        id: "open_history_search",
        label: "Search prompt history",
        detail: "Reverse-search previously sent prompts",
        keys: &["Ctrl+R"],
        slash: None,
        keywords: "history reverse previous prompts",
        handler: open_history_search,
    },
    NamedAction {
        id: "open_copy_picker",
        label: "Open copy picker",
        detail: "Copy latest bash commands, outputs, code blocks, or replies",
        keys: &[ALT_C_LABEL, "F5"],
        slash: Some("copy"),
        keywords: "clipboard yank",
        handler: open_copy_picker,
    },
    NamedAction {
        id: "enter_copy_mode",
        label: "Enter transcript copy mode",
        detail: "Keyboard-only Vim copy & link-open mode over the transcript",
        keys: &["Alt+V", "F8"],
        slash: Some("select"),
        keywords: "vim select visual yank",
        handler: enter_copy_mode,
    },
    NamedAction {
        id: "copy_last_response",
        label: "Copy last response",
        detail: "Copy the last assistant response to the clipboard",
        keys: &["Ctrl+O"],
        slash: None,
        keywords: "clipboard reply answer",
        handler: copy_last_response,
    },
    NamedAction {
        id: "open_rewind",
        label: "Rewind / fork to an earlier turn",
        detail: "Rewind or fork from any prior user turn (restores checkpoints)",
        keys: &["Esc×2"],
        slash: Some("rewind"),
        keywords: "undo checkpoint fork",
        handler: open_rewind,
    },
    NamedAction {
        id: "open_theme_picker",
        label: "Open theme picker",
        detail: "Live-preview and switch color themes, or create a custom theme",
        keys: &[],
        slash: Some("theme"),
        keywords: "colors palette appearance",
        handler: open_theme_picker,
    },
    NamedAction {
        id: "open_shortcuts",
        label: "Keyboard shortcuts",
        detail: "Open the keyboard shortcuts viewer",
        keys: &["?", "F1"],
        slash: Some("keys"),
        keywords: "keybindings help hotkeys",
        handler: open_shortcuts,
    },
    NamedAction {
        id: "stash_draft",
        label: "Stash / pop composer draft",
        detail: "Stash the current draft, or restore the stashed one",
        keys: &["Alt+S"],
        slash: Some("stash"),
        keywords: "draft save restore",
        handler: stash_draft,
    },
    NamedAction {
        id: "pop_queued_prompt",
        label: "Edit queued prompt",
        detail: "Pop the queued follow-up prompt back into the composer",
        keys: &["Alt+↑"],
        slash: None,
        keywords: "queue follow-up",
        handler: pop_queued_prompt,
    },
    NamedAction {
        id: "jump_prev_user_message",
        label: "Jump to previous user message",
        detail: "Scroll the transcript to the previous user message",
        keys: &["Ctrl+↑"],
        slash: None,
        keywords: "scroll navigate",
        handler: jump_prev_user_message,
    },
    NamedAction {
        id: "jump_next_user_message",
        label: "Jump to next user message",
        detail: "Scroll the transcript to the next user message",
        keys: &["Ctrl+↓"],
        slash: None,
        keywords: "scroll navigate",
        handler: jump_next_user_message,
    },
    NamedAction {
        id: "open_raw_scrollback",
        label: "Open plain scrollback view",
        detail: "Native-scrollback dump for terminal text selection (raw mode under --inline)",
        keys: &[ALT_R_LABEL, "F4"],
        slash: None,
        keywords: "raw native select",
        handler: open_raw_scrollback,
    },
    NamedAction {
        id: "edit_in_external_editor",
        label: "Edit draft in external editor",
        detail: "Open the composer draft in $VISUAL / $EDITOR",
        keys: &["Ctrl+G"],
        slash: None,
        keywords: "vim nano editor compose",
        handler: edit_in_external_editor,
    },
    NamedAction {
        id: "paste_clipboard_image",
        label: "Paste clipboard image",
        detail: "Attach an image from the OS clipboard to the next message",
        keys: &["Ctrl+V"],
        slash: None,
        keywords: "image screenshot attach",
        handler: paste_clipboard_image,
    },
    NamedAction {
        id: "quit",
        label: "Quit Entropy",
        detail: "Exit Entropy (or double-tap Ctrl+C)",
        keys: &["Ctrl+Q"],
        slash: Some("quit"),
        keywords: "exit close",
        handler: quit,
    },
];

pub(super) fn toggle_plan_mode(
    state: &mut AppState,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    let action = state.toggle_plan_mode();
    dispatch_action(state, action, tx)
}

pub(super) fn open_provider_picker(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_providers_overlay();
    LoopEffect::None
}

pub(super) fn open_model_picker(
    state: &mut AppState,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    let action = state.open_models_overlay();
    dispatch_action(state, action, tx)
}

pub(super) fn toggle_thinking(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.toggle_thinking_visibility();
    LoopEffect::None
}

pub(super) fn toggle_tool_cards(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.toggle_expand_tools();
    LoopEffect::None
}

pub(super) fn open_subagents(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_agents_overlay();
    LoopEffect::None
}

pub(super) fn open_commands_view(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_commands_overlay();
    LoopEffect::None
}

pub(super) fn toggle_sidebar(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.toggle_docked_sidebars();
    LoopEffect::None
}

pub(super) fn open_sessions(
    state: &mut AppState,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_sessions_overlay();
    spawn_worktrees_refresh(state, tx);
    LoopEffect::None
}

pub(super) fn open_threads(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_threads_overlay();
    LoopEffect::None
}

pub(super) fn open_transcript_search(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_transcript_search();
    LoopEffect::None
}

pub(super) fn open_history_search(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_history_search();
    LoopEffect::None
}

pub(super) fn open_copy_picker(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_copy_overlay(None);
    LoopEffect::None
}

pub(super) fn enter_copy_mode(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.enter_transcript_copy_mode();
    LoopEffect::None
}

pub(super) fn copy_last_response(
    _state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    LoopEffect::CopyLastResponse
}

pub(super) fn open_rewind(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_rewind_overlay();
    LoopEffect::None
}

pub(super) fn open_theme_picker(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_themes_overlay();
    LoopEffect::None
}

pub(super) fn open_shortcuts(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.open_shortcuts_overlay();
    LoopEffect::None
}

pub(super) fn stash_draft(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.stash_or_pop_composer(false);
    LoopEffect::None
}

pub(super) fn pop_queued_prompt(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    if !state.pop_queued_into_composer() {
        state.set_toast("No queued prompt to edit.");
    }
    LoopEffect::None
}

pub(super) fn jump_prev_user_message(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.jump_prev_user_message();
    LoopEffect::None
}

pub(super) fn jump_next_user_message(
    state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    state.jump_next_user_message();
    LoopEffect::None
}

pub(super) fn open_raw_scrollback(
    _state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    LoopEffect::RawScrollback
}

pub(super) fn edit_in_external_editor(
    _state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    LoopEffect::OpenEditor
}

pub(super) fn paste_clipboard_image(
    _state: &mut AppState,
    _tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    LoopEffect::PasteClipboardImage
}

pub(super) fn quit(state: &mut AppState, _tx: &mpsc::UnboundedSender<TuiEvent>) -> LoopEffect {
    state.should_quit = true;
    LoopEffect::None
}
