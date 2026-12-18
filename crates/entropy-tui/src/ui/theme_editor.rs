//! Interactive in-TUI Theme Creator & Editor (`/theme` -> `n`/`e`, `/theme new`, `/theme edit`).
//!
//! Keeps editor state, input handling, and split-pane rendering isolated from `ui/overlays.rs`
//! and `input.rs`. Every color tweak calls `apply_live_theme` so both the right-hand preview card
//! and the real transcript behind the modal update immediately.

use std::sync::Arc;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap,
};
use unicode_segmentation::UnicodeSegmentation as _;
use unicode_width::UnicodeWidthStr as _;

use super::format::truncate_display;
use super::theme::{
    CustomThemeSpec, THEME_TOKENS, Theme, ThemeEntry, ThemeGroup, ThemeToken, ThemeTokenMeta,
    apply_live_theme, color_to_rgb, format_color, hsl_to_rgb, parse_color, rgb_to_hsl,
    save_custom_theme, suggest_fork_slug, tokens_in_group, validate_custom_theme_slug,
    wcag_contrast_ratio,
};
use super::{
    c_accent, c_border_focus, c_border_subtle, c_err, c_muted, c_ok, c_surface_bg, c_surface_fg,
    c_user_bg, c_user_fg, c_warn, context_meter_bar,
};

const MAX_UNDO_STEPS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorChannelMode {
    Hsl,
    Rgb,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThemeEditorMode {
    Browse,
    HexEdit {
        buf: String,
        orig_color: Color,
        error: Option<String>,
    },
    SavePrompt {
        slug: String,
        label: String,
        /// 0 = slug, 1 = display label
        active_field: u8,
        error: Option<String>,
    },
}

/// Outcome returned from [`ThemeEditorState::handle_key`] to the top-level input router.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThemeEditorOutcome {
    Continue,
    /// User pressed `Esc` in Browse mode — revert already applied; close or return to picker.
    Cancel {
        return_to_picker: bool,
    },
    /// Theme was saved to disk and applied live; caller should persist `config.theme` and show toast.
    Saved {
        slug: String,
        label: String,
    },
}

/// Full interactive state for `Overlay::ThemeEditor`.
#[derive(Debug, Clone)]
pub struct ThemeEditorState {
    pub slug: String,
    pub label: String,
    pub tagline: String,
    pub base_preset: String,
    pub editing_existing_custom: bool,
    pub draft: Theme,
    pub saved_baseline: Theme,
    pub original: (Arc<str>, Theme),
    pub undo_stack: Vec<Theme>,
    pub group: ThemeGroup,
    pub selected_in_group: usize,
    pub channel_mode: ColorChannelMode,
    /// Active channel index (`0..=2` -> H/S/L or R/G/B).
    pub channel: u8,
    /// Working `(H, S, L)` coordinates for the currently selected token so ±1 HSL nudging never
    /// wedges due to 8-bit RGB round-trip quantization on dark or neutral colors.
    working_hsl: Option<(ThemeToken, (u16, u8, u8))>,
    pub mode: ThemeEditorMode,
    pub status_hint: Option<String>,
    pub return_to_picker: bool,
}

impl ThemeEditorState {
    pub fn from_entry(
        entry: &ThemeEntry,
        editing_existing_custom: bool,
        original: (Arc<str>, Theme),
        return_to_picker: bool,
    ) -> Self {
        let mut base_preset = if entry.is_custom {
            entry
                .base_preset
                .clone()
                .unwrap_or_else(|| "dark".to_string())
        } else {
            entry.name.clone()
        };
        let (slug, label) = if editing_existing_custom && entry.is_custom {
            (entry.name.clone(), entry.label.clone())
        } else {
            let suggested = suggest_fork_slug(&entry.name);
            let nice_label = format!("{} Custom", entry.label);
            (suggested, nice_label)
        };
        let tagline = if editing_existing_custom && entry.is_custom {
            entry.tagline.clone()
        } else {
            format!("Custom theme based on {}", entry.label)
        };
        let mut draft = entry.palette;
        // If someone forks the built-in `mono` preset, seed truecolor defaults and base on `dark`
        // so sliders work smoothly immediately without silently wiping user custom themes.
        if !entry.is_custom && entry.name == "mono" {
            draft = Theme::dark_truecolor();
            base_preset = "dark".to_string();
        }
        apply_live_theme(slug.clone(), draft);
        Self {
            slug,
            label,
            tagline,
            base_preset,
            editing_existing_custom: editing_existing_custom && entry.is_custom,
            draft,
            saved_baseline: draft,
            original,
            undo_stack: Vec::new(),
            group: ThemeGroup::Core,
            selected_in_group: 0,
            channel_mode: ColorChannelMode::Hsl,
            channel: 0,
            working_hsl: None,
            mode: ThemeEditorMode::Browse,
            status_hint: None,
            return_to_picker,
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.draft != self.saved_baseline
    }

    pub fn revert_live(&self) {
        apply_live_theme(Arc::clone(&self.original.0), self.original.1);
    }

    pub fn current_group_tokens(&self) -> Vec<&'static ThemeTokenMeta> {
        tokens_in_group(self.group).collect()
    }

    pub fn current_token_meta(&self) -> &'static ThemeTokenMeta {
        let list = self.current_group_tokens();
        let idx = self.selected_in_group.min(list.len().saturating_sub(1));
        list.get(idx).copied().unwrap_or(&THEME_TOKENS[0])
    }

    fn push_undo(&mut self) {
        if self.undo_stack.last() == Some(&self.draft) {
            return;
        }
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.draft);
    }

    fn apply_draft_live(&self) {
        apply_live_theme(self.slug.clone(), self.draft);
    }

    fn set_current_color(&mut self, color: Color) {
        self.working_hsl = None;
        let meta = self.current_token_meta();
        if self.draft.get(meta.token) == color {
            return;
        }
        self.push_undo();
        self.draft.set(meta.token, color);
        self.apply_draft_live();
    }

    pub fn current_hsl(&self) -> (u16, u8, u8) {
        let tok = self.current_token_meta().token;
        if let Some((cached_tok, hsl)) = self.working_hsl
            && cached_tok == tok
        {
            return hsl;
        }
        let (r, g, b) = color_to_rgb(self.draft.get(tok)).unwrap_or((128, 128, 128));
        rgb_to_hsl(r, g, b)
    }

    fn nudge_channel(&mut self, delta: i32) {
        let meta = self.current_token_meta();
        let cur = self.draft.get(meta.token);
        let (r, g, b) = color_to_rgb(cur).unwrap_or((128, 128, 128));
        self.status_hint = None;
        match self.channel_mode {
            ColorChannelMode::Rgb => {
                let clamp_u8 = |v: u8, d: i32| (i32::from(v) + d).clamp(0, 255) as u8;
                let next = match self.channel {
                    0 => Color::Rgb(clamp_u8(r, delta), g, b),
                    1 => Color::Rgb(r, clamp_u8(g, delta), b),
                    _ => Color::Rgb(r, g, clamp_u8(b, delta)),
                };
                self.set_current_color(next);
            }
            ColorChannelMode::Hsl => {
                let (h, s, l) = self.current_hsl();
                let (nh, ns, nl) = match self.channel {
                    0 => ((i32::from(h) + delta).rem_euclid(360) as u16, s, l),
                    1 => (h, (i32::from(s) + delta).clamp(0, 100) as u8, l),
                    _ => (h, s, (i32::from(l) + delta).clamp(0, 100) as u8),
                };
                self.working_hsl = Some((meta.token, (nh, ns, nl)));
                let (nr, ng, nb) = hsl_to_rgb(nh, ns, nl);
                let next = Color::Rgb(nr, ng, nb);
                if self.draft.get(meta.token) != next {
                    self.push_undo();
                    self.draft.set(meta.token, next);
                    self.apply_draft_live();
                }
            }
        }
    }

    pub fn handle_paste(&mut self, pasted: &str) -> bool {
        let clean: String = pasted
            .chars()
            .filter(|c| !c.is_control())
            .take(48)
            .collect();
        if clean.is_empty() {
            return false;
        }
        let meta = self.current_token_meta();
        let mut preview_color: Option<Color> = None;
        let mut commit_color: Option<Color> = None;
        let handled = match &mut self.mode {
            ThemeEditorMode::HexEdit { buf, error, .. } => {
                buf.clear();
                buf.push_str(clean.trim());
                *error = None;
                if let Some(c) = parse_color(buf) {
                    if c == Color::Reset && !meta.allows_reset {
                        *error = Some("This token cannot be transparent (`reset`).".into());
                    } else {
                        preview_color = Some(c);
                    }
                }
                true
            }
            ThemeEditorMode::SavePrompt {
                slug,
                label,
                active_field,
                error,
            } => {
                if *active_field == 0 {
                    for ch in clean.chars() {
                        if slug.len() < 32
                            && (ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
                        {
                            slug.push(ch.to_ascii_lowercase());
                        }
                    }
                } else {
                    for ch in clean.chars() {
                        if label.chars().count() < 36 {
                            label.push(ch);
                        }
                    }
                }
                *error = None;
                true
            }
            ThemeEditorMode::Browse => {
                // Allow pasting a hex color directly while browsing!
                if let Some(c) = parse_color(clean.trim()) {
                    if c == Color::Reset && !meta.allows_reset {
                        self.status_hint =
                            Some("This token requires an explicit color (cannot be reset).".into());
                    } else {
                        commit_color = Some(c);
                        self.status_hint = Some(format!(
                            "Applied pasted {} to {}",
                            format_color(c),
                            meta.label
                        ));
                    }
                    true
                } else {
                    false
                }
            }
        };
        if let Some(c) = commit_color {
            self.set_current_color(c);
        } else if let Some(c) = preview_color {
            // Live-preview pasted color inside HexEdit without polluting undo until Enter commits.
            self.working_hsl = None;
            self.draft.set(meta.token, c);
            self.apply_draft_live();
        }
        handled
    }

    pub fn handle_mouse_scroll(&mut self, down: bool) {
        if !matches!(self.mode, ThemeEditorMode::Browse) {
            return;
        }
        let len = self.current_group_tokens().len();
        if len == 0 {
            return;
        }
        if down {
            self.selected_in_group = (self.selected_in_group + 1) % len;
        } else {
            self.selected_in_group = (self.selected_in_group + len - 1) % len;
        }
        self.working_hsl = None;
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> ThemeEditorOutcome {
        let windows_altgr =
            cfg!(windows) && key.modifiers.contains(KeyModifiers::CONTROL | KeyModifiers::ALT);
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL) && !windows_altgr;
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let text_mods =
            !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) || windows_altgr;

        match &self.mode {
            ThemeEditorMode::HexEdit { .. } => self.handle_hex_edit_key(key, ctrl, text_mods),
            ThemeEditorMode::SavePrompt { .. } => self.handle_save_prompt_key(key, ctrl, text_mods),
            ThemeEditorMode::Browse => {
                // Ctrl+S opens save prompt.
                if ctrl && matches!(key.code, KeyCode::Char('s' | 'S')) {
                    self.open_save_prompt();
                    return ThemeEditorOutcome::Continue;
                }
                match key.code {
                    KeyCode::Esc => {
                        self.revert_live();
                        ThemeEditorOutcome::Cancel {
                            return_to_picker: self.return_to_picker,
                        }
                    }
                    KeyCode::Tab => {
                        self.group = ThemeGroup::from_index(self.group.index() + 1);
                        self.selected_in_group = 0;
                        self.working_hsl = None;
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::BackTab => {
                        self.group = ThemeGroup::from_index(self.group.index() + 4);
                        self.selected_in_group = 0;
                        self.working_hsl = None;
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char(d @ '1'..='5') if text_mods => {
                        let idx = (d as u8 - b'1') as usize;
                        self.group = ThemeGroup::from_index(idx);
                        self.selected_in_group = 0;
                        self.working_hsl = None;
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Up | KeyCode::Char('k') if text_mods => {
                        let len = self.current_group_tokens().len();
                        if len > 0 {
                            self.selected_in_group = (self.selected_in_group + len - 1) % len;
                        }
                        self.working_hsl = None;
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Down | KeyCode::Char('j') if text_mods => {
                        let len = self.current_group_tokens().len();
                        if len > 0 {
                            self.selected_in_group = (self.selected_in_group + 1) % len;
                        }
                        self.working_hsl = None;
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Left => {
                        let step = if shift { -8 } else { -1 };
                        self.nudge_channel(step);
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Right => {
                        let step = if shift { 8 } else { 1 };
                        self.nudge_channel(step);
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('-') if text_mods => {
                        self.nudge_channel(-1);
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('+' | '=') if text_mods => {
                        self.nudge_channel(1);
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('[') if text_mods => {
                        self.nudge_channel(-8);
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char(']') if text_mods => {
                        self.nudge_channel(8);
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('c') if text_mods => {
                        self.channel = (self.channel + 1) % 3;
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('m') if text_mods => {
                        self.channel_mode = match self.channel_mode {
                            ColorChannelMode::Hsl => ColorChannelMode::Rgb,
                            ColorChannelMode::Rgb => ColorChannelMode::Hsl,
                        };
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('h') if text_mods => {
                        self.channel_mode = ColorChannelMode::Hsl;
                        self.channel = 0;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('s') if text_mods => {
                        self.channel_mode = ColorChannelMode::Hsl;
                        self.channel = 1;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('l') if text_mods => {
                        self.channel_mode = ColorChannelMode::Hsl;
                        self.channel = 2;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('r') if text_mods => {
                        self.channel_mode = ColorChannelMode::Rgb;
                        self.channel = 0;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('g') if text_mods => {
                        self.channel_mode = ColorChannelMode::Rgb;
                        self.channel = 1;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('b') if text_mods => {
                        self.channel_mode = ColorChannelMode::Rgb;
                        self.channel = 2;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Enter | KeyCode::Char('#') if text_mods => {
                        let cur = self.draft.get(self.current_token_meta().token);
                        self.mode = ThemeEditorMode::HexEdit {
                            buf: format_color(cur),
                            orig_color: cur,
                            error: None,
                        };
                        self.status_hint = None;
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('t') if text_mods => {
                        let meta = self.current_token_meta();
                        if !meta.allows_reset {
                            self.status_hint = Some(format!(
                                "`{}` requires a color (cannot be transparent).",
                                meta.label
                            ));
                        } else if self.draft.get(meta.token) == Color::Reset {
                            let restored = self.saved_baseline.get(meta.token);
                            let next = if restored == Color::Reset {
                                Theme::dark_truecolor().get(meta.token)
                            } else {
                                restored
                            };
                            let next = if next == Color::Reset {
                                Color::Rgb(30, 34, 44)
                            } else {
                                next
                            };
                            self.set_current_color(next);
                            self.status_hint = Some(format!(
                                "Set `{}` to {}.",
                                meta.label,
                                format_color(next)
                            ));
                        } else {
                            self.set_current_color(Color::Reset);
                            self.status_hint =
                                Some(format!("Set `{}` to transparent (`reset`).", meta.label));
                        }
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('0') if text_mods => {
                        let meta = self.current_token_meta();
                        let base = self.saved_baseline.get(meta.token);
                        self.set_current_color(base);
                        self.status_hint =
                            Some(format!("Reset `{}` to baseline.", meta.label));
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('u') if text_mods => {
                        if let Some(prev) = self.undo_stack.pop() {
                            self.draft = prev;
                            self.working_hsl = None;
                            self.apply_draft_live();
                            self.status_hint = Some("Undid last color change.".into());
                        } else {
                            self.status_hint = Some("Nothing to undo.".into());
                        }
                        ThemeEditorOutcome::Continue
                    }
                    KeyCode::Char('w' | 'S') if text_mods => {
                        self.open_save_prompt();
                        ThemeEditorOutcome::Continue
                    }
                    _ => ThemeEditorOutcome::Continue,
                }
            }
        }
    }

    fn open_save_prompt(&mut self) {
        self.mode = ThemeEditorMode::SavePrompt {
            slug: self.slug.clone(),
            label: self.label.clone(),
            active_field: 0,
            error: None,
        };
        self.status_hint = None;
    }

    fn handle_hex_edit_key(
        &mut self,
        key: KeyEvent,
        ctrl: bool,
        text_mods: bool,
    ) -> ThemeEditorOutcome {
        let ThemeEditorMode::HexEdit {
            mut buf,
            orig_color,
            mut error,
        } = std::mem::replace(&mut self.mode, ThemeEditorMode::Browse)
        else {
            return ThemeEditorOutcome::Continue;
        };
        let meta = self.current_token_meta();
        match key.code {
            KeyCode::Esc => {
                self.working_hsl = None;
                self.draft.set(meta.token, orig_color);
                self.apply_draft_live();
                self.mode = ThemeEditorMode::Browse;
                return ThemeEditorOutcome::Continue;
            }
            KeyCode::Enter => {
                if let Some(parsed) = parse_color(&buf) {
                    if parsed == Color::Reset && !meta.allows_reset {
                        error = Some("This token cannot be transparent (`reset`).".into());
                        self.mode = ThemeEditorMode::HexEdit {
                            buf,
                            orig_color,
                            error,
                        };
                    } else {
                        self.working_hsl = None;
                        if parsed != orig_color {
                            // Restore `orig_color` briefly so undo records a single clean step
                            // from the pre-edit color to `parsed`.
                            self.draft.set(meta.token, orig_color);
                            self.push_undo();
                        }
                        self.draft.set(meta.token, parsed);
                        self.apply_draft_live();
                        self.mode = ThemeEditorMode::Browse;
                    }
                } else {
                    error = Some("Enter `#RRGGBB`, `#RGB`, ANSI name, or `reset`.".into());
                    self.mode = ThemeEditorMode::HexEdit {
                        buf,
                        orig_color,
                        error,
                    };
                }
                return ThemeEditorOutcome::Continue;
            }
            KeyCode::Backspace => {
                pop_last_grapheme(&mut buf);
                error = None;
                if let Some(parsed) = parse_color(&buf)
                    && (parsed != Color::Reset || meta.allows_reset)
                {
                    self.working_hsl = None;
                    self.draft.set(meta.token, parsed);
                    self.apply_draft_live();
                }
            }
            KeyCode::Char('u') if ctrl => {
                buf.clear();
                error = None;
            }
            KeyCode::Char(c) if text_mods && !c.is_control() && buf.len() < 24 => {
                buf.push(c);
                error = None;
                if let Some(parsed) = parse_color(&buf)
                    && (parsed != Color::Reset || meta.allows_reset)
                {
                    self.working_hsl = None;
                    self.draft.set(meta.token, parsed);
                    self.apply_draft_live();
                }
            }
            _ => {}
        }
        self.mode = ThemeEditorMode::HexEdit {
            buf,
            orig_color,
            error,
        };
        ThemeEditorOutcome::Continue
    }

    fn handle_save_prompt_key(
        &mut self,
        key: KeyEvent,
        ctrl: bool,
        text_mods: bool,
    ) -> ThemeEditorOutcome {
        let ThemeEditorMode::SavePrompt {
            mut slug,
            mut label,
            mut active_field,
            mut error,
        } = std::mem::replace(&mut self.mode, ThemeEditorMode::Browse)
        else {
            return ThemeEditorOutcome::Continue;
        };
        match key.code {
            KeyCode::Esc => {
                self.mode = ThemeEditorMode::Browse;
                return ThemeEditorOutcome::Continue;
            }
            KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down => {
                active_field = if active_field == 0 { 1 } else { 0 };
                error = None;
            }
            KeyCode::Enter => {
                match validate_custom_theme_slug(&slug) {
                    Ok(valid_slug) => {
                        let clean_label = if label.trim().is_empty() {
                            valid_slug.clone()
                        } else {
                            label.trim().to_string()
                        };
                        let spec = CustomThemeSpec {
                            slug: valid_slug.clone(),
                            label: clean_label.clone(),
                            tagline: self.tagline.clone(),
                            extends: self.base_preset.clone(),
                            palette: self.draft,
                        };
                        match save_custom_theme(&spec) {
                            Ok(saved) => {
                                self.slug = saved.name.clone();
                                self.label = saved.label.clone();
                                self.saved_baseline = saved.palette;
                                self.editing_existing_custom = true;
                                apply_live_theme(saved.name.clone(), saved.palette);
                                return ThemeEditorOutcome::Saved {
                                    slug: saved.name,
                                    label: saved.label,
                                };
                            }
                            Err(e) => {
                                error = Some(e);
                            }
                        }
                    }
                    Err(e) => {
                        error = Some(e);
                    }
                }
            }
            KeyCode::Backspace => {
                if active_field == 0 {
                    pop_last_grapheme(&mut slug);
                } else {
                    pop_last_grapheme(&mut label);
                }
                error = None;
            }
            KeyCode::Char('u') if ctrl => {
                if active_field == 0 {
                    slug.clear();
                } else {
                    label.clear();
                }
                error = None;
            }
            KeyCode::Char(c) if text_mods && !c.is_control() => {
                if active_field == 0 {
                    if slug.len() < 32
                        && (c.is_ascii_alphanumeric() || c == '-' || c == '_')
                    {
                        slug.push(c.to_ascii_lowercase());
                    }
                } else if label.chars().count() < 36 {
                    label.push(c);
                }
                error = None;
            }
            _ => {}
        }
        self.mode = ThemeEditorMode::SavePrompt {
            slug,
            label,
            active_field,
            error,
        };
        ThemeEditorOutcome::Continue
    }
}

fn pop_last_grapheme(s: &mut String) {
    if let Some((idx, _)) = s.grapheme_indices(true).next_back() {
        s.truncate(idx);
    }
}

fn modal_rect(area: Rect) -> Rect {
    let w = ((area.width as u32 * 90) / 100)
        .max(64)
        .min(area.width as u32) as u16;
    let h = ((area.height as u32 * 86) / 100)
        .max(18)
        .min(area.height as u32) as u16;
    Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    }
}

/// Renders the full in-TUI Theme Creator / Editor modal.
pub fn draw_theme_editor(frame: &mut Frame, area: Rect, editor: &ThemeEditorState) {
    let popup = modal_rect(area);
    frame.render_widget(Clear, popup);

    let dirty_dot = if editor.is_dirty() { " ●" } else { "" };
    let title = format!(
        " Theme Editor · {} ({}){dirty_dot} ",
        editor.label, editor.slug
    );
    let bottom_hint = match &editor.mode {
        ThemeEditorMode::Browse => {
            " 1-5/Tab group · ↑↓ token · ←→/[] adjust · c channel · m HSL/RGB · # hex · t reset · u undo · Ctrl+S save · Esc back "
        }
        ThemeEditorMode::HexEdit { .. } => {
            " Type or paste #RRGGBB / reset · Enter apply · Ctrl+U clear · Esc cancel "
        }
        ThemeEditorMode::SavePrompt { .. } => {
            " Tab switch field · Enter save to ~/.config/entropy/themes/ · Esc back "
        }
    };
    let surface = Style::default().fg(c_surface_fg()).bg(c_surface_bg());
    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(4) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(bottom_hint, popup.width.saturating_sub(4) as usize),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width < 20 || inner.height < 8 {
        return;
    }

    // Row 0: Category tabs; Rest: Left editor + optional Right live preview.
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(6)])
        .split(inner);

    draw_group_tabs(frame, rows[0], editor.group);

    let show_preview = rows[1].width >= 82 && rows[1].height >= 12;
    let (left_area, right_area) = if show_preview {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
            .split(rows[1]);
        (cols[0], Some(cols[1]))
    } else {
        (rows[1], None)
    };

    draw_left_pane(frame, left_area, editor);
    if let Some(preview_area) = right_area {
        draw_live_preview_pane(frame, preview_area, &editor.draft);
    }

    if let ThemeEditorMode::SavePrompt {
        slug,
        label,
        active_field,
        error,
    } = &editor.mode
    {
        draw_save_subdialog(frame, popup, slug, label, *active_field, error.as_deref());
    }
}

fn draw_group_tabs(frame: &mut Frame, area: Rect, active: ThemeGroup) {
    let mut spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    for (idx, group) in ThemeGroup::ALL.iter().enumerate() {
        let is_active = *group == active;
        let text = format!(" {} {} ", idx + 1, group.label());
        let style = if is_active {
            Style::default()
                .fg(c_surface_bg())
                .bg(c_accent())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted()).bg(c_surface_bg())
        };
        spans.push(Span::styled(text, style));
        spans.push(Span::raw(" "));
    }
    let sep = Line::from(Span::styled(
        "─".repeat(area.width as usize),
        Style::default().fg(c_border_subtle()),
    ));
    frame.render_widget(
        Paragraph::new(vec![Line::from(spans), sep])
            .style(Style::default().fg(c_surface_fg()).bg(c_surface_bg())),
        area,
    );
}

fn draw_left_pane(frame: &mut Frame, area: Rect, editor: &ThemeEditorState) {
    let controls_h: u16 = if area.height >= 14 { 8 } else { 6 };
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(controls_h)])
        .split(area);

    let tokens = editor.current_group_tokens();
    let sel = editor
        .selected_in_group
        .min(tokens.len().saturating_sub(1));
    let row_w = parts[0].width.saturating_sub(4) as usize;

    let items: Vec<ListItem> = tokens
        .iter()
        .map(|meta| {
            let color = editor.draft.get(meta.token);
            let hex = format_color(color);
            let changed = color != editor.saved_baseline.get(meta.token);
            let swatch = if color == Color::Reset {
                Span::styled("░░", Style::default().fg(c_muted()))
            } else {
                Span::styled("██", Style::default().fg(color))
            };
            let label_budget = row_w.saturating_sub(15).max(8);
            let label_str = truncate_display(meta.label, label_budget);
            let pad = label_budget.saturating_sub(label_str.width());
            let mut spans = vec![
                Span::raw(" "),
                swatch,
                Span::raw(" "),
                Span::styled(
                    label_str,
                    Style::default()
                        .fg(c_surface_fg())
                        .add_modifier(if changed {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
                Span::raw(" ".repeat(pad + 1)),
                Span::styled(
                    format!("{hex:<7}"),
                    Style::default().fg(if changed { c_accent() } else { c_muted() }),
                ),
            ];
            if changed {
                spans.push(Span::styled(" ●", Style::default().fg(c_warn())));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();

    let hl = if super::c_sel_bg() == Color::Reset {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .bg(super::c_sel_bg())
            .add_modifier(Modifier::BOLD)
    };
    let list = List::new(items)
        .highlight_style(hl)
        .highlight_symbol("▸ ")
        .scroll_padding(parts[0].height as usize / 2);
    let mut ls = ListState::default();
    ls.select(Some(sel));
    frame.render_stateful_widget(list, parts[0], &mut ls);

    draw_color_controls(frame, parts[1], editor);
}

fn draw_color_controls(frame: &mut Frame, area: Rect, editor: &ThemeEditorState) {
    let meta = editor.current_token_meta();
    let cur = editor.draft.get(meta.token);
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(Span::styled(
        "─".repeat(area.width as usize),
        Style::default().fg(c_border_subtle()),
    )));

    // Header row: swatch + token key + hex + WCAG contrast badge.
    let mut top = vec![
        Span::raw(" "),
        if cur == Color::Reset {
            Span::styled("░░", Style::default().fg(c_muted()))
        } else {
            Span::styled("██", Style::default().fg(cur))
        },
        Span::raw(" "),
        Span::styled(
            meta.key,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("  {}", format_color(cur)),
            Style::default().fg(c_surface_fg()),
        ),
        Span::styled(
            format!(
                "  [{}]",
                match editor.channel_mode {
                    ColorChannelMode::Hsl => "HSL",
                    ColorChannelMode::Rgb => "RGB",
                }
            ),
            Style::default().fg(c_muted()),
        ),
    ];
    if let Some(bg_tok) = meta.contrast_against
        && let (Some(a), Some(b)) = (
            color_to_rgb(cur),
            color_to_rgb(editor.draft.get(bg_tok)),
        )
    {
        let ratio = wcag_contrast_ratio(a, b);
        let (grade, grade_col) = if ratio >= 7.0 {
            ("AAA", c_ok())
        } else if ratio >= 4.5 {
            ("AA", c_accent())
        } else if ratio >= 3.0 {
            ("AA-lg", c_warn())
        } else {
            ("Low", c_err())
        };
        top.push(Span::styled("  ", Style::default()));
        top.push(Span::styled(
            format!("{ratio:.1}:1 {grade}"),
            Style::default().fg(grade_col).add_modifier(Modifier::BOLD),
        ));
    }
    lines.push(Line::from(top));

    if let ThemeEditorMode::HexEdit { buf, error, .. } = &editor.mode {
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                " Color › ",
                Style::default().fg(c_accent()).bg(c_user_bg()),
            ),
            Span::styled(
                format!("{buf}▏ "),
                Style::default()
                    .fg(c_user_fg())
                    .bg(c_user_bg())
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        if let Some(err) = error {
            lines.push(Line::from(Span::styled(
                format!(" {err}"),
                Style::default().fg(c_err()),
            )));
        } else {
            lines.push(Line::from(Span::styled(
                " Enter #RRGGBB, #RGB, ANSI name, or `reset`",
                Style::default().fg(c_muted()),
            )));
        }
    } else {
        let bar_w = area.width.saturating_sub(18).clamp(8, 26) as usize;
        let (r, g, b) = color_to_rgb(cur).unwrap_or((128, 128, 128));
        let channels: [(&str, u16, u16, Color, &str); 3] = match editor.channel_mode {
            ColorChannelMode::Hsl => {
                let (h, s, l) = editor.current_hsl();
                let pure_hue = {
                    let (hr, hg, hb) = hsl_to_rgb(h, 90, 58);
                    Color::Rgb(hr, hg, hb)
                };
                [
                    ("H", h, 359, pure_hue, "°"),
                    ("S", u16::from(s), 100, c_accent(), "%"),
                    ("L", u16::from(l), 100, c_surface_fg(), "%"),
                ]
            }
            ColorChannelMode::Rgb => [
                ("R", u16::from(r), 255, Color::Rgb(235, 110, 110), ""),
                ("G", u16::from(g), 255, Color::Rgb(110, 210, 140), ""),
                ("B", u16::from(b), 255, Color::Rgb(110, 165, 245), ""),
            ],
        };
        for (idx, (name, val, max_v, fill_col, unit)) in channels.into_iter().enumerate() {
            let active = editor.channel as usize == idx;
            let filled = ((val as usize * bar_w) + (max_v as usize / 2)) / (max_v as usize).max(1);
            let filled = filled.min(bar_w);
            let marker = if active { "▸" } else { " " };
            lines.push(Line::from(vec![
                Span::styled(
                    format!(" {marker}{name} {val:>3}{unit:<1} "),
                    Style::default()
                        .fg(if active { c_accent() } else { c_muted() })
                        .add_modifier(if active {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
                Span::styled("█".repeat(filled), Style::default().fg(fill_col)),
                Span::styled(
                    "░".repeat(bar_w.saturating_sub(filled)),
                    Style::default().fg(c_border_subtle()),
                ),
            ]));
        }
        if let Some(hint) = &editor.status_hint {
            lines.push(Line::from(Span::styled(
                format!(" {}", truncate_display(hint, area.width.saturating_sub(2) as usize)),
                Style::default().fg(c_warn()),
            )));
        }
    }

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().fg(c_surface_fg()).bg(c_surface_bg())),
        area,
    );
}

fn draw_live_preview_pane(frame: &mut Frame, area: Rect, pal: &Theme) {
    let block = Block::default()
        .title(Span::styled(
            " Live Preview ",
            Style::default()
                .fg(pal.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::LEFT)
        .border_style(Style::default().fg(pal.border_subtle))
        .style(Style::default().fg(pal.surface_fg).bg(pal.surface_bg));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width < 12 || inner.height < 6 {
        return;
    }

    let mut lines: Vec<Line<'static>> = vec![
        // Header strip
        Line::from(vec![
            Span::styled(
                " ◆ ",
                Style::default()
                    .fg(pal.accent)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "ENTROPY",
                Style::default()
                    .fg(pal.surface_fg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" · ", Style::default().fg(pal.border_subtle)),
            Span::styled("⎇ main", Style::default().fg(pal.branch)),
            Span::styled(" · ", Style::default().fg(pal.border_subtle)),
            Span::styled(
                format!("{} 68%", context_meter_bar(68, 5)),
                Style::default().fg(pal.warn),
            ),
            Span::styled(" · ", Style::default().fg(pal.border_subtle)),
            Span::styled(
                "⚡84 t/s",
                Style::default().fg(pal.ok).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::default(),
        // User prompt bubble
        Line::from(vec![
            Span::raw(" "),
            Span::styled("┃ ", Style::default().fg(pal.user_border).bg(pal.user_bg)),
            Span::styled(
                "Refactor theme engine for live editing ",
                Style::default()
                    .fg(pal.user_fg)
                    .bg(pal.user_bg)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::default(),
        // Assistant prose + inline code
        Line::from(vec![
            Span::raw(" "),
            Span::styled("Updated ", Style::default().fg(pal.surface_fg)),
            Span::styled(
                " theme.rs ",
                Style::default().fg(pal.code_fg).bg(pal.code_bg),
            ),
            Span::styled(" with live preview.", Style::default().fg(pal.surface_fg)),
        ]),
        Line::default(),
        // Thinking rail
        Line::from(vec![
            Span::raw(" "),
            Span::styled("┊ ", Style::default().fg(pal.think_border).bg(pal.think_bg)),
            Span::styled(
                "✦ Thought · checking WCAG contrast ",
                Style::default()
                    .fg(pal.think_fg)
                    .bg(pal.think_bg)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]),
        Line::default(),
        // Tool card
        Line::from(vec![
            Span::raw(" "),
            Span::styled("┃ ", Style::default().fg(pal.tool_border).bg(pal.tool_bg)),
            Span::styled(
                "✓ ",
                Style::default()
                    .fg(pal.ok)
                    .bg(pal.tool_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "edit",
                Style::default()
                    .fg(pal.tool_accent)
                    .bg(pal.tool_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                " src/ui/theme.rs ",
                Style::default().fg(pal.surface_fg).bg(pal.tool_bg),
            ),
            Span::styled(
                "+42",
                Style::default()
                    .fg(pal.ok)
                    .bg(pal.tool_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                " -6 ",
                Style::default()
                    .fg(pal.err)
                    .bg(pal.tool_bg)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::default(),
        // Syntax highlighted Rust block
        Line::from(vec![
            Span::raw(" "),
            Span::styled("│ ", Style::default().fg(pal.muted).bg(pal.code_bg)),
            Span::styled("pub fn ", Style::default().fg(pal.syn_kw).bg(pal.code_bg)),
            Span::styled("blend", Style::default().fg(pal.syn_plain).bg(pal.code_bg)),
            Span::styled("(t: ", Style::default().fg(pal.syn_plain).bg(pal.code_bg)),
            Span::styled("f32", Style::default().fg(pal.syn_type).bg(pal.code_bg)),
            Span::styled(") -> ", Style::default().fg(pal.syn_plain).bg(pal.code_bg)),
            Span::styled("Color ", Style::default().fg(pal.syn_type).bg(pal.code_bg)),
            Span::styled("// 60fps ", Style::default().fg(pal.syn_comment).bg(pal.code_bg)),
        ]),
        Line::from(vec![
            Span::raw(" "),
            Span::styled("│ ", Style::default().fg(pal.muted).bg(pal.code_bg)),
            Span::styled("  format!", Style::default().fg(pal.syn_macro).bg(pal.code_bg)),
            Span::styled("(", Style::default().fg(pal.syn_plain).bg(pal.code_bg)),
            Span::styled("\"#4FD1C5\"", Style::default().fg(pal.syn_str).bg(pal.code_bg)),
            Span::styled(", ", Style::default().fg(pal.syn_plain).bg(pal.code_bg)),
            Span::styled("255", Style::default().fg(pal.syn_num).bg(pal.code_bg)),
            Span::styled(") ", Style::default().fg(pal.syn_plain).bg(pal.code_bg)),
        ]),
        Line::default(),
        // Diff hunk
        Line::from(vec![
            Span::raw(" "),
            Span::styled(
                "- let delay = 420; ",
                Style::default().fg(pal.syn_del).bg(pal.diff_del_bg),
            ),
        ]),
        Line::from(vec![
            Span::raw(" "),
            Span::styled(
                "+ let delay = 0;   ",
                Style::default().fg(pal.ok).bg(pal.diff_add_bg),
            ),
        ]),
        Line::default(),
        // Chips, Selection & Error banner
        Line::from(vec![
            Span::raw(" "),
            Span::styled(
                " ACTIVE ",
                Style::default()
                    .fg(pal.badge_fg)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(
                " Ctrl+S ",
                Style::default().fg(pal.surface_fg).bg(pal.key_bg),
            ),
            Span::raw(" "),
            Span::styled(
                " Selected ",
                Style::default().fg(pal.surface_fg).bg(pal.sel_bg),
            ),
            Span::raw(" "),
            Span::styled(" Error ", Style::default().fg(pal.err).bg(pal.err_bg)),
        ]),
    ];

    lines.truncate(inner.height as usize);
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().fg(pal.surface_fg).bg(pal.surface_bg)),
        inner,
    );
}

fn draw_save_subdialog(
    frame: &mut Frame,
    parent: Rect,
    slug: &str,
    label: &str,
    active_field: u8,
    error: Option<&str>,
) {
    let desired_h = if error.is_some() { 11u16 } else { 9u16 };
    let w = 54u16
        .min(parent.width.saturating_sub(4))
        .max(32)
        .min(parent.width);
    let h = desired_h
        .min(parent.height.saturating_sub(2))
        .max(8)
        .min(parent.height);
    let rect = Rect {
        x: parent.x + parent.width.saturating_sub(w) / 2,
        y: parent.y + parent.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    }
    .intersection(parent);
    if rect.width < 6 || rect.height < 6 {
        return;
    }
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(Span::styled(
            truncate_display(" Save Custom Theme ", rect.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(
                " Tab switch · Enter save · Esc cancel ",
                rect.width.saturating_sub(2) as usize,
            ),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(Style::default().fg(c_surface_fg()).bg(c_surface_bg()));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    let max_val_cols = inner.width.saturating_sub(15) as usize;
    let field_line = |title: &str, value: &str, active: bool| -> Line<'static> {
        let caret = if active { "▏" } else { "" };
        let bg = if active { c_user_bg() } else { c_surface_bg() };
        let fg = if active { c_user_fg() } else { c_surface_fg() };
        let shown = truncate_display(value, max_val_cols.max(4));
        Line::from(vec![
            Span::styled(
                format!(" {title:<10} "),
                Style::default().fg(if active { c_accent() } else { c_muted() }),
            ),
            Span::styled(
                format!(" {shown}{caret} "),
                Style::default()
                    .fg(fg)
                    .bg(bg)
                    .add_modifier(if active {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ),
        ])
    };

    let mut lines = vec![
        Line::from(Span::styled(
            truncate_display(
                " Saves to ~/.config/entropy/themes/<id>.toml",
                inner.width as usize,
            ),
            Style::default().fg(c_muted()),
        )),
        Line::default(),
        field_line("Theme ID", slug, active_field == 0),
        Line::default(),
        field_line("Label", label, active_field == 1),
    ];
    if let Some(err) = error {
        lines.push(Line::from(Span::styled(
            format!(" {err}"),
            Style::default().fg(c_err()),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .style(Style::default().fg(c_surface_fg()).bg(c_surface_bg())),
        inner,
    );
}
