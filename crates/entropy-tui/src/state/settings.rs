//! Searchable `/settings` overlay state: resolves the effective value and source of every
//! descriptor in [`entropy::SETTINGS`] and applies inline edits by persisting them to the user
//! `config.toml` (comment-preserving) and hot-reloading through the same path as `/config edit`.

use std::path::PathBuf;

use entropy::{
    EntropyConfig, ResolvedSetting, SETTINGS, SettingApply, SettingDescriptor, SettingKind,
    SettingLayers, SettingSource, SettingValue, WorkspaceTrustStore,
};

use super::AppState;

/// Inline text/number input for the selected setting.
#[derive(Debug, Clone)]
pub struct SettingsInput {
    /// Dotted key of the setting being edited.
    pub key: &'static str,
    pub buffer: String,
    /// Validation error from the last `Enter`.
    pub error: Option<String>,
}

/// State of the `/settings` overlay.
#[derive(Debug, Clone)]
pub struct SettingsOverlayState {
    /// Fuzzy search query.
    pub filter: String,
    /// Selected row within the filtered list.
    pub selected: usize,
    /// Active inline input (numbers / custom strings).
    pub input: Option<SettingsInput>,
    /// Resolved effective state for each entry of [`SETTINGS`] (same order).
    pub rows: Vec<ResolvedSetting>,
    /// User config file edits are written to (`~/.config/entropy/config.toml`).
    pub user_path: Option<PathBuf>,
    /// Set when the user config can't be parsed; editing is disabled to avoid clobbering it.
    pub load_error: Option<String>,
    /// Outcome of the last edit (`(message, is_error)`).
    pub status: Option<(String, bool)>,
}

impl SettingsOverlayState {
    /// Indices into [`SETTINGS`] matching the current filter (best matches first).
    pub fn filtered(&self) -> Vec<usize> {
        entropy::filter_settings(&self.filter)
    }

    /// Index into [`SETTINGS`] of the selected row, if any.
    pub fn selected_setting(&self) -> Option<usize> {
        let filtered = self.filtered();
        if filtered.is_empty() {
            return None;
        }
        filtered.get(self.selected.min(filtered.len() - 1)).copied()
    }

    pub fn row(&self, idx: usize) -> Option<&ResolvedSetting> {
        self.rows.get(idx)
    }

    /// Moves the selection by `delta` rows, clamped to the filtered list.
    pub fn move_selection(&mut self, delta: isize) {
        let len = self.filtered().len();
        if len == 0 {
            self.selected = 0;
            return;
        }
        let cur = self.selected.min(len - 1) as isize;
        self.selected = (cur + delta).clamp(0, len as isize - 1) as usize;
    }
}

impl AppState {
    /// Opens the `/settings` overlay backed by the global user config.
    pub fn open_settings_overlay(&mut self) {
        let path = if cfg!(test) {
            None
        } else {
            EntropyConfig::global_path()
        };
        self.open_settings_overlay_at(path);
    }

    /// Opens the `/settings` overlay writing edits to `user_path` (explicit path for tests).
    pub fn open_settings_overlay_at(&mut self, user_path: Option<PathBuf>) {
        let mut st = SettingsOverlayState {
            filter: String::new(),
            selected: 0,
            input: None,
            rows: Vec::new(),
            user_path,
            load_error: None,
            status: None,
        };
        self.refresh_settings_rows(&mut st);
        self.overlay_scroll = 0;
        self.overlay = Some(super::Overlay::Settings(Box::new(st)));
    }

    /// Recomputes effective values/sources for every setting from the user/project config files,
    /// the merged effective config, CLI overrides, and live session state.
    pub fn refresh_settings_rows(&self, st: &mut SettingsOverlayState) {
        st.load_error = None;
        let user = match st.user_path.as_deref().map(entropy::read_config_table) {
            Some(Ok(table)) => table,
            Some(Err(err)) => {
                st.load_error = Some(err);
                None
            }
            None => None,
        };
        let project =
            entropy::read_config_table(&EntropyConfig::project_path(&self.workspace_root))
                .ok()
                .flatten();
        // What the loader actually merged from the project file: everything once trusted, only
        // the safe split while sensitive keys are withheld (a project file that fails to parse
        // as typed config is ignored entirely).
        let project_applied = project
            .as_ref()
            .and_then(|t| entropy::applied_project_table(t, self.workspace_trust.is_untrusted()));
        let effective = self.config.to_toml_table().ok();
        let layers = SettingLayers {
            user: user.as_ref(),
            project: project.as_ref(),
            project_applied: project_applied.as_ref(),
            effective: effective.as_ref(),
        };
        st.rows = SETTINGS
            .iter()
            .map(|d| {
                entropy::resolve_setting(
                    d,
                    layers,
                    self.cli_overrides_setting(d.key),
                    self.session_setting_value(d.key),
                )
            })
            .collect();
    }

    /// Whether a CLI flag for this run overrides `key`.
    fn cli_overrides_setting(&self, key: &str) -> bool {
        let c = &self.cli_overrides;
        match key {
            "approvals" => c.approvals.is_some(),
            "approvals_reviewer" => c.approvals_reviewer.is_some(),
            "sandbox" => c.sandbox.is_some(),
            "reasoning_effort" => c.think.is_some(),
            "reasoning_summary" => c.reasoning_summary.is_some(),
            "verbosity" => c.verbosity.is_some(),
            "stream_idle_timeout_secs" => c.stream_idle_timeout_secs.is_some(),
            "post_edit_check" => c.check.is_some(),
            "web_fetch" => c.web_fetch,
            "web_search.enabled" => c.web_search,
            "persistent_shell" => c.persistent_shell,
            "screen_reader" => c.accessible,
            "auto_load_skills" => c.auto_load_skills,
            "edit_mode" => c.edit_mode.is_some(),
            "image_max_dimension" => c.image_max_dimension.is_some(),
            "image_auto_resize" => {
                c.no_image_resize || c.image_max_dimension.is_some_and(|d| d > 0)
            }
            _ => false,
        }
    }

    /// Live session value for settings whose runtime state can diverge from the saved config
    /// (slash commands, modes, active profile, or CLI flags applied directly to the session).
    fn session_setting_value(&self, key: &str) -> Option<SettingValue> {
        use SettingValue::{Bool, Str};
        Some(match key {
            "approvals" => {
                let base = if self.minimal_context {
                    self.saved_approvals_before_minimal
                        .unwrap_or(self.approvals)
                } else {
                    self.approvals
                };
                Str(base.as_str().to_string())
            }
            "sandbox" => Str(self.sandbox.config_value().to_string()),
            "reasoning_effort" => Str(self.connection.reasoning_effort.config_value().to_string()),
            "reasoning_summary" => {
                Str(self.connection.reasoning_summary.config_value().to_string())
            }
            "vim_composer" => Bool(self.vim_composer_enabled),
            "show_thinking" => Bool(self.show_thinking),
            "transcript_verbosity" => Str(self.transcript_verbosity().as_str().to_string()),
            "persistent_shell" => Bool(self.persistent_shell),
            "show_files_sidebar" => Bool(self.files_sidebar_enabled),
            "post_edit_check" => Str(self
                .post_edit_check
                .clone()
                .unwrap_or_else(|| "off".to_string())),
            "web_search.enabled" if !self.plan_mode && !self.minimal_context => {
                Bool(self.toolset.web_search)
            }
            "screen_reader" if self.cli_overrides.accessible => Str("on".into()),
            _ => return None,
        })
    }

    /// Persists `value` for `desc` into the user config (or removes it when `None`) and applies
    /// it live through the config hot-reload path, recording the outcome in `st.status`.
    pub fn apply_setting_edit(
        &mut self,
        st: &mut SettingsOverlayState,
        desc: &'static SettingDescriptor,
        value: Option<SettingValue>,
    ) {
        if let Some(err) = &st.load_error {
            st.status = Some((
                format!("Not saved: {err}. Press Ctrl+E to fix it in $EDITOR."),
                true,
            ));
            return;
        }
        let Some(path) = st.user_path.clone() else {
            st.status = Some(("Couldn't determine the user config path.".into(), true));
            return;
        };
        if let Err(err) = entropy::write_user_setting(&path, desc.key, value.as_ref()) {
            st.status = Some((format!("Not saved: {err:#}"), true));
            return;
        }
        let trust_path = if cfg!(test) {
            None
        } else {
            WorkspaceTrustStore::default_path()
        };
        let reload = self.reload_global_config_from(&path, trust_path.as_deref());
        // Reload only re-applies verbosity keys that are present, so a reset (key removed)
        // must restore the resolved default explicitly.
        if desc.key == "transcript_verbosity" && value.is_none() && reload.is_ok() {
            let verbosity = super::TranscriptVerbosity::from_config(None, self.config.expand_tools);
            self.set_transcript_verbosity(verbosity);
        }
        self.refresh_settings_rows(st);

        let what = match &value {
            Some(v) => format!("Saved `{} = {}`", desc.key, v.toml_literal()),
            None => format!("Reset `{}` to default", desc.key),
        };
        let mut msg = match desc.apply {
            SettingApply::Live => format!("{what} · applied"),
            SettingApply::Restart => format!("{what} · takes effect after restarting Entropy"),
        };
        let mut is_error = false;
        match reload {
            Ok(reload_msg) => {
                for warn in reload_msg.lines().skip(1).filter(|l| !l.trim().is_empty()) {
                    msg.push_str(" · ");
                    msg.push_str(warn.trim());
                    is_error = true;
                }
            }
            Err(err) => {
                msg = format!("{what}, but reloading config failed: {err}");
                is_error = true;
            }
        }
        if let Some(row) = SETTINGS
            .iter()
            .position(|d| d.key == desc.key)
            .and_then(|i| st.rows.get(i))
        {
            let note = match row.source {
                SettingSource::Project => {
                    Some("`.entropy/config.toml` still overrides it in this workspace".to_string())
                }
                SettingSource::Cli => Some("a CLI flag overrides it for this run".to_string()),
                SettingSource::Session
                    if row.value != value.clone().or_else(|| desc.default_value()) =>
                {
                    Some(format!(
                    "this session still uses `{}` (active profile or mode)",
                    row.value
                        .as_ref()
                        .map(SettingValue::display)
                        .unwrap_or_else(|| desc.default.to_string())
                    ))
                }
                _ => None,
            };
            if let Some(note) = note {
                msg.push_str(" · ");
                msg.push_str(&note);
            }
        }
        st.status = Some((msg, is_error));
    }

    /// Toggles a bool / cycles an enum or text preset for the selected setting.
    pub fn cycle_selected_setting(&mut self, st: &mut SettingsOverlayState, forward: bool) {
        let Some(idx) = st.selected_setting() else {
            return;
        };
        let desc = &SETTINGS[idx];
        let current = st.row(idx).and_then(|r| r.value.clone());
        match desc.cycle(current.as_ref(), forward) {
            Some(next) => self.apply_setting_edit(st, desc, Some(next)),
            None => Self::begin_setting_input(st),
        }
    }

    /// Opens the inline input for the selected setting, prefilled with its current value.
    pub fn begin_setting_input(st: &mut SettingsOverlayState) {
        let Some(idx) = st.selected_setting() else {
            return;
        };
        let desc = &SETTINGS[idx];
        let buffer = st
            .row(idx)
            .and_then(|r| r.value.as_ref())
            .map(SettingValue::display)
            .unwrap_or_else(|| match desc.kind {
                SettingKind::Int { .. } => desc.default.to_string(),
                _ => String::new(),
            });
        st.input = Some(SettingsInput {
            key: desc.key,
            buffer,
            error: None,
        });
    }

    /// Validates and applies the inline input (keeping it open with an error when invalid).
    pub fn submit_setting_input(&mut self, st: &mut SettingsOverlayState) {
        let Some(input) = st.input.as_mut() else {
            return;
        };
        let Some(desc) = entropy::find_setting(input.key) else {
            st.input = None;
            return;
        };
        match desc.parse_input(&input.buffer) {
            Ok(value) => {
                st.input = None;
                self.apply_setting_edit(st, desc, Some(value));
            }
            Err(err) => input.error = Some(err),
        }
    }

    /// Removes the selected setting from the user config so the default (or project) applies.
    pub fn reset_selected_setting(&mut self, st: &mut SettingsOverlayState) {
        let Some(idx) = st.selected_setting() else {
            return;
        };
        let desc = &SETTINGS[idx];
        if st.row(idx).is_some_and(|r| r.user.is_none()) {
            st.status = Some((
                format!("`{}` isn't set in your user config.", desc.key),
                false,
            ));
            return;
        }
        self.apply_setting_edit(st, desc, None);
    }
}

#[cfg(test)]
mod tests {
    use super::super::Overlay;
    use super::*;

    fn settings_state(state: &mut AppState, raw: &str) -> (PathBuf, SettingsOverlayState) {
        let path = state.workspace_root.join("user-config.toml");
        std::fs::write(&path, raw).unwrap();
        // Mirror startup: the effective config is loaded from the same user file.
        let _ = state.reload_global_config_from(&path, None);
        state.open_settings_overlay_at(Some(path.clone()));
        let Some(Overlay::Settings(st)) = state.overlay.take() else {
            panic!("expected settings overlay");
        };
        (path, *st)
    }

    fn select(st: &mut SettingsOverlayState, key: &str) -> usize {
        st.filter = key.to_string();
        st.selected = 0;
        let idx = st.selected_setting().unwrap();
        assert_eq!(SETTINGS[idx].key, key);
        idx
    }

    #[test]
    fn settings_command_and_bare_config_open_overlay() {
        let mut state = super::super::tests::test_state();
        let _ = state.handle_slash_command("/settings");
        assert!(matches!(state.overlay, Some(Overlay::Settings(_))));
        state.overlay = None;
        let _ = state.handle_slash_command("/config");
        assert!(matches!(state.overlay, Some(Overlay::Settings(_))));
    }

    #[test]
    fn toggling_bool_persists_with_comments_and_applies_live() {
        let mut state = super::super::tests::test_state();
        let (path, mut st) =
            settings_state(&mut state, "# my config\nvim_composer = false # modal\n");
        let idx = select(&mut st, "vim_composer");
        assert_eq!(st.rows[idx].source, SettingSource::User);
        assert!(!state.vim_composer_enabled);

        state.cycle_selected_setting(&mut st, true);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "# my config\nvim_composer = true # modal\n"
        );
        assert!(state.vim_composer_enabled, "applied live via hot-reload");
        assert_eq!(st.rows[idx].value, Some(SettingValue::Bool(true)));
        let (msg, is_err) = st.status.clone().unwrap();
        assert!(!is_err, "{msg}");
        assert!(msg.contains("vim_composer = true"), "{msg}");
    }

    #[test]
    fn enum_cycle_and_reset_update_approvals() {
        let mut state = super::super::tests::test_state();
        let (path, mut st) = settings_state(&mut state, "");
        let idx = select(&mut st, "approvals");
        assert_eq!(st.rows[idx].source, SettingSource::Default);
        state.cycle_selected_setting(&mut st, false);
        assert_eq!(state.approvals, entropy::ApprovalPolicy::Never);
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("approvals = \"never\"")
        );
        assert_eq!(st.rows[idx].source, SettingSource::User);

        state.reset_selected_setting(&mut st);
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("approvals")
        );
        assert_eq!(st.rows[idx].user, None);
    }

    #[test]
    fn reset_restores_defaults_for_show_thinking_and_reasoning_effort() {
        let mut state = super::super::tests::test_state();
        let (path, mut st) = settings_state(
            &mut state,
            "show_thinking = true\nreasoning_effort = \"high\"\n",
        );
        assert!(state.show_thinking);
        assert_eq!(
            state.connection.reasoning_effort,
            entropy::ReasoningEffort::High
        );

        select(&mut st, "show_thinking");
        state.reset_selected_setting(&mut st);
        assert!(!state.show_thinking, "reset must apply the default live");

        let idx = select(&mut st, "reasoning_effort");
        state.reset_selected_setting(&mut st);
        assert_eq!(
            state.connection.reasoning_effort,
            entropy::ReasoningEffort::Auto
        );
        assert_eq!(st.rows[idx].source, SettingSource::Default);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "");
    }

    #[test]
    fn reset_reasoning_effort_keeps_cli_override() {
        let mut state = super::super::tests::test_state();
        state.cli_overrides.think = Some(entropy::ReasoningEffort::Low);
        state.connection.reasoning_effort = entropy::ReasoningEffort::Low;
        let (_path, mut st) = settings_state(&mut state, "reasoning_effort = \"high\"\n");
        assert_eq!(
            state.connection.reasoning_effort,
            entropy::ReasoningEffort::Low
        );
        let idx = select(&mut st, "reasoning_effort");
        state.reset_selected_setting(&mut st);
        assert_eq!(
            state.connection.reasoning_effort,
            entropy::ReasoningEffort::Low
        );
        assert_eq!(st.rows[idx].source, SettingSource::Cli);
        let (msg, _) = st.status.clone().unwrap();
        assert!(msg.contains("CLI flag"), "{msg}");
    }

    #[test]
    fn number_input_validates_before_saving() {
        let mut state = super::super::tests::test_state();
        let (path, mut st) = settings_state(&mut state, "");
        select(&mut st, "max_conversation_width");
        state.cycle_selected_setting(&mut st, true);
        let input = st.input.as_mut().expect("int opens inline input");
        assert_eq!(input.buffer, "120");
        input.buffer = "wide".into();
        state.submit_setting_input(&mut st);
        assert!(st.input.as_ref().unwrap().error.is_some());
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("max_conversation_width")
        );

        st.input.as_mut().unwrap().buffer = "96".into();
        state.submit_setting_input(&mut st);
        assert!(st.input.is_none());
        assert_eq!(state.config.max_conversation_width, Some(96));
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("max_conversation_width = 96")
        );
    }

    #[test]
    fn malformed_user_config_is_read_only() {
        let mut state = super::super::tests::test_state();
        let (path, mut st) = settings_state(&mut state, "vim_composer = [oops\n");
        assert!(st.load_error.is_some());
        select(&mut st, "vim_composer");
        state.cycle_selected_setting(&mut st, true);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "vim_composer = [oops\n"
        );
        assert!(st.status.as_ref().is_some_and(|(_, err)| *err));
    }

    #[test]
    fn project_and_cli_overrides_are_reported_not_silently_edited() {
        let mut state = super::super::tests::test_state();
        let proj = EntropyConfig::project_path(&state.workspace_root);
        std::fs::create_dir_all(proj.parent().unwrap()).unwrap();
        std::fs::write(&proj, "show_thinking = true\n").unwrap();
        state.config.show_thinking = Some(true);
        state.show_thinking = true;
        state.cli_overrides.sandbox = Some(entropy::SandboxMode::Off);
        let (path, mut st) = settings_state(&mut state, "");
        let idx = select(&mut st, "show_thinking");
        assert_eq!(st.rows[idx].source, SettingSource::Project);
        let sandbox_idx = SETTINGS.iter().position(|d| d.key == "sandbox").unwrap();
        assert_eq!(st.rows[sandbox_idx].source, SettingSource::Cli);

        state.cycle_selected_setting(&mut st, true);
        // Written to the user config only; the project file is untouched and still wins.
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("show_thinking = false")
        );
        assert_eq!(
            std::fs::read_to_string(&proj).unwrap(),
            "show_thinking = true\n"
        );
        let (msg, _) = st.status.clone().unwrap();
        assert!(msg.contains(".entropy/config.toml"), "{msg}");
    }

    #[test]
    fn keys_search_toggle_reset_and_render_settings_overlay() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let press = |state: &mut AppState, code: KeyCode, mods: KeyModifiers| {
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
            crate::input::handle_key_event(state, KeyEvent::new(code, mods), &tx)
        };
        let mut state = super::super::tests::test_state();
        let path = state.workspace_root.join("keys-config.toml");
        std::fs::write(&path, "# keep me\n").unwrap();
        state.open_settings_overlay_at(Some(path.clone()));

        for ch in "vim".chars() {
            press(&mut state, KeyCode::Char(ch), KeyModifiers::NONE);
        }
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 36)).unwrap();
        term.draw(|f| crate::ui::draw(f, &state)).unwrap();
        let screen: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(screen.contains("Settings"), "{screen}");
        assert!(screen.contains("Vim composer"), "{screen}");
        assert!(
            screen.contains("vim_composer"),
            "detail pane shows key path"
        );
        assert!(screen.contains("Ctrl+E $EDITOR"), "footer hints");

        // With a search active, Space is part of the query and never edits the setting.
        press(&mut state, KeyCode::Char(' '), KeyModifiers::NONE);
        assert!(!state.vim_composer_enabled);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "# keep me\n");
        let Some(Overlay::Settings(st)) = state.overlay.as_ref() else {
            panic!("settings overlay should stay open");
        };
        assert_eq!(st.filter, "vim ");

        // Enter toggles and persists, keeping the file's comment.
        press(&mut state, KeyCode::Enter, KeyModifiers::NONE);
        assert!(state.vim_composer_enabled);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(
            raw.starts_with("# keep me\n") && raw.contains("vim_composer = true"),
            "{raw}"
        );

        // Delete resets (removes the key) and the default applies again.
        press(&mut state, KeyCode::Delete, KeyModifiers::NONE);
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("vim_composer")
        );
        assert!(!state.vim_composer_enabled);

        // Esc clears the search first, then closes; Ctrl+E hands off to $EDITOR.
        press(&mut state, KeyCode::Esc, KeyModifiers::NONE);
        let Some(Overlay::Settings(st)) = state.overlay.as_ref() else {
            panic!("Esc with a filter should only clear it");
        };
        assert!(st.filter.is_empty());
        let eff = press(&mut state, KeyCode::Char('e'), KeyModifiers::CONTROL);
        assert!(matches!(eff, crate::input::LoopEffect::EditConfig));
        assert!(state.overlay.is_none());
    }
}
