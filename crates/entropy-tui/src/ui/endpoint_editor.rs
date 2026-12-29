//! Interactive in-TUI Custom API Endpoint creator & editor (`/provider` -> `+ Add custom endpoint…`
//! / `Ctrl+A` / `Ctrl+E`, `/provider add`, `/provider edit`).
//!
//! Saves custom local, LAN, or cloud endpoints directly as `[profiles.<name>]` in private
//! `~/.config/entropy/config.toml` (`0600`) so they work seamlessly with `/provider`, `--profile`,
//! `.entropy/config.toml` pinning, `[modes]`, `[subagent]`, and `[oracle]`.

use std::collections::BTreeMap;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use entropy::{
    ProfileConfig, ProviderPreset, WireProtocol, endpoint_url, find_provider_by_url,
    find_provider_preset, format_headers_spec, parse_headers_spec, suggest_profile_name_from_url,
    validate_and_normalize_endpoint_url, validate_profile_name,
};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Paragraph, Wrap};
use unicode_segmentation::UnicodeSegmentation as _;
use unicode_width::UnicodeWidthStr as _;

use super::format::{sanitize_terminal_text, truncate_display};
use super::{
    c_accent, c_accent_alt, c_border_focus, c_err, c_muted, c_ok, c_surface_bg, c_surface_fg,
    c_user_bg, c_user_fg, c_warn,
};

fn surface_style() -> Style {
    Style::default().bg(c_surface_bg()).fg(c_surface_fg())
}
use crate::connect::Connection;
use crate::state::parse_context_window_arg;

/// Authentication mode for a custom API endpoint profile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EndpointAuthMode {
    /// No API key (typical for local / LAN servers like llama-server, vLLM, Ollama, LM Studio).
    #[default]
    None,
    /// Read API key from an environment variable (`api_key_env` in `config.toml`; safe to commit).
    EnvVar,
    /// Store API key directly in private global `~/.config/entropy/config.toml` (`0600`).
    ApiKey,
}

impl EndpointAuthMode {
    pub const ALL: &'static [Self] = &[Self::None, Self::EnvVar, Self::ApiKey];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None (local / keyless)",
            Self::EnvVar => "Env var",
            Self::ApiKey => "API key (0600)",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::None => Self::EnvVar,
            Self::EnvVar => Self::ApiKey,
            Self::ApiKey => Self::None,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::None => Self::ApiKey,
            Self::EnvVar => Self::None,
            Self::ApiKey => Self::EnvVar,
        }
    }
}

/// Focused field inside [`CustomEndpointEditor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EndpointField {
    #[default]
    Name,
    BaseUrl,
    Wire,
    AuthMode,
    AuthValue,
    Model,
    ContextWindow,
    Headers,
}

impl EndpointField {
    fn all_for(auth_mode: EndpointAuthMode) -> &'static [Self] {
        match auth_mode {
            EndpointAuthMode::None => &[
                Self::Name,
                Self::BaseUrl,
                Self::Wire,
                Self::AuthMode,
                Self::Model,
                Self::ContextWindow,
                Self::Headers,
            ],
            EndpointAuthMode::EnvVar | EndpointAuthMode::ApiKey => &[
                Self::Name,
                Self::BaseUrl,
                Self::Wire,
                Self::AuthMode,
                Self::AuthValue,
                Self::Model,
                Self::ContextWindow,
                Self::Headers,
            ],
        }
    }

    fn next(self, auth_mode: EndpointAuthMode) -> Self {
        let fields = Self::all_for(auth_mode);
        let idx = fields.iter().position(|&f| f == self).unwrap_or(0);
        fields[(idx + 1) % fields.len()]
    }

    fn prev(self, auth_mode: EndpointAuthMode) -> Self {
        let fields = Self::all_for(auth_mode);
        let idx = fields.iter().position(|&f| f == self).unwrap_or(0);
        fields[(idx + fields.len() - 1) % fields.len()]
    }
}

/// Live connection-test status displayed inside the Custom Endpoint Editor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum EndpointProbeState {
    #[default]
    Idle,
    Probing {
        seq: u64,
    },
    Ok {
        model_count: usize,
        sample_models: Vec<String>,
        detected_context: Option<u64>,
    },
    Err(String),
}

/// Parameters for an async `/models` connection test initiated by `Ctrl+T`.
#[derive(Clone)]
pub struct EndpointProbeRequest {
    pub base_url: String,
    pub wire: WireProtocol,
    pub api_key: String,
    pub headers: BTreeMap<String, String>,
}

impl std::fmt::Debug for EndpointProbeRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let header_keys: Vec<&String> = self.headers.keys().collect();
        f.debug_struct("EndpointProbeRequest")
            .field("base_url", &self.base_url)
            .field("wire", &self.wire)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    ""
                } else {
                    "[REDACTED]"
                },
            )
            .field("header_keys", &header_keys)
            .finish()
    }
}

/// Action returned from [`CustomEndpointEditor::handle_key`] to the top-level input router.
#[derive(Debug)]
pub enum EndpointEditorOutcome {
    Continue,
    Cancel {
        return_to_picker: bool,
    },
    TestConnection(EndpointProbeRequest),
    Save {
        original_name: Option<String>,
        name: String,
        profile: Box<ProfileConfig>,
    },
}

/// Full interactive state for adding or editing a custom API endpoint (`[profiles.<name>]`).
#[derive(Clone)]
pub struct CustomEndpointEditor {
    /// Original profile key when editing an existing `[profiles.<name>]`, or `None` when creating.
    pub original_name: Option<String>,
    /// Original `ProfileConfig` preserved so advanced TOML fields (`temperature`, `extra_body`,
    /// `reasoning_effort`, `stream_idle_timeout_secs`, etc.) are never dropped on edit.
    pub original_profile: Option<ProfileConfig>,
    /// Existing profile names used for unique name auto-suggestion and collision checks.
    pub existing_names: Vec<String>,
    /// When `true`, `Esc` returns to the `/provider` list; when `false`, `Esc` closes the modal.
    pub return_to_picker: bool,
    /// True when editing a profile defined only in `.entropy/config.toml` (saving writes to global config).
    pub project_only_notice: bool,

    pub name: String,
    pub base_url: String,
    pub wire: WireProtocol,
    pub wire_manually_set: bool,
    pub auth_mode: EndpointAuthMode,
    pub auth_value: String,
    pub model: String,
    pub context_window: String,
    pub headers: String,
    pub reveal_secrets: bool,
    pub active_field: EndpointField,
    pub probe: EndpointProbeState,
    pub error: Option<String>,
}

impl std::fmt::Debug for CustomEndpointEditor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let auth_dbg = match self.auth_mode {
            EndpointAuthMode::ApiKey if !self.auth_value.is_empty() => "[REDACTED]",
            _ => self.auth_value.as_str(),
        };
        let headers_dbg = if self.headers.trim().is_empty() {
            ""
        } else {
            "[HEADERS_SET]"
        };
        f.debug_struct("CustomEndpointEditor")
            .field("original_name", &self.original_name)
            .field("name", &self.name)
            .field("base_url", &self.base_url)
            .field("wire", &self.wire)
            .field("auth_mode", &self.auth_mode)
            .field("auth_value", &auth_dbg)
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("headers", &headers_dbg)
            .field("reveal_secrets", &self.reveal_secrets)
            .field("active_field", &self.active_field)
            .field("probe", &self.probe)
            .field("error", &self.error)
            .finish()
    }
}

impl CustomEndpointEditor {
    /// Creates an empty form for adding a new custom local or remote API endpoint.
    pub fn new_empty(existing_names: Vec<String>, return_to_picker: bool) -> Self {
        Self {
            original_name: None,
            original_profile: None,
            existing_names,
            return_to_picker,
            project_only_notice: false,
            name: String::new(),
            base_url: String::new(),
            wire: WireProtocol::OpenAiCompletions,
            wire_manually_set: false,
            auth_mode: EndpointAuthMode::None,
            auth_value: String::new(),
            model: String::new(),
            context_window: String::new(),
            headers: String::new(),
            reveal_secrets: false,
            active_field: EndpointField::Name,
            probe: EndpointProbeState::Idle,
            error: None,
        }
    }

    /// Creates a new form pre-populated with a URL (e.g. from `/provider add <url>`).
    pub fn new_with_url(
        raw_url: &str,
        existing_names: Vec<String>,
        return_to_picker: bool,
    ) -> Self {
        let mut ed = Self::new_empty(existing_names.clone(), return_to_picker);
        ed.base_url = raw_url.trim().to_string();
        ed.name = suggest_profile_name_from_url(raw_url, &existing_names);
        ed.auto_infer_wire_from_url();
        ed.active_field = EndpointField::Name;
        ed
    }

    /// Opens an existing `[profiles.<name>]` for editing (preserving advanced TOML fields).
    pub fn from_profile(
        name: &str,
        prof: &ProfileConfig,
        existing_names: Vec<String>,
        project_only_notice: bool,
        return_to_picker: bool,
    ) -> Self {
        let preset = prof.provider.as_deref().and_then(find_provider_preset);
        let base_url = prof
            .base_url
            .clone()
            .or_else(|| preset.map(|p| p.base_url.to_string()))
            .unwrap_or_default();
        let wire = prof.effective_wire();
        let (auth_mode, auth_value) = if let Some(key) = prof
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            (EndpointAuthMode::ApiKey, key.to_string())
        } else if let Some(env) = prof
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            (EndpointAuthMode::EnvVar, env.to_string())
        } else if let Some(env) = preset.and_then(|p| p.api_key_env) {
            (EndpointAuthMode::EnvVar, env.to_string())
        } else {
            (EndpointAuthMode::None, String::new())
        };
        let context_window = prof
            .context_window
            .map(format_context_window_input)
            .unwrap_or_default();
        let headers = format_headers_spec(&prof.headers);

        Self {
            original_name: Some(name.to_string()),
            original_profile: Some(prof.clone()),
            existing_names,
            return_to_picker,
            project_only_notice,
            name: name.to_string(),
            base_url,
            wire,
            wire_manually_set: prof.wire.is_some(),
            auth_mode,
            auth_value,
            model: prof.model.clone().unwrap_or_default(),
            context_window,
            headers,
            reveal_secrets: false,
            active_field: EndpointField::BaseUrl,
            probe: EndpointProbeState::Idle,
            error: None,
        }
    }

    /// Forks a built-in provider preset into a customizable new endpoint profile.
    pub fn from_preset(
        preset: &ProviderPreset,
        existing_names: Vec<String>,
        return_to_picker: bool,
    ) -> Self {
        let mut ed = Self::new_empty(existing_names.clone(), return_to_picker);
        ed.name = suggest_profile_name_from_url(preset.base_url, &existing_names);
        ed.base_url = preset.base_url.to_string();
        ed.wire = preset.wire;
        ed.wire_manually_set = preset.wire != WireProtocol::OpenAiCompletions;
        if let Some(env) = preset.api_key_env {
            ed.auth_mode = EndpointAuthMode::EnvVar;
            ed.auth_value = env.to_string();
        }
        ed.model = preset.default_model.unwrap_or_default().to_string();
        ed.active_field = EndpointField::Name;
        ed
    }

    /// Pre-populates a new custom profile from the currently active non-profile connection
    /// (e.g. after `/connect <url>` or `--url`).
    pub fn from_connection(
        conn: &Connection,
        existing_names: Vec<String>,
        return_to_picker: bool,
    ) -> Self {
        let mut ed = Self::new_empty(existing_names.clone(), return_to_picker);
        if !conn.base_url.trim().is_empty() {
            ed.base_url = conn.base_url.clone();
            ed.name = suggest_profile_name_from_url(&conn.base_url, &existing_names);
        }
        ed.wire = conn.wire;
        ed.wire_manually_set = conn.wire != WireProtocol::OpenAiCompletions;
        if let Some(env) = conn
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            ed.auth_mode = EndpointAuthMode::EnvVar;
            ed.auth_value = env.to_string();
        } else if !conn.api_key.trim().is_empty() {
            ed.auth_mode = EndpointAuthMode::ApiKey;
            ed.auth_value = conn.api_key.clone();
        }
        ed.model = conn.model.clone();
        if conn.is_context_window_overridden() {
            ed.context_window = format_context_window_input(conn.context_window);
        }
        ed.headers = format_headers_spec(&conn.request_overrides.headers);
        ed.active_field = EndpointField::Name;
        ed
    }

    /// Returns the effective profile name (either typed by the user or auto-suggested from URL).
    pub fn effective_name(&self) -> String {
        let trimmed = self.name.trim();
        if !trimmed.is_empty() {
            trimmed.to_string()
        } else if !self.base_url.trim().is_empty() {
            suggest_profile_name_from_url(&self.base_url, &self.existing_names)
        } else {
            String::new()
        }
    }

    /// Auto-infers wire protocol from `base_url` unless the user explicitly changed it.
    fn auto_infer_wire_from_url(&mut self) {
        if self.wire_manually_set {
            return;
        }
        if let Ok(norm) = validate_and_normalize_endpoint_url(&self.base_url) {
            if let Some(explicit) = WireProtocol::explicit_from_endpoint_url(&norm) {
                self.wire = explicit;
            } else if let Some(preset) = find_provider_by_url(&norm) {
                self.wire = preset.wire;
            } else {
                self.wire = WireProtocol::OpenAiCompletions;
            }
        }
    }

    /// Builds a validated [`EndpointProbeRequest`] from the current form fields.
    pub fn build_probe_request(&self) -> Result<EndpointProbeRequest, String> {
        let base_url = validate_and_normalize_endpoint_url(&self.base_url)?;
        let headers = parse_headers_spec(&self.headers)?;
        let api_key = match self.auth_mode {
            EndpointAuthMode::None => String::new(),
            EndpointAuthMode::EnvVar => {
                let env_name = validate_env_var_name(&self.auth_value)?;
                std::env::var(&env_name)
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| {
                        format!(
                            "Environment variable `{env_name}` is not set in this shell — export it or switch Auth to API key."
                        )
                    })?
            }
            EndpointAuthMode::ApiKey => {
                let k = self.auth_value.trim();
                if k.is_empty() {
                    return Err("Enter an API key or switch Auth to None / Env var.".into());
                }
                k.to_string()
            }
        };
        Ok(EndpointProbeRequest {
            base_url,
            wire: self.wire,
            api_key,
            headers,
        })
    }

    /// Validates all form fields and constructs `(profile_name, ProfileConfig)`.
    pub fn build_profile(&self) -> Result<(String, ProfileConfig), String> {
        let base_url = validate_and_normalize_endpoint_url(&self.base_url)?;
        let raw_name = self.effective_name();
        let name = validate_profile_name(&raw_name)?;

        let is_rename_collision = self
            .original_name
            .as_deref()
            .is_none_or(|orig| orig != name)
            && self.existing_names.iter().any(|existing| existing == &name);
        if is_rename_collision {
            return Err(format!(
                "Profile `{name}` already exists — choose a different name or edit it with Ctrl+E."
            ));
        }

        let headers = parse_headers_spec(&self.headers)?;

        let context_window = if self.context_window.trim().is_empty() {
            None
        } else {
            let parsed = parse_context_window_arg(&self.context_window).ok_or_else(|| {
                format!(
                    "Invalid context window `{}` (examples: `32k`, `128k`, `1m`, `65536`).",
                    self.context_window.trim()
                )
            })?;
            Some(parsed)
        };

        let (api_key, api_key_env) = match self.auth_mode {
            EndpointAuthMode::None => (None, None),
            EndpointAuthMode::EnvVar => {
                let env_name = validate_env_var_name(&self.auth_value)?;
                (None, Some(env_name))
            }
            EndpointAuthMode::ApiKey => {
                let key = self.auth_value.trim();
                if key.is_empty() {
                    return Err(
                        "API key cannot be empty (switch Auth to None or Env var if keyless)."
                            .into(),
                    );
                }
                (Some(key.to_string()), None)
            }
        };

        // Preserve untouched advanced fields when editing an existing profile.
        let mut prof = self.original_profile.clone().unwrap_or_default();
        // Custom endpoints are keyed by explicit `base_url`; clear any old `provider` preset or
        // external CLI harness fields so changing to an HTTP URL never silently keeps running the
        // old harness or pulling in a preset's default env var / model.
        prof.provider = None;
        prof.harness = None;
        prof.command = None;
        prof.args.clear();
        prof.env.clear();
        prof.wire = ProfileConfig::wire_override_for_target(self.wire, None, Some(&base_url));
        prof.base_url = Some(base_url);
        prof.api_key = api_key;
        prof.api_key_env = api_key_env;
        let model_trimmed = self.model.trim();
        prof.model = (!model_trimmed.is_empty()).then(|| model_trimmed.to_string());
        prof.context_window = context_window;
        prof.headers = headers;

        Ok((name, prof))
    }

    /// Updates probe status when an async connection test finishes.
    pub fn apply_probe_result(
        &mut self,
        seq: u64,
        result: Result<(Vec<String>, Option<u64>), String>,
    ) {
        if !matches!(self.probe, EndpointProbeState::Probing { seq: s } if s == seq) {
            return;
        }
        match result {
            Ok((models, detected_ctx)) => {
                let model_count = models.len();
                let sample_models: Vec<String> = models.into_iter().take(3).collect();
                self.probe = EndpointProbeState::Ok {
                    model_count,
                    sample_models,
                    detected_context: detected_ctx,
                };
                self.error = None;
            }
            Err(err) => {
                self.probe = EndpointProbeState::Err(err);
            }
        }
    }

    /// Handles a bracketed paste event while the endpoint editor is active.
    pub fn handle_paste(&mut self, pasted: &str) -> bool {
        let active = self.active_field;
        let to_insert = match active {
            EndpointField::Headers => pasted
                .lines()
                .map(|l| sanitize_terminal_text(l).trim().to_string())
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join("; "),
            _ => sanitize_terminal_text(pasted)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect(),
        };
        if to_insert.is_empty() {
            return false;
        }
        let Some(field_buf) = self.active_text_buf_mut() else {
            return false;
        };
        if active == EndpointField::Headers && !field_buf.trim().is_empty() {
            if !field_buf.trim_end().ends_with(';') {
                field_buf.push_str("; ");
            } else if !field_buf.ends_with(' ') {
                field_buf.push(' ');
            }
        }
        field_buf.push_str(&to_insert);
        self.on_field_mutated();
        true
    }

    /// Handles a single key event inside the Custom Endpoint Editor.
    pub fn handle_key(&mut self, key: KeyEvent) -> EndpointEditorOutcome {
        let windows_altgr =
            cfg!(windows) && key.modifiers.contains(KeyModifiers::CONTROL | KeyModifiers::ALT);
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL) && !windows_altgr;
        let text_mods =
            !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) || windows_altgr;

        if key.code == KeyCode::Esc {
            return EndpointEditorOutcome::Cancel {
                return_to_picker: self.return_to_picker,
            };
        }

        if ctrl {
            match key.code {
                KeyCode::Char('s') => return self.try_save(),
                KeyCode::Char('t') => match self.build_probe_request() {
                    Ok(req) => {
                        self.error = None;
                        return EndpointEditorOutcome::TestConnection(req);
                    }
                    Err(err) => {
                        self.error = Some(err);
                        return EndpointEditorOutcome::Continue;
                    }
                },
                KeyCode::Char('r') => {
                    self.reveal_secrets = !self.reveal_secrets;
                    return EndpointEditorOutcome::Continue;
                }
                KeyCode::Char('u') => {
                    if let Some(buf) = self.active_text_buf_mut() {
                        buf.clear();
                        self.on_field_mutated();
                    }
                    return EndpointEditorOutcome::Continue;
                }
                KeyCode::Char('w') => {
                    if let Some(buf) = self.active_text_buf_mut() {
                        pop_word(buf);
                        self.on_field_mutated();
                    }
                    return EndpointEditorOutcome::Continue;
                }
                KeyCode::Char('p') => {
                    self.active_field = self.active_field.prev(self.auth_mode);
                    return EndpointEditorOutcome::Continue;
                }
                KeyCode::Char('n') => {
                    self.active_field = self.active_field.next(self.auth_mode);
                    return EndpointEditorOutcome::Continue;
                }
                _ => return EndpointEditorOutcome::Continue,
            }
        }

        match key.code {
            KeyCode::Tab | KeyCode::Down => {
                self.active_field = self.active_field.next(self.auth_mode);
            }
            KeyCode::BackTab | KeyCode::Up => {
                self.active_field = self.active_field.prev(self.auth_mode);
            }
            KeyCode::Left => match self.active_field {
                EndpointField::Wire => {
                    self.wire = self.wire.prev();
                    self.wire_manually_set = true;
                    self.reset_probe();
                }
                EndpointField::AuthMode => {
                    self.cycle_auth_mode(false);
                }
                _ => {}
            },
            KeyCode::Right => match self.active_field {
                EndpointField::Wire => {
                    self.wire = self.wire.next();
                    self.wire_manually_set = true;
                    self.reset_probe();
                }
                EndpointField::AuthMode => {
                    self.cycle_auth_mode(true);
                }
                _ => {}
            },
            KeyCode::Char(' ')
                if text_mods
                    && matches!(self.active_field, EndpointField::Wire | EndpointField::AuthMode) =>
            {
                match self.active_field {
                    EndpointField::Wire => {
                        self.wire = self.wire.next();
                        self.wire_manually_set = true;
                        self.reset_probe();
                    }
                    EndpointField::AuthMode => {
                        self.cycle_auth_mode(true);
                    }
                    _ => {}
                }
            }
            KeyCode::Backspace => {
                if let Some(buf) = self.active_text_buf_mut() {
                    pop_grapheme(buf);
                    self.on_field_mutated();
                }
            }
            KeyCode::Enter => {
                // If Base URL isn't filled yet and user hits Enter on Name, advance to Base URL.
                if self.active_field == EndpointField::Name && self.base_url.trim().is_empty() {
                    self.active_field = EndpointField::BaseUrl;
                    return EndpointEditorOutcome::Continue;
                }
                // On AuthMode when switched to EnvVar/ApiKey with empty value, advance to AuthValue.
                if self.active_field == EndpointField::AuthMode
                    && self.auth_mode != EndpointAuthMode::None
                    && self.auth_value.trim().is_empty()
                {
                    self.active_field = EndpointField::AuthValue;
                    return EndpointEditorOutcome::Continue;
                }
                return self.try_save();
            }
            KeyCode::Char(ch) if text_mods => {
                let allow_space = self.active_field == EndpointField::Headers;
                if ch.is_control() || (!allow_space && ch.is_whitespace()) {
                    return EndpointEditorOutcome::Continue;
                }
                if let Some(buf) = self.active_text_buf_mut() {
                    buf.push(ch);
                    self.on_field_mutated();
                }
            }
            _ => {}
        }
        EndpointEditorOutcome::Continue
    }

    fn try_save(&mut self) -> EndpointEditorOutcome {
        match self.build_profile() {
            Ok((name, profile)) => {
                self.error = None;
                EndpointEditorOutcome::Save {
                    original_name: self.original_name.clone(),
                    name,
                    profile: Box::new(profile),
                }
            }
            Err(err) => {
                self.error = Some(err);
                EndpointEditorOutcome::Continue
            }
        }
    }

    fn cycle_auth_mode(&mut self, forward: bool) {
        let prev = self.auth_mode;
        self.auth_mode = if forward {
            self.auth_mode.next()
        } else {
            self.auth_mode.prev()
        };
        if prev != self.auth_mode {
            // Never carry a plaintext API key into an env-var name field or vice versa.
            self.auth_value.clear();
            self.reset_probe();
        }
        self.error = None;
    }

    fn active_text_buf_mut(&mut self) -> Option<&mut String> {
        match self.active_field {
            EndpointField::Name => Some(&mut self.name),
            EndpointField::BaseUrl => Some(&mut self.base_url),
            EndpointField::AuthValue if self.auth_mode != EndpointAuthMode::None => {
                Some(&mut self.auth_value)
            }
            EndpointField::Model => Some(&mut self.model),
            EndpointField::ContextWindow => Some(&mut self.context_window),
            EndpointField::Headers => Some(&mut self.headers),
            _ => None,
        }
    }

    fn on_field_mutated(&mut self) {
        self.error = None;
        if self.active_field == EndpointField::BaseUrl {
            self.auto_infer_wire_from_url();
        }
        if matches!(
            self.active_field,
            EndpointField::BaseUrl | EndpointField::AuthValue | EndpointField::Headers
        ) {
            self.reset_probe();
        }
    }

    fn reset_probe(&mut self) {
        self.probe = EndpointProbeState::Idle;
    }
}

/// Renders the Custom API Endpoint Creator / Editor modal inside `popup`.
pub fn draw_endpoint_editor(frame: &mut Frame, popup: Rect, editor: &CustomEndpointEditor) {
    let title = if let Some(orig) = editor.original_name.as_deref() {
        format!(" Edit Custom Endpoint · {} ", sanitize_terminal_text(orig))
    } else {
        " Add Custom API Endpoint ".to_string()
    };
    let bottom_hint = if editor.auth_mode == EndpointAuthMode::ApiKey || !editor.headers.is_empty()
    {
        " Tab/↑↓ fields · ←/→ cycle · Ctrl+T test · Ctrl+R show/hide · Enter/Ctrl+S save · Esc back "
    } else {
        " Tab/↑↓ fields · ←/→ cycle · Ctrl+T test · Enter/Ctrl+S save · Esc back "
    };
    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(bottom_hint, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let inner_w = inner.width.saturating_sub(2).max(20) as usize;
    let label_w = 14usize;
    let field_w = inner_w.saturating_sub(label_w + 5).max(14);
    let mut lines: Vec<Line<'static>> = Vec::new();

    if editor.project_only_notice {
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                "Note: defined in .entropy/config.toml; saving writes a personal copy to ~/.config/entropy/config.toml.",
                Style::default().fg(c_warn()),
            ),
        ]));
    }

    // 1. Name
    let auto_name_hint = if editor.name.trim().is_empty() && !editor.base_url.trim().is_empty() {
        format!(
            "auto: {}",
            suggest_profile_name_from_url(&editor.base_url, &editor.existing_names)
        )
    } else {
        "e.g. my-vllm, lan-llama, litellm (blank = auto)".to_string()
    };
    lines.push(render_text_field_row(
        "Name",
        &editor.name,
        &auto_name_hint,
        editor.active_field == EndpointField::Name,
        false,
        label_w,
        field_w,
    ));

    // 2. Base URL + live resolved endpoint preview
    lines.push(render_text_field_row(
        "Base URL",
        &editor.base_url,
        "http://127.0.0.1:8001/v1  or  :8001  or  https://api.example.com/v1",
        editor.active_field == EndpointField::BaseUrl,
        false,
        label_w,
        field_w,
    ));
    let preview_line = if editor.base_url.trim().is_empty() {
        Line::from(vec![
            Span::raw(" ".repeat(label_w + 3)),
            Span::styled(
                "Local, LAN IP, or remote HTTPS URL (shorthand `:8001` or `localhost:8001` works)",
                Style::default().fg(c_muted()),
            ),
        ])
    } else {
        match validate_and_normalize_endpoint_url(&editor.base_url) {
            Ok(norm) => {
                let target = endpoint_url(&norm, editor.wire);
                let locality = if entropy::is_local_url(&norm) {
                    "local"
                } else {
                    "remote"
                };
                let preview = truncate_display(
                    &format!("→ {target} ({locality})"),
                    inner_w.saturating_sub(label_w + 4).max(16),
                );
                Line::from(vec![
                    Span::raw(" ".repeat(label_w + 3)),
                    Span::styled(preview, Style::default().fg(c_ok())),
                ])
            }
            Err(msg) => Line::from(vec![
                Span::raw(" ".repeat(label_w + 3)),
                Span::styled(
                    truncate_display(&msg, inner_w.saturating_sub(label_w + 4).max(16)),
                    Style::default().fg(c_warn()),
                ),
            ]),
        }
    };
    lines.push(preview_line);

    // 3. Wire Protocol selector
    lines.push(render_wire_row(
        editor.wire,
        editor.active_field == EndpointField::Wire,
        label_w,
    ));

    // 4. Auth Mode selector
    lines.push(render_auth_mode_row(
        editor.auth_mode,
        editor.active_field == EndpointField::AuthMode,
        label_w,
    ));

    // 4b. Auth Value (shown only when AuthMode != None)
    match editor.auth_mode {
        EndpointAuthMode::None => {}
        EndpointAuthMode::EnvVar => {
            lines.push(render_text_field_row(
                "Env var",
                &editor.auth_value,
                "e.g. LITELLM_API_KEY",
                editor.active_field == EndpointField::AuthValue,
                false,
                label_w,
                field_w,
            ));
            let trimmed_env = editor.auth_value.trim();
            if !trimmed_env.is_empty() {
                let is_set = std::env::var(trimmed_env)
                    .ok()
                    .is_some_and(|v| !v.trim().is_empty());
                let (badge, color) = if is_set {
                    (format!("✓ `{trimmed_env}` is set in this shell"), c_ok())
                } else {
                    (
                        format!("`{trimmed_env}` not currently exported (you can still save)"),
                        c_warn(),
                    )
                };
                lines.push(Line::from(vec![
                    Span::raw(" ".repeat(label_w + 3)),
                    Span::styled(
                        truncate_display(&badge, inner_w.saturating_sub(label_w + 4).max(16)),
                        Style::default().fg(color),
                    ),
                ]));
            }
        }
        EndpointAuthMode::ApiKey => {
            lines.push(render_text_field_row(
                "API key",
                &editor.auth_value,
                "Paste API key (saved to ~/.config/entropy/config.toml, 0600)",
                editor.active_field == EndpointField::AuthValue,
                !editor.reveal_secrets,
                label_w,
                field_w,
            ));
        }
    }

    // 5. Model (optional)
    lines.push(render_text_field_row(
        "Model",
        &editor.model,
        "Optional — leave blank to auto-detect from /models",
        editor.active_field == EndpointField::Model,
        false,
        label_w,
        field_w,
    ));

    // 6. Context Window (optional)
    lines.push(render_text_field_row(
        "Context",
        &editor.context_window,
        "Optional — e.g. 64k, 128k, 1m (blank = auto-detect)",
        editor.active_field == EndpointField::ContextWindow,
        false,
        label_w,
        field_w,
    ));

    // 7. Custom HTTP Headers (optional)
    let headers_display = if editor.reveal_secrets {
        editor.headers.clone()
    } else {
        mask_auth_headers_display(&editor.headers)
    };
    lines.push(render_text_field_row(
        "Headers",
        &headers_display,
        "Optional — e.g. X-Title: Entropy; OpenAI-Organization: org_...",
        editor.active_field == EndpointField::Headers,
        false,
        label_w,
        field_w,
    ));

    // Live connection test feedback row
    lines.push(Line::default());
    match &editor.probe {
        EndpointProbeState::Idle => {
            lines.push(Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    "Press Ctrl+T to test endpoint & discover models, or Enter / Ctrl+S to save & connect.",
                    Style::default().fg(c_muted()),
                ),
            ]));
        }
        EndpointProbeState::Probing { .. } => {
            lines.push(Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    "⟳ Testing endpoint (/models)…",
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ),
            ]));
        }
        EndpointProbeState::Ok {
            model_count,
            sample_models,
            detected_context,
        } => {
            let mut summary = if *model_count == 0 {
                "✓ Reachable (0 models listed — specify Model manually if needed)".to_string()
            } else {
                let preview = sample_models.join(", ");
                let suffix = if *model_count > sample_models.len() {
                    format!(", +{} more", model_count - sample_models.len())
                } else {
                    String::new()
                };
                format!("✓ Reachable · {model_count} model(s): {preview}{suffix}")
            };
            if let Some(ctx) = detected_context {
                summary.push_str(&format!(" · {}k ctx", ctx / 1_024));
            }
            lines.push(Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    truncate_display(&summary, inner_w),
                    Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
                ),
            ]));
        }
        EndpointProbeState::Err(err) => {
            lines.push(Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    truncate_display(
                        &format!("✗ Test failed: {}", sanitize_terminal_text(err)),
                        inner_w,
                    ),
                    Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
                ),
            ]));
        }
    }

    if let Some(err) = editor.error.as_deref() {
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                truncate_display(&sanitize_terminal_text(err), inner_w),
                Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
            ),
        ]));
    }

    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .style(surface_style()),
        inner,
    );
}

fn render_text_field_row(
    label: &str,
    value: &str,
    placeholder: &str,
    focused: bool,
    masked: bool,
    label_w: usize,
    field_w: usize,
) -> Line<'static> {
    let prefix = if focused { "▸ " } else { "  " };
    let label_style = if focused {
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(c_surface_fg())
    };
    let label_col = format!("{label:<label_w$}");

    let mut spans = vec![
        Span::styled(prefix, Style::default().fg(c_accent())),
        Span::styled(label_col, label_style),
        Span::raw(" "),
    ];

    let bg_style = if focused {
        Style::default().bg(c_user_bg())
    } else {
        surface_style()
    };

    if value.is_empty() {
        let ph = truncate_display(placeholder, field_w.saturating_sub(2));
        let pad = field_w.saturating_sub(ph.width() + usize::from(focused));
        if focused {
            spans.push(Span::styled("▏", Style::default().fg(c_accent()).bg(c_user_bg())));
        }
        spans.push(Span::styled(ph, bg_style.fg(c_muted())));
        if focused && pad > 0 {
            spans.push(Span::styled(" ".repeat(pad), bg_style));
        }
    } else {
        let shown = if masked {
            "•".repeat(value.chars().count().min(field_w.saturating_sub(1)))
        } else {
            tail_fit(&sanitize_terminal_text(value), field_w.saturating_sub(1))
        };
        let pad = field_w.saturating_sub(shown.width() + usize::from(focused));
        let val_style = if focused {
            Style::default()
                .fg(c_user_fg())
                .bg(c_user_bg())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_surface_fg())
        };
        spans.push(Span::styled(shown, val_style));
        if focused {
            spans.push(Span::styled("▏", Style::default().fg(c_accent()).bg(c_user_bg())));
            if pad > 0 {
                spans.push(Span::styled(" ".repeat(pad), bg_style));
            }
        }
    }

    Line::from(spans)
}

fn render_wire_row(active: WireProtocol, focused: bool, label_w: usize) -> Line<'static> {
    let prefix = if focused { "▸ " } else { "  " };
    let label_style = if focused {
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(c_surface_fg())
    };
    let mut spans = vec![
        Span::styled(prefix, Style::default().fg(c_accent())),
        Span::styled(format!("{:<label_w$}", "Wire API"), label_style),
        Span::raw(" "),
    ];
    for (idx, &proto) in WireProtocol::ALL.iter().enumerate() {
        if idx > 0 {
            spans.push(Span::styled("  ", Style::default().fg(c_muted())));
        }
        let selected = proto == active;
        let text = if selected {
            format!("[{}]", proto.label())
        } else {
            proto.label().to_string()
        };
        let style = if selected && focused {
            Style::default()
                .fg(c_user_fg())
                .bg(c_user_bg())
                .add_modifier(Modifier::BOLD)
        } else if selected {
            Style::default()
                .fg(c_accent_alt())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        spans.push(Span::styled(text, style));
    }
    Line::from(spans)
}

fn render_auth_mode_row(active: EndpointAuthMode, focused: bool, label_w: usize) -> Line<'static> {
    let prefix = if focused { "▸ " } else { "  " };
    let label_style = if focused {
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(c_surface_fg())
    };
    let mut spans = vec![
        Span::styled(prefix, Style::default().fg(c_accent())),
        Span::styled(format!("{:<label_w$}", "Auth"), label_style),
        Span::raw(" "),
    ];
    for (idx, &mode) in EndpointAuthMode::ALL.iter().enumerate() {
        if idx > 0 {
            spans.push(Span::styled("  ", Style::default().fg(c_muted())));
        }
        let selected = mode == active;
        let text = if selected {
            format!("[{}]", mode.label())
        } else {
            mode.label().to_string()
        };
        let style = if selected && focused {
            Style::default()
                .fg(c_user_fg())
                .bg(c_user_bg())
                .add_modifier(Modifier::BOLD)
        } else if selected {
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        spans.push(Span::styled(text, style));
    }
    Line::from(spans)
}

fn validate_env_var_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Environment variable name cannot be empty (e.g. `MY_API_KEY`).".into());
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || trimmed.as_bytes()[0].is_ascii_digit()
    {
        return Err(format!(
            "Invalid environment variable name `{trimmed}` (expected e.g. `MY_API_KEY`)."
        ));
    }
    Ok(trimmed.to_string())
}

fn format_context_window_input(tokens: u64) -> String {
    if tokens >= 1_048_576 && tokens.is_multiple_of(1_048_576) {
        format!("{}m", tokens / 1_048_576)
    } else if tokens >= 1_024 && tokens.is_multiple_of(1_024) {
        format!("{}k", tokens / 1_024)
    } else {
        tokens.to_string()
    }
}

/// Masks values of authentication-bearing custom headers in the display buffer unless revealed.
fn mask_auth_headers_display(raw: &str) -> String {
    if raw.trim().is_empty() {
        return String::new();
    }
    let mut out = Vec::new();
    for seg in raw.split(';') {
        if let Some(pos) = seg.find([':', '=']) {
            let delim = seg.as_bytes()[pos] as char;
            let name = &seg[..pos];
            let val = &seg[pos + 1..];
            if entropy::secrets::is_auth_header_name(name.trim()) && !val.trim().is_empty() {
                let dots = "•".repeat(val.trim().chars().count().min(12));
                if delim == ':' {
                    out.push(format!("{name}: {dots}"));
                } else {
                    out.push(format!("{name}={dots}"));
                }
            } else {
                out.push(seg.to_string());
            }
        } else {
            out.push(seg.to_string());
        }
    }
    out.join(";")
}

fn tail_fit(s: &str, max_width: usize) -> String {
    if s.width() <= max_width {
        return s.to_string();
    }
    let budget = max_width.saturating_sub(1);
    let mut rev = Vec::new();
    let mut w = 0usize;
    for g in s.graphemes(true).rev() {
        let gw = g.width();
        if w + gw > budget {
            break;
        }
        w += gw;
        rev.push(g);
    }
    rev.reverse();
    let tail: String = rev.into_iter().collect();
    format!("…{tail}")
}

fn pop_grapheme(buf: &mut String) {
    if let Some((idx, _)) = buf.grapheme_indices(true).next_back() {
        buf.truncate(idx);
    }
}

fn pop_word(buf: &mut String) {
    let is_sep = |ch: char| ch.is_whitespace() || matches!(ch, '/' | ':' | ';' | '-');
    while let Some(ch) = buf.chars().next_back() {
        if !is_sep(ch) {
            break;
        }
        pop_grapheme(buf);
    }
    while let Some(ch) = buf.chars().next_back() {
        if is_sep(ch) {
            break;
        }
        pop_grapheme(buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_auth_headers_display_masks_both_colon_and_equals_delimiters() {
        let masked = mask_auth_headers_display(
            "Authorization=Bearer sk-secret-123; X-Custom=visible; x-api-key: sk-999",
        );
        assert!(!masked.contains("sk-secret-123"), "{masked}");
        assert!(!masked.contains("sk-999"), "{masked}");
        assert!(masked.contains("Authorization=••••••••••••"), "{masked}");
        assert!(masked.contains("X-Custom=visible"), "{masked}");
        assert!(masked.contains("x-api-key: ••••••"), "{masked}");
    }
}
