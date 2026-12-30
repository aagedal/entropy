//! Descriptor table for commonly changed **scalar** settings (the TUI `/settings` overlay).
//!
//! [`SETTINGS`] is the single source of truth for each setting's TOML key path, label, value
//! type / allowed values, default, description, whether it applies live or needs a restart, and
//! whether it is security-sensitive in a project `.entropy/config.toml` (withheld until the
//! workspace is trusted). A unit test checks every entry against `docs/config.schema.json` so the
//! table cannot silently drift from the schema.
//!
//! Edits are persisted with [`write_user_setting`], which goes through
//! [`EntropyConfig::edit_file`] so comments and formatting in the user's `config.toml` survive.

use std::path::Path;

use anyhow::Context;

use super::EntropyConfig;

/// Value type and constraints of a [`SettingDescriptor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingKind {
    /// `true` / `false` (toggled inline).
    Bool,
    /// One of a fixed set of string values (cycled inline).
    Enum(&'static [&'static str]),
    /// Non-negative integer in `min..=max` (edited via inline input).
    Int { min: u64, max: u64 },
    /// Short free-form string with optional suggested presets (cycled inline or typed).
    Text { presets: &'static [&'static str] },
}

impl SettingKind {
    /// Short human-readable type summary (e.g. `"bool"`, `"commands | everything | never"`).
    pub fn summary(&self) -> String {
        match self {
            Self::Bool => "on | off".into(),
            Self::Enum(values) => values.join(" | "),
            Self::Int { min, max } => format!("integer {min}..={max}"),
            Self::Text { presets: [] } => "text".into(),
            Self::Text { presets } => format!("{} | <custom>", presets.join(" | ")),
        }
    }
}

/// When an edited setting takes effect in a running session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingApply {
    /// Applied immediately via config hot-reload (UI settings instantly, turn settings on the next turn).
    Live,
    /// Only read at startup; takes effect after restarting Entropy.
    Restart,
}

/// One commonly changed scalar setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingDescriptor {
    /// Dotted TOML key path (e.g. `"approvals"` or `"web_search.enabled"`).
    pub key: &'static str,
    /// Short human label.
    pub label: &'static str,
    /// Display grouping (e.g. `"Safety"`, `"Model"`, `"Interface"`).
    pub category: &'static str,
    pub kind: SettingKind,
    /// Display string of the built-in default used when the key is unset.
    pub default: &'static str,
    pub description: &'static str,
    pub apply: SettingApply,
    /// Security-sensitive in project `.entropy/config.toml` (withheld until `/trust`).
    pub sensitive: bool,
    /// Extra search aliases (related slash commands, synonyms).
    pub keywords: &'static str,
}

impl SettingDescriptor {
    /// Looks up this setting's raw value inside a parsed TOML table.
    pub fn lookup<'a>(&self, table: &'a toml::Table) -> Option<&'a toml::Value> {
        lookup_toml_path(table, self.key)
    }

    /// Typed value of this setting inside `table`, if present and of the right TOML type.
    pub fn value_in(&self, table: &toml::Table) -> Option<SettingValue> {
        self.lookup(table).and_then(SettingValue::from_toml)
    }

    /// Canonical form of a raw file value as the typed config reads it (e.g. `"x-high"` →
    /// `"xhigh"`, provider `"ddg"` → `"duckduckgo"`), so values from hand-edited files compare
    /// equal to the re-serialized effective config. Values the typed config rejects are kept.
    pub fn normalize(&self, value: SettingValue) -> SettingValue {
        EntropyConfig::default()
            .with_setting(self.key, Some(&value))
            .ok()
            .and_then(|cfg| cfg.to_toml_table().ok())
            .and_then(|t| self.value_in(&t))
            .unwrap_or(value)
    }

    /// Typed built-in default (`None` when the default is "unset", e.g. `post_edit_check`).
    pub fn default_value(&self) -> Option<SettingValue> {
        self.parse_input(self.default).ok()
    }

    /// Validates and parses user-typed input for this setting.
    pub fn parse_input(&self, raw: &str) -> Result<SettingValue, String> {
        let trimmed = raw.trim();
        match self.kind {
            SettingKind::Bool => match trimmed.to_ascii_lowercase().as_str() {
                "true" | "on" | "yes" | "1" | "enable" | "enabled" => Ok(SettingValue::Bool(true)),
                "false" | "off" | "no" | "0" | "disable" | "disabled" => {
                    Ok(SettingValue::Bool(false))
                }
                _ => Err(format!("`{trimmed}` is not on/off")),
            },
            SettingKind::Enum(values) => values
                .iter()
                .find(|v| v.eq_ignore_ascii_case(trimmed))
                .map(|v| SettingValue::Str((*v).to_string()))
                .ok_or_else(|| format!("expected one of: {}", values.join(", "))),
            SettingKind::Int { min, max } => {
                let n: u64 = trimmed
                    .parse()
                    .map_err(|_| format!("`{trimmed}` is not a whole number"))?;
                if n < min || n > max {
                    return Err(format!("must be between {min} and {max}"));
                }
                i64::try_from(n)
                    .map(SettingValue::Int)
                    .map_err(|_| "number too large".to_string())
            }
            SettingKind::Text { .. } => {
                if trimmed.is_empty() {
                    Err("value cannot be empty (use reset to unset)".into())
                } else if trimmed.chars().any(char::is_control) {
                    Err("value cannot contain control characters".into())
                } else {
                    Ok(SettingValue::Str(trimmed.to_string()))
                }
            }
        }
    }

    /// Checks that `value` has the right type and satisfies this setting's constraints.
    pub fn validate(&self, value: &SettingValue) -> Result<(), String> {
        let ok_type = matches!(
            (self.kind, value),
            (SettingKind::Bool, SettingValue::Bool(_))
                | (SettingKind::Int { .. }, SettingValue::Int(_))
                | (
                    SettingKind::Enum(_) | SettingKind::Text { .. },
                    SettingValue::Str(_)
                )
        );
        if !ok_type {
            return Err(format!("expected {}", self.kind.summary()));
        }
        self.parse_input(&value.display()).map(|_| ())
    }

    /// Next value when toggling / cycling inline from `current` (`None` for integers and
    /// preset-less text, which need typed input).
    pub fn cycle(&self, current: Option<&SettingValue>, forward: bool) -> Option<SettingValue> {
        let current = current.cloned().or_else(|| self.default_value());
        match self.kind {
            SettingKind::Bool => {
                let on = matches!(current, Some(SettingValue::Bool(true)));
                Some(SettingValue::Bool(!on))
            }
            SettingKind::Enum(values) | SettingKind::Text { presets: values } => {
                if values.is_empty() {
                    return None;
                }
                let cur = current.as_ref().map(SettingValue::display);
                let idx = cur
                    .as_deref()
                    .and_then(|c| values.iter().position(|v| v.eq_ignore_ascii_case(c)));
                let next = match (idx, forward) {
                    (Some(i), true) => (i + 1) % values.len(),
                    (Some(i), false) => (i + values.len() - 1) % values.len(),
                    (None, true) => 0,
                    (None, false) => values.len() - 1,
                };
                Some(SettingValue::Str(values[next].to_string()))
            }
            SettingKind::Int { .. } => None,
        }
    }
}

/// A typed scalar setting value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettingValue {
    Bool(bool),
    Int(i64),
    Str(String),
}

impl SettingValue {
    /// Converts a raw TOML scalar (`None` for tables/arrays/floats/datetimes).
    pub fn from_toml(value: &toml::Value) -> Option<Self> {
        match value {
            toml::Value::Boolean(b) => Some(Self::Bool(*b)),
            toml::Value::Integer(i) => Some(Self::Int(*i)),
            toml::Value::String(s) => Some(Self::Str(s.clone())),
            _ => None,
        }
    }

    pub fn to_toml(&self) -> toml::Value {
        match self {
            Self::Bool(b) => toml::Value::Boolean(*b),
            Self::Int(i) => toml::Value::Integer(*i),
            Self::Str(s) => toml::Value::String(s.clone()),
        }
    }

    /// Display / input form (`on`/`off` for booleans).
    pub fn display(&self) -> String {
        match self {
            Self::Bool(true) => "on".into(),
            Self::Bool(false) => "off".into(),
            Self::Int(i) => i.to_string(),
            Self::Str(s) => s.clone(),
        }
    }

    /// TOML literal form (e.g. `true`, `120`, `"never"`).
    pub fn toml_literal(&self) -> String {
        self.to_toml().to_string()
    }
}

/// Where a setting's effective value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingSource {
    /// Built-in default (unset everywhere).
    Default,
    /// `~/.config/entropy/config.toml`.
    User,
    /// `<workspace>/.entropy/config.toml` (overrides the user config).
    Project,
    /// A command-line flag for this run.
    Cli,
    /// Changed in this session (slash command, mode, or active profile) and not saved.
    Session,
}

impl SettingSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::User => "user",
            Self::Project => "project",
            Self::Cli => "cli",
            Self::Session => "session",
        }
    }
}

/// Resolved effective state of one setting for display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSetting {
    /// Effective value (`None` = built-in default).
    pub value: Option<SettingValue>,
    pub source: SettingSource,
    /// Value saved in the user config, if any.
    pub user: Option<SettingValue>,
    /// Value set in the project config, if any.
    pub project: Option<SettingValue>,
    /// The project config sets this key but it is not applied (withheld until `/trust`).
    pub project_withheld: bool,
}

/// Inputs for [`resolve_setting`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SettingLayers<'a> {
    /// Parsed user config file.
    pub user: Option<&'a toml::Table>,
    /// Parsed project config file.
    pub project: Option<&'a toml::Table>,
    /// The part of the project config that was actually merged: all of it when the workspace is
    /// trusted, only the safe subset while untrusted (`None` = nothing applied).
    pub project_applied: Option<&'a toml::Table>,
    /// Serialized effective merged config (after trust gating and CLI overrides).
    pub effective: Option<&'a toml::Table>,
}

/// Determines a setting's effective value and source from the config layers, an optional CLI
/// override flag, and an optional live session value that may differ from the config.
pub fn resolve_setting(
    desc: &SettingDescriptor,
    layers: SettingLayers<'_>,
    cli_override: bool,
    session: Option<SettingValue>,
) -> ResolvedSetting {
    // Raw file spellings are normalized through the typed config so aliases compare equal to
    // the re-serialized effective value.
    let user = layers
        .user
        .and_then(|t| desc.value_in(t))
        .map(|v| desc.normalize(v));
    let project = layers
        .project
        .and_then(|t| desc.value_in(t))
        .map(|v| desc.normalize(v));
    let config_value = layers.effective.and_then(|t| desc.value_in(t));
    // Trust decides whether the project value was merged, not whether it happens to equal the
    // effective value (an untrusted value equal to the user's must still read as withheld).
    let project_merged = project.is_some()
        && layers
            .project_applied
            .is_some_and(|t| desc.lookup(t).is_some());
    let project_applied = project_merged && project == config_value;
    let project_withheld = project.is_some() && !project_merged && !cli_override;
    let config_effective = config_value.clone().or_else(|| desc.default_value());

    let (value, source) = if cli_override {
        (session.or(config_value), SettingSource::Cli)
    } else if let Some(live) = session.filter(|v| Some(v) != config_effective.as_ref()) {
        (Some(live), SettingSource::Session)
    } else if project_applied {
        (config_value, SettingSource::Project)
    } else if user.is_some() && user == config_value {
        (config_value, SettingSource::User)
    } else if config_value.is_some() {
        // Effective value comes from somewhere we can't attribute precisely (e.g. CLI-applied
        // config or a profile); treat it as session-scoped rather than claiming a file.
        (config_value, SettingSource::Session)
    } else {
        (None, SettingSource::Default)
    };
    ResolvedSetting {
        value,
        source,
        user,
        project,
        project_withheld,
    }
}

/// A parsed `config.toml` layer (see [`SettingLayers`]).
pub type ConfigTable = toml::Table;

/// The part of a raw project config table the loader actually merges (for
/// [`SettingLayers::project_applied`]): all of it when `sensitive_withheld` is false, otherwise
/// only the [`EntropyConfig::split_safe_and_sensitive`] safe subset. `None` when the table isn't a
/// valid config (the loader ignores such a project file entirely).
pub fn applied_project_table(
    project: &ConfigTable,
    sensitive_withheld: bool,
) -> Option<ConfigTable> {
    let cfg: EntropyConfig = toml::Value::Table(project.clone()).try_into().ok()?;
    if sensitive_withheld {
        cfg.split_safe_and_sensitive().safe.to_toml_table().ok()
    } else {
        cfg.to_toml_table().ok()
    }
}

/// Reads and parses a config file as a raw table (`Ok(None)` when the file doesn't exist).
pub fn read_config_table(path: &Path) -> Result<Option<ConfigTable>, String> {
    match std::fs::read_to_string(path) {
        Ok(raw) => toml::from_str::<ConfigTable>(&raw)
            .map(Some)
            .map_err(|e| format!("{} couldn't be parsed ({e})", path.display())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("couldn't read {} ({err})", path.display())),
    }
}

/// Looks up a dotted key path (e.g. `"web_search.enabled"`) in a TOML table.
pub fn lookup_toml_path<'a>(table: &'a toml::Table, dotted: &str) -> Option<&'a toml::Value> {
    let mut parts = dotted.split('.');
    let first = parts.next()?;
    let mut cur = table.get(first)?;
    for part in parts {
        cur = cur.as_table()?.get(part)?;
    }
    Some(cur)
}

/// Finds a descriptor by its dotted key.
pub fn find_setting(key: &str) -> Option<&'static SettingDescriptor> {
    SETTINGS.iter().find(|d| d.key == key)
}

/// Returns indices into [`SETTINGS`] matching `query`, best matches first: key/label prefix >
/// key/label substring > category/keywords/description (all whitespace-separated tokens) >
/// fuzzy subsequence on key or label. An empty query returns every setting in table order.
pub fn filter_settings(query: &str) -> Vec<usize> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return (0..SETTINGS.len()).collect();
    }
    let tokens: Vec<&str> = q.split_whitespace().collect();
    let mut scored: Vec<(u8, usize)> = Vec::new();
    for (idx, d) in SETTINGS.iter().enumerate() {
        let key = d.key.to_ascii_lowercase();
        let label = d.label.to_ascii_lowercase();
        let key_spaced = key.replace(['_', '.'], " ");
        let rank = if key.starts_with(&q) || label.starts_with(&q) || key_spaced.starts_with(&q) {
            0
        } else if key.contains(&q) || label.contains(&q) || key_spaced.contains(&q) {
            1
        } else {
            let hay = format!(
                "{key} {key_spaced} {label} {} {} {}",
                d.category, d.keywords, d.description
            )
            .to_ascii_lowercase();
            if tokens.iter().all(|t| hay.contains(t)) {
                2
            } else if is_subsequence(&q, &key) || is_subsequence(&q, &label) {
                3
            } else {
                continue;
            }
        };
        scored.push((rank, idx));
    }
    scored.sort_by_key(|&(rank, idx)| (rank, idx));
    scored.into_iter().map(|(_, idx)| idx).collect()
}

fn is_subsequence(needle: &str, haystack: &str) -> bool {
    let mut h = haystack.chars();
    needle
        .chars()
        .filter(|c| !c.is_whitespace())
        .all(|nc| h.any(|hc| hc == nc))
}

impl EntropyConfig {
    /// Serializes this config into a TOML table (unset keys omitted).
    pub fn to_toml_table(&self) -> anyhow::Result<toml::Table> {
        match toml::Value::try_from(self).context("serializing config")? {
            toml::Value::Table(table) => Ok(table),
            _ => anyhow::bail!("config did not serialize to a table"),
        }
    }

    /// Returns a copy of `self` with the dotted `key` set to `value` (or removed when `None`),
    /// validated by round-tripping through the typed config so invalid values are rejected.
    pub fn with_setting(&self, key: &str, value: Option<&SettingValue>) -> anyhow::Result<Self> {
        let mut root = self.to_toml_table()?;
        let mut parts: Vec<&str> = key.split('.').collect();
        let leaf = parts
            .pop()
            .filter(|k| !k.is_empty())
            .context("empty setting key")?;
        let mut table = &mut root;
        for part in parts {
            let entry = table
                .entry(part.to_string())
                .or_insert_with(|| toml::Value::Table(toml::Table::new()));
            table = entry
                .as_table_mut()
                .with_context(|| format!("`{part}` is not a table"))?;
        }
        match value {
            Some(v) => {
                table.insert(leaf.to_string(), v.to_toml());
            }
            None => {
                table.remove(leaf);
            }
        }
        toml::Value::Table(root)
            .try_into()
            .with_context(|| format!("invalid value for `{key}`"))
    }
}

/// Persists one setting into the **user** config file at `path` (never a project config),
/// preserving comments and formatting. `None` removes the key so the default applies again.
pub fn write_user_setting(
    path: &Path,
    key: &str,
    value: Option<&SettingValue>,
) -> anyhow::Result<()> {
    let Some(desc) = find_setting(key) else {
        anyhow::bail!("`{key}` is not an editable setting");
    };
    if let Some(v) = value {
        desc.validate(v)
            .map_err(|e| anyhow::anyhow!("invalid value for `{key}`: {e}"))?;
    }
    EntropyConfig::edit_file(path, |cfg| {
        *cfg = cfg.with_setting(key, value)?;
        Ok(())
    })
}

const ON_OFF_DEFAULT_MAC: &str = if cfg!(target_os = "macos") {
    "on"
} else {
    "off"
};

/// Commonly changed scalar settings shown in the `/settings` overlay (in display order).
///
/// Modes with their own confirmation flows (e.g. `minimal_context` via `/minimal`) and secrets
/// (`api_key`, endpoint URLs) are deliberately not listed here.
pub const SETTINGS: &[SettingDescriptor] = &[
    // ── Safety ─────────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "approvals",
        label: "Approval policy",
        category: "Safety",
        kind: SettingKind::Enum(&["commands", "everything", "never"]),
        default: "commands",
        description: "Interactive tool approval policy: `commands` asks before non-safe shell commands, `everything` asks before edits and commands, `never` auto-runs tools (destructive safety rules stay active).",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "/approvals permissions yolo auto ask",
    },
    SettingDescriptor {
        key: "approvals_reviewer",
        label: "Approvals reviewer",
        category: "Safety",
        kind: SettingKind::Enum(&["user", "guardian"]),
        default: "user",
        description: "Who evaluates borderline tool calls: `user` (default) or `guardian` (AI safety reviewer failing closed to user).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "guardian classifier review",
    },
    SettingDescriptor {
        key: "sandbox",
        label: "OS shell sandbox",
        category: "Safety",
        kind: SettingKind::Enum(&["off", "workspace", "workspace-net"]),
        default: "off",
        description: "OS-level shell sandbox mode (macOS Seatbelt / Linux Bubblewrap or Landlock). `workspace` blocks network; `workspace-net` allows it.",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "/sandbox seatbelt bubblewrap landlock bwrap",
    },
    SettingDescriptor {
        key: "git_checkpoints",
        label: "Git-tree checkpoints",
        category: "Safety",
        kind: SettingKind::Bool,
        default: "off",
        description: "Opt-in deduplicated Git-tree turn checkpoints via temporary GIT_INDEX_FILE (default off: lightweight per-file checkpoints capped at 4 MiB per touched file).",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "undo rewind snapshot",
    },
    // ── Model ──────────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "reasoning_effort",
        label: "Reasoning effort",
        category: "Model",
        kind: SettingKind::Enum(&["auto", "off", "low", "medium", "high", "xhigh"]),
        default: "auto",
        description: "Model reasoning / thinking effort budget (same as `/think`). An active profile's own `reasoning_effort` takes precedence.",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/think thinking budget",
    },
    SettingDescriptor {
        key: "reasoning_summary",
        label: "Reasoning summary",
        category: "Model",
        kind: SettingKind::Enum(&["auto", "concise", "detailed", "none"]),
        default: "auto",
        description: "Reasoning summary verbosity for the OpenAI Responses API (same as `/think summary`).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/think summary",
    },
    SettingDescriptor {
        key: "verbosity",
        label: "Output verbosity",
        category: "Model",
        kind: SettingKind::Enum(&["auto", "low", "medium", "high"]),
        default: "auto",
        description: "Output verbosity preference (OpenAI Responses text.verbosity and headless -p output).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "text verbosity",
    },
    SettingDescriptor {
        key: "cache_warming",
        label: "Idle cache warming",
        category: "Model",
        kind: SettingKind::Enum(&["off", "idle"]),
        default: "off",
        description: "Optional idle prompt-cache warming mode for Anthropic cloud sessions.",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "prompt cache anthropic",
    },
    SettingDescriptor {
        key: "stream_idle_timeout_secs",
        label: "Stream idle timeout (s)",
        category: "Model",
        kind: SettingKind::Int {
            min: 0,
            max: 86_400,
        },
        default: "300",
        description: "SSE stream idle timeout in seconds (0 disables idle timeout; default 300, auto-scaled for very large local windows and slow thinking endpoints).",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "timeout slow cpu prefill",
    },
    // ── Editing & checks ───────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "edit_mode",
        label: "Edit protocol",
        category: "Editing",
        kind: SettingKind::Enum(&["replace", "hashline"]),
        default: "replace",
        description: "File editing protocol: `replace` (default, 0 extra tokens) or `hashline` (content-hashed line anchors).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "hashline edit",
    },
    SettingDescriptor {
        key: "post_edit_check",
        label: "Post-edit check",
        category: "Editing",
        kind: SettingKind::Text {
            presets: &["lsp", "auto", "off"],
        },
        default: "off",
        description: "Post-edit verification command: `auto`, `lsp`, `off`, or a shell command (supports `{{path}}`).",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "/check lsp diagnostics lint",
    },
    SettingDescriptor {
        key: "post_edit_check_timeout_secs",
        label: "Post-edit check timeout (s)",
        category: "Editing",
        kind: SettingKind::Int { min: 1, max: 3_600 },
        default: "15",
        description: "Timeout in seconds for post_edit_check (default 15).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "check timeout",
    },
    SettingDescriptor {
        key: "done_check",
        label: "Done check (Stop gate)",
        category: "Editing",
        kind: SettingKind::Text {
            presets: &["auto", "off"],
        },
        default: "off",
        description: "Blocking Stop-hook verification command run before ending a turn: `auto`, `off`, or a shell command.",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "stop hook verify test",
    },
    // ── Interface ──────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "theme",
        label: "Theme",
        category: "Interface",
        kind: SettingKind::Text {
            presets: &[
                "auto",
                "dark",
                "tokyo",
                "catppuccin",
                "gruvbox",
                "synthwave",
                "nord",
                "rose-pine",
                "light",
                "ansi",
                "mono",
            ],
        },
        default: "auto",
        description: "TUI theme preset or custom theme slug (`Enter` opens the live `/theme` picker).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/theme colors palette",
    },
    SettingDescriptor {
        key: "vim_composer",
        label: "Vim composer",
        category: "Interface",
        kind: SettingKind::Bool,
        default: "off",
        description: "Enable modal Vim editing inside the prompt composer (toggle via /vim).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/vim modal keybindings",
    },
    SettingDescriptor {
        key: "show_thinking",
        label: "Show thinking",
        category: "Interface",
        kind: SettingKind::Bool,
        default: "off",
        description: "Show reasoning / thinking blocks expanded in the transcript (Ctrl+T toggles for the session).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/thinking reasoning ctrl+t",
    },
    SettingDescriptor {
        key: "transcript_verbosity",
        label: "Transcript verbosity",
        category: "Interface",
        kind: SettingKind::Enum(&["grouped", "normal", "verbose"]),
        default: "grouped",
        description: "How much tool activity the transcript shows: `grouped` collapses runs of tool calls into one expandable row, `normal` shows one compact card per call, `verbose` expands every card (Ctrl+E toggles for the session).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "tools ctrl+e expand_tools activity cards /tools grouped",
    },
    SettingDescriptor {
        key: "max_conversation_width",
        label: "Max conversation width",
        category: "Interface",
        kind: SettingKind::Int {
            min: 0,
            max: 65_535,
        },
        default: "120",
        description: "Max conversation column width on wide terminals (default 120; 0 = full width; positive values clamp to >= 40).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/width columns",
    },
    SettingDescriptor {
        key: "screen_reader",
        label: "Screen reader mode",
        category: "Interface",
        kind: SettingKind::Enum(&["auto", "on", "off"]),
        default: "auto",
        description: "Accessible / screen-reader TUI mode (disables decorative animations and spinners).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "accessible accessibility a11y --accessible",
    },
    SettingDescriptor {
        key: "welcome_animation_loop",
        label: "Loop welcome animation",
        category: "Interface",
        kind: SettingKind::Bool,
        default: "off",
        description: "Continuously loop the 3D Braille welcome animation while visible and focused (default off: plays once on launch, toggle via `/entropy loop`).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/entropy animation",
    },
    SettingDescriptor {
        key: "show_files_sidebar",
        label: "Changed-files sidebar",
        category: "Interface",
        kind: SettingKind::Bool,
        default: "off",
        description: "Show the live Changed-Files Git panel in the docked right-hand sidebar (toggle via /sidebar files).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/sidebar git files",
    },
    SettingDescriptor {
        key: "macos_option_shortcuts",
        label: "macOS Option shortcuts",
        category: "Interface",
        kind: SettingKind::Bool,
        default: ON_OFF_DEFAULT_MAC,
        description: "Map macOS Option-composed characters to Alt shortcuts (default on for macOS, off elsewhere).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "alt meta option keyboard",
    },
    // ── Tools ──────────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "auto_load_skills",
        label: "Auto-load skills",
        category: "Tools",
        kind: SettingKind::Bool,
        default: "off",
        description: "Automatically include discovered SKILL.md skills in the system prompt index so the agent can proactively use them (default off: skills load on demand via /<skill> with 0 base tokens).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/skills auto",
    },
    SettingDescriptor {
        key: "background_review",
        label: "Background memory review",
        category: "Tools",
        kind: SettingKind::Bool,
        default: "off",
        description: "Opt-in non-blocking post-turn review staging proposed memory/skill updates into the pending review queue.",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "/memory review learn",
    },
    SettingDescriptor {
        key: "ask_user",
        label: "ask_user tool",
        category: "Tools",
        kind: SettingKind::Bool,
        default: "on",
        description: "Enable the built-in interactive ask_user structured clarification tool in TUI/RPC sessions (default on; suppressed in minimal_context and headless runs).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "clarification questions",
    },
    SettingDescriptor {
        key: "resource_meter",
        label: "Resource meter",
        category: "Tools",
        kind: SettingKind::Bool,
        default: "on",
        description: "Append a compact `[ctx: ...]` resource meter to the final tool result of each step (zero KV-cache impact).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "ctx context meter",
    },
    SettingDescriptor {
        key: "web_fetch",
        label: "Web fetch tool",
        category: "Tools",
        kind: SettingKind::Bool,
        default: "off",
        description: "Enable the opt-in built-in `web_fetch` tool (disabled under the offline `workspace` sandbox).",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "--web-fetch internet http",
    },
    SettingDescriptor {
        key: "web_search.enabled",
        label: "Web search tool",
        category: "Tools",
        kind: SettingKind::Bool,
        default: "off",
        description: "Enable the opt-in built-in `web_search` tool (same as `/web-search on|off`).",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "/web-search --web-search internet",
    },
    SettingDescriptor {
        key: "web_search.provider",
        label: "Web search provider",
        category: "Tools",
        kind: SettingKind::Enum(&[
            "duckduckgo",
            "searxng",
            "firecrawl",
            "kagi",
            "brave",
            "tavily",
            "exa",
        ]),
        default: "duckduckgo",
        description: "Search backend for `web_search`. Keys/URLs for keyed or self-hosted providers live under `[web_search]` (edit the file with Ctrl+E).",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "/web-search ddg searxng",
    },
    // ── Shell ──────────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "persistent_shell",
        label: "Persistent shell",
        category: "Shell",
        kind: SettingKind::Bool,
        default: "off",
        description: "Persist `cwd` and exported env vars across `bash` tool calls (session-scoped).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "--persistent-shell bash cwd env",
    },
    SettingDescriptor {
        key: "max_bash_timeout_secs",
        label: "Max bash timeout (s)",
        category: "Shell",
        kind: SettingKind::Int { min: 1, max: 3_600 },
        default: "600",
        description: "Upper ceiling for the per-call `bash` timeout parameter (default 600, clamped 1..=3600).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "bash timeout",
    },
    SettingDescriptor {
        key: "idle_background_secs",
        label: "Idle auto-background (s)",
        category: "Shell",
        kind: SettingKind::Int {
            min: 0,
            max: 86_400,
        },
        default: "15",
        description: "Silent seconds before a foreground `bash` command auto-backgrounds (default 15; 0 disables).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "bash background idle",
    },
    SettingDescriptor {
        key: "foreground_background_secs",
        label: "Foreground auto-background (s)",
        category: "Shell",
        kind: SettingKind::Int {
            min: 0,
            max: 86_400,
        },
        default: "30",
        description: "Active foreground seconds before `bash` auto-backgrounds when no explicit timeout is set (default 30; 0 disables early promotion).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "bash background foreground",
    },
    // ── Images ─────────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "image_auto_resize",
        label: "Auto-resize images",
        category: "Images",
        kind: SettingKind::Bool,
        default: "on",
        description: "Automatically downscale attached or read images whose long edge exceeds image_max_dimension (default on; off sends original full-resolution images).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "--no-image-resize downscale vision",
    },
    SettingDescriptor {
        key: "image_max_dimension",
        label: "Image max dimension (px)",
        category: "Images",
        kind: SettingKind::Int {
            min: 0,
            max: 16_384,
        },
        default: "2048",
        description: "Maximum long-edge pixel dimension for automatic image downscaling (default 2048; 0 disables resizing; positive values clamp to 256..=16384).",
        apply: SettingApply::Live,
        sensitive: false,
        keywords: "--image-max-dimension pixels vision",
    },
    // ── Context ────────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "compaction.background",
        label: "Background compaction",
        category: "Context",
        kind: SettingKind::Bool,
        default: "on",
        description: "Proactively pre-compute compaction summaries asynchronously before hitting the hard compaction threshold.",
        apply: SettingApply::Live,
        sensitive: true,
        keywords: "/compact compaction",
    },
    // ── Updates ────────────────────────────────────────────────────────────────────────────
    SettingDescriptor {
        key: "auto_update_check",
        label: "Startup update check",
        category: "Updates",
        kind: SettingKind::Bool,
        default: "on",
        description: "Non-blocking background update checks against GitHub Releases on interactive startup (cached for 12 hours; also disabled by ENTROPY_NO_UPDATE_CHECK=1).",
        apply: SettingApply::Restart,
        sensitive: false,
        keywords: "/update releases",
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn schema() -> Value {
        serde_json::from_str(include_str!("../../../../docs/config.schema.json"))
            .expect("valid config.schema.json")
    }

    fn schema_prop<'a>(schema: &'a Value, dotted: &str) -> Option<&'a Value> {
        let mut cur = schema;
        for part in dotted.split('.') {
            cur = cur.get("properties")?.get(part)?;
        }
        Some(cur)
    }

    #[test]
    fn descriptor_table_matches_config_schema() {
        let schema = schema();
        let mut seen = std::collections::HashSet::new();
        for d in SETTINGS {
            assert!(seen.insert(d.key), "duplicate settings key `{}`", d.key);
            let prop = schema_prop(&schema, d.key)
                .unwrap_or_else(|| panic!("`{}` missing from docs/config.schema.json", d.key));
            let ty = prop["type"].as_str().unwrap_or_default();
            match d.kind {
                SettingKind::Bool => assert_eq!(ty, "boolean", "`{}` type", d.key),
                SettingKind::Int { min, max } => {
                    assert_eq!(ty, "integer", "`{}` type", d.key);
                    if let Some(smin) = prop["minimum"].as_u64() {
                        assert!(
                            min >= smin,
                            "`{}` min {min} below schema minimum {smin}",
                            d.key
                        );
                    }
                    if let Some(smax) = prop["maximum"].as_u64() {
                        assert!(
                            max <= smax,
                            "`{}` max {max} above schema maximum {smax}",
                            d.key
                        );
                    }
                }
                SettingKind::Enum(values) => {
                    assert_eq!(ty, "string", "`{}` type", d.key);
                    let allowed: Vec<&str> = prop["enum"]
                        .as_array()
                        .unwrap_or_else(|| panic!("`{}` has no schema enum", d.key))
                        .iter()
                        .filter_map(Value::as_str)
                        .collect();
                    for v in values {
                        assert!(
                            allowed.contains(v),
                            "`{}` value `{v}` not in schema enum",
                            d.key
                        );
                    }
                }
                SettingKind::Text { .. } => {
                    assert_eq!(ty, "string", "`{}` type", d.key);
                    assert!(
                        prop.get("enum").is_none(),
                        "`{}` should be an Enum kind",
                        d.key
                    );
                }
            }
        }
    }

    #[test]
    fn every_descriptor_default_and_cycle_round_trips_through_typed_config() {
        for d in SETTINGS {
            let default = d
                .default_value()
                .unwrap_or_else(|| panic!("`{}` default `{}` doesn't parse", d.key, d.default));
            let cfg = EntropyConfig::default()
                .with_setting(d.key, Some(&default))
                .unwrap_or_else(|e| panic!("`{}` default rejected by typed config: {e:#}", d.key));
            let table = cfg.to_toml_table().unwrap();
            assert_eq!(d.value_in(&table), Some(default.clone()), "`{}`", d.key);
            if let Some(next) = d.cycle(Some(&default), true) {
                EntropyConfig::default()
                    .with_setting(d.key, Some(&next))
                    .unwrap_or_else(|e| panic!("`{}` value {next:?} rejected: {e:#}", d.key));
            }
            // Removing the key leaves no trace.
            let cleared = cfg.with_setting(d.key, None).unwrap();
            let table = cleared.to_toml_table().unwrap();
            assert_eq!(d.lookup(&table), None, "`{}`", d.key);
        }
    }

    #[test]
    fn descriptor_table_covers_known_top_level_keys() {
        for d in SETTINGS {
            let top = d.key.split('.').next().unwrap();
            assert!(
                super::super::KNOWN_TOP_LEVEL_CONFIG_KEYS.contains(&top),
                "`{}` isn't a known config key",
                d.key
            );
        }
    }

    #[test]
    fn parse_input_validates_types_and_ranges() {
        let width = find_setting("max_conversation_width").unwrap();
        assert_eq!(width.parse_input(" 100 "), Ok(SettingValue::Int(100)));
        assert!(width.parse_input("-1").is_err());
        assert!(width.parse_input("70000").is_err());
        assert!(width.parse_input("wide").is_err());
        let approvals = find_setting("approvals").unwrap();
        assert_eq!(
            approvals.parse_input("NEVER"),
            Ok(SettingValue::Str("never".into()))
        );
        assert!(approvals.parse_input("sometimes").is_err());
        let vim = find_setting("vim_composer").unwrap();
        assert_eq!(vim.parse_input("on"), Ok(SettingValue::Bool(true)));
        let check = find_setting("post_edit_check").unwrap();
        assert_eq!(
            check.parse_input("cargo check"),
            Ok(SettingValue::Str("cargo check".into()))
        );
        assert!(check.parse_input("  ").is_err());
        assert!(check.parse_input("a\u{1b}[31m").is_err());
    }

    #[test]
    fn cycle_toggles_bools_and_wraps_enums_from_default() {
        let vim = find_setting("vim_composer").unwrap();
        assert_eq!(vim.cycle(None, true), Some(SettingValue::Bool(true)));
        assert_eq!(
            vim.cycle(Some(&SettingValue::Bool(true)), true),
            Some(SettingValue::Bool(false))
        );
        let approvals = find_setting("approvals").unwrap();
        assert_eq!(
            approvals.cycle(None, true),
            Some(SettingValue::Str("everything".into()))
        );
        assert_eq!(
            approvals.cycle(None, false),
            Some(SettingValue::Str("never".into()))
        );
        let check = find_setting("post_edit_check").unwrap();
        assert_eq!(
            check.cycle(Some(&SettingValue::Str("cargo check".into())), true),
            Some(SettingValue::Str("lsp".into()))
        );
        assert_eq!(
            find_setting("max_conversation_width")
                .unwrap()
                .cycle(None, true),
            None
        );
    }

    #[test]
    fn filter_ranks_prefix_then_substring_then_description_then_fuzzy() {
        let keys = |q: &str| -> Vec<&str> {
            filter_settings(q)
                .into_iter()
                .map(|i| SETTINGS[i].key)
                .collect()
        };
        assert_eq!(keys("").len(), SETTINGS.len());
        assert_eq!(keys("vim").first(), Some(&"vim_composer"));
        assert_eq!(keys("approvals").first(), Some(&"approvals"));
        assert!(keys("approvals").contains(&"approvals_reviewer"));
        assert!(
            keys("yolo").contains(&"approvals"),
            "keywords are searchable"
        );
        assert!(keys("/width").contains(&"max_conversation_width"));
        assert!(
            keys("mxcw").contains(&"max_conversation_width"),
            "fuzzy subsequence"
        );
        assert!(keys("web search").contains(&"web_search.enabled"));
        assert!(keys("zzzz-nothing").is_empty());
    }

    #[test]
    fn resolve_setting_attributes_sources() {
        let d = find_setting("vim_composer").unwrap();
        let user: toml::Table = toml::from_str("vim_composer = true").unwrap();
        let project: toml::Table = toml::from_str("vim_composer = false").unwrap();
        let effective_user = user.clone();
        let effective_project = project.clone();
        let empty = toml::Table::new();

        let r = resolve_setting(
            d,
            SettingLayers {
                user: None,
                project: None,
                project_applied: None,
                effective: Some(&empty),
            },
            false,
            None,
        );
        assert_eq!((r.value, r.source), (None, SettingSource::Default));

        let r = resolve_setting(
            d,
            SettingLayers {
                user: Some(&user),
                project: None,
                project_applied: None,
                effective: Some(&effective_user),
            },
            false,
            Some(SettingValue::Bool(true)),
        );
        assert_eq!(r.source, SettingSource::User);
        assert_eq!(r.value, Some(SettingValue::Bool(true)));

        let r = resolve_setting(
            d,
            SettingLayers {
                user: Some(&user),
                project: Some(&project),
                project_applied: Some(&project),
                effective: Some(&effective_project),
            },
            false,
            None,
        );
        assert_eq!(r.source, SettingSource::Project);
        assert!(!r.project_withheld);

        // Project sets a value that wasn't merged (untrusted) → withheld, user value wins.
        let r = resolve_setting(
            d,
            SettingLayers {
                user: Some(&user),
                project: Some(&project),
                project_applied: None,
                effective: Some(&effective_user),
            },
            false,
            None,
        );
        assert_eq!(r.source, SettingSource::User);
        assert!(r.project_withheld);

        // Live session value differs from config → session.
        let r = resolve_setting(
            d,
            SettingLayers {
                user: Some(&user),
                project: None,
                project_applied: None,
                effective: Some(&effective_user),
            },
            false,
            Some(SettingValue::Bool(false)),
        );
        assert_eq!(r.source, SettingSource::Session);
        assert_eq!(r.value, Some(SettingValue::Bool(false)));

        let r = resolve_setting(
            d,
            SettingLayers {
                user: None,
                project: None,
                project_applied: None,
                effective: Some(&empty),
            },
            true,
            Some(SettingValue::Bool(true)),
        );
        assert_eq!(r.source, SettingSource::Cli);

        // Untrusted project value that happens to equal the user's value: still withheld and
        // attributed to the user file, not the project.
        let same: toml::Table = toml::from_str("vim_composer = true").unwrap();
        let r = resolve_setting(
            d,
            SettingLayers {
                user: Some(&user),
                project: Some(&same),
                project_applied: None,
                effective: Some(&effective_user),
            },
            false,
            None,
        );
        assert_eq!(r.source, SettingSource::User);
        assert!(r.project_withheld);
    }

    #[test]
    fn applied_project_table_withholds_sensitive_keys_until_trusted() {
        let project: toml::Table =
            toml::from_str("approvals = \"never\"\nvim_composer = true").unwrap();
        let untrusted = applied_project_table(&project, true).unwrap();
        assert!(find_setting("approvals").unwrap().lookup(&untrusted).is_none());
        assert!(find_setting("vim_composer").unwrap().lookup(&untrusted).is_some());
        let trusted = applied_project_table(&project, false).unwrap();
        assert!(find_setting("approvals").unwrap().lookup(&trusted).is_some());
    }

    #[test]
    fn resolve_setting_normalizes_alias_spellings_in_files() {
        let d = find_setting("reasoning_effort").unwrap();
        let user: toml::Table = toml::from_str("reasoning_effort = \"x-high\"").unwrap();
        let effective = EntropyConfig::default()
            .with_setting(d.key, d.value_in(&user).as_ref())
            .unwrap()
            .to_toml_table()
            .unwrap();
        let layers = SettingLayers {
            user: Some(&user),
            effective: Some(&effective),
            ..SettingLayers::default()
        };
        let r = resolve_setting(d, layers, false, Some(SettingValue::Str("xhigh".into())));
        assert_eq!(r.source, SettingSource::User);
        assert_eq!(r.user, Some(SettingValue::Str("xhigh".into())));

        let d = find_setting("web_search.provider").unwrap();
        let project: toml::Table = toml::from_str("[web_search]\nprovider = \"ddg\"").unwrap();
        let effective = EntropyConfig::default()
            .with_setting(d.key, d.value_in(&project).as_ref())
            .unwrap()
            .to_toml_table()
            .unwrap();
        let layers = SettingLayers {
            project: Some(&project),
            project_applied: Some(&project),
            effective: Some(&effective),
            ..SettingLayers::default()
        };
        let r = resolve_setting(d, layers, false, None);
        assert_eq!(r.source, SettingSource::Project);
        assert!(!r.project_withheld);
    }

    #[test]
    fn write_user_setting_preserves_comments_and_rejects_unknown_keys() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-settings-write-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            "# my settings\napprovals = \"commands\" # careful\n\n[profiles.local]\nprovider = \"ollama\"\n",
        )
        .unwrap();
        write_user_setting(&path, "approvals", Some(&SettingValue::Str("never".into()))).unwrap();
        write_user_setting(&path, "web_search.enabled", Some(&SettingValue::Bool(true))).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(
            raw.starts_with("# my settings\napprovals = \"never\" # careful\n"),
            "{raw}"
        );
        assert!(raw.contains("[web_search]\nenabled = true"), "{raw}");
        write_user_setting(&path, "approvals", None).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("approvals"), "{raw}");
        assert!(raw.contains("# my settings"), "{raw}");
        assert!(
            write_user_setting(&path, "api_key", Some(&SettingValue::Str("x".into()))).is_err()
        );
        assert!(
            write_user_setting(&path, "approvals", Some(&SettingValue::Str("bogus".into())))
                .is_err(),
            "typed validation rejects invalid enum values"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
