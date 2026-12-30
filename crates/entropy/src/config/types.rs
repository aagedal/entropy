use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models::{
    CacheWarmingMode, ExternalHarnessKind, ExternalHarnessSpec, ReasoningEffort, ReasoningSummary,
    RequestOverrides, WireProtocol, find_harness_preset, find_provider_by_url,
    find_provider_preset,
};

/// Default maximum column width for the main conversation area (transcript, banners, and prompt
/// composer) on wide terminals when `max_conversation_width` is unset. Set `max_conversation_width = 0`
/// (or run `/width off`) for unbounded full terminal width.
pub const DEFAULT_MAX_CONVERSATION_WIDTH: u16 = 120;

pub(super) fn redacted_opt(val: &Option<String>) -> &'static str {
    if val.as_deref().is_some_and(|s| !s.is_empty()) {
        "[REDACTED]"
    } else {
        "None"
    }
}

const RESERVED_PROFILE_NAMES: &[&str] = &["add", "new", "edit", "delete", "remove", "rm"];

/// Validates a custom endpoint / profile name for `[profiles.<name>]` in `config.toml`.
pub fn validate_profile_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Endpoint name cannot be empty.".into());
    }
    if trimmed.len() > 64 {
        return Err("Endpoint name must be at most 64 characters.".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    if RESERVED_PROFILE_NAMES.contains(&lower.as_str()) {
        return Err(format!(
            "`{trimmed}` is a reserved `/provider` action name; choose another name."
        ));
    }
    let mut chars = trimmed.chars();
    let first = chars.next().unwrap();
    if !first.is_ascii_alphanumeric() {
        return Err("Endpoint name must start with a letter or digit.".into());
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
        return Err(
            "Endpoint name may only contain ASCII letters, digits, `-`, `_`, and `.`.".into(),
        );
    }
    Ok(trimmed.to_string())
}

/// Parses a single HTTP header entry (`Name: Value` or `Name=Value`).
pub fn parse_header_entry(raw: &str) -> Result<(String, String), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Header entry cannot be empty.".into());
    }
    let delim = trimmed.find([':', '=']).ok_or_else(|| {
        format!("Invalid header `{trimmed}` (expected `Header-Name: value`).")
    })?;
    let (name_raw, val_raw) = (&trimmed[..delim], &trimmed[delim + 1..]);
    let name = name_raw.trim();
    let val = val_raw.trim();
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(format!("Invalid HTTP header name `{name}`."));
    }
    if val.is_empty() {
        return Err(format!("Header `{name}` value cannot be empty."));
    }
    if val.chars().any(|c| c == '\r' || c == '\n' || c == '\0') {
        return Err(format!("Header `{name}` value contains invalid control characters."));
    }
    Ok((name.to_string(), val.to_string()))
}

/// Parses semicolon- or newline-separated custom HTTP headers (`Name: Value; Name2: Value2`).
pub fn parse_headers_spec(raw: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for segment in raw.split([';', '\n']) {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        let (k, v) = parse_header_entry(seg)?;
        out.insert(k, v);
    }
    Ok(out)
}

/// Formats a header map as a compact single-line `Name: Value; Name2: Value2` string.
pub fn format_headers_spec(headers: &BTreeMap<String, String>) -> String {
    headers
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join("; ")
}

/// A named model/provider profile (`[profiles.<name>]` in `config.toml`).
///
/// Profiles make it effortless to keep local servers and cloud APIs side by side and switch
/// per project (via `profile = "claude"` in `.entropy/config.toml`) or per task (`--profile`
/// or `/provider`). Using `api_key_env` keeps project configs safe to commit to git.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileConfig {
    /// Built-in provider preset name (e.g. `"openai"`, `"anthropic"`, `"openrouter"`, `"gemini"`,
    /// `"deepseek"`, `"groq"`, `"ollama"`, `"llama-server"`, `"superviser"`, `"unsloth"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Optional wire protocol override (`"openai-completions"`, `"anthropic-messages"`,
    /// `"openai-responses"`, `"google-genai"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire: Option<WireProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Name of the environment variable holding the API key (e.g. `"OPENROUTER_API_KEY"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// Reasoning / thinking budget (`"auto"`, `"off"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Optional reasoning effort override used only on the first inference request of a turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_step_effort: Option<ReasoningEffort>,
    /// Reasoning summary verbosity for OpenAI Responses API (`"auto"`, `"concise"`, `"detailed"`, `"none"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_summary: Option<ReasoningSummary>,
    /// Output verbosity preference (`"auto"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<crate::models::TextVerbosity>,
    /// Optional idle prompt-cache warming mode for cloud profiles (`"off"` or `"idle"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_warming: Option<CacheWarmingMode>,
    /// Optional SSE idle timeout override in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_idle_timeout_secs: Option<u64>,
    /// Optional sampling temperature override (unset preserves server defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Optional nucleus sampling `top_p` override (unset preserves server defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Optional provider-specific extra top-level JSON request fields (e.g. `top_k`, `min_p`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_body: BTreeMap<String, Value>,
    /// Optional per-reasoning-effort sampling overrides
    /// (`[profiles.<name>.sampling_by_effort.high] temperature = 0.6`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sampling_by_effort: BTreeMap<ReasoningEffort, crate::models::SamplingOverrides>,
    /// Optional custom HTTP headers sent on outgoing model API requests (e.g.
    /// `OpenAI-Organization`, `anthropic-beta`, `cf-aig-authorization`, `HTTP-Referer`, `X-Title`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Optional per-profile minimal context (bash-only) override (`true` / `false`).
    /// Overrides top-level `minimal_context` when this profile is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimal_context: Option<bool>,
    /// Optional per-profile toolset preset and per-tool overrides (`[profiles.<name>.toolset]`).
    #[serde(default, skip_serializing_if = "crate::tools::ToolSetConfig::is_empty")]
    pub toolset: crate::tools::ToolSetConfig,
    /// Optional per-profile compaction thresholds (`[profiles.<name>.compaction]`), allowing
    /// tighter `auto_compact_at` / `buffer` / `max_tokens` limits on smaller local models.
    #[serde(default, skip_serializing_if = "CompactionConfig::is_empty")]
    pub compaction: CompactionConfig,
    /// Optional external CLI harness backend (`"acp"`, `"claude-code"`, `"codex"`).
    /// When set (or when `provider` names a built-in external harness preset), Entropy delegates
    /// turns to the external CLI subprocess instead of running its native HTTP LLM loop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<ExternalHarnessKind>,
    /// Executable command for an external CLI harness profile (e.g. `"claude"`, `"codex"`, `"goose"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Extra CLI arguments passed when spawning an external CLI harness profile.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Extra environment variables passed to an external CLI harness subprocess.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

impl ProfileConfig {
    /// Infers the wire protocol that endpoint resolution chooses when `wire` is omitted (`None`),
    /// matching [`super::EntropyConfig::resolve_endpoint`]:
    /// 1. Explicit URL endpoint suffix (`/responses`, `/messages`, `/chat/completions`, Gemini URL)
    /// 2. Named provider preset (`provider = "openai"` / `"anthropic"` / `"gemini"` / …)
    /// 3. Known provider matched by `base_url` host/prefix (`find_provider_by_url`)
    /// 4. Default (`WireProtocol::OpenAiCompletions`).
    pub fn infer_wire_for_target(
        provider: Option<&str>,
        base_url: Option<&str>,
    ) -> WireProtocol {
        let url = base_url.map(str::trim).filter(|s| !s.is_empty());
        let prov = provider.map(str::trim).filter(|s| !s.is_empty());
        url.and_then(WireProtocol::explicit_from_endpoint_url)
            .or_else(|| prov.and_then(find_provider_preset).map(|p| p.wire))
            .or_else(|| url.and_then(find_provider_by_url).map(|p| p.wire))
            .unwrap_or_default()
    }

    /// Returns `Some(wire)` when `wire` differs from what would be inferred for
    /// `(provider, base_url)` (preserving explicit `openai-completions` overrides on preset or
    /// suffix URLs), or when saving a non-completions custom URL endpoint without a preset.
    pub fn wire_override_for_target(
        wire: WireProtocol,
        provider: Option<&str>,
        base_url: Option<&str>,
    ) -> Option<WireProtocol> {
        let inferred = Self::infer_wire_for_target(provider, base_url);
        (wire != inferred || (provider.is_none() && wire != WireProtocol::OpenAiCompletions))
            .then_some(wire)
    }

    /// Returns the effective wire protocol for this profile (explicit `wire` override or inferred).
    pub fn effective_wire(&self) -> WireProtocol {
        self.wire.unwrap_or_else(|| {
            Self::infer_wire_for_target(self.provider.as_deref(), self.base_url.as_deref())
        })
    }

    /// Resolves this profile into an [`ExternalHarnessSpec`] if it targets an external CLI harness
    /// (via `harness = ...`, `command = ...`, or `provider = "<builtin-harness>"`).
    pub fn external_harness_spec(&self) -> Option<ExternalHarnessSpec> {
        let preset = self
            .provider
            .as_deref()
            .and_then(find_harness_preset);
        let kind = self.harness.or_else(|| preset.map(|p| p.kind))?;
        let command = self
            .command
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| preset.map(|p| p.command.to_string()))
            .or_else(|| match kind {
                ExternalHarnessKind::ClaudeCode => Some("claude".to_string()),
                ExternalHarnessKind::Codex => Some("codex".to_string()),
                ExternalHarnessKind::Acp => None,
            })?;
        let args = if !self.args.is_empty() {
            self.args.clone()
        } else if let Some(p) = preset {
            p.args.iter().map(|s| (*s).to_string()).collect()
        } else if kind == ExternalHarnessKind::Codex {
            vec!["app-server".to_string(), "--stdio".to_string()]
        } else {
            Vec::new()
        };
        Some(ExternalHarnessSpec {
            kind,
            command,
            args,
            env: self.env.clone(),
        })
    }

    /// Returns `true` when this profile delegates turns to an external CLI harness.
    pub fn is_external_harness(&self) -> bool {
        self.harness.is_some()
            || self
                .provider
                .as_deref()
                .and_then(find_harness_preset)
                .is_some()
    }
}

/// Effective endpoint settings resolved from config, active profile, and provider preset.
#[derive(Clone, Default, PartialEq)]
pub struct ResolvedEndpointConfig {
    pub profile: Option<String>,
    pub provider: Option<String>,
    pub wire: Option<WireProtocol>,
    pub label: Option<String>,
    pub base_url: Option<String>,
    /// Original trimmed endpoint URL when it contains an explicit query string (e.g. Azure
    /// `?api-version=...`) or explicit protocol path, preserved before `normalize_base_url`.
    pub raw_endpoint_url: Option<String>,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub model: Option<String>,
    pub context_window: Option<u64>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub first_step_effort: Option<ReasoningEffort>,
    pub reasoning_summary: Option<ReasoningSummary>,
    pub verbosity: Option<crate::models::TextVerbosity>,
    pub cache_warming: Option<CacheWarmingMode>,
    pub stream_idle_timeout_secs: Option<u64>,
    pub minimal_context: Option<bool>,
    pub request_overrides: RequestOverrides,
    /// When set, turns are delegated to this external CLI harness subprocess instead of HTTP APIs.
    pub external_harness: Option<ExternalHarnessSpec>,
}

/// Optional per-mode model/profile pinning (`[modes]` in `config.toml`), enabling Aider/Roo-style
/// Architect/Editor workflows (e.g., cloud reasoning model in Plan mode, fast local model in Build).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModesConfig {
    /// Named profile from `[profiles.<name>]` to activate when entering Plan mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_profile: Option<String>,
    /// Named profile from `[profiles.<name>]` to activate when entering Build mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_profile: Option<String>,
}

impl ModesConfig {
    pub fn is_empty(&self) -> bool {
        self.plan_profile.is_none() && self.build_profile.is_none()
    }

    pub fn merge(&mut self, other: Self) {
        if let Some(p) = other.plan_profile.filter(|s| !s.trim().is_empty()) {
            self.plan_profile = Some(p);
        }
        if let Some(b) = other.build_profile.filter(|s| !s.trim().is_empty()) {
            self.build_profile = Some(b);
        }
    }
}

/// Optional frontier-advisor consultation settings (`[oracle]` in `config.toml`), inspired by
/// Amp's Oracle and Goose's Lead/Worker escalation: keep everyday turns fast & local, and consult
/// a stronger reasoning model on demand via `/oracle <question>` (0 base prompt tokens).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleConfig {
    /// Named profile from `[profiles.<name>]` to use for `/oracle` consultations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Optional model ID override on top of `profile`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional reasoning effort override for oracle consultations (defaults to `high`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Maximum read-only investigation steps for an oracle consultation (default 8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    /// Opt-in: expose `"oracle"` mode inside the `subagent` tool schema so the main model can
    /// escalate autonomously. Defaults to `false` (0 extra schema tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_enabled: Option<bool>,
}

impl OracleConfig {
    pub fn is_empty(&self) -> bool {
        self.profile.is_none()
            && self.model.is_none()
            && self.reasoning_effort.is_none()
            && self.max_steps.is_none()
            && self.tool_enabled.is_none()
    }

    pub fn is_tool_enabled(&self) -> bool {
        self.tool_enabled.unwrap_or(false)
    }

    pub fn merge(&mut self, other: Self) {
        if let Some(p) = other.profile.filter(|s| !s.trim().is_empty()) {
            self.profile = Some(p);
        }
        if let Some(m) = other.model.filter(|s| !s.trim().is_empty()) {
            self.model = Some(m);
        }
        if other.reasoning_effort.is_some() {
            self.reasoning_effort = other.reasoning_effort;
        }
        if other.max_steps.is_some() {
            self.max_steps = other.max_steps;
        }
        if other.tool_enabled.is_some() {
            self.tool_enabled = other.tool_enabled;
        }
    }
}

/// Who evaluates borderline tool calls that reach `ApprovalDecision::Ask`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalsReviewer {
    /// Prompt the human user interactively (default).
    #[default]
    User,
    /// Consult the AI Guardian (`[classifier]` / `[oracle]` / active model) before prompting;
    /// fails closed to human review on uncertainty or error.
    Guardian,
}

impl ApprovalsReviewer {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "user" | "human" | "manual" => Some(Self::User),
            "guardian" | "auto" | "ai" => Some(Self::Guardian),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Guardian => "guardian",
        }
    }
}

/// Optional fast auxiliary model role (`[classifier]` in `config.toml`) used for lightweight
/// triage tasks such as AI Guardian approval reviews, `/commit` drafting, and background memory
/// distillation without disrupting the primary coding model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassifierConfig {
    /// Named profile from `[profiles.<name>]` to use for classifier/triage requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Optional model ID override on top of `profile`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional reasoning effort override (defaults to `off` for fast low-latency triage).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl ClassifierConfig {
    pub fn is_empty(&self) -> bool {
        self.profile.is_none() && self.model.is_none() && self.reasoning_effort.is_none()
    }

    pub fn merge(&mut self, other: Self) {
        if let Some(p) = other.profile.filter(|s| !s.trim().is_empty()) {
            self.profile = Some(p);
        }
        if let Some(m) = other.model.filter(|s| !s.trim().is_empty()) {
            self.model = Some(m);
        }
        if other.reasoning_effort.is_some() {
            self.reasoning_effort = other.reasoning_effort;
        }
    }
}

/// How the interactive TUI raises desktop notifications (`[terminal] notifications`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalNotifications {
    /// Pick a method from terminal detection (`TERM_PROGRAM`, …), falling back to the bell.
    Auto,
    /// iTerm2-style `OSC 9` notification (iTerm2, WezTerm, Ghostty, kitty, …).
    Osc9,
    /// rxvt/foot-style `OSC 777;notify` notification.
    Osc777,
    /// Plain terminal bell (`BEL`).
    Bell,
    /// No notifications.
    Off,
}

impl TerminalNotifications {
    /// Parses a config value (`"auto"`, `"osc9"`, `"osc777"`, `"bell"`, `"off"`; case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "osc9" => Some(Self::Osc9),
            "osc777" => Some(Self::Osc777),
            "bell" => Some(Self::Bell),
            "off" | "none" | "false" => Some(Self::Off),
            _ => None,
        }
    }
}

/// One `[keybindings]` entry in the user `config.toml`: a single chord string (`"alt+a"`), a list
/// of chords (`["ctrl+shift+b", "f6"]`), or an empty list / `"none"` to unbind the action.
///
/// Values are kept as raw strings here; the interactive TUI parses and validates chords (the core
/// library stays UI-agnostic). Any other TOML value type is preserved as [`Self::Invalid`] so a
/// typo in one binding produces a warning instead of rejecting the whole config file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KeybindingSpec {
    One(String),
    Many(Vec<String>),
    Invalid(toml::Value),
}

impl KeybindingSpec {
    /// Chord strings for this entry, or a description of the unsupported value type.
    pub fn chords(&self) -> Result<Vec<&str>, String> {
        match self {
            Self::One(chord) => Ok(vec![chord.as_str()]),
            Self::Many(chords) => Ok(chords.iter().map(String::as_str).collect()),
            Self::Invalid(value) => Err(format!(
                "expected a chord string or a list of chord strings, found {}",
                value.type_str()
            )),
        }
    }
}

/// Terminal attention signals emitted by the interactive TUI (`[terminal]` in `config.toml`):
/// desktop notifications, window title, `OSC 9;4` progress, and `OSC 7501` program status.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalConfig {
    /// `"auto"` (default), `"osc9"`, `"osc777"`, `"bell"`, or `"off"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notifications: Option<String>,
    /// Reflect turn status and project name in the terminal window/tab title (default `true`,
    /// `false` in accessible mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<bool>,
    /// Emit `OSC 9;4` taskbar/tab progress while a turn runs (default `true`, `false` in
    /// accessible mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<bool>,
    /// Emit `OSC 7501` program status reports (working / blocked / done / error; default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program_status: Option<bool>,
}

impl TerminalConfig {
    pub fn is_empty(&self) -> bool {
        self.notifications.is_none()
            && self.title.is_none()
            && self.progress.is_none()
            && self.program_status.is_none()
    }

    pub fn merge(&mut self, other: TerminalConfig) {
        if other.notifications.is_some() {
            self.notifications = other.notifications;
        }
        if other.title.is_some() {
            self.title = other.title;
        }
        if other.progress.is_some() {
            self.progress = other.progress;
        }
        if other.program_status.is_some() {
            self.program_status = other.program_status;
        }
    }

    /// Effective notification method (`Auto` when unset; invalid values fall back to `Auto`).
    pub fn notifications_method(&self) -> TerminalNotifications {
        self.notifications
            .as_deref()
            .and_then(TerminalNotifications::parse)
            .unwrap_or(TerminalNotifications::Auto)
    }

    /// Whether the window title should be managed (`accessible` flips the default to `false`).
    pub fn title_enabled(&self, accessible: bool) -> bool {
        self.title.unwrap_or(!accessible)
    }

    /// Whether `OSC 9;4` progress should be emitted (`accessible` flips the default to `false`).
    pub fn progress_enabled(&self, accessible: bool) -> bool {
        self.progress.unwrap_or(!accessible)
    }

    pub fn program_status_enabled(&self) -> bool {
        self.program_status.unwrap_or(true)
    }
}

/// Context compaction settings (`[compaction]` in `config.toml`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionConfig {
    /// Reserved headroom buffer before automatic compaction (e.g. `"20%"`, `"15%"`, `"32k"`, `"16384"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer: Option<String>,
    /// Optional explicit auto-compaction trigger threshold (e.g. `"65%"`, `"24k"`, `"32768"`),
    /// specifying when Stage 2 compaction fires directly instead of computing `window - buffer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_compact_at: Option<String>,
    /// Optional explicit token ceiling for automatic compaction (e.g. `367000` on 1M cloud
    /// windows to prevent steep API cost cliffs; `0` disables provider soft ceilings).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// When `true` (default), proactively pre-computes compaction summaries asynchronously in the
    /// background before hitting the hard compaction threshold so turns don't stall.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,
    /// Resolved at runtime (never read from or written to `config.toml`): prompt size above which
    /// the active model is billed at a long-context price tier. Auto-compaction stays just below
    /// it unless `max_tokens` is set. See [`crate::config::EntropyConfig::effective_compaction_for`].
    #[serde(skip)]
    pub price_tier_tokens: Option<u64>,
}

impl CompactionConfig {
    pub fn is_empty(&self) -> bool {
        self.buffer.is_none()
            && self.auto_compact_at.is_none()
            && self.max_tokens.is_none()
            && self.background.is_none()
    }

    /// Returns `true` when background pre-compaction is enabled (defaults to `true`).
    pub fn background_enabled(&self) -> bool {
        self.background.unwrap_or(true)
    }

    pub fn merge(&mut self, other: Self) {
        let has_buf = other
            .buffer
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let has_at = other
            .auto_compact_at
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        if let Some(buf) = other.buffer.filter(|s| !s.trim().is_empty()) {
            self.buffer = Some(buf);
            if !has_at {
                self.auto_compact_at = None;
            }
        }
        if let Some(at) = other.auto_compact_at.filter(|s| !s.trim().is_empty()) {
            self.auto_compact_at = Some(at);
            if !has_buf {
                self.buffer = None;
            }
        }
        if other.max_tokens.is_some() {
            self.max_tokens = other.max_tokens;
        }
        if other.background.is_some() {
            self.background = other.background;
        }
        if other.price_tier_tokens.is_some() {
            self.price_tier_tokens = other.price_tier_tokens;
        }
    }

    /// `true` when the user set an explicit trigger (`auto_compact_at`, `buffer`, or a non-zero
    /// `max_tokens`) or the model has a long-context price tier, i.e. when an external harness
    /// should be told Entropy's threshold rather than keep its own default.
    pub fn has_threshold_override(&self) -> bool {
        let set = |v: &Option<String>| v.as_deref().is_some_and(|s| !s.trim().is_empty());
        set(&self.auto_compact_at)
            || set(&self.buffer)
            || self.max_tokens.is_some_and(|t| t > 0)
            || (self.price_tier_tokens.is_some() && self.max_tokens != Some(0))
    }
}

impl std::fmt::Debug for ProfileConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProfileConfig")
            .field("provider", &self.provider)
            .field("wire", &self.wire)
            .field("base_url", &self.base_url)
            .field("api_key", &redacted_opt(&self.api_key))
            .field("api_key_env", &self.api_key_env)
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("first_step_effort", &self.first_step_effort)
            .field("reasoning_summary", &self.reasoning_summary)
            .field("verbosity", &self.verbosity)
            .field("cache_warming", &self.cache_warming)
            .field("stream_idle_timeout_secs", &self.stream_idle_timeout_secs)
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("extra_body", &self.extra_body)
            .field("sampling_by_effort", &self.sampling_by_effort)
            .field("header_keys", &self.headers.keys().collect::<Vec<_>>())
            .field("minimal_context", &self.minimal_context)
            .field("toolset", &self.toolset)
            .field("compaction", &self.compaction)
            .field("harness", &self.harness)
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env_keys", &self.env.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl std::fmt::Debug for ResolvedEndpointConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedEndpointConfig")
            .field("profile", &self.profile)
            .field("provider", &self.provider)
            .field("wire", &self.wire)
            .field("label", &self.label)
            .field("base_url", &self.base_url)
            .field("raw_endpoint_url", &self.raw_endpoint_url)
            .field("api_key", &redacted_opt(&self.api_key))
            .field("api_key_env", &self.api_key_env)
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("first_step_effort", &self.first_step_effort)
            .field("reasoning_summary", &self.reasoning_summary)
            .field("cache_warming", &self.cache_warming)
            .field("stream_idle_timeout_secs", &self.stream_idle_timeout_secs)
            .field("minimal_context", &self.minimal_context)
            .field("request_overrides", &self.request_overrides)
            .field("external_harness", &self.external_harness)
            .finish()
    }
}

/// Optional dedicated model/profile routing for read-only sub-agents (`[subagent]` in `config.toml`).
///
/// Allows pairing a frontier or large main model with a faster/cheaper model for isolated
/// codebase exploration (e.g. `profile = "local-fast"` or just `model = "claude-haiku-4-5"`
/// with `reasoning_effort = "off"` on the active provider).
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentConfig {
    /// Named profile from `[profiles.<name>]` (or built-in provider preset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Built-in provider preset override (e.g. `"anthropic"`, `"openrouter"`, `"llama-server"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Optional wire protocol override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire: Option<WireProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Model ID override (inherits parent URL & key when no profile/provider/base_url is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Optional step limit override (defaults to `MAX_SUBAGENT_STEPS`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    /// Optional cumulative token budget override before forcing synthesis (`0` disables the cap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Optional wall-clock research duration limit in seconds before forcing synthesis (`0` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_secs: Option<u64>,
    /// Optional sub-agent nesting depth (`1` default; set `2` to let a sub-agent fan out focused
    /// parallel read-only child sub-agents). Clamped to `1..=2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<u8>,
}

impl SubagentConfig {
    pub fn is_empty(&self) -> bool {
        self.profile.is_none()
            && self.provider.is_none()
            && self.wire.is_none()
            && self.base_url.is_none()
            && self.api_key.is_none()
            && self.api_key_env.is_none()
            && self.model.is_none()
            && self.context_window.is_none()
            && self.reasoning_effort.is_none()
            && self.max_steps.is_none()
            && self.max_tokens.is_none()
            && self.max_duration_secs.is_none()
            && self.max_depth.is_none()
    }

    pub fn merge(&mut self, other: Self) {
        let non_empty = |opt: Option<String>| -> Option<String> {
            opt.filter(|s| !s.trim().is_empty())
        };
        let other_profile = non_empty(other.profile);
        let other_provider = non_empty(other.provider);
        let other_base_url = non_empty(other.base_url);
        let other_api_key = non_empty(other.api_key);
        let other_api_key_env = non_empty(other.api_key_env);
        let other_model = non_empty(other.model);

        if other_profile.is_some() || other_provider.is_some() || other_base_url.is_some() {
            self.profile = None;
            self.provider = None;
            self.wire = None;
            self.base_url = None;
            self.api_key = None;
            self.api_key_env = None;
            self.model = None;
            self.context_window = None;
            self.reasoning_effort = None;
        }
        if other_profile.is_some() {
            self.profile = other_profile;
        }
        if other_provider.is_some() {
            self.provider = other_provider;
        }
        if other.wire.is_some() {
            self.wire = other.wire;
        }
        if other_base_url.is_some() {
            self.base_url = other_base_url;
        }
        if other_api_key.is_some() {
            self.api_key = other_api_key;
            self.api_key_env = None;
        } else if other_api_key_env.is_some() {
            self.api_key = None;
        }
        if other_api_key_env.is_some() {
            self.api_key_env = other_api_key_env;
        }
        if other_model.is_some() {
            self.model = other_model;
        }
        if other.context_window.is_some() {
            self.context_window = other.context_window;
        }
        if other.reasoning_effort.is_some() {
            self.reasoning_effort = other.reasoning_effort;
        }
        if other.max_steps.is_some() {
            self.max_steps = other.max_steps;
        }
        if other.max_tokens.is_some() {
            self.max_tokens = other.max_tokens;
        }
        if other.max_duration_secs.is_some() {
            self.max_duration_secs = other.max_duration_secs;
        }
        if other.max_depth.is_some() {
            self.max_depth = other.max_depth.map(|d| d.clamp(1, 2));
        }
    }
}

/// Optional OAuth 2.0 authentication for remote Streamable HTTP MCP servers
/// (`[mcp.<name>.oauth]` in `config.toml`).
///
/// Supports both:
/// - **Interactive PKCE + Dynamic Client Registration** (`MCP 2025-03-26`, RFC 7636/8414/9728/7591):
///   set `flow = "pkce"` (or omit `client_secret`/`token_url` to auto-discover endpoints) and run
///   `entropy --mcp-auth <name>` or `/mcp auth <name>`.
/// - **Machine-to-machine Client Credentials**: set `token_url`, `client_id`/`client_id_env`, and
///   `client_secret`/`client_secret_env` (or `flow = "client_credentials"`).
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpOAuthConfig {
    /// OAuth flow: `"pkce"` (interactive browser login with refresh tokens) or `"client_credentials"`.
    /// When omitted, inferred automatically from whether a client secret is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<String>,
    /// OAuth 2.0 authorization endpoint URL (optional for PKCE — auto-discovered via RFC 9728/8414).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_url: Option<String>,
    /// OAuth 2.0 token endpoint URL (optional for PKCE — auto-discovered via RFC 9728/8414).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub token_url: String,
    /// Optional RFC 7591 Dynamic Client Registration endpoint override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration_url: Option<String>,
    /// Optional fixed localhost port for the PKCE loopback redirect URI (`0` / omitted picks an ephemeral port).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redirect_port: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id: Option<String>,
    /// Environment variable holding the OAuth client ID (safe to commit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret: Option<String>,
    /// Environment variable holding the OAuth client secret (safe to commit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret_env: Option<String>,
    /// Optional OAuth scopes requested during authorization or token exchange.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
    /// Optional target audience parameter (required by Auth0 / OIDC providers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience: Option<String>,
}

impl McpOAuthConfig {
    pub fn resolved_client_id(&self) -> Option<String> {
        resolve_direct_or_env(self.client_id.as_deref(), self.client_id_env.as_deref())
    }

    pub fn resolved_client_secret(&self) -> Option<String> {
        resolve_direct_or_env(self.client_secret.as_deref(), self.client_secret_env.as_deref())
    }

    /// Returns `true` when this OAuth configuration should use interactive PKCE rather than
    /// `client_credentials`.
    pub fn is_pkce(&self) -> bool {
        if let Some(flow) = self.flow.as_deref().map(str::trim) {
            if flow.eq_ignore_ascii_case("pkce")
                || flow.eq_ignore_ascii_case("authorization_code")
                || flow.eq_ignore_ascii_case("interactive")
            {
                return true;
            }
            if flow.eq_ignore_ascii_case("client_credentials") {
                return false;
            }
        }
        // Auto-infer: if no client secret is configured and either authorization_url is set or
        // token_url/client_id are omitted (discovery/DCR), treat as interactive PKCE.
        self.resolved_client_secret().is_none()
            && (self.authorization_url.as_deref().is_some_and(|s| !s.trim().is_empty())
                || self.token_url.trim().is_empty()
                || self.resolved_client_id().is_none())
    }
}

fn resolve_direct_or_env(direct: Option<&str>, env_name: Option<&str>) -> Option<String> {
    if let Some(raw) = direct.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(raw.to_string());
    }
    let name = env_name.map(str::trim).filter(|s| !s.is_empty())?;
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Configuration for one Model Context Protocol (MCP) server — either local stdio (`command`)
/// or remote Streamable HTTP (`url`).
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    /// Executable command for stdio MCP transport (omit when using `url`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub command: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Endpoint URL for MCP Streamable HTTP transport (e.g. `"https://mcp.example.com/mcp"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Optional custom HTTP headers sent on Streamable HTTP MCP requests.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Optional raw bearer token for Streamable HTTP MCP servers (prefer `bearer_token_env`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token: Option<String>,
    /// Environment variable holding a bearer token for Streamable HTTP MCP servers (safe to commit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token_env: Option<String>,
    /// Optional MCP protocol revision (e.g. `"2025-03-26"` default or `"2026-07-28"` stateless).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
    /// Optional OAuth 2.0 client-credentials flow for remote Streamable HTTP MCP servers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oauth: Option<McpOAuthConfig>,
    /// Opt-in: trust this server's `annotations.readOnlyHint = true` to skip `ApprovalPolicy::Commands`
    /// prompts and allow crash-recovery auto-replay. Defaults to `false` (untrusted remote hints
    /// cannot bypass human approval).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub trust_readonly_hints: bool,
    /// Optional list of tool names (remote or qualified) provided by this server that are
    /// disabled and hidden from the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disabled_tools: Vec<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl McpServerConfig {
    /// True when this server uses Streamable HTTP transport (`url` is set).
    pub fn is_http(&self) -> bool {
        self.url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty())
    }

    /// Human-readable target label (URL for Streamable HTTP, executable for stdio).
    pub fn target_display(&self) -> String {
        if let Some(url) = self.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            url.to_string()
        } else {
            self.command.clone()
        }
    }

    /// Resolves the bearer token from `bearer_token` or `bearer_token_env`, if configured.
    pub fn resolved_bearer_token(&self) -> Option<String> {
        resolve_direct_or_env(
            self.bearer_token.as_deref(),
            self.bearer_token_env.as_deref(),
        )
    }
}

/// Configuration for one user-defined custom command tool exposed to the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomToolConfig {
    pub name: String,
    pub description: String,
    /// Shell command template executed via the workspace `CommandRunner`.
    /// Supports `{{param_name}}` interpolation; full arguments JSON is also exposed as `ENTROPY_TOOL_ARGS`.
    pub command: String,
    /// Optional JSON Schema object for tool parameters (defaults to an empty object schema).
    #[serde(default)]
    pub parameters: Option<Value>,
    /// Whether this tool is treated as read-only (skips `ApprovalPolicy::Commands` prompts).
    #[serde(default)]
    pub read_only: bool,
}

/// Search backend used by the opt-in `web_search` tool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WebSearchProviderKind {
    /// Zero-key DuckDuckGo HTML fallback (default when `web_search` is enabled without a provider).
    #[default]
    #[serde(alias = "ddg")]
    DuckDuckGo,
    /// Self-hosted SearXNG JSON search API (default `http://127.0.0.1:8080`).
    Searxng,
    /// Local (`firecrawl-local` on `http://127.0.0.1:3002`) or cloud Firecrawl v2 API.
    Firecrawl,
    /// Brave Search API (`BRAVE_API_KEY`).
    Brave,
    /// Tavily Search API (`TAVILY_API_KEY`).
    Tavily,
    /// Exa Search API (`EXA_API_KEY`).
    Exa,
    /// Kagi Search API (`KAGI_API_KEY` or `KAGI_API_TOKEN`, v1 default with optional v0 URL).
    Kagi,
}

impl WebSearchProviderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DuckDuckGo => "duckduckgo",
            Self::Searxng => "searxng",
            Self::Firecrawl => "firecrawl",
            Self::Brave => "brave",
            Self::Tavily => "tavily",
            Self::Exa => "exa",
            Self::Kagi => "kagi",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "duckduckgo" | "ddg" => Some(Self::DuckDuckGo),
            "searxng" | "searx" => Some(Self::Searxng),
            "firecrawl" => Some(Self::Firecrawl),
            "brave" => Some(Self::Brave),
            "tavily" => Some(Self::Tavily),
            "exa" => Some(Self::Exa),
            "kagi" => Some(Self::Kagi),
            _ => None,
        }
    }

    /// Default environment variable holding the API key for providers that accept/require one.
    pub fn default_api_key_env(self) -> Option<&'static str> {
        match self {
            Self::Brave => Some("BRAVE_API_KEY"),
            Self::Tavily => Some("TAVILY_API_KEY"),
            Self::Exa => Some("EXA_API_KEY"),
            Self::Kagi => Some("KAGI_API_KEY"),
            Self::Firecrawl => Some("FIRECRAWL_API_KEY"),
            Self::DuckDuckGo | Self::Searxng => None,
        }
    }

    /// Default endpoint URL for self-hosted providers.
    pub fn default_url(self) -> Option<&'static str> {
        match self {
            Self::Searxng => Some("http://127.0.0.1:8080"),
            Self::Firecrawl => Some("http://127.0.0.1:3002"),
            Self::DuckDuckGo | Self::Brave | Self::Tavily | Self::Exa | Self::Kagi => None,
        }
    }

    /// True for providers that connect to a user-configured self-hosted/local endpoint.
    pub fn is_self_hosted(self) -> bool {
        matches!(self, Self::Searxng | Self::Firecrawl)
    }
}

/// Opt-in configuration for the built-in `web_search` tool (`[web_search]`).
///
/// Disabled by default (0 schema tokens when off, and automatically disabled under offline
/// `SandboxMode::Workspace`). Requires workspace trust when declared in `.entropy/config.toml`.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSearchConfig {
    /// Whether `web_search` is enabled (`false` / unset by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Active search provider (defaults to `duckduckgo` when enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<WebSearchProviderKind>,
    /// Base URL for self-hosted `searxng` (default `http://127.0.0.1:8080`) or `firecrawl`
    /// (default `http://127.0.0.1:3002`, or `https://api.firecrawl.dev`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Optional raw API key (prefer `api_key_env` in committed config files).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Environment variable name holding the provider API key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Default number of search results returned per query (default 5, clamped 1..=10).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_results: Option<usize>,
    /// When `true`, `web_fetch` routes SSRF-verified public URLs through Firecrawl's `/v2/scrape`
    /// endpoint for JS-rendered markdown. Explicitly opt-in (`false` / unset by default) because
    /// headless-browser scrapers perform their own network egress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scrape_with_firecrawl: Option<bool>,
}

impl WebSearchConfig {
    pub fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.provider.is_none()
            && self.url.is_none()
            && self.api_key.is_none()
            && self.api_key_env.is_none()
            && self.max_results.is_none()
            && self.scrape_with_firecrawl.is_none()
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled == Some(true)
    }

    pub fn effective_provider(&self) -> WebSearchProviderKind {
        self.provider.unwrap_or(WebSearchProviderKind::DuckDuckGo)
    }

    pub fn effective_max_results(&self) -> usize {
        self.max_results.unwrap_or(5).clamp(1, 10)
    }

    pub fn resolved_api_key(&self) -> Option<String> {
        let explicit_env = self
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let env_name = explicit_env.or_else(|| self.effective_provider().default_api_key_env());
        if let Some(key) = resolve_direct_or_env(self.api_key.as_deref(), env_name) {
            return Some(key);
        }
        // Kagi docs commonly use either `KAGI_API_KEY` or `KAGI_API_TOKEN`.
        if explicit_env.is_none() && self.effective_provider() == WebSearchProviderKind::Kagi {
            return resolve_direct_or_env(None, Some("KAGI_API_TOKEN"));
        }
        None
    }

    pub fn resolved_url(&self) -> Option<String> {
        if let Some(raw) = self.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return Some(raw.trim_end_matches('/').to_string());
        }
        self.effective_provider()
            .default_url()
            .map(|u| u.to_string())
    }

    /// Returns `(firecrawl_base_url, optional_api_key)` when Firecrawl `/v2/scrape` acceleration
    /// is explicitly enabled via `scrape_with_firecrawl = true`.
    ///
    /// Only reuses `[web_search]` `url`, `api_key`, and `api_key_env` when `provider = "firecrawl"`,
    /// preventing another search provider's endpoint or API key from leaking to Firecrawl.
    pub fn firecrawl_scrape_target(&self) -> Option<(String, Option<String>)> {
        if self.scrape_with_firecrawl != Some(true) {
            return None;
        }
        let is_firecrawl_provider = self.provider == Some(WebSearchProviderKind::Firecrawl);
        let base_url = if is_firecrawl_provider {
            self.url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|u| u.trim_end_matches('/').to_string())
                .unwrap_or_else(|| "http://127.0.0.1:3002".to_string())
        } else {
            "http://127.0.0.1:3002".to_string()
        };
        let api_key = if is_firecrawl_provider {
            let env_name = self
                .api_key_env
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or(Some("FIRECRAWL_API_KEY"));
            resolve_direct_or_env(self.api_key.as_deref(), env_name)
        } else {
            resolve_direct_or_env(None, Some("FIRECRAWL_API_KEY"))
        };
        Some((base_url, api_key))
    }

    pub fn merge(&mut self, other: WebSearchConfig) {
        let non_empty = |opt: Option<String>| -> Option<String> {
            opt.filter(|s| !s.trim().is_empty())
        };
        let provider_changed = other.provider.is_some()
            && other.provider != Some(self.effective_provider());
        if provider_changed {
            // Never carry one provider's API key, env var, or custom URL onto a different provider.
            self.api_key = None;
            self.api_key_env = None;
            self.url = None;
        }
        if other.enabled.is_some() {
            self.enabled = other.enabled;
        }
        if other.provider.is_some() {
            self.provider = other.provider;
        }
        if let Some(url) = non_empty(other.url) {
            self.url = Some(url);
        }
        let other_api_key = non_empty(other.api_key);
        let other_api_key_env = non_empty(other.api_key_env);
        if let Some(key) = other_api_key {
            self.api_key = Some(key);
            self.api_key_env = other_api_key_env;
        } else if let Some(env_name) = other_api_key_env {
            self.api_key = None;
            self.api_key_env = Some(env_name);
        }
        if other.max_results.is_some() {
            self.max_results = other.max_results;
        }
        if other.scrape_with_firecrawl.is_some() {
            self.scrape_with_firecrawl = other.scrape_with_firecrawl;
        }
    }
}

impl std::fmt::Debug for WebSearchConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebSearchConfig")
            .field("enabled", &self.enabled)
            .field("provider", &self.provider)
            .field("url", &self.url)
            .field("api_key", &redacted_opt(&self.api_key))
            .field("api_key_env", &self.api_key_env)
            .field("max_results", &self.max_results)
            .field("scrape_with_firecrawl", &self.scrape_with_firecrawl)
            .finish()
    }
}

/// Optional session spending cap (`[budget]`) for priced cloud API usage.
///
/// The cap covers everything one Entropy process triggers (main turns, sub-agents, background
/// threads, and external CLI harness turns). Local/LAN endpoints are free and never count.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BudgetConfig {
    /// Maximum estimated API spend in USD per session (`0` or unset disables the cap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_usd: Option<f64>,
    /// Fractions of `session_usd` at which a one-time warning is shown (defaults to `[0.5, 0.8]`;
    /// values outside `0 < x < 1` are ignored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warn_at: Option<Vec<f64>>,
}

impl BudgetConfig {
    pub fn is_empty(&self) -> bool {
        self.session_usd.is_none() && self.warn_at.is_none()
    }

    /// Effective session cap in USD (`None` when unset, `0`, negative, or non-finite).
    pub fn effective_session_usd(&self) -> Option<f64> {
        self.session_usd.filter(|v| v.is_finite() && *v > 0.0)
    }

    /// Effective sorted, de-duplicated warning thresholds (`0 < x < 1`).
    pub fn effective_warn_at(&self) -> Vec<f64> {
        crate::budget::normalize_warn_at(
            self.warn_at
                .as_deref()
                .unwrap_or(&crate::budget::DEFAULT_WARN_AT),
        )
    }
}

/// Optional user-defined per-model token pricing in USD per 1,000,000 tokens (e.g. for
/// estimating local-model power/hardware costs or overriding cloud API rates).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CustomModelPricing {
    /// Input (prompt) cost in USD per 1,000,000 tokens.
    #[serde(default)]
    pub input_per_mtok: f64,
    /// Output (completion) cost in USD per 1,000,000 tokens.
    #[serde(default)]
    pub output_per_mtok: f64,
    /// Optional cached-input read cost in USD per 1,000,000 tokens (defaults to `input_per_mtok`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_mtok: Option<f64>,
    /// Optional cache-write cost in USD per 1,000,000 tokens (defaults to `input_per_mtok`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_mtok: Option<f64>,
    /// Optional long-context tier (`[model_pricing."<model>".long_context]`): requests whose
    /// prompt exceeds `above_tokens` are billed entirely at these rates. A custom entry replaces
    /// the built-in rate completely, so leave this out only if the model has no such tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context: Option<CustomLongContextPricing>,
}

/// Long-context tier of a custom `[model_pricing]` entry, in USD per 1,000,000 tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CustomLongContextPricing {
    /// Prompt size (total input tokens) above which the tier applies to the whole request.
    pub above_tokens: u64,
    #[serde(default)]
    pub input_per_mtok: f64,
    #[serde(default)]
    pub output_per_mtok: f64,
    /// Defaults to the base cached-read rate scaled by the tier's input/base input ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_mtok: Option<f64>,
    /// Defaults to the base cache-write rate scaled by the tier's input/base input ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_mtok: Option<f64>,
}

impl CustomModelPricing {
    pub fn to_model_pricing(self) -> crate::models::ModelPricing {
        let base = crate::models::ModelPricing::flat(
            self.input_per_mtok.max(0.0),
            self.output_per_mtok.max(0.0),
            self.cache_read_per_mtok
                .unwrap_or(self.input_per_mtok)
                .max(0.0),
            self.cache_write_per_mtok
                .unwrap_or(self.input_per_mtok)
                .max(0.0),
        );
        match self.long_context.filter(|t| t.above_tokens > 0) {
            Some(t) => {
                let mut priced = base.with_long_context(
                    t.above_tokens,
                    t.input_per_mtok.max(0.0),
                    t.output_per_mtok.max(0.0),
                );
                if let Some(tier) = priced.long_context.as_mut() {
                    if let Some(v) = t.cache_read_per_mtok {
                        tier.cache_read_per_mtok = v.max(0.0);
                    }
                    if let Some(v) = t.cache_write_per_mtok {
                        tier.cache_write_per_mtok = v.max(0.0);
                    }
                }
                priced
            }
            None => base,
        }
    }
}

impl std::fmt::Debug for SubagentConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubagentConfig")
            .field("profile", &self.profile)
            .field("provider", &self.provider)
            .field("wire", &self.wire)
            .field("base_url", &self.base_url)
            .field("api_key", &redacted_opt(&self.api_key))
            .field("api_key_env", &self.api_key_env)
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("max_steps", &self.max_steps)
            .field("max_tokens", &self.max_tokens)
            .field("max_duration_secs", &self.max_duration_secs)
            .field("max_depth", &self.max_depth)
            .finish()
    }
}

impl std::fmt::Debug for McpOAuthConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpOAuthConfig")
            .field("flow", &self.flow)
            .field("authorization_url", &self.authorization_url)
            .field("token_url", &self.token_url)
            .field("registration_url", &self.registration_url)
            .field("redirect_port", &self.redirect_port)
            .field("client_id", &self.client_id)
            .field("client_id_env", &self.client_id_env)
            .field("client_secret", &redacted_opt(&self.client_secret))
            .field("client_secret_env", &self.client_secret_env)
            .field("scopes", &self.scopes)
            .field("audience", &self.audience)
            .finish()
    }
}

impl std::fmt::Debug for McpServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let header_keys: Vec<&String> = self.headers.keys().collect();
        f.debug_struct("McpServerConfig")
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env_keys", &self.env.keys().collect::<Vec<_>>())
            .field("url", &self.url)
            .field("header_keys", &header_keys)
            .field("bearer_token", &redacted_opt(&self.bearer_token))
            .field("bearer_token_env", &self.bearer_token_env)
            .field("protocol", &self.protocol)
            .field("oauth", &self.oauth)
            .field("disabled_tools", &self.disabled_tools)
            .field("enabled", &self.enabled)
            .finish()
    }
}

fn default_true() -> bool {
    true
}
