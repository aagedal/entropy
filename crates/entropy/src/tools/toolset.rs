//! Composable tool selection (`ToolSet`), built-in presets, and TOML config overrides.
//!
//! Unifies which built-in and optional tools are exposed in schemas, executed at runtime,
//! described in the system prompt, and edited in the interactive `/tools` overlay.

use serde::{Deserialize, Serialize};

use crate::edit::EditMode;

/// Logical grouping of tools shown in the `/tools` overlay and documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToolCategory {
    Core,
    Workflow,
    Optional,
}

impl ToolCategory {
    pub const ALL: [Self; 3] = [Self::Core, Self::Workflow, Self::Optional];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Core => "Core",
            Self::Workflow => "Workflow",
            Self::Optional => "Optional & External",
        }
    }
}

/// Every toggleable built-in or external tool group in Entropy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolId {
    Read,
    Glob,
    Grep,
    Write,
    Edit,
    ApplyPatch,
    Bash,
    Subagent,
    Swarm,
    Board,
    Tasks,
    AskUser,
    Memory,
    GitRead,
    Batch,
    SessionSearch,
    WebFetch,
    WebSearch,
    Lsp,
    Mcp,
    Custom,
}

impl ToolId {
    /// Canonical display order for UI overlays and config serialization.
    pub const ALL: [Self; 21] = [
        Self::Read,
        Self::Glob,
        Self::Grep,
        Self::Write,
        Self::Edit,
        Self::ApplyPatch,
        Self::Bash,
        Self::Subagent,
        Self::Swarm,
        Self::Board,
        Self::Tasks,
        Self::AskUser,
        Self::Memory,
        Self::GitRead,
        Self::Batch,
        Self::SessionSearch,
        Self::WebFetch,
        Self::WebSearch,
        Self::Lsp,
        Self::Mcp,
        Self::Custom,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Glob => "glob",
            Self::Grep => "grep",
            Self::Write => "write",
            Self::Edit => "edit",
            Self::ApplyPatch => "apply_patch",
            Self::Bash => "bash",
            Self::Subagent => "subagent",
            Self::Swarm => "swarm",
            Self::Board => "board",
            Self::Tasks => "tasks",
            Self::AskUser => "ask_user",
            Self::Memory => "memory",
            Self::GitRead => "git_read",
            Self::Batch => "batch",
            Self::SessionSearch => "session_search",
            Self::WebFetch => "web_fetch",
            Self::WebSearch => "web_search",
            Self::Lsp => "lsp",
            Self::Mcp => "mcp",
            Self::Custom => "custom",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "read" => Some(Self::Read),
            "glob" | "find" => Some(Self::Glob),
            "grep" | "search" => Some(Self::Grep),
            "write" => Some(Self::Write),
            "edit" => Some(Self::Edit),
            "apply_patch" | "patch" => Some(Self::ApplyPatch),
            "bash" | "shell" => Some(Self::Bash),
            "subagent" | "subagents" | "agents" => Some(Self::Subagent),
            "swarm" | "async_subagent" => Some(Self::Swarm),
            "board" | "scratchpad" => Some(Self::Board),
            "tasks" | "todo" | "todos" => Some(Self::Tasks),
            "ask_user" | "ask" => Some(Self::AskUser),
            "memory" | "project_memory" => Some(Self::Memory),
            "git_read" | "git" => Some(Self::GitRead),
            "batch" | "batch_query" | "codemode" | "code_mode" => Some(Self::Batch),
            "session_search" | "recall" | "history_search" => Some(Self::SessionSearch),
            "web_fetch" | "webfetch" | "fetch" => Some(Self::WebFetch),
            "web_search" | "websearch" => Some(Self::WebSearch),
            "lsp" => Some(Self::Lsp),
            "mcp" => Some(Self::Mcp),
            "custom" | "custom_tools" => Some(Self::Custom),
            _ => None,
        }
    }

    pub const fn category(self) -> ToolCategory {
        match self {
            Self::Read
            | Self::Glob
            | Self::Grep
            | Self::Write
            | Self::Edit
            | Self::ApplyPatch
            | Self::Bash => ToolCategory::Core,
            Self::Subagent | Self::Swarm | Self::Board | Self::Tasks | Self::AskUser | Self::Memory => {
                ToolCategory::Workflow
            }
            Self::GitRead
            | Self::Batch
            | Self::SessionSearch
            | Self::WebFetch
            | Self::WebSearch
            | Self::Lsp
            | Self::Mcp
            | Self::Custom => ToolCategory::Optional,
        }
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::Read => "Read files, dirs, batches, images, and symbol outlines",
            Self::Glob => "Find files by glob pattern (.gitignore-aware)",
            Self::Grep => "Search file contents with regex/literal matching",
            Self::Write => "Create or overwrite files (with chunked-write guard)",
            Self::Edit => "Surgical multi-strategy or hashline file edits",
            Self::ApplyPatch => "Apply multi-file structured patches or unified diffs atomically",
            Self::Bash => "Run shell commands with output compaction & bg jobs",
            Self::Subagent => "Delegate isolated read-only, verify, or worktree tasks",
            Self::Swarm => "Async sub-agent controls (background, wait, steer, cancel, dry-run)",
            Self::Board => "Shared session coordination board for main agent & sub-agents",
            Self::Tasks => "Persisted session checklist (survives compaction)",
            Self::AskUser => "Interactive multiple-choice clarification prompt",
            Self::Memory => "Read or update durable notes in .entropy/MEMORY.md",
            Self::GitRead => "Read-only Git status, diff, log, show, blame (no shell)",
            Self::Batch => "Scripted read-only query pipelines (chain glob/grep/read/outline/git)",
            Self::SessionSearch => "BM25 cross-session transcript search to recall past fixes",
            Self::WebFetch => "Fetch bounded HTTP/HTTPS pages as Markdown (network)",
            Self::WebSearch => "Search the web (DuckDuckGo or configured provider)",
            Self::Lsp => "Semantic LSP lookup, diagnostics, and refactors (if active)",
            Self::Mcp => "Configured MCP server tools, resources, and prompts",
            Self::Custom => "User-defined [[tools]] shell templates from config.toml",
        }
    }

    /// Approximate Step-0 JSON schema token cost (`~4 bytes/token`) when active.
    pub const fn estimated_schema_tokens(self, edit_mode: EditMode, bash_only: bool) -> usize {
        match self {
            Self::Read => 112,
            Self::Glob => 56,
            Self::Grep => 116,
            Self::Write => 76,
            Self::Edit => match edit_mode {
                EditMode::Replace => 132,
                EditMode::Hashline => 185,
            },
            Self::ApplyPatch => 105,
            Self::Bash => {
                if bash_only {
                    72
                } else {
                    120
                }
            }
            Self::Subagent => 120,
            Self::Swarm => 55,
            Self::Board => 96,
            Self::Tasks => 138,
            Self::AskUser => 138,
            Self::Memory => 76,
            Self::GitRead => 98,
            Self::Batch => 125,
            Self::SessionSearch => 62,
            Self::WebFetch => 82,
            Self::WebSearch => 78,
            Self::Lsp => 170,
            Self::Mcp => 0,
            Self::Custom => 0,
        }
    }
}

/// Built-in curated toolset presets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ToolPreset {
    /// Balanced toolset that works reliably across both small local models and large frontier models.
    #[default]
    Default,
    /// Compact 4-tool coding core (`read`, `write`, `edit`, `bash`) with minimal schema overhead.
    Lean,
    /// Bash-only mode for maximum context efficiency (best suited for large models & tight windows).
    Minimal,
    /// Safe read-only exploration (`read`, `glob`, `grep`, `git_read`, plus read-only `lsp` and `subagent`).
    ReadOnly,
    /// Pure chat mode with all tools disabled (0 schema tokens).
    ChatOnly,
    /// Every built-in, swarm, memory, git, and web tool enabled (best suited for large capable models).
    All,
}

impl ToolPreset {
    pub const ALL: [Self; 6] = [
        Self::Default,
        Self::Lean,
        Self::Minimal,
        Self::ReadOnly,
        Self::ChatOnly,
        Self::All,
    ];

    pub const fn config_value(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Lean => "lean",
            Self::Minimal => "minimal",
            Self::ReadOnly => "read-only",
            Self::ChatOnly => "chat-only",
            Self::All => "all",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Lean => "Lean",
            Self::Minimal => "Minimal",
            Self::ReadOnly => "Read-Only",
            Self::ChatOnly => "Chat Only",
            Self::All => "All Tools",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Default => "Balanced core + workflow tools (great for small local & large models)",
            Self::Lean => "Core 4 primitives (read, write, edit, bash) for low token overhead",
            Self::Minimal => "Bash-only mode for maximum context efficiency (best for large models)",
            Self::ReadOnly => "Read-only code & Git exploration (no edits or shell execution)",
            Self::ChatOnly => "No tools enabled (0 schema tokens; pure chat and Q&A)",
            Self::All => "All built-in, swarm, memory, git & web tools (best for large models)",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "default" | "entropy" | "entropy-default" | "standard" => Some(Self::Default),
            "lean" | "core" | "core4" | "compact" => Some(Self::Lean),
            "minimal" | "min" | "bash-only" | "bash" => Some(Self::Minimal),
            "read-only" | "readonly" | "ro" | "explore" | "review" | "plan" => Some(Self::ReadOnly),
            "chat-only" | "chatonly" | "chat" | "none" | "no-tools" => Some(Self::ChatOnly),
            "all" | "all-tools" | "full" | "swarm" => Some(Self::All),
            _ => None,
        }
    }
}

/// Concrete set of enabled tools for a session, turn, or model profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSet {
    pub read: bool,
    pub glob: bool,
    pub grep: bool,
    pub write: bool,
    pub edit: bool,
    pub apply_patch: bool,
    pub bash: bool,
    pub subagent: bool,
    pub swarm: bool,
    pub board: bool,
    pub tasks: bool,
    pub ask_user: bool,
    pub memory: bool,
    pub git_read: bool,
    pub batch: bool,
    pub session_search: bool,
    pub web_fetch: bool,
    pub web_search: bool,
    pub lsp: bool,
    pub mcp: bool,
    pub custom: bool,
}

impl Default for ToolSet {
    fn default() -> Self {
        Self::from_preset(ToolPreset::Default)
    }
}

impl ToolSet {
    /// All tools disabled (useful as a base for explicit `--tools` allowlists).
    pub const fn empty() -> Self {
        Self {
            read: false,
            glob: false,
            grep: false,
            write: false,
            edit: false,
            apply_patch: false,
            bash: false,
            subagent: false,
            swarm: false,
            board: false,
            tasks: false,
            ask_user: false,
            memory: false,
            git_read: false,
            batch: false,
            session_search: false,
            web_fetch: false,
            web_search: false,
            lsp: false,
            mcp: false,
            custom: false,
        }
    }

    /// Constructs the concrete toolset for a built-in [`ToolPreset`].
    pub const fn from_preset(preset: ToolPreset) -> Self {
        match preset {
            ToolPreset::Default => Self {
                read: true,
                glob: true,
                grep: true,
                write: true,
                edit: true,
                apply_patch: false,
                bash: true,
                subagent: true,
                swarm: false,
                board: false,
                tasks: true,
                ask_user: true,
                memory: false,
                git_read: false,
                batch: false,
                session_search: false,
                web_fetch: false,
                web_search: false,
                lsp: true,
                mcp: true,
                custom: true,
            },
            ToolPreset::Lean => Self {
                read: true,
                glob: false,
                grep: false,
                write: true,
                edit: true,
                apply_patch: false,
                bash: true,
                subagent: false,
                swarm: false,
                board: false,
                tasks: false,
                ask_user: false,
                memory: false,
                git_read: false,
                batch: false,
                session_search: false,
                web_fetch: false,
                web_search: false,
                lsp: false,
                mcp: false,
                custom: false,
            },
            ToolPreset::Minimal => Self {
                read: false,
                glob: false,
                grep: false,
                write: false,
                edit: false,
                apply_patch: false,
                bash: true,
                subagent: false,
                swarm: false,
                board: false,
                tasks: false,
                ask_user: false,
                memory: false,
                git_read: false,
                batch: false,
                session_search: false,
                web_fetch: false,
                web_search: false,
                lsp: false,
                mcp: false,
                custom: false,
            },
            ToolPreset::ReadOnly => Self {
                read: true,
                glob: true,
                grep: true,
                write: false,
                edit: false,
                apply_patch: false,
                bash: false,
                subagent: true,
                swarm: false,
                board: false,
                tasks: false,
                ask_user: false,
                memory: false,
                git_read: true,
                batch: false,
                session_search: false,
                web_fetch: false,
                web_search: false,
                lsp: true,
                mcp: false,
                custom: false,
            },
            ToolPreset::ChatOnly => Self::empty(),
            ToolPreset::All => Self {
                read: true,
                glob: true,
                grep: true,
                write: true,
                edit: true,
                apply_patch: true,
                bash: true,
                subagent: true,
                swarm: true,
                board: true,
                tasks: true,
                ask_user: true,
                memory: true,
                git_read: true,
                batch: true,
                session_search: true,
                web_fetch: true,
                web_search: true,
                lsp: true,
                mcp: true,
                custom: true,
            },
        }
    }

    pub const fn is_enabled(&self, id: ToolId) -> bool {
        match id {
            ToolId::Read => self.read,
            ToolId::Glob => self.glob,
            ToolId::Grep => self.grep,
            ToolId::Write => self.write,
            ToolId::Edit => self.edit,
            ToolId::ApplyPatch => self.apply_patch,
            ToolId::Bash => self.bash,
            ToolId::Subagent => self.subagent,
            ToolId::Swarm => self.swarm,
            ToolId::Board => self.board,
            ToolId::Tasks => self.tasks,
            ToolId::AskUser => self.ask_user,
            ToolId::Memory => self.memory,
            ToolId::GitRead => self.git_read,
            ToolId::Batch => self.batch,
            ToolId::SessionSearch => self.session_search,
            ToolId::WebFetch => self.web_fetch,
            ToolId::WebSearch => self.web_search,
            ToolId::Lsp => self.lsp,
            ToolId::Mcp => self.mcp,
            ToolId::Custom => self.custom,
        }
    }

    pub fn set(&mut self, id: ToolId, enabled: bool) {
        match id {
            ToolId::Read => self.read = enabled,
            ToolId::Glob => self.glob = enabled,
            ToolId::Grep => self.grep = enabled,
            ToolId::Write => self.write = enabled,
            ToolId::Edit => self.edit = enabled,
            ToolId::ApplyPatch => self.apply_patch = enabled,
            ToolId::Bash => self.bash = enabled,
            ToolId::Subagent => self.subagent = enabled,
            ToolId::Swarm => self.swarm = enabled,
            ToolId::Board => self.board = enabled,
            ToolId::Tasks => self.tasks = enabled,
            ToolId::AskUser => self.ask_user = enabled,
            ToolId::Memory => self.memory = enabled,
            ToolId::GitRead => self.git_read = enabled,
            ToolId::Batch => self.batch = enabled,
            ToolId::SessionSearch => self.session_search = enabled,
            ToolId::WebFetch => self.web_fetch = enabled,
            ToolId::WebSearch => self.web_search = enabled,
            ToolId::Lsp => self.lsp = enabled,
            ToolId::Mcp => self.mcp = enabled,
            ToolId::Custom => self.custom = enabled,
        }
    }

    pub fn toggle(&mut self, id: ToolId) -> bool {
        let next = !self.is_enabled(id);
        self.set(id, next);
        next
    }

    /// Returns `true` when `bash` is the sole enabled tool (Minimal / bash-only mode).
    pub const fn is_bash_only(&self) -> bool {
        self.bash
            && !self.read
            && !self.glob
            && !self.grep
            && !self.write
            && !self.edit
            && !self.apply_patch
            && !self.subagent
            && !self.swarm
            && !self.board
            && !self.tasks
            && !self.ask_user
            && !self.memory
            && !self.git_read
            && !self.batch
            && !self.session_search
            && !self.web_fetch
            && !self.web_search
            && !self.lsp
            && !self.mcp
            && !self.custom
    }

    /// Returns `true` when all tools are disabled (`ChatOnly` / pure chat mode).
    pub const fn is_empty(&self) -> bool {
        !self.read
            && !self.glob
            && !self.grep
            && !self.write
            && !self.edit
            && !self.apply_patch
            && !self.bash
            && !self.subagent
            && !self.swarm
            && !self.board
            && !self.tasks
            && !self.ask_user
            && !self.memory
            && !self.git_read
            && !self.batch
            && !self.session_search
            && !self.web_fetch
            && !self.web_search
            && !self.lsp
            && !self.mcp
            && !self.custom
    }

    /// Returns `true` when no file-mutating or shell-execution tools are enabled.
    pub const fn is_read_only(&self) -> bool {
        !self.write && !self.edit && !self.apply_patch && !self.bash
    }

    /// Returns `true` when any file-editing tool (`write`, `edit`, or `apply_patch`) is enabled.
    pub const fn allows_edits(&self) -> bool {
        self.write || self.edit || self.apply_patch
    }

    /// Returns `true` when either `web_fetch` or `web_search` is enabled.
    pub const fn has_web_tools(&self) -> bool {
        self.web_fetch || self.web_search
    }

    /// Narrows a base toolset for read-only Plan mode (or `--no-edits --no-bash`).
    ///
    /// - If `self` is bash-only ([`ToolPreset::Minimal`]), falls back to [`ToolPreset::ReadOnly`]
    ///   so Plan mode remains useful when starting from Minimal mode.
    /// - Otherwise, intersects `self` with [`ToolPreset::ReadOnly`] (bitwise AND of each tool
    ///   flag) so stricter toolsets like [`ToolPreset::ChatOnly`] or `--tools read` stay narrowed
    ///   instead of widening to all read-only tools.
    pub const fn for_plan_mode(self) -> Self {
        let ro = Self::from_preset(ToolPreset::ReadOnly);
        if self.is_bash_only() {
            return ro;
        }
        Self {
            read: self.read && ro.read,
            glob: self.glob && ro.glob,
            grep: self.grep && ro.grep,
            write: self.write && ro.write,
            edit: self.edit && ro.edit,
            apply_patch: self.apply_patch && ro.apply_patch,
            bash: self.bash && ro.bash,
            subagent: self.subagent && ro.subagent,
            swarm: self.swarm && ro.swarm,
            board: self.board && ro.board,
            tasks: self.tasks && ro.tasks,
            ask_user: self.ask_user && ro.ask_user,
            memory: self.memory && ro.memory,
            git_read: self.git_read && ro.git_read,
            batch: self.batch && ro.batch,
            session_search: self.session_search && ro.session_search,
            web_fetch: self.web_fetch && ro.web_fetch,
            web_search: self.web_search && ro.web_search,
            lsp: self.lsp && ro.lsp,
            mcp: self.mcp && ro.mcp,
            custom: self.custom && ro.custom,
        }
    }

    /// Returns the matching built-in preset, or `None` when customized.
    pub fn matching_preset(&self) -> Option<ToolPreset> {
        ToolPreset::ALL
            .into_iter()
            .find(|&p| Self::from_preset(p) == *self)
    }

    /// Human-readable name for the active preset (or `"Custom"`).
    pub fn preset_label(&self) -> &'static str {
        self.matching_preset()
            .map(ToolPreset::label)
            .unwrap_or("Custom")
    }

    /// Count of enabled tool slots in this `ToolSet`.
    pub fn enabled_count(&self) -> usize {
        ToolId::ALL.into_iter().filter(|&id| self.is_enabled(id)).count()
    }

    /// Returns enabled tool IDs in canonical order.
    pub fn enabled_ids(&self) -> Vec<ToolId> {
        ToolId::ALL
            .into_iter()
            .filter(|&id| self.is_enabled(id))
            .collect()
    }

    /// Estimates Step-0 schema token cost for the built-in tools enabled in this set.
    ///
    /// `lsp_available` should be `true` only when an LSP server is configured/active so unconfigured
    /// LSP adds 0 tokens (matching runtime behavior).
    pub fn estimated_schema_tokens(&self, edit_mode: EditMode, lsp_available: bool) -> usize {
        let bash_only = self.is_bash_only();
        ToolId::ALL
            .into_iter()
            .filter(|&id| {
                if !self.is_enabled(id) {
                    return false;
                }
                if id == ToolId::Lsp && !lsp_available {
                    return false;
                }
                true
            })
            .map(|id| id.estimated_schema_tokens(edit_mode, bash_only))
            .sum()
    }

    /// Serializes this `ToolSet` into the most compact [`ToolSetConfig`] diff against a built-in preset.
    pub fn to_config(&self) -> ToolSetConfig {
        if let Some(preset) = self.matching_preset() {
            return ToolSetConfig {
                preset: Some(preset),
                enabled: Vec::new(),
                disabled: Vec::new(),
            };
        }
        let mut best_preset = ToolPreset::Default;
        let mut best_diff = usize::MAX;

        for preset in ToolPreset::ALL {
            let base = Self::from_preset(preset);
            let diff = ToolId::ALL
                .into_iter()
                .filter(|&id| self.is_enabled(id) != base.is_enabled(id))
                .count();
            if diff < best_diff {
                best_diff = diff;
                best_preset = preset;
            }
        }
        let base = Self::from_preset(best_preset);
        let mut enabled = Vec::new();
        let mut disabled = Vec::new();
        for id in ToolId::ALL {
            match (base.is_enabled(id), self.is_enabled(id)) {
                (false, true) => enabled.push(id.as_str().to_string()),
                (true, false) => disabled.push(id.as_str().to_string()),
                _ => {}
            }
        }
        ToolSetConfig {
            preset: Some(best_preset),
            enabled,
            disabled,
        }
    }

    /// Parses a CLI `--tools` specification.
    ///
    /// Supports:
    /// - Explicit allowlist: `"read,write,edit,bash"` (only listed tools are enabled)
    /// - Preset name: `"lean"`, `"minimal"`, `"default"`, `"read-only"`
    /// - Delta modifiers against `base`: `"+web_search,-tasks,-ask_user"` (when every token starts
    ///   with `+` or `-`)
    /// - `"none"` to disable all tools.
    pub fn parse_cli_spec(raw: &str, base: Self) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("empty --tools specification".into());
        }
        if trimmed.eq_ignore_ascii_case("none") {
            return Ok(Self::empty());
        }
        let parts: Vec<&str> = trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err("empty --tools specification".into());
        }
        if parts.len() == 1
            && !parts[0].starts_with('+')
            && !parts[0].starts_with('-')
            && let Some(preset) = ToolPreset::parse(parts[0])
            && ToolId::parse(parts[0]).is_none()
        {
            return Ok(Self::from_preset(preset));
        }
        let all_deltas = parts.iter().all(|p| p.starts_with('+') || p.starts_with('-'));
        let mut out = if all_deltas { base } else { Self::empty() };
        for part in parts {
            if let Some(rest) = part.strip_prefix('+') {
                let id = ToolId::parse(rest)
                    .ok_or_else(|| format!("unknown tool `{rest}` in `--tools`"))?;
                out.set(id, true);
            } else if let Some(rest) = part.strip_prefix('-') {
                let id = ToolId::parse(rest)
                    .ok_or_else(|| format!("unknown tool `{rest}` in `--tools`"))?;
                out.set(id, false);
            } else if all_deltas {
                unreachable!()
            } else if let Some(id) = ToolId::parse(part) {
                out.set(id, true);
            } else if let Some(preset) = ToolPreset::parse(part) {
                let preset_set = Self::from_preset(preset);
                for id in ToolId::ALL {
                    if preset_set.is_enabled(id) {
                        out.set(id, true);
                    }
                }
            } else {
                return Err(format!("unknown tool or preset `{part}` in `--tools`"));
            }
        }
        Ok(out)
    }
}

/// Serializable toolset selection stored in `config.toml` (`[toolset]`, `[profiles.<name>.toolset]`,
/// and `[model_tools."<model>"]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSetConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<ToolPreset>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub enabled: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disabled: Vec<String>,
}

impl ToolSetConfig {
    pub fn is_empty(&self) -> bool {
        self.preset.is_none() && self.enabled.is_empty() && self.disabled.is_empty()
    }

    /// Resolves this config into a concrete [`ToolSet`] starting from `fallback` when `preset` is unset.
    pub fn resolve_over(&self, fallback: ToolSet) -> ToolSet {
        let mut set = match self.preset {
            Some(p) => ToolSet::from_preset(p),
            None => fallback,
        };
        for name in &self.enabled {
            if let Some(id) = ToolId::parse(name) {
                set.set(id, true);
            }
        }
        for name in &self.disabled {
            if let Some(id) = ToolId::parse(name) {
                set.set(id, false);
            }
        }
        set
    }

    /// Returns any unrecognized tool names in `enabled` or `disabled` for config validation warnings.
    pub fn unknown_tool_names(&self) -> Vec<&str> {
        self.enabled
            .iter()
            .chain(self.disabled.iter())
            .map(String::as_str)
            .filter(|name| ToolId::parse(name).is_none())
            .collect()
    }

    /// Layers a higher-precedence [`ToolSetConfig`] over `self`.
    ///
    /// When `other` specifies an explicit `preset`, it replaces `self` cleanly; when `other`
    /// only carries `enabled`/`disabled` deltas (`preset: None`), those deltas are layered onto
    /// `self` so restrictive global presets or disabled tools are preserved instead of wiped.
    pub fn merge_over(&mut self, other: Self) {
        if other.is_empty() {
            return;
        }
        if other.preset.is_some() {
            *self = other;
            return;
        }
        for name in other.enabled {
            if let Some(id) = ToolId::parse(&name) {
                self.disabled
                    .retain(|d| ToolId::parse(d) != Some(id));
                if !self.enabled.iter().any(|e| ToolId::parse(e) == Some(id)) {
                    self.enabled.push(name);
                }
            } else if !self.enabled.contains(&name) {
                self.enabled.push(name);
            }
        }
        for name in other.disabled {
            if let Some(id) = ToolId::parse(&name) {
                self.enabled
                    .retain(|e| ToolId::parse(e) != Some(id));
                if !self.disabled.iter().any(|d| ToolId::parse(d) == Some(id)) {
                    self.disabled.push(name);
                }
            } else if !self.disabled.contains(&name) {
                self.disabled.push(name);
            }
        }
    }

    /// Converts an untrusted project [`ToolSetConfig`] into a pure `disabled`-only mask (no
    /// `preset`, no `enabled`) containing every tool that `other` would disable.
    ///
    /// Layering the returned mask via [`Self::merge_over`] can only *narrow* an existing base,
    /// profile, or model toolset and can never overwrite a restrictive profile (e.g. `read-only` or
    /// `chat-only`) with a materialized preset.
    pub fn restrictive_disable_mask(&self) -> Self {
        if self.is_empty() {
            return Self::default();
        }
        let allowed = self.resolve_over(ToolSet::from_preset(ToolPreset::All));
        let disabled = ToolId::ALL
            .into_iter()
            .filter(|&id| !allowed.is_enabled(id))
            .map(|id| id.as_str().to_string())
            .collect();
        Self {
            preset: None,
            enabled: Vec::new(),
            disabled,
        }
    }

    /// Intersects `self` with an untrusted project's safe [`ToolSetConfig`] override relative to
    /// `base`, guaranteeing that an untrusted project config can only *narrow* (disable) tools and
    /// can never re-enable a tool disabled by the user's global configuration.
    pub fn merge_restrictive_over(&mut self, base: ToolSet, other: Self) {
        if other.is_empty() {
            return;
        }
        let cur = self.resolve_over(base);
        let candidate = other.resolve_over(cur);
        let mut narrowed = ToolSet::from_preset(ToolPreset::ChatOnly);
        for id in ToolId::ALL {
            if cur.is_enabled(id) && candidate.is_enabled(id) {
                narrowed.set(id, true);
            }
        }
        *self = narrowed.to_config();
    }

    /// Returns `true` when this config requests Minimal (bash-only) mode or enables
    /// write/execution/network/external tools beyond safe restrictive overrides.
    pub fn has_sensitive_project_settings(&self) -> bool {
        if matches!(
            self.preset,
            Some(ToolPreset::Minimal | ToolPreset::All | ToolPreset::Default)
        ) {
            return true;
        }
        if self.enabled.iter().any(|name| {
            matches!(
                ToolId::parse(name),
                Some(
                    ToolId::Bash
                        | ToolId::Write
                        | ToolId::Edit
                        | ToolId::ApplyPatch
                        | ToolId::Subagent
                        | ToolId::Swarm
                        | ToolId::Memory
                        | ToolId::WebFetch
                        | ToolId::WebSearch
                        | ToolId::Mcp
                        | ToolId::Custom
                )
            )
        }) {
            return true;
        }
        self.resolve_over(ToolSet::default()).is_bash_only()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_match_expected_shapes_and_round_trip() {
        let def = ToolSet::from_preset(ToolPreset::Default);
        assert!(def.read && def.glob && def.grep && def.write && def.edit && def.bash);
        assert!(def.subagent && def.tasks && def.ask_user);
        assert!(!def.web_fetch && !def.web_search);
        assert!(!def.is_bash_only() && !def.is_read_only());
        assert_eq!(def.matching_preset(), Some(ToolPreset::Default));

        let lean = ToolSet::from_preset(ToolPreset::Lean);
        assert!(lean.read && lean.write && lean.edit && lean.bash);
        assert!(!lean.glob && !lean.grep && !lean.subagent && !lean.tasks && !lean.ask_user);
        assert_eq!(lean.matching_preset(), Some(ToolPreset::Lean));
        assert!(
            lean.estimated_schema_tokens(EditMode::Replace, false)
                < def.estimated_schema_tokens(EditMode::Replace, false) / 2
        );

        let min = ToolSet::from_preset(ToolPreset::Minimal);
        assert!(min.is_bash_only());
        assert_eq!(min.matching_preset(), Some(ToolPreset::Minimal));

        let ro = ToolSet::from_preset(ToolPreset::ReadOnly);
        assert!(ro.is_read_only());
        assert!(ro.read && ro.glob && ro.grep && ro.lsp && ro.subagent);
        assert_eq!(ro.matching_preset(), Some(ToolPreset::ReadOnly));

        let chat = ToolSet::from_preset(ToolPreset::ChatOnly);
        assert!(chat.is_empty() && chat.is_read_only());
        assert_eq!(chat.enabled_count(), 0);
        assert_eq!(chat.estimated_schema_tokens(EditMode::Replace, true), 0);
        assert_eq!(chat.matching_preset(), Some(ToolPreset::ChatOnly));
        assert_eq!(ToolPreset::parse("none"), Some(ToolPreset::ChatOnly));
        assert_eq!(ToolPreset::parse("chat-only"), Some(ToolPreset::ChatOnly));

        let all = ToolSet::from_preset(ToolPreset::All);
        assert_eq!(all.enabled_count(), ToolId::ALL.len());
        assert!(all.has_web_tools() && all.apply_patch && all.swarm && all.board && all.memory && all.git_read);
        assert_eq!(all.matching_preset(), Some(ToolPreset::All));

        for preset in ToolPreset::ALL {
            let set = ToolSet::from_preset(preset);
            let cfg = set.to_config();
            assert_eq!(cfg.preset, Some(preset));
            assert!(cfg.enabled.is_empty() && cfg.disabled.is_empty());
            assert_eq!(cfg.resolve_over(ToolSet::default()), set);
        }
    }

    #[test]
    fn custom_toolset_serializes_minimal_diff_and_round_trips() {
        let mut set = ToolSet::from_preset(ToolPreset::Lean);
        set.set(ToolId::Subagent, true);
        assert_eq!(set.matching_preset(), None);
        assert_eq!(set.preset_label(), "Custom");

        let cfg = set.to_config();
        assert_eq!(cfg.preset, Some(ToolPreset::Lean));
        assert_eq!(cfg.enabled, vec!["subagent"]);
        assert!(cfg.disabled.is_empty());
        assert_eq!(cfg.resolve_over(ToolSet::default()), set);

        let mut no_tasks = ToolSet::from_preset(ToolPreset::Default);
        no_tasks.set(ToolId::Tasks, false);
        let cfg2 = no_tasks.to_config();
        assert_eq!(cfg2.preset, Some(ToolPreset::Default));
        assert!(cfg2.enabled.is_empty());
        assert_eq!(cfg2.disabled, vec!["tasks"]);
        assert_eq!(cfg2.resolve_over(ToolSet::default()), no_tasks);
    }

    #[test]
    fn parse_cli_spec_handles_allowlists_presets_and_deltas() {
        let allow = ToolSet::parse_cli_spec("read,write,edit,bash", ToolSet::default()).unwrap();
        assert_eq!(allow, ToolSet::from_preset(ToolPreset::Lean));

        let preset = ToolSet::parse_cli_spec("read-only", ToolSet::default()).unwrap();
        assert_eq!(preset, ToolSet::from_preset(ToolPreset::ReadOnly));

        let delta =
            ToolSet::parse_cli_spec("+web_search,-tasks,-ask_user", ToolSet::default()).unwrap();
        assert!(delta.web_search);
        assert!(!delta.tasks && !delta.ask_user);
        assert!(delta.read && delta.edit && delta.bash);

        let none = ToolSet::parse_cli_spec("none", ToolSet::default()).unwrap();
        assert_eq!(none.enabled_count(), 0);

        // Preset listed after explicit tools unions rather than overwriting earlier items.
        let unioned = ToolSet::parse_cli_spec("web_search,lean", ToolSet::default()).unwrap();
        assert!(unioned.web_search && unioned.read && unioned.write && unioned.edit && unioned.bash);
        let unioned_plus = ToolSet::parse_cli_spec("+web_search,lean", ToolSet::default()).unwrap();
        assert!(
            unioned_plus.web_search
                && unioned_plus.read
                && unioned_plus.write
                && unioned_plus.edit
                && unioned_plus.bash
        );

        assert!(ToolSet::parse_cli_spec("not_a_tool", ToolSet::default()).is_err());
    }

    #[test]
    fn for_plan_mode_intersects_with_read_only_except_minimal_fallback() {
        let ro = ToolSet::from_preset(ToolPreset::ReadOnly);

        // ChatOnly stays 0 tools.
        let chat = ToolSet::from_preset(ToolPreset::ChatOnly).for_plan_mode();
        assert!(chat.is_empty());
        assert_eq!(chat.enabled_count(), 0);

        // `--tools read` stays `read`-only instead of widening to all read-only tools.
        let read_only_single = ToolSet::parse_cli_spec("read", ToolSet::default())
            .unwrap()
            .for_plan_mode();
        assert!(read_only_single.read);
        assert_eq!(read_only_single.enabled_count(), 1);
        assert!(!read_only_single.glob && !read_only_single.grep && !read_only_single.subagent);

        // Minimal (bash-only) falls back to ReadOnly so Plan mode remains useful.
        let minimal = ToolSet::from_preset(ToolPreset::Minimal).for_plan_mode();
        assert_eq!(minimal, ro);

        // Default intersects with ReadOnly (`git_read` was disabled in Default, so it stays off).
        let default_plan = ToolSet::from_preset(ToolPreset::Default).for_plan_mode();
        assert!(default_plan.is_read_only());
        assert!(
            default_plan.read
                && default_plan.glob
                && default_plan.grep
                && default_plan.subagent
                && default_plan.lsp
        );
        assert!(
            !default_plan.git_read
                && !default_plan.write
                && !default_plan.edit
                && !default_plan.bash
                && !default_plan.tasks
                && !default_plan.ask_user
                && !default_plan.mcp
                && !default_plan.custom
        );

        // Lean (`read, write, edit, bash`) intersects down to `read` only.
        let lean_plan = ToolSet::from_preset(ToolPreset::Lean).for_plan_mode();
        assert!(lean_plan.read);
        assert_eq!(lean_plan.enabled_count(), 1);

        // All intersects down to full ReadOnly preset.
        let all_plan = ToolSet::from_preset(ToolPreset::All).for_plan_mode();
        assert_eq!(all_plan, ro);
    }
}
