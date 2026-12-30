//! Fuzzy command palette (`Ctrl+P` / `/palette`): one searchable list of built-in slash
//! commands, discovered skills, custom agents, MCP prompt commands, and named keybinding actions.
//!
//! The named actions themselves (stable ids, labels, key chords, and handlers) live in
//! [`crate::input::NAMED_ACTIONS`] so keybindings and the palette dispatch the same code path.

use super::composer::{builtin_slash_commands, mcp_prompt_arg_hint};
use super::{AppState, Overlay};

/// Maximum number of recently-run palette entries remembered for the session.
pub const PALETTE_MRU_CAP: usize = 16;

/// What kind of thing a palette row runs (shown as a short tag column).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteKind {
    Action,
    Command,
    Skill,
    Agent,
    Mcp,
}

impl PaletteKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Action => "action",
            Self::Command => "cmd",
            Self::Skill => "skill",
            Self::Agent => "agent",
            Self::Mcp => "mcp",
        }
    }
}

/// What pressing `Enter` on a palette row does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaletteTarget {
    /// Runs a named action from [`crate::input::NAMED_ACTIONS`] by its stable id.
    Action(&'static str),
    /// Runs slash-command text immediately (e.g. `/status`).
    Run(String),
    /// Inserts text into the composer so the user can type the required argument (e.g. `/goal `).
    Insert(String),
}

/// One row in the command palette.
#[derive(Debug, Clone)]
pub struct PaletteEntry {
    /// Stable identity used for MRU ranking (e.g. `action:toggle_plan_mode`, `cmd:status`).
    pub key: String,
    pub kind: PaletteKind,
    /// Primary label (`Toggle Plan / Build mode`, `/status`, `/my-skill`).
    pub label: String,
    /// Dimmed text after the label: equivalent slash command for actions, or an argument hint.
    pub hint: String,
    pub description: String,
    /// Keybinding display (e.g. `Shift+Tab`, `Alt+M / F3`); empty when unbound.
    pub keys: String,
    pub target: PaletteTarget,
    label_lc: String,
    /// Equivalent slash command name for actions (e.g. `model`), matched like a label prefix.
    alias_lc: String,
    haystack_lc: String,
}

impl PaletteEntry {
    pub fn new(
        key: String,
        kind: PaletteKind,
        label: String,
        hint: String,
        description: String,
        keys: String,
        target: PaletteTarget,
    ) -> Self {
        let label_lc = label.trim_start_matches('/').to_ascii_lowercase();
        let alias_lc = hint
            .strip_prefix('/')
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or("")
            .to_ascii_lowercase();
        let haystack_lc = format!(
            "{} {} {} {} {}",
            label.to_ascii_lowercase(),
            hint.to_ascii_lowercase(),
            description.to_ascii_lowercase(),
            keys.to_ascii_lowercase(),
            kind.label()
        );
        Self {
            key,
            kind,
            label,
            hint,
            description,
            keys,
            target,
            label_lc,
            alias_lc,
            haystack_lc,
        }
    }

    /// Adds extra lowercase search keywords (synonyms) without displaying them.
    fn with_keywords(mut self, keywords: &str) -> Self {
        if !keywords.is_empty() {
            self.haystack_lc.push(' ');
            self.haystack_lc.push_str(&keywords.to_ascii_lowercase());
        }
        self
    }

    /// Ranks this entry against a lowercased, trimmed query (`None` = no match). Mirrors the
    /// tiered matching used by `/` autocomplete and the `@file` picker:
    /// prefix > word prefix > substring > description/keyword substring > subsequence.
    fn rank(&self, query: &str) -> Option<u8> {
        if query.is_empty() {
            return Some(0);
        }
        let q = query.trim_start_matches('/');
        if q.is_empty() {
            return (self.kind != PaletteKind::Action).then_some(0);
        }
        if q.contains(char::is_whitespace) {
            let all_label = q.split_whitespace().all(|t| self.label_lc.contains(t));
            if all_label {
                return Some(2);
            }
            return q
                .split_whitespace()
                .all(|t| self.haystack_lc.contains(t))
                .then_some(3);
        }
        if self.label_lc.starts_with(q)
            || (!self.alias_lc.is_empty() && self.alias_lc.starts_with(q))
        {
            Some(0)
        } else if self
            .label_lc
            .split(|c: char| c.is_whitespace() || matches!(c, '-' | '_' | ':' | '/'))
            .any(|word| word.starts_with(q))
        {
            Some(1)
        } else if self.label_lc.contains(q) {
            Some(2)
        } else if self.haystack_lc.contains(q) {
            Some(3)
        } else if is_subsequence(q, &self.label_lc) {
            Some(4)
        } else {
            None
        }
    }
}

fn is_subsequence(needle: &str, haystack: &str) -> bool {
    let mut h = haystack.chars();
    needle.chars().all(|nc| h.any(|hc| hc == nc))
}

/// Interactive state for `Overlay::Palette`.
#[derive(Debug, Clone, Default)]
pub struct CommandPaletteState {
    /// All entries, already ordered with recently-used entries first.
    pub entries: Vec<PaletteEntry>,
    pub filter: String,
    pub selected: usize,
}

impl CommandPaletteState {
    /// Indices into `entries` matching `filter`, best match first. Ties keep the base order, so
    /// recently-used entries rank above others within the same match tier.
    pub fn filtered_indices(&self) -> Vec<usize> {
        let q = self.filter.trim().to_ascii_lowercase();
        let mut scored: Vec<(u8, usize)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| entry.rank(&q).map(|rank| (rank, idx)))
            .collect();
        scored.sort_by_key(|&(rank, idx)| (rank, idx));
        scored.into_iter().map(|(_, idx)| idx).collect()
    }

    /// Currently highlighted entry (clamped to the filtered list).
    pub fn selected_entry(&self) -> Option<&PaletteEntry> {
        let indices = self.filtered_indices();
        let sel = self.selected.min(indices.len().saturating_sub(1));
        indices.get(sel).and_then(|&idx| self.entries.get(idx))
    }
}

impl AppState {
    /// Opens the fuzzy command palette (`Ctrl+P` / `/palette`).
    pub fn open_command_palette(&mut self) {
        let trusted = self.is_workspace_trusted();
        let agents = entropy::discover_agents(Some(&self.workspace_root), trusted);
        let entries = self.build_palette_entries(&agents);
        self.overlay = Some(Overlay::Palette(Box::new(CommandPaletteState {
            entries,
            filter: String::new(),
            selected: 0,
        })));
    }

    /// Builds every palette entry (named actions, built-in commands, skills, custom agents, MCP
    /// prompts), ordered with this session's recently-used entries first.
    pub fn build_palette_entries(&self, agents: &[entropy::CustomAgent]) -> Vec<PaletteEntry> {
        let commands = builtin_slash_commands();
        let mut entries: Vec<PaletteEntry> = Vec::with_capacity(commands.len() + 48);
        let mut claimed_slash: Vec<&str> = Vec::new();

        for action in crate::input::NAMED_ACTIONS {
            // Opening the palette from inside the palette is pointless.
            if action.id == "open_command_palette" {
                continue;
            }
            let hint = action.slash.map_or_else(String::new, |name| {
                claimed_slash.push(name);
                let arg = commands
                    .iter()
                    .find(|&&(cmd, ..)| cmd == name)
                    .map(|&(_, hint, ..)| hint)
                    .unwrap_or("");
                if arg.is_empty() {
                    format!("/{name}")
                } else {
                    format!("/{name} {arg}")
                }
            });
            entries.push(
                PaletteEntry::new(
                    format!("action:{}", action.id),
                    PaletteKind::Action,
                    action.label.to_string(),
                    hint,
                    action.detail.to_string(),
                    self.keymap.label(action.id),
                    PaletteTarget::Action(action.id),
                )
                .with_keywords(&format!("{} {}", action.id, action.keywords)),
            );
        }

        for &(name, hint, desc, needs_arg) in commands {
            if name == "palette" || claimed_slash.contains(&name) {
                continue;
            }
            let target = if needs_arg {
                PaletteTarget::Insert(format!("/{name} "))
            } else {
                PaletteTarget::Run(format!("/{name}"))
            };
            entries.push(PaletteEntry::new(
                format!("cmd:{name}"),
                PaletteKind::Command,
                format!("/{name}"),
                hint.to_string(),
                desc.to_string(),
                String::new(),
                target,
            ));
        }

        for skill in &self.skills {
            entries.push(PaletteEntry::new(
                format!("skill:{}", skill.name),
                PaletteKind::Skill,
                format!("/{}", skill.name),
                "[args]".into(),
                skill.description.clone(),
                String::new(),
                // Mirrors `/` autocomplete: Enter on a skill runs it immediately.
                PaletteTarget::Run(format!("/{}", skill.name)),
            ));
        }

        for agent in agents {
            entries.push(PaletteEntry::new(
                format!("agent:{}", agent.name),
                PaletteKind::Agent,
                format!("/agent {}", agent.name),
                "<task>".into(),
                if agent.description.is_empty() {
                    format!(
                        "Run custom agent `{}` ({})",
                        agent.name,
                        agent.scope.label()
                    )
                } else {
                    agent.description.clone()
                },
                String::new(),
                PaletteTarget::Insert(format!("/agent {} ", agent.name)),
            ));
        }

        if let Some(mcp) = &self.mcp_manager {
            for prompt in mcp.live_prompts() {
                let cmd_name = format!("{}:{}", prompt.server, prompt.name);
                let has_required = prompt.arguments.iter().any(|a| a.required);
                let description = if prompt.description.is_empty() {
                    format!("Run MCP prompt `{}` from `{}`", prompt.name, prompt.server)
                } else {
                    prompt.description.clone()
                };
                entries.push(PaletteEntry::new(
                    format!("mcp:{cmd_name}"),
                    PaletteKind::Mcp,
                    format!("/{cmd_name}"),
                    mcp_prompt_arg_hint(&prompt),
                    description,
                    String::new(),
                    if has_required {
                        PaletteTarget::Insert(format!("/{cmd_name} "))
                    } else {
                        PaletteTarget::Run(format!("/{cmd_name}"))
                    },
                ));
            }
        }

        // Stable-partition recently used entries to the front, most recent first.
        let mut recent: Vec<PaletteEntry> = Vec::new();
        for key in &self.palette_mru {
            if let Some(pos) = entries.iter().position(|e| &e.key == key) {
                recent.push(entries.remove(pos));
            }
        }
        recent.extend(entries);
        recent
    }

    /// Records `key` as the most recently used palette entry for this session.
    pub fn record_palette_use(&mut self, key: &str) {
        self.palette_mru.retain(|k| k != key);
        self.palette_mru.insert(0, key.to_string());
        self.palette_mru.truncate(PALETTE_MRU_CAP);
    }

    /// Inserts `text` (e.g. `/goal `) into the composer with the cursor at the end, ready for the
    /// argument. Any existing draft is replaced (recoverable with `Ctrl+Z`).
    pub fn insert_palette_command(&mut self, text: &str) {
        let had_draft = !self.composer.text.trim().is_empty();
        self.composer.replace_all(text);
        self.on_composer_edited();
        if had_draft {
            self.set_info_toast("Replaced composer draft · Ctrl+Z restores it.");
        }
    }
}
