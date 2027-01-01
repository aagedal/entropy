//! `AppState` methods for overlays, sessions, rewind/checkpoints, providers/profiles,
//! tools/presets/MCP, skills, themes, and persistence.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use entropy::{
    ApprovalPolicy, BUILTIN_HARNESS_PRESETS, BUILTIN_PROVIDERS, EntropyConfig, ModelInfo,
    SandboxMode, WireProtocol, find_binary_on_path, find_provider_preset,
};

use super::helpers::{extract_user_text, rewrite_profile_references};
use super::{
    AppState, CommandAction, CommandDetailView, CommandViewItem, MAX_PERSISTED_CHECKPOINTS,
    MainAgentActivity, McpAddForm, McpOverlayState, Overlay, ProviderOption, ProviderTarget,
    RewindTurn, ToolSaveTarget, build_session_tree, commands, mutate_global_config_file,
    parse_mcp_command_line, truncate_inline,
};
use crate::connect::ConnectionSpec;

impl AppState {
    /// Opens the Commands inspector (`Ctrl+B` / `F6` / `/commands`).
    /// When one or more commands are currently ongoing, jumps straight into the expanded detail
    /// view (with the multi-command tab strip when multiple commands exist) so one keypress reveals
    /// full command & live output; press `Tab`/`1`-`9` to switch or `l` for the full list.
    pub fn open_commands_overlay(&mut self) {
        let items = self.command_summaries();
        let ongoing: Vec<&CommandViewItem> = items.iter().filter(|i| i.is_ongoing()).collect();
        if let Some(first) = ongoing.first() {
            let target_id = first.id.clone();
            self.overlay = Some(Overlay::Commands {
                selected: 0,
                detail: Some(CommandDetailView {
                    id: target_id,
                    scroll: 0,
                    follow: true,
                    unified_scroll: false,
                    return_to_list: false,
                }),
            });
        } else {
            self.overlay = Some(Overlay::Commands {
                selected: 0,
                detail: None,
            });
        }
    }

    /// Opens the expanded detail view directly for command `id`.
    pub fn open_command_detail(&mut self, id: String, return_to_list: bool) {
        let items = self.command_summaries();
        let selected = items.iter().position(|i| i.id == id).unwrap_or(0);
        self.overlay = Some(Overlay::Commands {
            selected,
            detail: Some(CommandDetailView {
                id,
                scroll: 0,
                follow: true,
                unified_scroll: false,
                return_to_list,
            }),
        });
    }

    /// Classifies what the **main** Entropy agent is currently doing while `self.busy` is true.
    pub fn main_agent_activity(&self) -> Option<MainAgentActivity> {
        if !self.busy {
            return None;
        }
        if let Some(label) = &self.busy_label {
            return Some(MainAgentActivity::Custom(label.clone()));
        }
        if let Some(pending) = &self.pending_approval {
            return Some(MainAgentActivity::WaitingApproval(pending.name.clone()));
        }
        if !self.streaming_content.is_empty() {
            return Some(MainAgentActivity::Writing);
        }
        if !self.streaming_reasoning.is_empty() {
            return Some(MainAgentActivity::Thinking);
        }

        let mut running_subagents = 0usize;
        let mut single_role: Option<String> = None;
        for id in &self.subagent_order {
            if let Some(sub) = self.active_subagents.get(id)
                && sub.is_running()
            {
                running_subagents += 1;
                if running_subagents == 1 {
                    single_role = Some(sub.role.clone());
                } else {
                    single_role = None;
                }
            }
        }

        // Inspect uncompleted tool calls in the most recent assistant turn (if it hasn't settled).
        let mut completed_in_tail: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut other_tools: Vec<&str> = Vec::new();
        let mut pending_subagent_calls = 0usize;
        for msg in self.chat.messages.iter().rev() {
            match msg["role"].as_str() {
                Some("tool") => {
                    if let Some(id) = msg["tool_call_id"].as_str() {
                        completed_in_tail.insert(id);
                    }
                }
                Some("assistant") => {
                    if let Some(calls) = msg["tool_calls"].as_array() {
                        for call in calls {
                            let id = call["id"].as_str().unwrap_or("");
                            if !id.is_empty() && completed_in_tail.contains(id) {
                                continue;
                            }
                            let name = call["function"]["name"].as_str().unwrap_or("tool");
                            if name == "subagent" {
                                pending_subagent_calls += 1;
                            } else {
                                other_tools.push(name);
                            }
                        }
                    }
                    break;
                }
                _ => break,
            }
        }

        if !other_tools.is_empty() {
            let label = if other_tools.contains(&"bash") {
                "running command".to_string()
            } else if other_tools.iter().any(|&t| matches!(t, "edit" | "write")) {
                "editing files".to_string()
            } else if other_tools
                .iter()
                .all(|&t| matches!(t, "read" | "glob" | "grep" | "lsp"))
            {
                "reading workspace".to_string()
            } else if other_tools.len() == 1 {
                format!("running {}", other_tools[0])
            } else {
                format!("running {} tools", other_tools.len())
            };
            return Some(MainAgentActivity::RunningTool {
                label,
                running_subagents,
            });
        }

        if running_subagents > 0 || pending_subagent_calls > 0 {
            let count = running_subagents.max(pending_subagent_calls);
            return Some(MainAgentActivity::WaitingOnSubagents { count, single_role });
        }

        Some(MainAgentActivity::Working { running_subagents })
    }

    pub fn open_rewind_overlay(&mut self) {
        if self.busy {
            self.push_notice("Stop or wait for the current turn before rewinding.", true);
            return;
        }
        let turns = self.collect_rewind_turns();
        if turns.is_empty() {
            self.push_notice("No prior turns to rewind to yet.", false);
            return;
        }
        let selected = turns.len().saturating_sub(1);
        self.overlay = Some(Overlay::Rewind { turns, selected });
    }

    pub fn collect_rewind_turns(&self) -> Vec<RewindTurn> {
        let active_start = self.chat.active_start_index();
        let mut turns = Vec::new();
        for (idx, msg) in self.chat.messages.iter().enumerate() {
            if msg["role"].as_str() != Some("user") {
                continue;
            }
            let prompt = extract_user_text(&msg["content"]);
            let has_checkpoint = self
                .checkpoints
                .iter()
                .any(|c| c.turn_message_index >= idx);
            turns.push(RewindTurn {
                message_index: idx,
                turn_number: turns.len() + 1,
                prompt,
                has_checkpoint,
                compacted: idx < active_start,
            });
        }
        turns
    }

    /// Validates a partial "summarize up to here" compaction that folds every turn before the user
    /// message at `msg_idx` into the summary checkpoint (keeping that turn and all later turns
    /// verbatim, never touching files). Pushes a notice and returns the action to dispatch, or
    /// `None` (with an explanatory notice) when it can't run.
    pub fn prepare_compact_before_turn(
        &mut self,
        msg_idx: usize,
        focus: Option<String>,
    ) -> Option<CommandAction> {
        if !self.connection.is_ready() {
            self.push_notice("No model selected. Run `/model` first.", true);
            return None;
        }
        if self.busy {
            self.push_notice(
                "Wait for the current turn to finish before compacting up to an earlier turn.",
                true,
            );
            return None;
        }
        if self.connection.is_external_harness() {
            self.push_notice(
                format!(
                    "Partial compaction isn't available for external CLI harness `{}` (use `/compact`).",
                    self.connection.source_label
                ),
                true,
            );
            return None;
        }
        if self
            .chat
            .messages
            .get(msg_idx)
            .is_none_or(|m| m["role"].as_str() != Some("user"))
        {
            return None;
        }
        let turn_number = self.chat.messages[..=msg_idx]
            .iter()
            .filter(|m| m["role"].as_str() == Some("user"))
            .count();
        if msg_idx <= self.chat.active_start_index() {
            self.push_notice(
                format!(
                    "Nothing to compact before turn #{turn_number}: earlier turns are already summarized or cleared."
                ),
                false,
            );
            return None;
        }
        self.push_notice(
            format!(
                "Compacting turns before #{turn_number} into a summary checkpoint (turn #{turn_number} onward stays verbatim)…"
            ),
            false,
        );
        Some(CommandAction::Compact {
            focus,
            before_index: Some(msg_idx),
        })
    }

    /// Rewinds (in-place with optional checkpoint restore) or forks from a prior user turn at `msg_idx`.
    pub fn rewind_to_turn(&mut self, msg_idx: usize, in_place: bool, prefill_composer: bool) -> bool {
        if msg_idx >= self.chat.messages.len() {
            return false;
        }
        if self.busy {
            self.push_notice(
                "Wait for the current turn to finish before rewinding or forking.",
                true,
            );
            return false;
        }
        let prompt = extract_user_text(&self.chat.messages[msg_idx]["content"]);
        if in_place {
            if !self.capabilities.edits
                && self
                    .checkpoints
                    .last()
                    .is_some_and(|c| c.turn_message_index >= msg_idx)
            {
                self.push_notice(
                    "In-place rewind with file restoration is disabled when file edits are off (`--no-edits` or Plan mode).",
                    true,
                );
                return false;
            }
            // Restore checkpoints from newest back to `msg_idx`.
            let mut restored_files = 0usize;
            let mut removed_files = 0usize;
            let mut restore_warnings: Vec<String> = Vec::new();
            let allowed_roots = [self.workspace_root.clone()];
            while let Some(last) = self.checkpoints.last() {
                if last.turn_message_index < msg_idx {
                    break;
                }
                let ckpt = self.checkpoints.pop().unwrap();
                match ckpt.restore_in(&allowed_roots) {
                    Ok(rep) => {
                        restored_files += rep.restored.len();
                        removed_files += rep.removed.len();
                    }
                    Err(e) => {
                        self.checkpoints.push(ckpt);
                        restore_warnings.push(format!("Checkpoint restore warning: {e:#}"));
                        break;
                    }
                }
            }
            if !restore_warnings.is_empty() {
                // Persist remaining checkpoints so disk matches the partial restore,
                // and leave `self.chat.messages` intact so checkpoint indices stay aligned.
                let _ = self
                    .store
                    .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
                for warn in restore_warnings {
                    self.push_notice(warn, true);
                }
                return false;
            }
            self.chat.messages.truncate(msg_idx);
            self.chat.prune_state = Default::default();
            self.chat.frozen_system_prompt = None;
            self.chat.last_system_prompt = None;
            let had_external_session = self.chat.external_session.take().is_some();
            if had_external_session || self.connection.is_external_harness() {
                let cid = self.chat.id.clone();
                self.invalidate_external_harness_for_chat(&cid);
            }
            self.reset_transient_session_state(false, false);
            self.emitted_message_count = self.emitted_message_count.min(msg_idx);
            if let Some(comp) = &self.chat.compaction
                && comp.before_index > msg_idx
            {
                self.chat.compaction = None;
            }
            if self
                .chat
                .clear_before_index
                .is_some_and(|c| c > msg_idx || msg_idx == 0)
            {
                self.chat.clear_before_index = None;
            }
            let _ = self.store.save(&mut self.chat);
            let _ = self
                .store
                .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
            self.notices.retain(|n| n.after_message <= msg_idx);
            let file_note = if restored_files + removed_files > 0 {
                format!(" (reverted {restored_files} modified, {removed_files} created file(s))")
            } else {
                String::new()
            };
            let ext_note = if had_external_session {
                " External CLI session was reset."
            } else {
                ""
            };
            self.push_notice(
                format!("Rewound chat to message #{msg_idx}{file_note}.{ext_note}"),
                false,
            );
        } else {
            let mut forked = self.chat.fork(msg_idx);
            match self.store.save(&mut forked) {
                Ok(()) => {
                    let old_id = self.chat.id.clone();
                    self.clear_chat_runtime_state(&old_id);
                    self.thread_connect_seq.remove(&old_id);
                    self.thread_models_seq.remove(&old_id);
                    self.chat = forked;
                    self.sync_active_thread_registration();
                    self.reset_transient_session_state(true, true);
                    self.emitted_message_count = 0;
                    self.push_notice(
                        format!("Forked from turn before message #{msg_idx} into \"{}\".", self.chat.title),
                        false,
                    );
                }
                Err(e) => {
                    self.push_notice(format!("Fork failed: {e:#}"), true);
                    return false;
                }
            }
        }
        if prefill_composer && !prompt.is_empty() {
            self.composer.clear();
            self.composer.insert_str(&prompt);
            self.on_composer_edited();
        }
        self.scroll_to_bottom();
        true
    }

    /// Reverts the most recent turn's file checkpoint (`/undo`), pushing its inverse onto the redo stack.
    pub fn undo_last_checkpoint(&mut self) -> bool {
        if !self.capabilities.edits {
            self.push_notice(
                "`/undo` is disabled when file edits are off (`--no-edits` or Plan mode).",
                true,
            );
            return false;
        }
        if self.busy {
            self.push_notice("Wait for the current turn to finish before running `/undo`.", true);
            return false;
        }
        let Some(ckpt) = self.checkpoints.pop() else {
            self.push_notice("No turn file checkpoints to undo in this session.", false);
            return false;
        };
        let allowed_roots = [self.workspace_root.clone()];
        match ckpt.restore_with_redo_in(&allowed_roots) {
            Ok((report, redo_ckpt)) => {
                self.redo_checkpoints.push(redo_ckpt);
                let _ = self
                    .store
                    .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
                let mut parts = Vec::new();
                if !report.restored.is_empty() {
                    parts.push(format!("restored {} file(s)", report.restored.len()));
                }
                if !report.removed.is_empty() {
                    parts.push(format!("removed {} created file(s)", report.removed.len()));
                }
                if !report.skipped_oversized.is_empty() {
                    parts.push(format!(
                        "skipped {} oversized file(s) (>4 MiB)",
                        report.skipped_oversized.len()
                    ));
                }
                let detail = if parts.is_empty() {
                    "no changes".to_string()
                } else {
                    parts.join(", ")
                };
                self.push_notice(
                    format!(
                        "Undid turn \"{}\": {detail}. (Run `/redo` to re-apply.)",
                        truncate_inline(&ckpt.label, 48)
                    ),
                    !report.skipped_oversized.is_empty(),
                );
                true
            }
            Err(e) => {
                self.checkpoints.push(ckpt);
                self.push_notice(format!("Undo failed: {e:#}"), true);
                false
            }
        }
    }

    /// Re-applies the most recently undone turn checkpoint (`/redo`).
    pub fn redo_last_checkpoint(&mut self) -> bool {
        if !self.capabilities.edits {
            self.push_notice(
                "`/redo` is disabled when file edits are off (`--no-edits` or Plan mode).",
                true,
            );
            return false;
        }
        if self.busy {
            self.push_notice("Wait for the current turn to finish before running `/redo`.", true);
            return false;
        }
        let Some(redo) = self.redo_checkpoints.pop() else {
            self.push_notice("No undone turn checkpoints to redo in this session.", false);
            return false;
        };
        let allowed_roots = [self.workspace_root.clone()];
        match redo.restore_with_redo_in(&allowed_roots) {
            Ok((report, undo_ckpt)) => {
                self.checkpoints.push(undo_ckpt);
                if self.checkpoints.len() > MAX_PERSISTED_CHECKPOINTS {
                    let excess = self.checkpoints.len() - MAX_PERSISTED_CHECKPOINTS;
                    self.checkpoints.drain(..excess);
                }
                let _ = self
                    .store
                    .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
                let mut parts = Vec::new();
                if !report.restored.is_empty() {
                    parts.push(format!("restored {} file(s)", report.restored.len()));
                }
                if !report.removed.is_empty() {
                    parts.push(format!("removed {} file(s)", report.removed.len()));
                }
                let detail = if parts.is_empty() {
                    "no changes".to_string()
                } else {
                    parts.join(", ")
                };
                self.push_notice(
                    format!(
                        "Redid turn \"{}\": {detail}.",
                        truncate_inline(&redo.label, 48)
                    ),
                    false,
                );
                true
            }
            Err(e) => {
                self.redo_checkpoints.push(redo);
                self.push_notice(format!("Redo failed: {e:#}"), true);
                false
            }
        }
    }

    /// Returns the most recent non-empty assistant response text (or live streamed content).
    pub fn last_assistant_response(&self) -> Option<String> {
        if !self.streaming_content.trim().is_empty() {
            return Some(self.streaming_content.clone());
        }
        self.chat
            .messages
            .iter()
            .rev()
            .filter(|m| m["role"].as_str() == Some("assistant"))
            .filter_map(|m| m["content"].as_str())
            .map(str::trim)
            .find(|s| !s.is_empty())
            .map(str::to_string)
    }

    pub fn open_sessions_overlay(&mut self) {
        self.confirm_delete_session = None;
        let items: Vec<entropy::ChatSummary> = self
            .store
            .list(&self.project_id)
            .into_iter()
            .filter(|c| !c.archived)
            .collect();
        self.session_tree_cache.borrow_mut().valid = false;
        let selected = build_session_tree(&items, "")
            .iter()
            .position(|row| row.summary.id == self.chat.id)
            .unwrap_or(0);
        // Worktrees are populated asynchronously on `spawn_blocking` via `TuiEvent::WorktreesLoaded`
        // so opening `/sessions` never blocks the UI thread on a `git worktree list` subprocess.
        self.overlay = Some(Overlay::Sessions {
            items,
            filter: String::new(),
            selected,
            worktrees: Vec::new(),
            show_worktrees: false,
        });
    }

    pub fn open_search_overlay(&mut self, initial_query: &str) -> CommandAction {
        let query = initial_query.trim().to_string();
        let searching = !query.is_empty();
        self.overlay = Some(Overlay::Search {
            query: query.clone(),
            hits: Vec::new(),
            selected: 0,
            searching,
        });
        if searching {
            CommandAction::SearchSessions { query }
        } else {
            CommandAction::None
        }
    }

    pub fn open_models_overlay(&mut self) -> CommandAction {
        let items = self.connection.available_models.clone();
        let selected = items
            .iter()
            .position(|m| m.id == self.connection.model)
            .unwrap_or(0);
        self.overlay = Some(Overlay::Models {
            items,
            filter: String::new(),
            selected,
            loading: true,
            error: None,
        });
        CommandAction::RefreshModels
    }

    pub fn open_providers_overlay(&mut self) {
        let items = self.provider_options();
        let selected = items.iter().position(|p| p.is_active).unwrap_or(0);
        self.overlay = Some(Overlay::Providers {
            items,
            filter: String::new(),
            selected,
            api_key_prompt: None,
            endpoint_editor: None,
            confirm_delete_profile: None,
        });
    }

    /// Opens the interactive Add Custom Endpoint modal (optionally prefilled with `initial_url`).
    pub fn open_add_endpoint_overlay(&mut self, initial_url: Option<&str>, return_to_picker: bool) {
        let items = self.provider_options();
        let selected = items.iter().position(|p| p.is_active).unwrap_or(0);
        let existing_names: Vec<String> = self.config.profiles.keys().cloned().collect();
        let editor = match initial_url.map(str::trim).filter(|s| !s.is_empty()) {
            Some(url) => crate::ui::CustomEndpointEditor::new_with_url(
                url,
                existing_names,
                return_to_picker,
            ),
            None => {
                crate::ui::CustomEndpointEditor::new_empty(existing_names, return_to_picker)
            }
        };
        self.overlay = Some(Overlay::Providers {
            items,
            filter: String::new(),
            selected,
            api_key_prompt: None,
            endpoint_editor: Some(Box::new(editor)),
            confirm_delete_profile: None,
        });
    }

    /// Opens the Custom Endpoint editor for an existing profile, preset, or the active connection.
    pub fn open_edit_endpoint_overlay(&mut self, target: Option<&str>, return_to_picker: bool) {
        let items = self.provider_options();
        let selected = items.iter().position(|p| p.is_active).unwrap_or(0);
        let existing_names: Vec<String> = self.config.profiles.keys().cloned().collect();
        let target_name = target
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.connection.profile.clone());

        let editor = if let Some(name) = target_name {
            if let Some(prof) = self.config.profiles.get(&name).cloned() {
                let project_only = self.is_profile_project_only(&name);
                crate::ui::CustomEndpointEditor::from_profile(
                    &name,
                    &prof,
                    existing_names,
                    project_only,
                    return_to_picker,
                )
            } else if let Some(preset) = find_provider_preset(&name) {
                crate::ui::CustomEndpointEditor::from_preset(
                    preset,
                    existing_names,
                    return_to_picker,
                )
            } else {
                self.push_notice(
                    format!(
                        "No saved endpoint profile named `{name}`. Run `/provider add` to create one."
                    ),
                    true,
                );
                return;
            }
        } else if !self.connection.base_url.trim().is_empty() && !self.connection.auto_detected {
            crate::ui::CustomEndpointEditor::from_connection(
                &self.connection,
                existing_names,
                return_to_picker,
            )
        } else {
            crate::ui::CustomEndpointEditor::new_empty(existing_names, return_to_picker)
        };

        self.overlay = Some(Overlay::Providers {
            items,
            filter: String::new(),
            selected,
            api_key_prompt: None,
            endpoint_editor: Some(Box::new(editor)),
            confirm_delete_profile: None,
        });
    }

    /// Returns `true` when `name` exists in `self.config.profiles` but is not defined in global
    /// `~/.config/entropy/config.toml` (i.e. it came only from project `.entropy/config.toml`).
    pub(crate) fn is_profile_project_only(&self, name: &str) -> bool {
        if cfg!(test) {
            return false;
        }
        let Some(path) = EntropyConfig::global_path() else {
            return false;
        };
        if !path.exists() {
            return self.config.profiles.contains_key(name);
        }
        EntropyConfig::load_file(&path)
            .map(|g| !g.profiles.contains_key(name))
            .unwrap_or(false)
    }

    /// Saves a created or edited `[profiles.<name>]` entry to `path` and updates `self.config`.
    pub fn save_custom_endpoint_profile_to(
        &mut self,
        path: &Path,
        original_name: Option<&str>,
        name: String,
        profile: entropy::ProfileConfig,
    ) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            if let Some(orig) = original_name
                && orig != name
            {
                let was_default = global.profile.as_deref() == Some(orig);
                global.remove_profile(orig);
                if was_default {
                    global.profile = Some(name.clone());
                }
                rewrite_profile_references(global, orig, &name);
            }
            global.upsert_profile(name.clone(), profile.clone());
        })?;
        self.apply_profile_mutation_in_memory(original_name, name, profile);
        Ok(())
    }

    /// Saves a created or edited `[profiles.<name>]` entry to `~/.config/entropy/config.toml`
    /// (skipped in unit tests unless using [`Self::save_custom_endpoint_profile_to`]) and updates
    /// `self.config` in memory.
    pub fn save_custom_endpoint_profile(
        &mut self,
        original_name: Option<&str>,
        name: String,
        profile: entropy::ProfileConfig,
    ) -> Result<(), String> {
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            return self.save_custom_endpoint_profile_to(&path, original_name, name, profile);
        }
        self.apply_profile_mutation_in_memory(original_name, name, profile);
        Ok(())
    }

    fn apply_profile_mutation_in_memory(
        &mut self,
        original_name: Option<&str>,
        name: String,
        profile: entropy::ProfileConfig,
    ) {
        if let Some(orig) = original_name
            && orig != name
        {
            let was_default = self.config.profile.as_deref() == Some(orig);
            self.config.remove_profile(orig);
            if was_default {
                self.config.profile = Some(name.clone());
            }
            rewrite_profile_references(&mut self.config, orig, &name);
            if self.connection.profile.as_deref() == Some(orig) {
                self.connection.profile = Some(name.clone());
            }
        }
        self.config.upsert_profile(name, profile);
        self.slash_suggest_cache.borrow_mut().valid = false;
    }

    /// Removes `[profiles.<name>]` from `path` and updates `self.config`. Returns `Ok(false)` if
    /// `name` was not present in `path` (e.g. defined only in project `.entropy/config.toml`).
    pub fn delete_custom_endpoint_profile_from(
        &mut self,
        path: &Path,
        name: &str,
    ) -> Result<bool, String> {
        let mut removed = false;
        mutate_global_config_file(path, |global| {
            removed = global.remove_profile(name).is_some();
        })?;
        if removed {
            self.config.remove_profile(name);
            if self.connection.profile.as_deref() == Some(name) {
                self.connection.profile = None;
            }
            self.slash_suggest_cache.borrow_mut().valid = false;
        }
        Ok(removed)
    }

    /// Removes `[profiles.<name>]` from `~/.config/entropy/config.toml` and `self.config`.
    pub fn delete_custom_endpoint_profile(&mut self, name: &str) -> Result<bool, String> {
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            return self.delete_custom_endpoint_profile_from(&path, name);
        }
        let removed = self.config.remove_profile(name).is_some();
        if removed {
            if self.connection.profile.as_deref() == Some(name) {
                self.connection.profile = None;
            }
            self.slash_suggest_cache.borrow_mut().valid = false;
        }
        Ok(removed)
    }

    /// Builds the ordered list of switchable targets for `/provider` (profiles, add custom, local auto/servers, cloud APIs).
    pub fn provider_options(&self) -> Vec<ProviderOption> {
        let mut out = Vec::new();

        // 1. User-defined `[profiles.<name>]` from global + project config.toml.
        for (name, prof) in &self.config.profiles {
            if let Some(ext) = prof.external_harness_spec() {
                let is_active = self.connection.profile.as_deref() == Some(name.as_str());
                let installed = find_binary_on_path(&ext.command).is_some();
                out.push(ProviderOption {
                    target: name.clone(),
                    kind: ProviderTarget::Profile(name.clone()),
                    label: name.clone(),
                    category: "Harness",
                    detail: format!(
                        "{} · `{}` (external CLI; some Entropy features unavailable)",
                        ext.kind.protocol_label(),
                        ext.command_display(),
                    ),
                    status: if installed {
                        "✓ installed".into()
                    } else {
                        "not on PATH".into()
                    },
                    key_ready: installed,
                    is_active,
                });
                continue;
            }
            let preset = prof.provider.as_deref().and_then(find_provider_preset);
            let env_name = prof
                .api_key_env
                .as_deref()
                .or_else(|| preset.and_then(|p| p.api_key_env));
            let is_active = self.connection.profile.as_deref() == Some(name.as_str());
            let has_active_key = is_active && !self.connection.api_key.trim().is_empty();
            let has_auth_header = entropy::RequestOverrides {
                headers: prof.headers.clone(),
                ..Default::default()
            }
            .has_auth_header();
            let has_key = prof.api_key.as_deref().is_some_and(|k| !k.trim().is_empty())
                || prof
                    .api_key_env
                    .as_deref()
                    .is_some_and(|e| std::env::var(e).is_ok_and(|v| !v.trim().is_empty()))
                || (prof.api_key_env.is_none()
                    && preset.is_some_and(|p| p.has_env_api_key()))
                || has_auth_header
                || has_active_key;
            let is_local = preset.is_some_and(|p| p.is_local)
                || (env_name.is_none()
                    && prof
                        .base_url
                        .as_deref()
                        .is_some_and(entropy::is_local_url));
            let status = if is_local {
                "local".into()
            } else if has_key {
                "✓ key set".into()
            } else if let Some(env) = env_name {
                format!("set {env}")
            } else {
                "custom".into()
            };
            let wire_tag = prof
                .wire
                .filter(|w| *w != WireProtocol::OpenAiCompletions)
                .map(|w| w.label());
            let base_detail = match (&prof.model, &prof.provider, &prof.base_url) {
                (Some(m), Some(p), _) => format!("{p} · {m}"),
                (Some(m), None, Some(u)) => format!("{m} · {u}"),
                (Some(m), None, None) => m.clone(),
                (None, Some(p), _) => p.clone(),
                (None, None, Some(u)) => u.clone(),
                (None, None, None) => "profile".into(),
            };
            let detail = match wire_tag {
                Some(wt) => format!("{wt} · {base_detail}"),
                None => base_detail,
            };
            out.push(ProviderOption {
                target: name.clone(),
                kind: ProviderTarget::Profile(name.clone()),
                label: name.clone(),
                category: "Profile",
                detail,
                status,
                key_ready: is_local || has_key || env_name.is_none(),
                is_active,
            });
        }

        // 2. Built-in custom endpoint creator shortcut (local, LAN, or remote API).
        out.push(ProviderOption {
            target: "add".into(),
            kind: ProviderTarget::AddCustom,
            label: "+ Add custom endpoint…".into(),
            category: "Custom",
            detail: "Local, LAN, or remote OpenAI / Anthropic / Gemini API".into(),
            status: "Ctrl+A".into(),
            key_ready: true,
            is_active: false,
        });

        // 2. Local auto-discovery shortcut.
        let auto_active = self.connection.auto_detected && self.connection.profile.is_none();
        let auto_status = if auto_active {
            if self.connection.connecting {
                "scanning…".into()
            } else if self.connection.reachable {
                format!("auto · {}", self.connection.source_label)
            } else {
                "auto · offline".into()
            }
        } else {
            "auto".into()
        };
        out.push(ProviderOption {
            target: "local".into(),
            kind: ProviderTarget::AutoLocal,
            label: "Auto-detect local servers".into(),
            category: "Local",
            detail: "Agent Superviser, llama-server, LM Studio, Ollama, oMLX, Unsloth".into(),
            status: auto_status,
            key_ready: true,
            is_active: auto_active,
        });

        // 3. Built-in local & cloud presets.
        for preset in BUILTIN_PROVIDERS {
            let has_env_key = preset.has_env_api_key();
            let has_saved_key = self.config.provider.as_deref() == Some(preset.id)
                && self
                    .config
                    .api_key
                    .as_deref()
                    .is_some_and(|k| !k.trim().is_empty());
            let has_active_key = self.connection.profile.is_none()
                && self.connection.provider.as_deref() == Some(preset.id)
                && !self.connection.api_key.trim().is_empty();
            let has_key = has_env_key || has_saved_key || has_active_key;
            let status = if preset.is_local {
                "local".into()
            } else if has_key {
                "✓ key set".into()
            } else if let Some(env) = preset.api_key_env {
                format!("set {env}")
            } else {
                "ready".into()
            };
            let is_active = !auto_active
                && self.connection.profile.is_none()
                && self.connection.provider.as_deref() == Some(preset.id);
        let detail = preset
                .default_model
                .map(|m| {
                    if preset.wire != WireProtocol::OpenAiCompletions {
                        format!("{} · {} · {m}", preset.wire.label(), preset.base_url)
                    } else {
                        format!("{} · default {m}", preset.base_url)
                    }
                })
                .unwrap_or_else(|| preset.base_url.to_string());
            out.push(ProviderOption {
                target: preset.id.to_string(),
                kind: ProviderTarget::Preset(preset.id),
                label: preset.label.to_string(),
                category: if preset.is_local { "Local" } else { "API" },
                detail,
                status,
                key_ready: preset.is_local || has_key,
                is_active,
            });
        }

        // 4. Built-in external CLI harnesses (native drivers + ACP v1 bridges).
        for hp in BUILTIN_HARNESS_PRESETS {
            let installed = hp.is_installed();
            let is_active = !auto_active
                && self.connection.profile.is_none()
                && self.connection.is_external_harness()
                && self.connection.provider.as_deref() == Some(hp.id);
            out.push(ProviderOption {
                target: hp.id.to_string(),
                kind: ProviderTarget::Harness(hp.id),
                label: hp.label.to_string(),
                category: "Harness",
                detail: format!(
                    "{} · {} (external CLI; limited Entropy features)",
                    hp.kind.protocol_label(),
                    hp.auth_hint,
                ),
                status: if installed {
                    "✓ installed".into()
                } else {
                    "not on PATH".into()
                },
                key_ready: installed,
                is_active,
            });
        }

        out
    }

    /// Toggles read-only Plan mode. The turn keeps the Build tool list (cache-stable) and refuses
    /// `edit`/`write`/`bash` and other side-effecting calls at call time.
    /// Returns `CommandAction::McpReconnect` when configured MCP servers should be re-filtered.
    pub fn toggle_plan_mode(&mut self) -> CommandAction {
        if self.plan_mode && !self.build_capabilities.edits && !self.build_capabilities.bash {
            self.push_notice(
                "Cannot switch to Build mode when both edits and bash are disabled by CLI flags (`--no-edits --no-bash`).",
                true,
            );
            return CommandAction::None;
        }
        let prev_turn_caps = self.turn_capabilities();
        let prev_minimal = self.minimal_context;
        self.plan_mode = !self.plan_mode;
        if self.plan_mode {
            let exited_minimal = if self.minimal_context {
                self.was_minimal_before_plan = true;
                self.minimal_context = false;
                if let Some(prev) = self.saved_approvals_before_minimal.take() {
                    self.approvals = prev;
                }
                true
            } else {
                self.was_minimal_before_plan = false;
                false
            };
            self.capabilities.edits = false;
            self.capabilities.bash = false;
            let extra = if exited_minimal {
                " Paused minimal context mode and restored approvals."
            } else {
                ""
            };
            let plan_desc = match self
                .connection
                .external_harness
                .as_deref()
                .map(|ext| ext.kind)
            {
                Some(entropy::ExternalHarnessKind::ClaudeCode) => {
                    "Claude Code `--permission-mode plan`"
                }
                Some(entropy::ExternalHarnessKind::Codex) => "Codex `read-only` sandbox",
                Some(entropy::ExternalHarnessKind::Acp) => {
                    "requests ACP `plan` mode best-effort; enforcement depends on the external agent"
                }
                None => "read-only: edits, commands and side-effecting tools are refused; tool list unchanged",
            };
            self.push_notice(
                format!(
                    "Switched to Plan mode ({plan_desc}). Press Shift+Tab or `/plan` to return to Build mode.{extra}"
                ),
                false,
            );
        } else {
            self.capabilities = self.build_capabilities;
            let active_model = (!self.connection.model.trim().is_empty())
                .then_some(self.connection.model.as_str());
            let config_wants_minimal = self
                .config
                .effective_toolset(self.connection.profile.as_deref(), active_model)
                .is_bash_only();
            let restore_minimal = (self.was_minimal_before_plan
                || (self.minimal_context_user_override != Some(false)
                    && (self.cli_overrides.minimal_context || config_wants_minimal)))
                && self.capabilities.bash
                && self.capabilities.edits;
            self.was_minimal_before_plan = false;
            if restore_minimal && !self.minimal_context {
                self.saved_approvals_before_minimal = Some(self.approvals);
                self.minimal_context = true;
                if self.cli_overrides.approvals.is_none() {
                    self.approvals = ApprovalPolicy::Never;
                }
                self.push_notice(
                    "Switched to Build mode — restored minimal context mode (bash-only).",
                    false,
                );
            } else {
                self.push_notice("Switched to Build mode (edits & commands enabled).", false);
            }
        }
        // Optional per-mode profile pinning (`[modes]` in config.toml: e.g. cloud model for Plan,
        // local model for Build). Zero overhead when `[modes]` is unset.
        let target_profile = if self.plan_mode {
            self.config.modes.plan_profile.as_deref()
        } else {
            self.config.modes.build_profile.as_deref()
        }
        .map(str::trim)
        .filter(|s| !s.is_empty());
        // Plan mode keeps the Build capabilities for the turn, so MCP servers stay connected (their
        // tools stay listed and side-effecting calls are refused) unless minimal mode changed.
        let turn_caps = self.turn_capabilities();
        let reconnect_mcp = !self.config.mcp.is_empty()
            && (prev_turn_caps.edits != turn_caps.edits
                || prev_turn_caps.bash != turn_caps.bash
                || prev_minimal != self.minimal_context);
        if let Some(prof_name) = target_profile
            && self.connection.profile.as_deref() != Some(prof_name)
        {
            let spec = ConnectionSpec::from_cli_and_config(
                &self.config,
                Some(prof_name.to_string()),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .with_stream_idle_timeout_override(self.cli_overrides.stream_idle_timeout_secs)
            .with_workspace_root(self.workspace_root.clone());
            self.connection.connecting = true;
            self.pin_after_connect = false;
            self.persist_after_connect = false;
            self.persist_api_key_after_connect = false;
            let mode_name = if self.plan_mode { "Plan" } else { "Build" };
            self.push_notice(
                format!("{mode_name} mode pinned to profile `{prof_name}` — switching…"),
                false,
            );
            // A pinned profile may resolve a different toolset (e.g. `mcp` on/off), so re-filter
            // MCP servers alongside the connection switch.
            return if reconnect_mcp || !self.config.mcp.is_empty() {
                CommandAction::ConnectAndMcpReconnect(spec)
            } else {
                CommandAction::Connect(spec)
            };
        }
        if reconnect_mcp {
            CommandAction::McpReconnect
        } else {
            CommandAction::None
        }
    }

    /// Enables Minimal Context (bash-only) mode after the user acknowledges the security warning.
    /// Switches exposed tools to `bash` only, turns off interactive approvals (`Never`), keeps
    /// catastrophic + non-`/tmp` recursive `rm` safety guards active, and optionally enables
    /// workspace OS sandboxing.
    pub fn enable_minimal_context(&mut self, enable_sandbox: bool) {
        if !self.build_capabilities.bash || !self.build_capabilities.edits {
            self.push_notice(
                "Cannot enable minimal context mode when shell execution or file edits are disabled (`--no-bash` / `--no-edits`).",
                true,
            );
            return;
        }
        if enable_sandbox && !self.sandbox.is_enabled() {
            if let Err(err) =
                entropy::SandboxedShellRunner::check_available_for_mode(SandboxMode::Workspace)
            {
                self.push_notice(
                    format!(
                        "Cannot enable OS sandbox (`workspace`): {err}. Minimal context mode was not enabled."
                    ),
                    true,
                );
                return;
            }
            self.sandbox = SandboxMode::Workspace;
            self.persistent_runner = None;
        }
        if self.plan_mode {
            self.plan_mode = false;
            self.capabilities = self.build_capabilities;
        }
        if !self.minimal_context {
            self.saved_approvals_before_minimal = Some(self.approvals);
            if !self.toolset.is_bash_only() {
                self.saved_toolset_before_minimal = Some(self.toolset);
            }
        }
        self.minimal_context = true;
        self.minimal_context_user_override = Some(true);
        self.toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal);
        self.toolset_user_override = true;
        self.was_minimal_before_plan = false;
        self.approvals = ApprovalPolicy::Never;
        let sb_note = if self.sandbox.is_enabled() {
            format!(" OS sandbox: {}.", self.sandbox.config_value())
        } else {
            " Consider `/sandbox workspace` to confine writes.".into()
        };
        self.push_notice(
            format!(
                "Minimal context mode ON (bash-only, approvals OFF; catastrophic commands & non-/tmp `rm -rf` remain guarded).{sb_note} Use `/minimal off` to restore full tools & approvals."
            ),
            true,
        );
        self.set_warn_toast("Minimal context ON (bash-only)");
    }

    /// Exits Minimal Context (bash-only) mode and restores the prior approval policy.
    pub fn disable_minimal_context(&mut self) {
        if !self.minimal_context {
            self.push_notice("Minimal context mode is already off.", false);
            return;
        }
        self.minimal_context = false;
        self.minimal_context_user_override = Some(false);
        self.toolset = self
            .saved_toolset_before_minimal
            .take()
            .filter(|t| !t.is_bash_only())
            .unwrap_or_default();
        self.toolset_user_override = true;
        let restored = self
            .saved_approvals_before_minimal
            .take()
            .unwrap_or(ApprovalPolicy::Commands);
        self.approvals = restored;
        if restored != ApprovalPolicy::Never {
            self.sessions.set_auto_allow_session(false);
        }
        let policy_label = match restored {
            ApprovalPolicy::Commands => "commands",
            ApprovalPolicy::Everything => "everything",
            ApprovalPolicy::Never => "never",
        };
        self.push_notice(
            format!(
                "Minimal context mode OFF — restored full toolset and approvals (`{policy_label}`)."
            ),
            false,
        );
        self.set_toast("Minimal context OFF");
    }

    /// Capabilities the engine is built with. Plan mode keeps the Build capabilities so the tool
    /// list sent to the model stays byte-identical across Plan ↔ Build (prompt caches survive the
    /// toggle); the turn then refuses edits, commands and side-effecting calls at call time.
    /// `self.capabilities` keeps the effective (read-only) view for UI and command gating.
    pub fn turn_capabilities(&self) -> crate::WorkspaceCapabilities {
        if self.plan_mode {
            crate::WorkspaceCapabilities {
                edits: self.build_capabilities.edits,
                bash: self.build_capabilities.bash,
                subagents: self.capabilities.subagents,
            }
        } else {
            self.capabilities
        }
    }

    /// Toolset offered in Plan mode for a Build-mode `base`: unchanged (side effects are refused
    /// at call time), except bash-only bases and fixed read-only sessions (`--no-edits --no-bash`)
    /// which narrow to read-only tools since nothing else could ever run.
    pub(crate) fn plan_toolset(&self, base: entropy::ToolSet) -> entropy::ToolSet {
        let caps = self.turn_capabilities();
        if base.is_bash_only() || (!caps.edits && !caps.bash) {
            base.for_plan_mode()
        } else {
            base
        }
    }

    /// Returns the effective [`entropy::ToolSet`] after enforcing Plan mode and hard capability bounds.
    pub fn effective_toolset(&self) -> entropy::ToolSet {
        let caps = self.turn_capabilities();
        let mut ts = if self.plan_mode {
            self.plan_toolset(self.toolset)
        } else if self.minimal_context && caps.bash && caps.edits {
            entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal)
        } else {
            self.toolset
        };
        if !caps.edits {
            ts.write = false;
            ts.edit = false;
            ts.apply_patch = false;
        }
        if !caps.bash {
            ts.bash = false;
        }
        if !caps.subagents {
            ts.subagent = false;
            ts.swarm = false;
        }
        ts
    }

    /// Opens the interactive `/tools` overlay pre-populated with the active toolset
    /// (or in read-only inspection mode when an external CLI harness is active).
    pub fn open_tools_overlay(&mut self) {
        self.transcript_selection = None;
        self.overlay_scroll = 0;
        self.overlay = Some(Overlay::Tools {
            draft: self.effective_toolset(),
            selected: 0,
            inspect: None,
            read_only: self.connection.is_external_harness(),
        });
    }

    /// Opens the interactive `/mcp` management overlay pre-populated with configured MCP servers.
    pub fn open_mcp_overlay(&mut self) {
        self.transcript_selection = None;
        self.overlay_scroll = 0;
        let mut draft_enabled = std::collections::BTreeMap::new();
        let mut draft_trust_ro = std::collections::BTreeMap::new();
        let mut draft_disabled_tools = std::collections::BTreeMap::new();
        for (name, cfg) in &self.config.mcp {
            draft_enabled.insert(name.clone(), cfg.enabled);
            draft_trust_ro.insert(name.clone(), cfg.trust_readonly_hints);
            let disabled_set: std::collections::BTreeSet<String> =
                cfg.disabled_tools.iter().cloned().collect();
            draft_disabled_tools.insert(name.clone(), disabled_set);
        }
        self.overlay = Some(Overlay::Mcp(McpOverlayState {
            draft_enabled,
            draft_trust_ro,
            draft_disabled_tools,
            selected: 0,
            confirm_delete: None,
            add_form: None,
            detail: None,
            tab: 0,
        }));
    }

    /// Returns ALL discovered tools (enabled and disabled) for `server_name`, falling back to
    /// `self.mcp_statuses` when `self.mcp_manager` is absent (e.g., offline or unit tests).
    pub fn mcp_server_all_tools(&self, server_name: &str) -> Vec<entropy::McpToolInfo> {
        if let Some(mgr) = &self.mcp_manager {
            let mut tools: Vec<entropy::McpToolInfo> = mgr
                .all_live_tools()
                .into_iter()
                .filter(|t| t.server == server_name)
                .collect();
            tools.sort_by(|a, b| a.remote_name.cmp(&b.remote_name));
            return tools;
        }
        let Some(st) = self.mcp_statuses.iter().find(|s| s.name == server_name) else {
            return Vec::new();
        };
        let prefix = format!("mcp__{server_name}__");
        let mut tools: Vec<entropy::McpToolInfo> = st
            .tools
            .iter()
            .map(|raw| {
                let remote = raw.strip_prefix(&prefix).unwrap_or(raw).to_string();
                let qualified = if raw.starts_with("mcp__") {
                    raw.clone()
                } else {
                    format!("{prefix}{raw}")
                };
                entropy::McpToolInfo {
                    qualified_name: qualified,
                    server: server_name.to_string(),
                    remote_name: remote,
                    description: String::new(),
                    input_schema: serde_json::json!({"type": "object"}),
                    read_only_hint: None,
                    destructive_hint: None,
                }
            })
            .collect();
        tools.sort_by(|a, b| a.remote_name.cmp(&b.remote_name));
        tools
    }

    /// Filters `mcp_server_all_tools(server_name)` case-insensitively by `filter`.
    pub fn mcp_filtered_server_tools(
        &self,
        server_name: &str,
        filter: &str,
    ) -> Vec<entropy::McpToolInfo> {
        let tools = self.mcp_server_all_tools(server_name);
        let q = filter.trim().to_ascii_lowercase();
        if q.is_empty() {
            return tools;
        }
        tools
            .into_iter()
            .filter(|t| {
                t.remote_name.to_ascii_lowercase().contains(&q)
                    || t.qualified_name.to_ascii_lowercase().contains(&q)
                    || t.description.to_ascii_lowercase().contains(&q)
            })
            .collect()
    }

    /// Returns live discovered resources for `server_name`.
    pub fn mcp_server_resources(&self, server_name: &str) -> Vec<entropy::McpResourceInfo> {
        let Some(mgr) = &self.mcp_manager else {
            return Vec::new();
        };
        let mut res: Vec<entropy::McpResourceInfo> = mgr
            .live_resources()
            .into_iter()
            .filter(|r| r.server == server_name)
            .collect();
        res.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.uri.cmp(&b.uri)));
        res
    }

    /// Returns live discovered prompts for `server_name`.
    pub fn mcp_server_prompts(&self, server_name: &str) -> Vec<entropy::McpPromptInfo> {
        let Some(mgr) = &self.mcp_manager else {
            return Vec::new();
        };
        let mut prm: Vec<entropy::McpPromptInfo> = mgr
            .live_prompts()
            .into_iter()
            .filter(|p| p.server == server_name)
            .collect();
        prm.sort_by(|a, b| a.name.cmp(&b.name));
        prm
    }

    /// Returns the sorted list of MCP server names displayed in `Overlay::Mcp` (union of
    /// configured servers in `self.config.mcp` and any live/test statuses).
    pub fn mcp_overlay_server_names(&self) -> Vec<String> {
        let mut names: std::collections::BTreeSet<String> =
            self.config.mcp.keys().cloned().collect();
        if let Some(mgr) = &self.mcp_manager {
            for st in mgr.live_statuses() {
                names.insert(st.name);
            }
        } else {
            for st in &self.mcp_statuses {
                names.insert(st.name.clone());
            }
        }
        names.into_iter().collect()
    }

    /// Returns `true` when `mcp_state`'s draft toggles differ from `self.config.mcp`.
    pub fn mcp_draft_has_changes(&self, mcp_state: &McpOverlayState) -> bool {
        self.config.mcp.iter().any(|(name, cfg)| {
            let cur_disabled: std::collections::BTreeSet<&str> =
                cfg.disabled_tools.iter().map(String::as_str).collect();
            let draft_disabled_differs = mcp_state.draft_disabled_tools.get(name).is_some_and(|set| {
                set.len() != cur_disabled.len()
                    || set.iter().any(|item| !cur_disabled.contains(item.as_str()))
            });
            mcp_state
                .draft_enabled
                .get(name)
                .is_some_and(|&en| en != cfg.enabled)
                || mcp_state
                    .draft_trust_ro
                    .get(name)
                    .is_some_and(|&tr| tr != cfg.trust_readonly_hints)
                || draft_disabled_differs
        })
    }

    /// Applies draft MCP server toggles (`enabled`, `trust_readonly_hints`, and per-server
    /// `disabled_tools`) to the current session and optionally saves them to
    /// `~/.config/entropy/config.toml`.
    ///
    /// Per-tool `disabled_tools` changes take effect immediately on the live `McpManager` without
    /// reconnecting; returns `true` only when server-level `enabled` or `trust_readonly_hints`
    /// changed and requires a reconnect.
    pub fn apply_mcp_draft(
        &mut self,
        draft_enabled: &std::collections::BTreeMap<String, bool>,
        draft_trust_ro: &std::collections::BTreeMap<String, bool>,
        draft_disabled_tools: &std::collections::BTreeMap<String, std::collections::BTreeSet<String>>,
        save_global: bool,
    ) -> bool {
        let mut changed_servers: Vec<(String, entropy::McpServerConfig)> = Vec::new();
        let mut needs_reconnect = false;
        for (name, cfg) in &mut self.config.mcp {
            let next_en = draft_enabled.get(name).copied().unwrap_or(cfg.enabled);
            let next_ro = draft_trust_ro
                .get(name)
                .copied()
                .unwrap_or(cfg.trust_readonly_hints);
            let next_disabled: Vec<String> = draft_disabled_tools
                .get(name)
                .map(|set| set.iter().cloned().collect())
                .unwrap_or_else(|| cfg.disabled_tools.clone());
            let mut cur_sorted = cfg.disabled_tools.clone();
            cur_sorted.sort();
            cur_sorted.dedup();
            let server_level_changed =
                next_en != cfg.enabled || next_ro != cfg.trust_readonly_hints;
            let tools_changed = next_disabled != cur_sorted;
            if server_level_changed || tools_changed {
                cfg.enabled = next_en;
                cfg.trust_readonly_hints = next_ro;
                cfg.disabled_tools = next_disabled;
                changed_servers.push((name.clone(), cfg.clone()));
                if server_level_changed {
                    needs_reconnect = true;
                }
            }
        }

        // Push per-tool disabled sets immediately into the live McpManager (no reconnect needed,
        // and even when a reconnect is triggered this hides newly disabled tools immediately).
        if !changed_servers.is_empty()
            && let Some(mgr) = &self.mcp_manager
        {
            let live_map: HashMap<String, HashSet<String>> = self
                .config
                .mcp
                .iter()
                .filter(|(_, c)| !c.disabled_tools.is_empty())
                .map(|(k, c)| (k.clone(), c.disabled_tools.iter().cloned().collect()))
                .collect();
            mgr.set_disabled_tools(live_map);
            self.mcp_statuses = mgr.live_statuses();
            self.slash_suggest_cache.borrow_mut().valid = false;
        }

        if save_global
            && !changed_servers.is_empty()
            && !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = mutate_global_config_file(&path, |global| {
                for (name, updated) in &changed_servers {
                    if let Some(existing) = global.mcp.get_mut(name) {
                        existing.enabled = updated.enabled;
                        existing.trust_readonly_hints = updated.trust_readonly_hints;
                        existing.disabled_tools = updated.disabled_tools.clone();
                    } else {
                        global.mcp.insert(name.clone(), updated.clone());
                    }
                }
            })
        {
            self.set_warn_toast(format!("Applied to session, but couldn't save config: {err}"));
            return needs_reconnect;
        }

        if changed_servers.is_empty() {
            return false;
        }
        let enabled_count = self.config.mcp.values().filter(|c| c.enabled).count();
        let total = self.config.mcp.len();
        let disabled_tool_total: usize = self
            .config
            .mcp
            .values()
            .map(|c| c.disabled_tools.len())
            .sum();
        let tool_note = if disabled_tool_total > 0 {
            format!(
                ", {disabled_tool_total} tool{} disabled",
                if disabled_tool_total == 1 { "" } else { "s" }
            )
        } else {
            String::new()
        };
        let reconn_suffix = if needs_reconnect {
            " Reconnecting…"
        } else {
            " Applied live."
        };
        if save_global {
            self.push_notice(
                format!(
                    "Saved MCP settings to ~/.config/entropy/config.toml ({enabled_count}/{total} enabled{tool_note}).{reconn_suffix}"
                ),
                false,
            );
            self.set_toast(format!("Saved MCP ({enabled_count}/{total} enabled{tool_note})"));
        } else {
            self.push_notice(
                format!(
                    "Updated MCP settings for this session ({enabled_count}/{total} enabled{tool_note}).{reconn_suffix}"
                ),
                false,
            );
            self.set_toast(format!("MCP: {enabled_count}/{total} enabled{tool_note}"));
        }
        needs_reconnect
    }

    /// Validates and adds (or updates) a configured MCP server from `McpAddForm`.
    pub fn add_mcp_server_from_form(
        &mut self,
        form: &McpAddForm,
        save_global: bool,
    ) -> Result<String, String> {
        let name = form.name.trim().to_string();
        if name.is_empty() {
            return Err("Server name is required (e.g. `github` or `filesystem`).".into());
        }
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err("Name may only contain letters, digits, `-`, `_`, and `.`.".into());
        }
        let target = form.target.trim();
        let cfg = if form.is_http {
            if !(target.starts_with("http://") || target.starts_with("https://")) {
                return Err("HTTP endpoint URL must start with `http://` or `https://`.".into());
            }
            let bearer_env = form.bearer_token_env.trim();
            if !bearer_env.is_empty()
                && !bearer_env
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return Err(
                    "Bearer token env var must be an identifier (e.g. `GITHUB_TOKEN`).".into(),
                );
            }
            entropy::McpServerConfig {
                url: Some(target.to_string()),
                bearer_token_env: (!bearer_env.is_empty()).then(|| bearer_env.to_string()),
                enabled: true,
                ..Default::default()
            }
        } else {
            let Some((command, args)) = parse_mcp_command_line(target) else {
                return Err("Command is required (e.g. `npx -y @modelcontextprotocol/server-filesystem .`).".into());
            };
            entropy::McpServerConfig {
                command,
                args,
                enabled: true,
                ..Default::default()
            }
        };

        if save_global && !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                global.mcp.insert(name.clone(), cfg.clone());
            })?;
        }
        self.config.mcp.insert(name.clone(), cfg);
        let scope = if save_global {
            "~/.config/entropy/config.toml"
        } else {
            "this session"
        };
        self.push_notice(
            format!("Added MCP server `{name}` ({scope}). Reconnecting…"),
            false,
        );
        self.set_toast(format!("Added MCP `{name}`"));
        Ok(name)
    }

    /// Removes a configured MCP server from the active session and (when not in test) from
    /// global `~/.config/entropy/config.toml`.
    pub fn remove_mcp_server(&mut self, name: &str) -> Result<(), String> {
        if !self.config.mcp.contains_key(name) {
            return Err(format!("MCP server `{name}` is not in config."));
        }
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                global.mcp.remove(name);
            })?;
        }
        self.config.mcp.remove(name);
        self.push_notice(format!("Removed MCP server `{name}`. Reconnecting…"), false);
        self.set_toast(format!("Removed MCP `{name}`"));
        Ok(())
    }

    /// Enables the global `mcp` tool category in `self.toolset` (when not in Minimal mode).
    /// Returns `true` if MCP servers should reconnect.
    pub fn enable_global_mcp_tool(&mut self) -> bool {
        if self.minimal_context {
            self.set_warn_toast("MCP is suppressed in Minimal mode (run `/minimal off`).");
            return false;
        }
        if self.toolset.mcp {
            return false;
        }
        self.toolset.mcp = true;
        self.toolset_user_override = true;
        self.push_notice("Enabled MCP tools in active toolset. Reconnecting…", false);
        self.set_toast("MCP tools enabled");
        true
    }

    /// Applies a chosen [`entropy::ToolSet`] for the current session.
    ///
    /// When switching into `Minimal` (bash-only) mode interactively with `require_minimal_confirm`,
    /// opens `Overlay::MinimalConfirm` so the user explicitly confirms automatic approvals.
    /// Returns `true` if MCP servers should be reconnected (e.g. MCP was just enabled/re-enabled).
    pub fn apply_toolset(
        &mut self,
        mut next: entropy::ToolSet,
        require_minimal_confirm: bool,
    ) -> bool {
        if !self.build_capabilities.edits {
            next.write = false;
            next.edit = false;
            next.apply_patch = false;
        }
        if !self.build_capabilities.bash {
            next.bash = false;
        }
        if !self.build_capabilities.subagents {
            next.subagent = false;
            next.swarm = false;
        }

        let prev_mcp = !self.minimal_context && self.toolset.mcp;
        if next.is_bash_only() {
            if !self.build_capabilities.bash || !self.build_capabilities.edits {
                self.push_notice(
                    "Cannot enable Minimal (bash-only) preset when shell execution or file editing is disabled (`--no-bash` / `--no-edits`).",
                    true,
                );
                return false;
            }
            if !self.minimal_context && require_minimal_confirm {
                self.pending_minimal_save = None;
                self.overlay_scroll = 0;
                self.overlay = Some(Overlay::MinimalConfirm);
                return false;
            }
            if !self.minimal_context {
                self.enable_minimal_context(false);
            }
            return false;
        }

        // Switching to a non-minimal toolset.
        let was_minimal = self.minimal_context;
        if was_minimal {
            self.minimal_context = false;
            self.minimal_context_user_override = Some(false);
            if self.cli_overrides.approvals.is_none()
                && let Some(prev) = self.saved_approvals_before_minimal.take()
            {
                self.approvals = prev;
                if prev != ApprovalPolicy::Never {
                    if self.background_threads.is_empty() {
                        self.sessions.set_auto_allow_session(false);
                    } else {
                        self.sessions
                            .set_auto_allow_session_for_chat(&self.chat.id, false);
                    }
                }
            }
        }
        self.toolset = next;
        self.toolset_user_override = true;
        self.saved_toolset_before_minimal = None;

        let lsp_avail = self.lsp_manager.is_some();
        let est_tok = next.estimated_schema_tokens(
            self.config.edit_mode.unwrap_or_default(),
            lsp_avail,
        );
        let label = next.preset_label();
        let count = next.enabled_count();
        self.push_notice(
            format!("Toolset set to {label} ({count} enabled · ~{est_tok} schema tok)."),
            false,
        );
        self.set_toast(format!("Tools: {label} (~{est_tok} tok)"));

        !self.config.mcp.is_empty() && (!prev_mcp && next.mcp)
    }

    /// Applies a toolset (and optionally saves it to global/model/profile config), prompting with
    /// [`Overlay::WebToolsConfirm`] when enabling `web_search` / `web_fetch` while the OS sandbox
    /// is either `off` (untrusted web prompt-injection warning) or `workspace` (offline).
    pub fn apply_toolset_with_confirm(
        &mut self,
        next: entropy::ToolSet,
        save_target: ToolSaveTarget,
    ) -> bool {
        let enabling_web = next.has_web_tools()
            && (!self.effective_toolset().has_web_tools()
                || self.sandbox == SandboxMode::Workspace);
        if enabling_web && self.sandbox != SandboxMode::WorkspaceNet {
            self.overlay_scroll = 0;
            self.overlay = Some(Overlay::WebToolsConfirm {
                pending_toolset: next,
                save_target,
                offline_sandbox: self.sandbox == SandboxMode::Workspace,
            });
            return false;
        }
        self.commit_toolset_with_save(next, save_target, true)
    }

    /// Completes [`Overlay::WebToolsConfirm`], optionally switching the OS sandbox to
    /// `workspace-net` before applying and saving `pending`.
    pub fn confirm_web_tools(
        &mut self,
        enable_workspace_net: bool,
        pending: entropy::ToolSet,
        save_target: ToolSaveTarget,
    ) -> bool {
        let mut sandbox_changed = false;
        if enable_workspace_net && self.sandbox != SandboxMode::WorkspaceNet {
            if let Err(err) =
                entropy::SandboxedShellRunner::check_available_for_mode(SandboxMode::WorkspaceNet)
            {
                self.push_notice(
                    format!(
                        "Cannot enable OS sandbox (`workspace-net`): {err}. Web tools were not enabled; keeping current sandbox (`{}`).",
                        self.sandbox.config_value()
                    ),
                    true,
                );
                self.set_warn_toast("OS sandbox unavailable; web tools not enabled");
                return false;
            }
            self.sandbox = SandboxMode::WorkspaceNet;
            self.persistent_runner = None;
            sandbox_changed = true;
            self.push_notice(
                "OS sandbox switched to `workspace-net` (workspace+temp writes, outbound web allowed).",
                false,
            );
        }
        let reconnect = self.commit_toolset_with_save(pending, save_target, true);
        reconnect || (sandbox_changed && !self.config.mcp.is_empty())
    }

    /// Persists `next` to the requested global/model/profile config target and emits a confirmation
    /// notice/toast (or warning toast on error).
    pub fn persist_toolset_save(
        &mut self,
        next: entropy::ToolSet,
        save_target: ToolSaveTarget,
    ) -> bool {
        let label = next.preset_label();
        match save_target {
            ToolSaveTarget::SessionOnly => true,
            ToolSaveTarget::Global => match self.save_toolset_global(next) {
                Ok(()) => {
                    self.push_notice(
                        format!(
                            "Saved {label} as global default toolset in ~/.config/entropy/config.toml."
                        ),
                        false,
                    );
                    self.set_toast(format!("Saved global default: {label}"));
                    true
                }
                Err(err) => {
                    self.set_warn_toast(err);
                    false
                }
            },
            ToolSaveTarget::Model => match self.save_toolset_for_model(next) {
                Ok(model_name) => {
                    self.push_notice(
                        format!(
                            "Saved {label} toolset for model `{model_name}` in ~/.config/entropy/config.toml."
                        ),
                        false,
                    );
                    self.set_toast(format!("Saved {label} for {model_name}"));
                    true
                }
                Err(err) => {
                    self.set_warn_toast(err);
                    false
                }
            },
            ToolSaveTarget::Profile => match self.save_toolset_for_profile(next) {
                Ok(prof_name) => {
                    self.push_notice(
                        format!(
                            "Saved {label} toolset for profile `{prof_name}` in ~/.config/entropy/config.toml."
                        ),
                        false,
                    );
                    self.set_toast(format!("Saved {label} for profile {prof_name}"));
                    true
                }
                Err(err) => {
                    self.set_warn_toast(err);
                    false
                }
            },
        }
    }

    fn commit_toolset_with_save(
        &mut self,
        next: entropy::ToolSet,
        save_target: ToolSaveTarget,
        require_minimal_confirm: bool,
    ) -> bool {
        // Validate capability bounds and defer saving Minimal mode until the user confirms
        // `Overlay::MinimalConfirm` so cancelling never leaves Minimal persisted in `config.toml`.
        if next.is_bash_only() {
            if !self.build_capabilities.bash || !self.build_capabilities.edits {
                self.push_notice(
                    "Cannot enable Minimal (bash-only) preset when shell execution or file editing is disabled (`--no-bash` / `--no-edits`).",
                    true,
                );
                return false;
            }
            if !self.minimal_context && require_minimal_confirm {
                self.pending_minimal_save =
                    (save_target != ToolSaveTarget::SessionOnly).then_some(save_target);
                self.overlay_scroll = 0;
                self.overlay = Some(Overlay::MinimalConfirm);
                return false;
            }
        }
        if save_target != ToolSaveTarget::SessionOnly && !self.persist_toolset_save(next, save_target)
        {
            return false;
        }
        self.apply_toolset(next, false)
    }

    /// Saves `ts` as the default `[toolset]` in global `~/.config/entropy/config.toml`.
    pub fn save_toolset_global(&mut self, ts: entropy::ToolSet) -> Result<(), String> {
        let cfg_ts = ts.to_config();
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                global.toolset = cfg_ts.clone();
                if ts.is_bash_only() {
                    global.minimal_context = Some(true);
                } else if global.minimal_context == Some(true) {
                    global.minimal_context = None;
                }
            })?;
        }
        self.config.toolset = cfg_ts;
        if ts.is_bash_only() {
            self.config.minimal_context = Some(true);
        } else if self.config.minimal_context == Some(true) {
            self.config.minimal_context = None;
        }
        Ok(())
    }

    /// Saves `ts` for the active model under `[model_tools."<model>"]` in global `config.toml`.
    pub fn save_toolset_for_model(&mut self, ts: entropy::ToolSet) -> Result<String, String> {
        let key = self.connection.model.trim().to_string();
        if key.is_empty() {
            return Err("No active model selected.".into());
        }
        let cfg_ts = ts.to_config();
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                let stale: Vec<String> = global
                    .model_tools
                    .keys()
                    .filter(|k| k.trim().eq_ignore_ascii_case(&key))
                    .cloned()
                    .collect();
                for k in stale {
                    global.model_tools.remove(&k);
                }
                global.model_tools.insert(key.clone(), cfg_ts.clone());
            })?;
        }
        let stale: Vec<String> = self
            .config
            .model_tools
            .keys()
            .filter(|k| k.trim().eq_ignore_ascii_case(&key))
            .cloned()
            .collect();
        for k in stale {
            self.config.model_tools.remove(&k);
        }
        self.config.model_tools.insert(key.clone(), cfg_ts);
        Ok(key)
    }

    /// Saves `ts` for the active named profile under `[profiles.<name>.toolset]` in global `config.toml`.
    pub fn save_toolset_for_profile(&mut self, ts: entropy::ToolSet) -> Result<String, String> {
        let Some(prof_name) = self
            .connection
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        else {
            return Err("No named profile active.".into());
        };
        let cfg_ts = ts.to_config();
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            let mut found = false;
            mutate_global_config_file(&path, |global| {
                if let Some(prof) = global.profiles.get_mut(&prof_name) {
                    prof.toolset = cfg_ts.clone();
                    prof.minimal_context = None;
                    found = true;
                }
            })?;
            if !found {
                return Err(format!(
                    "Profile `{prof_name}` is defined in .entropy/config.toml, not in ~/.config/entropy/config.toml."
                ));
            }
        }
        if let Some(prof) = self.config.profiles.get_mut(&prof_name) {
            prof.toolset = cfg_ts;
            prof.minimal_context = None;
        }
        Ok(prof_name)
    }

    /// Synchronizes `toolset` and `minimal_context` (plus approval policy) when the active profile
    /// or model changes.
    pub(crate) fn sync_minimal_context_for_active_profile(&mut self) {
        self.sync_minimal_context_for_active_profile_inner(true);
    }

    /// Like [`Self::sync_minimal_context_for_active_profile`] without pushing transcript notices,
    /// used when switching foreground/background threads so profile-specific toolset and approval
    /// policies stay isolated without spamming notices on every tab switch.
    pub(crate) fn sync_minimal_context_for_active_profile_quiet(&mut self) {
        self.sync_minimal_context_for_active_profile_inner(false);
    }

    /// Resolves `(toolset, minimal_context, approvals)` for launching a background thread turn
    /// against `conn` so a foreground thread's profile-scoped Minimal mode (`ApprovalPolicy::Never`)
    /// or custom `[model_tools]` never leaks into a sibling background thread.
    pub(crate) fn resolved_turn_policy_for_connection(
        &self,
        conn: &crate::Connection,
    ) -> (entropy::ToolSet, bool, ApprovalPolicy) {
        let base_approvals = if self.minimal_context {
            self.saved_approvals_before_minimal.unwrap_or(self.approvals)
        } else {
            self.approvals
        };
        if self.plan_mode {
            let base = if self.cli_overrides.minimal_context {
                entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal)
            } else if let Some(ts) = self.cli_overrides.toolset {
                ts
            } else {
                let active_model = (!conn.model.trim().is_empty()).then_some(conn.model.as_str());
                let model_explicit = active_model
                    .and_then(|m| self.config.lookup_model_toolset(m))
                    .is_some_and(|t| !t.is_empty());
                let profile_explicit = conn
                    .profile
                    .as_deref()
                    .and_then(|name| self.config.profiles.get(name))
                    .is_some_and(|p| p.minimal_context.is_some() || !p.toolset.is_empty());
                if (self.minimal_context_user_override.is_some() || self.toolset_user_override)
                    && !profile_explicit
                    && !model_explicit
                {
                    self.toolset
                } else {
                    self.config
                        .effective_toolset(conn.profile.as_deref(), active_model)
                }
            };
            let caps = self.turn_capabilities();
            let mut ts = self.plan_toolset(base);
            if !caps.edits {
                ts.write = false;
                ts.edit = false;
                ts.apply_patch = false;
            }
            if !caps.bash {
                ts.bash = false;
            }
            if !caps.subagents {
                ts.subagent = false;
                ts.swarm = false;
            }
            return (ts, false, base_approvals);
        }
        if self.cli_overrides.minimal_context {
            return (
                entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal),
                true,
                self.approvals,
            );
        }
        if let Some(ts) = self.cli_overrides.toolset {
            let min = ts.is_bash_only();
            let pol = if min && self.cli_overrides.approvals.is_none() {
                ApprovalPolicy::Never
            } else {
                base_approvals
            };
            return (ts, min, pol);
        }
        if !self.capabilities.bash || !self.capabilities.edits {
            return (self.effective_toolset(), false, base_approvals);
        }
        let active_model = (!conn.model.trim().is_empty()).then_some(conn.model.as_str());
        let model_explicit = active_model
            .and_then(|m| self.config.lookup_model_toolset(m))
            .is_some_and(|t| !t.is_empty());
        let profile_explicit = conn
            .profile
            .as_deref()
            .and_then(|name| self.config.profiles.get(name))
            .is_some_and(|p| p.minimal_context.is_some() || !p.toolset.is_empty());
        if (self.minimal_context_user_override.is_some() || self.toolset_user_override)
            && !profile_explicit
            && !model_explicit
        {
            return (self.effective_toolset(), self.minimal_context, self.approvals);
        }
        let resolved = self
            .config
            .effective_toolset(conn.profile.as_deref(), active_model);
        let min = resolved.is_bash_only();
        let pol = if min && self.cli_overrides.approvals.is_none() {
            ApprovalPolicy::Never
        } else {
            base_approvals
        };
        (resolved, min, pol)
    }

    fn sync_minimal_context_for_active_profile_inner(&mut self, emit_notice: bool) {
        if self.cli_overrides.minimal_context || self.cli_overrides.toolset.is_some() || self.plan_mode {
            return;
        }
        if !self.capabilities.bash || !self.capabilities.edits {
            return;
        }
        let active_model = (!self.connection.model.trim().is_empty())
            .then_some(self.connection.model.as_str());
        let model_explicit = active_model
            .and_then(|m| self.config.lookup_model_toolset(m))
            .is_some_and(|t| !t.is_empty());
        let profile_explicit = self
            .connection
            .profile
            .as_deref()
            .and_then(|name| self.config.profiles.get(name))
            .is_some_and(|p| p.minimal_context.is_some() || !p.toolset.is_empty());
        if (self.minimal_context_user_override.is_some() || self.toolset_user_override)
            && !profile_explicit
            && !model_explicit
        {
            return;
        }
        let resolved = self
            .config
            .effective_toolset(self.connection.profile.as_deref(), active_model);
        let target = resolved.is_bash_only();
        let source_label = if model_explicit {
            format!("model `{}`", active_model.unwrap_or(""))
        } else if let Some(p) = self.connection.profile.as_deref() {
            format!("profile `{p}`")
        } else {
            "config".to_string()
        };
        let prev_toolset = self.toolset;
        self.toolset = resolved;
        if target && !self.minimal_context {
            self.saved_approvals_before_minimal = Some(self.approvals);
            if !prev_toolset.is_bash_only() {
                self.saved_toolset_before_minimal = Some(prev_toolset);
            }
            self.minimal_context = true;
            if self.cli_overrides.approvals.is_none() {
                self.approvals = ApprovalPolicy::Never;
            }
            if emit_notice {
                let approvals_note = match self.effective_approvals() {
                    ApprovalPolicy::Never => "approvals OFF",
                    ApprovalPolicy::Commands => "approvals: commands",
                    ApprovalPolicy::Everything => "approvals: everything",
                };
                self.push_notice(
                    format!(
                        "Minimal context mode ON via {source_label} (bash-only, {approvals_note}; catastrophic commands & non-/tmp `rm -rf` remain guarded). Use `/minimal off` or `/tools` to restore full tools."
                    ),
                    true,
                );
                self.set_warn_toast("Minimal context ON (bash-only)");
            }
        } else if !target && self.minimal_context {
            self.minimal_context = false;
            if self.cli_overrides.approvals.is_none()
                && let Some(prev) = self.saved_approvals_before_minimal.take()
            {
                self.approvals = prev;
                if prev != ApprovalPolicy::Never {
                    if self.background_threads.is_empty() {
                        self.sessions.set_auto_allow_session(false);
                    } else {
                        self.sessions
                            .set_auto_allow_session_for_chat(&self.chat.id, false);
                    }
                }
            }
            if emit_notice {
                let policy_label = match self.effective_approvals() {
                    ApprovalPolicy::Commands => "commands",
                    ApprovalPolicy::Everything => "everything",
                    ApprovalPolicy::Never => "never",
                };
                self.push_notice(
                    format!(
                        "Minimal context mode OFF via {source_label} — restored {} toolset and approvals (`{policy_label}`).",
                        resolved.preset_label()
                    ),
                    false,
                );
                self.set_toast(format!("Tools: {}", resolved.preset_label()));
            }
        } else if emit_notice && resolved != prev_toolset && (model_explicit || profile_explicit) {
            self.push_notice(
                format!(
                    "Loaded {} toolset via {source_label} ({} tools).",
                    resolved.preset_label(),
                    resolved.enabled_count()
                ),
                false,
            );
            self.set_toast(format!("Tools: {}", resolved.preset_label()));
        }
    }

    pub fn open_skills_overlay(&mut self) {
        self.refresh_skills();
        self.overlay = Some(Overlay::Skills {
            items: self.skills.clone(),
            selected: 0,
            detail_scroll: None,
        });
    }

    pub fn open_skill_reader(&mut self, query: &str) {
        self.refresh_skills();
        let needle = query.trim().trim_start_matches('/');
        if needle.is_empty() {
            self.overlay = Some(Overlay::Skills {
                items: self.skills.clone(),
                selected: 0,
                detail_scroll: (!self.skills.is_empty()).then_some(0),
            });
            return;
        }
        let slug = entropy::skills::slugify(needle);
        let idx = self
            .skills
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(needle) || s.name == slug);
        if let Some(selected) = idx {
            self.overlay = Some(Overlay::Skills {
                items: self.skills.clone(),
                selected,
                detail_scroll: Some(0),
            });
        } else {
            self.push_notice(
                format!(
                    "No discovered skill named `{needle}`. Run `/skills` to browse available skills."
                ),
                true,
            );
        }
    }

    /// Opens the live-preview interactive `/theme` palette picker, remembering the active theme so
    /// pressing `Esc` cleanly restores it.
    pub fn open_themes_overlay(&mut self) {
        let (orig_name, orig_pal) = crate::ui::active_theme_snapshot();
        let entries = crate::ui::all_theme_entries();
        let selected = entries
            .iter()
            .position(|p| p.name.eq_ignore_ascii_case(&orig_name))
            .unwrap_or(0);
        self.overlay = Some(Overlay::Themes {
            selected,
            original_theme: orig_name.to_string(),
            original_palette: orig_pal,
        });
    }

    /// Opens the interactive in-TUI Theme Creator / Editor starting from `target` (or the currently
    /// active theme when `None`).
    pub fn open_theme_editor(
        &mut self,
        target: Option<&str>,
        force_new: bool,
        return_to_picker: bool,
    ) -> Result<(), String> {
        let original = crate::ui::active_theme_snapshot();
        let entries = crate::ui::all_theme_entries();
        let chosen = if let Some(raw) = target.map(str::trim).filter(|s| !s.is_empty()) {
            entries
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(raw))
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "Unknown base theme `{raw}`. Run `/theme` to see available presets and custom themes."
                    )
                })?
        } else {
            entries
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(&original.0))
                .cloned()
                .unwrap_or_else(|| entries[0].clone())
        };
        let editing_existing = !force_new && chosen.is_custom;
        let editor =
            crate::ui::ThemeEditorState::from_entry(&chosen, editing_existing, original, return_to_picker);
        self.overlay = Some(Overlay::ThemeEditor(Box::new(editor)));
        Ok(())
    }

    /// Applies and persists the chosen theme preset or custom theme, refusing to overwrite a malformed config.toml.
    pub fn commit_theme_selection(&mut self, name: &str) -> Result<String, String> {
        let applied = crate::ui::set_theme_by_name(name)?;
        let persisted_val = if name.trim().eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(applied.clone())
        };
        self.config.theme = persisted_val.clone();
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = mutate_global_config_file(&path, |global| {
                global.theme = persisted_val;
            })
        {
            self.push_notice(
                format!("Theme applied for this session, but couldn't persist to {}: {err}", path.display()),
                true,
            );
        }
        Ok(applied)
    }

    pub fn switch_to_session(&mut self, id: &str) {
        self.switch_to_thread_or_session(id);
    }

    /// Persists the active connection's provider/profile/endpoint/model choice to `path`
    /// without touching unrelated global settings and refusing to clobber malformed TOML or
    /// write a project-only profile reference into global config.
    #[cfg(test)]
    pub fn persist_provider_settings_to(&self, path: &Path) -> Result<(), String> {
        Self::persist_provider_settings_for_to(&self.connection, path)
    }

    fn persist_provider_settings_for_to(
        conn: &crate::Connection,
        path: &Path,
    ) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            if let Some(profile) = conn.profile.as_deref()
                && !global.profiles.contains_key(profile)
                && entropy::find_provider_preset(profile).is_none()
            {
                return;
            }
            commands::apply_connection_to_config(conn, global);
        })
    }

    /// Persists only `model`/`context_window` to `path` when `path` already targets the same
    /// endpoint, so one-off CLI (`--provider`/`--url`) or project `.entropy/config.toml` sessions
    /// never clobber the user's global provider or saved `api_key`.
    pub fn persist_model_settings_to(&self, path: &Path) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            if commands::connection_matches_global_endpoint(&self.connection, global) {
                commands::apply_connection_to_config(&self.connection, global);
            }
        })
    }

    /// Persists the active connection's API key into `path`. Returns `Ok(true)` when written,
    /// or `Ok(false)` when connected to a project-only profile absent from global config.
    #[cfg(test)]
    pub fn persist_global_api_key_to(&self, path: &Path) -> Result<bool, String> {
        Self::persist_global_api_key_for_to(&self.connection, path)
    }

    fn persist_global_api_key_for_to(conn: &crate::Connection, path: &Path) -> Result<bool, String> {
        let key = conn.api_key.trim().to_string();
        if key.is_empty() {
            return Ok(false);
        }
        if let Some(profile_name) = conn.profile.as_deref() {
            let mut found = false;
            mutate_global_config_file(path, |global| {
                if let Some(prof) = global.profiles.get_mut(profile_name) {
                    prof.api_key = Some(key.clone());
                    found = true;
                }
            })?;
            Ok(found)
        } else {
            mutate_global_config_file(path, |global| {
                global.api_key = Some(key.clone());
            })?;
            Ok(true)
        }
    }

    /// Persists the active provider's API key to private global `~/.config/entropy/config.toml`
    /// (`0600`) when explicitly requested by the user in the `/provider` API key dialog.
    pub(crate) fn persist_global_api_key(&mut self) {
        let conn = self.connection.clone();
        self.persist_global_api_key_for(&conn);
    }

    pub(crate) fn persist_global_api_key_for(&mut self, conn: &crate::Connection) {
        let key = conn.api_key.trim().to_string();
        if key.is_empty() {
            return;
        }
        if let Some(profile_name) = conn.profile.clone() {
            if let Some(prof) = self.config.profiles.get_mut(&profile_name) {
                prof.api_key = Some(key.clone());
            }
            if !cfg!(test)
                && let Some(path) = EntropyConfig::global_path()
            {
                match Self::persist_global_api_key_for_to(conn, &path) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.push_notice(
                            format!(
                                "Connected for this session, but profile `{profile_name}` is not defined in {} — define `[profiles.{profile_name}]` there or export its API key env var to persist it.",
                                path.display()
                            ),
                            true,
                        );
                    }
                    Err(err) => {
                        self.push_notice(
                            format!(
                                "Connected for this session, but couldn't save API key to {}: {err}",
                                path.display()
                            ),
                            true,
                        );
                    }
                }
            }
        } else {
            self.config.api_key = Some(key.clone());
            if !cfg!(test)
                && let Some(path) = EntropyConfig::global_path()
                && let Err(err) = Self::persist_global_api_key_for_to(conn, &path)
            {
                self.push_notice(
                    format!(
                        "Connected for this session, but couldn't save API key to {}: {err}",
                        path.display()
                    ),
                    true,
                );
            }
        }
    }

    /// Persists the active provider settings to `~/.config/entropy/config.toml` and keeps
    /// `self.config` in sync in memory.
    pub(crate) fn persist_provider_settings(&mut self) {
        let conn = self.connection.clone();
        self.persist_provider_settings_for(&conn);
    }

    pub(crate) fn persist_provider_settings_for(&mut self, conn: &crate::Connection) {
        commands::apply_connection_to_config(conn, &mut self.config);
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = Self::persist_provider_settings_for_to(conn, &path)
        {
            self.push_notice(
                format!(
                    "Provider switched for this session, but couldn't save to {}: {err}",
                    path.display()
                ),
                true,
            );
        }
    }

    /// Persists model switches to `~/.config/entropy/config.toml` only when the active endpoint
    /// matches the saved global endpoint (preserving CLI/project overrides and saved keys).
    pub(crate) fn persist_model_settings(&mut self) {
        if commands::connection_matches_global_endpoint(&self.connection, &self.config) {
            commands::apply_connection_to_config(&self.connection, &mut self.config);
        }
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = self.persist_model_settings_to(&path)
        {
            self.push_notice(
                format!(
                    "Model switched for this session, but couldn't save to {}: {err}",
                    path.display()
                ),
                true,
            );
        }
    }

    /// Persists the active reasoning settings to `path` without touching unrelated global settings.
    pub fn persist_reasoning_settings_to(&self, path: &Path) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            commands::apply_reasoning_to_config(&self.connection, global);
        })
    }

    /// Persists reasoning effort/summary changes to `~/.config/entropy/config.toml` and keeps
    /// `self.config` in sync in memory.
    pub(crate) fn persist_reasoning_settings(&mut self) {
        commands::apply_reasoning_to_config(&self.connection, &mut self.config);
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = self.persist_reasoning_settings_to(&path)
        {
            self.push_notice(
                format!(
                    "Reasoning updated for this session, but couldn't save to {}: {err}",
                    path.display()
                ),
                true,
            );
        }
    }

    pub fn select_model(&mut self, model: ModelInfo) {
        self.warm_seq = self.warm_seq.wrapping_add(1);
        self.cache_warm_in_flight = false;
        self.last_llm_activity = None;
        self.idle_warm_count = 0;
        self.connection.model = model.id.clone();
        if let Some(ctx) = model
            .context_window
            .or_else(|| entropy::infer_context_window(&model.id))
        {
            self.connection.context_window = ctx;
            self.usage_size = ctx;
        }
        if !self.connection.auto_detected {
            self.persist_model_settings();
        }
        self.push_notice(format!("Switched model to `{}`.", model.id), false);
        self.request_router_load_if_needed(&model);
        self.sync_minimal_context_for_active_profile();
    }

    /// When the picked model is listed as unloaded by a local `llama-server` router, asks the
    /// router to load it right away (`POST /models/load`). This warms it up while the user types
    /// and makes selection work on routers started with `--no-models-autoload`. Detached and
    /// best-effort: a single-model server simply 404s and nothing changes.
    fn request_router_load_if_needed(&self, model: &ModelInfo) {
        if !model.load_status.is_some_and(entropy::ModelLoadStatus::wants_router_load)
            || self.connection.is_external_harness()
            || self.connection.wire != entropy::WireProtocol::OpenAiCompletions
            || !entropy::is_local_url(&self.connection.base_url)
        {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let base_url = self.connection.base_url.clone();
        let api_key = self.connection.api_key.clone();
        let headers = self.connection.request_overrides.headers.clone();
        let model_id = model.id.clone();
        handle.spawn(async move {
            let _ =
                entropy::request_router_model_load(&base_url, &api_key, &headers, &model_id).await;
        });
    }

    /// Sets or resets a session context window override (`None` restores the backend-detected
    /// default). Requested sizes are floored at `4,096` tokens and clamped so they never exceed
    /// the active model's known capability (`max_context_window`).
    pub fn apply_context_window_override(&mut self, requested: Option<u64>) -> (u64, String) {
        const MIN_CTX: u64 = 4_096;
        let detected = self.connection.detected_context_window();
        let max_cap = self.connection.max_context_window_capability();

        let Some(raw) = requested else {
            let restored = detected.unwrap_or(crate::connect::DEFAULT_CONTEXT_WINDOW);
            self.connection.context_window = restored;
            self.usage_size = restored;
            let label = crate::ui::format::fmt_tokens(restored);
            let msg = if detected.is_some() {
                format!("Context window reset to backend default ({label} tokens).")
            } else {
                format!("Context window reset to default ({label} tokens).")
            };
            return (restored, msg);
        };

        let floor = max_cap.map_or(MIN_CTX, |c| MIN_CTX.min(c).max(1));
        let mut target = raw.max(floor);
        let mut notes: Vec<String> = Vec::new();
        if raw < floor {
            let floor_lbl = crate::ui::format::fmt_tokens(floor);
            notes.push(format!("raised to minimum {floor_lbl}"));
        }
        if let Some(cap) = max_cap
            && target > cap
        {
            let cap_lbl = crate::ui::format::fmt_tokens(cap);
            let req_lbl = crate::ui::format::fmt_tokens(target);
            target = cap;
            notes.push(format!(
                "clamped from {req_lbl} to model max capability ({cap_lbl})"
            ));
        }

        self.connection.context_window = target;
        self.usage_size = target;

        if let Some(det) = detected
            && target > det
        {
            let det_lbl = crate::ui::format::fmt_tokens(det);
            if self.connection.is_llama_server() {
                notes.push(format!(
                    "llama-server currently reports a {det_lbl} slot — restart with `llama-server -c {target}` to raise the server limit"
                ));
            } else if self.connection.is_ollama() {
                notes.push(format!(
                    "Ollama's /v1 endpoint uses its loaded context ({det_lbl}) — set `OLLAMA_CONTEXT_LENGTH={target}` or Modelfile `PARAMETER num_ctx {target}` to raise the server limit"
                ));
            }
        }

        let target_lbl = crate::ui::format::fmt_tokens(target);
        let msg = if notes.is_empty() {
            format!("Context window set to {target_lbl} tokens ({target}).")
        } else {
            format!(
                "Context window set to {target_lbl} tokens ({target}) — {}.",
                notes.join("; ")
            )
        };
        (target, msg)
    }

    /// Steps the active context window up (`delta > 0`) or down (`delta < 0`) through standard
    /// token-window presets, bounded by `[4_096, max_context_window_capability]`.
    pub fn step_context_window(&mut self, up: bool) -> (u64, String) {
        const PRESETS: &[u64] = &[
            4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 200_000, 262_144, 524_288, 1_048_576,
        ];
        let cur = self.connection.context_window;
        let max_cap = self.connection.max_context_window_capability();
        let next = if up {
            match (PRESETS.iter().copied().find(|&p| p > cur), max_cap) {
                (_, Some(cap)) if cur >= cap => cap,
                (Some(p), Some(cap)) => p.min(cap),
                (None, Some(cap)) => cap,
                (Some(p), None) => p,
                (None, None) => cur,
            }
        } else {
            let floor = max_cap.map_or(4_096, |c| 4_096u64.min(c).max(1));
            PRESETS
                .iter()
                .rev()
                .copied()
                .find(|&p| p < cur)
                .unwrap_or(floor)
        };
        self.apply_context_window_override(Some(next))
    }
}
