//! TUI application state, multi-line composer, overlays, and slash-command controller.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use entropy::{
    ApprovalPolicy, Chat, ChatStore, ChatSummary, EntropyConfig, EventSink, GitSummary,
    HarnessEvent, ImageAttachment, MAX_IMAGES_PER_MESSAGE, McpManager, McpServerStatus, ModelInfo,
    SessionManager, Skill, SubagentEvent, SubagentObserver, TurnCheckpoint, files, skills,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::connect::Connection;

/// Internal events fed from background harness tasks into the TUI loop.
#[derive(Debug)]
pub enum TuiEvent {
    Harness(HarnessEvent),
    Subagent(SubagentEvent),
    ModelsLoaded(Result<Vec<ModelInfo>, String>),
    Connected(Connection),
    GitUpdated(Option<GitSummary>),
    GitActionFinished {
        message: String,
        is_error: bool,
    },
    DiffLoaded {
        title: String,
        result: Result<String, String>,
    },
    ShellFinished {
        command: String,
        output: String,
        is_error: bool,
    },
    FilesIndexed(Vec<String>),
    McpReady(Arc<McpManager>),
    CompactFinished {
        chat_id: String,
        result: Result<Option<String>, String>,
    },
    TurnFinished {
        chat_id: String,
        error: Option<String>,
        checkpoint: Option<TurnCheckpoint>,
    },
}

/// Bridges `entropy::EventSink` into the TUI's `mpsc::UnboundedSender<TuiEvent>`.
pub struct TuiEventSink {
    pub tx: mpsc::UnboundedSender<TuiEvent>,
}

impl EventSink for TuiEventSink {
    fn emit(&self, event: HarnessEvent) {
        let _ = self.tx.send(TuiEvent::Harness(event));
    }
}

/// Bridges `entropy::SubagentObserver` into the TUI's `mpsc::UnboundedSender<TuiEvent>`.
pub struct TuiSubagentObserver {
    pub tx: mpsc::UnboundedSender<TuiEvent>,
}

impl SubagentObserver for TuiSubagentObserver {
    fn on_event(&self, event: SubagentEvent) {
        let _ = self.tx.send(TuiEvent::Subagent(event));
    }
}

/// A tool approval currently waiting for the user's `[y] / [n] / [a]` keypress.
#[derive(Debug, Clone)]
pub struct PendingApproval {
    pub chat: String,
    pub call: String,
    pub name: String,
    pub arguments: String,
}

/// One tool step executed inside a read-only sub-agent.
#[derive(Debug, Clone)]
pub struct SubagentStep {
    pub step_id: String,
    pub verb: String,
    pub subject: String,
    pub status: String,
    pub output: String,
}

impl SubagentStep {
    pub fn label(&self) -> String {
        if self.subject.is_empty() {
            self.verb.clone()
        } else {
            format!("{} {}", self.verb, self.subject)
        }
    }
}

/// Live or persisted state of a read-only sub-agent associated with the current chat.
#[derive(Debug, Clone)]
pub struct ActiveSubagent {
    #[allow(dead_code)]
    pub id: String,
    pub child_chat_id: Option<String>,
    pub role: String,
    pub title: String,
    pub prompt: String,
    pub model: String,
    pub status: String,
    pub started_at: Option<Instant>,
    pub elapsed_ms: u64,
    pub tokens: u64,
    pub steps: Vec<SubagentStep>,
    pub live_text: Option<String>,
    pub result: Option<String>,
}

impl ActiveSubagent {
    pub fn is_running(&self) -> bool {
        self.status == "running" || self.status == "synthesizing"
    }

    pub fn elapsed_ms_now(&self) -> u64 {
        if self.is_running()
            && let Some(started) = self.started_at
        {
            return started.elapsed().as_millis() as u64;
        }
        self.elapsed_ms
    }

    pub fn elapsed_display(&self) -> String {
        let ms = self.elapsed_ms_now();
        if ms < 1_000 {
            format!("{ms}ms")
        } else if ms < 60_000 {
            format!("{:.1}s", ms as f64 / 1_000.0)
        } else {
            let secs = ms / 1_000;
            format!("{}m{:02}s", secs / 60, secs % 60)
        }
    }
}

/// Interactive child-transcript inspection state inside `Overlay::Agents`.
#[derive(Debug, Clone)]
pub struct AgentDetailView {
    pub index: usize,
    pub scroll: usize,
    pub expanded_steps: HashSet<usize>,
    pub focused_step: usize,
    pub expand_all: bool,
}

/// One prior user turn selectable in the `Esc Esc` / `/rewind` overlay.
#[derive(Debug, Clone)]
pub struct RewindTurn {
    pub message_index: usize,
    pub turn_number: usize,
    pub prompt: String,
    pub has_checkpoint: bool,
}

/// Ephemeral status notice shown inline in the transcript (not persisted to `chat.messages`).
#[derive(Debug, Clone)]
pub struct NoticeEntry {
    /// Insert after this index in `chat.messages`.
    pub after_message: usize,
    pub is_error: bool,
    pub text: String,
}

/// Interactive modal overlays triggered by slash commands or hotkeys.
#[derive(Debug, Clone)]
pub enum Overlay {
    Sessions {
        items: Vec<ChatSummary>,
        selected: usize,
    },
    Models {
        items: Vec<ModelInfo>,
        selected: usize,
        loading: bool,
        error: Option<String>,
    },
    Agents {
        selected: usize,
        detail: Option<AgentDetailView>,
    },
    Diff {
        title: String,
        lines: Vec<String>,
        scroll: usize,
    },
    Rewind {
        turns: Vec<RewindTurn>,
        selected: usize,
    },
    Skills {
        items: Vec<Skill>,
        selected: usize,
    },
    Mcp,
    Help,
}

/// Multi-line text composer with cursor & prompt history.
#[derive(Debug, Default)]
pub struct Composer {
    pub text: String,
    /// Byte offset into `text` (always on a UTF-8 char boundary).
    pub cursor: usize,
    pub history: Vec<String>,
    pub history_idx: Option<usize>,
    pub draft_before_history: String,
}

impl Composer {
    pub fn insert_char(&mut self, ch: char) {
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
        self.history_idx = None;
    }

    pub fn insert_str(&mut self, s: &str) {
        self.text.insert_str(self.cursor, s);
        self.cursor += s.len();
        self.history_idx = None;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = prev_char_boundary(&self.text, self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
        self.history_idx = None;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        let next = next_char_boundary(&self.text, self.cursor);
        self.text.drain(self.cursor..next);
        self.history_idx = None;
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = prev_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.text.len() {
            self.cursor = next_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_home(&mut self) {
        let before = &self.text[..self.cursor];
        self.cursor = before.rfind('\n').map_or(0, |i| i + 1);
    }

    pub fn move_end(&mut self) {
        let after = &self.text[self.cursor..];
        if let Some(rel) = after.find('\n') {
            self.cursor += rel;
        } else {
            self.cursor = self.text.len();
        }
    }

    pub fn delete_word_back(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let mut idx = self.cursor;
        while idx > 0 {
            let p = prev_char_boundary(&self.text, idx);
            if !self.text[p..idx].chars().all(char::is_whitespace) {
                break;
            }
            idx = p;
        }
        while idx > 0 {
            let p = prev_char_boundary(&self.text, idx);
            if self.text[p..idx].chars().all(char::is_whitespace) {
                break;
            }
            idx = p;
        }
        self.text.drain(idx..self.cursor);
        self.cursor = idx;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
    }

    pub fn take_and_record(&mut self) -> String {
        let submitted = self.text.trim().to_string();
        if !submitted.is_empty() && self.history.last().map(String::as_str) != Some(submitted.as_str()) {
            self.history.push(submitted.clone());
        }
        self.clear();
        submitted
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft_before_history = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.text.len();
    }

    pub fn history_next(&mut self) {
        let Some(idx) = self.history_idx else {
            return;
        };
        if idx + 1 < self.history.len() {
            self.history_idx = Some(idx + 1);
            self.text = self.history[idx + 1].clone();
        } else {
            self.history_idx = None;
            self.text = std::mem::take(&mut self.draft_before_history);
        }
        self.cursor = self.text.len();
    }

    pub fn is_multiline(&self) -> bool {
        self.text.contains('\n')
    }

    /// Returns `(line_index, column_chars)` of the cursor in `text`.
    pub fn cursor_line_col(&self) -> (usize, usize) {
        let before = &self.text[..self.cursor];
        let line = before.matches('\n').count();
        let line_start = before.rfind('\n').map_or(0, |i| i + 1);
        let col = unicode_width::UnicodeWidthStr::width(&before[line_start..]);
        (line, col)
    }
}

fn prev_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.saturating_sub(1);
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn next_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = (idx + 1).min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Capabilities enabled for the current workspace session.
#[derive(Debug, Clone, Copy)]
pub struct WorkspaceCapabilities {
    pub edits: bool,
    pub bash: bool,
    pub subagents: bool,
}

/// One autosuggest entry displayed above the composer when typing `/...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashSuggestion {
    /// Text inserted into the composer when completed with `Tab` (e.g. `"/compact"` or `"/approvals "`).
    pub insert: String,
    /// Primary label shown in the popup (e.g. `"/model"` or `"never"`).
    pub label: String,
    /// Optional argument hint shown dimmed next to the label (e.g. `"[id]"`).
    pub arg_hint: String,
    /// Short description shown on the right.
    pub description: String,
    /// Optional category tag (e.g. `"Skill · Project"`).
    pub badge: Option<String>,
    /// If true, pressing Enter fills `insert` into the composer instead of executing immediately
    /// (e.g. `/approvals ` so the user can pick a mode from sub-suggestions).
    pub needs_more_input: bool,
}

const BUILTIN_SLASH_COMMANDS: &[(&str, &str, &str, bool)] = &[
    ("agents", "", "Inspect, navigate, or cancel sub-agents (Ctrl+A)", false),
    ("diff", "[args]", "Show colored working-tree git diff", false),
    ("undo", "", "Revert file edits from the last agent turn", false),
    ("rewind", "", "Rewind or fork from any prior user turn (Esc Esc)", false),
    ("check", "[cmd|off]", "Set optional post-edit checker command (e.g. cargo check)", false),
    ("connect", "[url] [key]", "Auto-detect local servers or switch endpoint", false),
    ("model", "[id]", "Pick or switch the active model (Alt+M)", false),
    ("sessions", "", "Browse, resume, or delete saved sessions (Ctrl+S)", false),
    ("new", "", "Start a fresh session", false),
    ("fork", "", "Branch the current chat into a new session", false),
    ("compact", "", "Compact earlier turns into a summary checkpoint", false),
    ("copy", "", "Copy last assistant response to clipboard (Ctrl+O)", false),
    ("commit", "[message]", "Stage all & commit (auto-drafts message if omitted)", false),
    ("push", "", "Push current branch to remote (auto-sets upstream)", false),
    ("pr", "[--draft] [title]", "Push & open a GitHub PR via `gh` (or show open PR)", false),
    ("git", "", "Show Git working tree status and current PR", false),
    ("approvals", "<mode>", "Set approvals: commands | everything | never", true),
    ("attach", "<path>", "Attach a PNG/JPEG/WebP/GIF image to next message", true),
    ("detach", "", "Clear pending image attachments", false),
    ("tools", "", "Toggle expanded vs compact tool output (Ctrl+E)", false),
    ("mcp", "", "Inspect connected MCP servers and custom tools", false),
    ("config", "[save|show]", "Save current settings to ~/.config/entropy/config.toml", false),
    ("skills", "", "Browse discovered SKILL.md skills", false),
    ("thinking", "", "Toggle reasoning visibility (Ctrl+T)", false),
    ("help", "", "Show commands and keybindings", false),
    ("quit", "", "Exit Entropy", false),
];

const APPROVAL_OPTIONS: &[(&str, &str)] = &[
    ("commands", "Ask before shell commands; allow file edits"),
    ("everything", "Ask before both file edits and shell commands"),
    ("never", "Auto-run all tools without interactive prompts"),
];

/// Action returned by `AppState::handle_slash_command` for the async runtime loop to execute.
#[derive(Debug)]
pub enum CommandAction {
    None,
    SendPrompt(String),
    RefreshModels,
    Connect {
        url: Option<String>,
        api_key: Option<String>,
    },
    GitStatus,
    GitDiff {
        args: Vec<String>,
    },
    GitCommit {
        message: Option<String>,
    },
    GitPush,
    GitPr {
        title: Option<String>,
        draft: bool,
    },
    Compact,
    CopyLastResponse,
    RefreshGit,
    Quit,
}

/// Complete state of the Entropy TUI.
pub struct AppState {
    pub workspace_root: PathBuf,
    pub project_name: String,
    pub project_id: String,
    pub store: ChatStore,
    pub sessions: Arc<SessionManager>,
    pub connection: Connection,
    pub config: EntropyConfig,
    pub capabilities: WorkspaceCapabilities,
    pub approvals: ApprovalPolicy,
    pub skills: Vec<Skill>,
    pub workspace_files: Vec<String>,
    pub git: Option<GitSummary>,
    pub mcp_manager: Option<Arc<McpManager>>,
    pub mcp_statuses: Vec<McpServerStatus>,

    pub chat: Chat,
    pub notices: Vec<NoticeEntry>,
    pub busy: bool,
    pub streaming_content: String,
    pub streaming_reasoning: String,
    pub live_tool_outputs: HashMap<String, String>,
    pub usage_used: u64,
    pub usage_size: u64,
    pub pending_approval: Option<PendingApproval>,
    pub pending_images: Vec<ImageAttachment>,
    pub active_subagents: HashMap<String, ActiveSubagent>,
    pub subagent_order: Vec<String>,
    pub checkpoints: Vec<TurnCheckpoint>,
    pub post_edit_check: Option<String>,

    pub composer: Composer,
    pub slash_selected: usize,
    pub slash_dismissed: bool,
    pub at_selected: usize,
    pub at_dismissed: bool,
    pub overlay: Option<Overlay>,
    pub show_thinking: bool,
    pub expand_tools: bool,
    pub inline_mode: bool,
    pub raw_mode: bool,
    pub emitted_message_count: usize,
    pub scroll_from_bottom: usize,
    pub max_scroll: Cell<usize>,
    pub auto_follow: bool,
    pub tick: u64,
    pub should_quit: bool,
    pub last_ctrl_c_tick: Option<u64>,
    pub last_esc_tick: Option<u64>,
}

impl AppState {
    pub fn new(
        workspace_root: PathBuf,
        store: ChatStore,
        connection: Connection,
        config: EntropyConfig,
        approvals: ApprovalPolicy,
        capabilities: WorkspaceCapabilities,
        initial_chat: Chat,
    ) -> Self {
        let project_name = workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_string();
        let project_id = initial_chat.project.clone();
        let global_skill_dirs = skills::default_global_dirs();
        let discovered_skills = skills::discover_in(Some(&workspace_root), &global_skill_dirs);
        let usage_size = connection.context_window;
        let show_thinking = config.show_thinking.unwrap_or(false);
        let expand_tools = config.expand_tools.unwrap_or(false);
        let post_edit_check = config
            .post_edit_check
            .clone()
            .filter(|s| !s.trim().is_empty());

        let mut notices = Vec::new();
        if let Some(warn) = &connection.startup_warning {
            notices.push(NoticeEntry {
                after_message: initial_chat.messages.len(),
                is_error: !connection.reachable,
                text: warn.clone(),
            });
        }

        let mut state = Self {
            workspace_root,
            project_name,
            project_id,
            store,
            sessions: Arc::new(SessionManager::new()),
            connection,
            config,
            capabilities,
            approvals,
            skills: discovered_skills,
            workspace_files: Vec::new(),
            git: None,
            mcp_manager: None,
            mcp_statuses: Vec::new(),
            chat: initial_chat,
            notices,
            busy: false,
            streaming_content: String::new(),
            streaming_reasoning: String::new(),
            live_tool_outputs: HashMap::new(),
            usage_used: 0,
            usage_size,
            pending_approval: None,
            pending_images: Vec::new(),
            active_subagents: HashMap::new(),
            subagent_order: Vec::new(),
            checkpoints: Vec::new(),
            post_edit_check,
            composer: Composer::default(),
            slash_selected: 0,
            slash_dismissed: false,
            at_selected: 0,
            at_dismissed: false,
            overlay: None,
            show_thinking,
            expand_tools,
            inline_mode: false,
            raw_mode: false,
            emitted_message_count: 0,
            scroll_from_bottom: 0,
            max_scroll: Cell::new(0),
            auto_follow: true,
            tick: 0,
            should_quit: false,
            last_ctrl_c_tick: None,
            last_esc_tick: None,
        };
        state.load_persisted_subagents();
        state
    }

    pub fn push_notice(&mut self, text: impl Into<String>, is_error: bool) {
        self.notices.push(NoticeEntry {
            after_message: self.chat.messages.len(),
            is_error,
            text: text.into(),
        });
        if self.auto_follow {
            self.scroll_from_bottom = 0;
        }
    }

    pub fn refresh_skills(&mut self) {
        let global_dirs = skills::default_global_dirs();
        self.skills = skills::discover_in(Some(&self.workspace_root), &global_dirs);
    }

    /// Resets slash and `@file` autosuggest selection/dismissal after the user edits the composer text.
    pub fn on_composer_edited(&mut self) {
        self.slash_dismissed = false;
        self.slash_selected = 0;
        self.at_dismissed = false;
        self.at_selected = 0;
    }

    /// Finds the active `@query` token ending at `self.composer.cursor`, returning `(at_byte_index, query)`.
    pub fn active_at_mention(&self) -> Option<(usize, &str)> {
        if self.at_dismissed
            || self.overlay.is_some()
            || self.pending_approval.is_some()
            || self.workspace_files.is_empty()
        {
            return None;
        }
        let before = &self.composer.text[..self.composer.cursor];
        let token_start = before
            .rfind(|c: char| c.is_whitespace())
            .map_or(0, |i| i + 1);
        let token = &before[token_start..];
        let query = token.strip_prefix('@')?;
        Some((token_start, query))
    }

    /// Returns matching workspace file paths for the active `@file` mention at the cursor.
    pub fn at_suggestions(&self) -> Vec<String> {
        let Some((_, query)) = self.active_at_mention() else {
            return Vec::new();
        };
        files::match_files(&self.workspace_files, query, 10)
    }

    pub fn move_at_selection(&mut self, delta: isize) -> bool {
        let len = self.at_suggestions().len();
        if len == 0 {
            return false;
        }
        let cur = self.at_selected.min(len - 1) as isize;
        self.at_selected = (cur + delta).rem_euclid(len as isize) as usize;
        true
    }

    /// Replaces the active `@query` at the cursor with `@selected/path `.
    pub fn apply_at_suggestion(&mut self) -> bool {
        let Some((start, _)) = self.active_at_mention() else {
            return false;
        };
        let items = self.at_suggestions();
        if items.is_empty() {
            return false;
        }
        let chosen = &items[self.at_selected.min(items.len() - 1)];
        let replacement = format!("@{chosen} ");
        let end = self.composer.cursor;
        self.composer.text.replace_range(start..end, &replacement);
        self.composer.cursor = start + replacement.len();
        self.at_selected = 0;
        self.at_dismissed = false;
        true
    }

    /// Attaches a validated image file (relative to workspace or absolute) to the next user message.
    pub fn attach_image(&mut self, raw_path: &str) {
        if self.pending_images.len() >= MAX_IMAGES_PER_MESSAGE {
            self.push_notice(
                format!("Maximum {MAX_IMAGES_PER_MESSAGE} images per message reached."),
                true,
            );
            return;
        }
        let cleaned = raw_path.trim().trim_matches(|c| c == '"' || c == '\'');
        if cleaned.is_empty() {
            self.push_notice("Usage: `/attach <path-to-image>` (PNG, JPEG, WebP, or GIF).", true);
            return;
        }
        let path = if let Some(rest) = cleaned.strip_prefix("~/") {
            directories::BaseDirs::new()
                .map(|b| b.home_dir().join(rest))
                .unwrap_or_else(|| PathBuf::from(cleaned))
        } else {
            let p = PathBuf::from(cleaned);
            if p.is_absolute() { p } else { self.workspace_root.join(p) }
        };
        match ImageAttachment::from_path(&path) {
            Ok(img) => {
                let label = img.name.clone();
                let kb = img.size_bytes.div_ceil(1024);
                self.pending_images.push(img);
                self.push_notice(
                    format!("Attached image `{label}` ({kb} KB). Send a message or `/detach` to clear."),
                    false,
                );
            }
            Err(e) => self.push_notice(format!("Couldn't attach image: {e:#}"), true),
        }
    }

    /// Returns matching slash-command / argument / skill suggestions for the current composer text.
    pub fn slash_suggestions(&self) -> Vec<SlashSuggestion> {
        if self.slash_dismissed
            || self.overlay.is_some()
            || self.pending_approval.is_some()
            || self.composer.is_multiline()
        {
            return Vec::new();
        }
        let Some(after_slash) = self.composer.text.strip_prefix('/') else {
            return Vec::new();
        };

        // Sub-command argument suggestions (e.g. `/approvals <mode>` or `/model <id>`).
        if let Some((cmd_raw, rest_raw)) = after_slash.split_once(char::is_whitespace) {
            let cmd = cmd_raw.trim().to_ascii_lowercase();
            let arg_q = rest_raw.trim_start().to_ascii_lowercase();
            match cmd.as_str() {
                "approvals" | "approve" => {
                    return APPROVAL_OPTIONS
                        .iter()
                        .filter(|(mode, _)| arg_q.is_empty() || mode.contains(&arg_q))
                        .map(|(mode, desc)| SlashSuggestion {
                            insert: format!("/approvals {mode}"),
                            label: format!("/approvals {mode}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some("Policy".into()),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "model" | "models" => {
                    let mut matches: Vec<SlashSuggestion> = self
                        .connection
                        .available_models
                        .iter()
                        .filter(|m| arg_q.is_empty() || m.id.to_ascii_lowercase().contains(&arg_q))
                        .map(|m| SlashSuggestion {
                            insert: format!("/model {}", m.id),
                            label: format!("/model {}", m.id),
                            arg_hint: String::new(),
                            description: m
                                .context_window
                                .map(|c| format!("{}k ctx", c / 1_000))
                                .unwrap_or_else(|| "loaded model".into()),
                            badge: (m.id == self.connection.model).then(|| "Active".into()),
                            needs_more_input: false,
                        })
                        .collect();
                    matches.sort_by_key(|s| {
                        let id = s.label.trim_start_matches("/model ").to_ascii_lowercase();
                        (!id.starts_with(&arg_q), id)
                    });
                    return matches;
                }
                _ => return Vec::new(),
            }
        }

        let query = after_slash.to_ascii_lowercase();
        let mut prefix_matches = Vec::new();
        let mut contains_matches = Vec::new();

        for &(name, hint, desc, needs_arg) in BUILTIN_SLASH_COMMANDS {
            let item = SlashSuggestion {
                insert: if needs_arg {
                    format!("/{name} ")
                } else {
                    format!("/{name}")
                },
                label: format!("/{name}"),
                arg_hint: hint.to_string(),
                description: desc.to_string(),
                badge: None,
                needs_more_input: needs_arg,
            };
            if query.is_empty() || name.starts_with(&query) {
                prefix_matches.push(item);
            } else if name.contains(&query) || desc.to_ascii_lowercase().contains(&query) {
                contains_matches.push(item);
            }
        }

        for skill in &self.skills {
            let item = SlashSuggestion {
                insert: format!("/{} ", skill.name),
                label: format!("/{}", skill.name),
                arg_hint: "[args]".into(),
                description: skill.description.clone(),
                badge: Some(format!("Skill · {}", skill.scope.label())),
                needs_more_input: false,
            };
            let name_l = skill.name.to_ascii_lowercase();
            if query.is_empty() || name_l.starts_with(&query) {
                prefix_matches.push(item);
            } else if name_l.contains(&query) || skill.description.to_ascii_lowercase().contains(&query) {
                contains_matches.push(item);
            }
        }

        prefix_matches.extend(contains_matches);
        prefix_matches
    }

    /// Moves selection up or down in the active slash autosuggest list (wrapping cleanly).
    pub fn move_slash_selection(&mut self, delta: isize) -> bool {
        let len = self.slash_suggestions().len();
        if len == 0 {
            return false;
        }
        let cur = self.slash_selected.min(len - 1) as isize;
        let next = (cur + delta).rem_euclid(len as isize) as usize;
        self.slash_selected = next;
        true
    }

    /// Applies the currently highlighted slash suggestion into the composer (used by `Tab`).
    pub fn apply_slash_suggestion(&mut self) -> Option<SlashSuggestion> {
        let items = self.slash_suggestions();
        if items.is_empty() {
            return None;
        }
        let idx = self.slash_selected.min(items.len() - 1);
        let chosen = items[idx].clone();
        self.composer.text = chosen.insert.clone();
        self.composer.cursor = self.composer.text.len();
        self.composer.history_idx = None;
        self.slash_selected = 0;
        self.slash_dismissed = false;
        Some(chosen)
    }

    pub fn scroll_up(&mut self, lines: usize) {
        let max = self.max_scroll.get();
        if max == 0 {
            self.scroll_from_bottom = 0;
            self.auto_follow = true;
            return;
        }
        let next = self.scroll_from_bottom.saturating_add(lines).min(max);
        self.scroll_from_bottom = next;
        self.auto_follow = next == 0;
    }

    pub fn scroll_down(&mut self, lines: usize) {
        let max = self.max_scroll.get();
        let clamped = self.scroll_from_bottom.min(max);
        self.scroll_from_bottom = clamped.saturating_sub(lines);
        if self.scroll_from_bottom == 0 {
            self.auto_follow = true;
        }
    }

    pub fn scroll_to_bottom(&mut self) {
        self.scroll_from_bottom = 0;
        self.auto_follow = true;
    }

    pub fn start_new_chat(&mut self) {
        if self.busy {
            self.sessions.stop(&self.chat.id);
        }
        self.chat = Chat::new(&self.project_id);
        self.notices.clear();
        self.streaming_content.clear();
        self.streaming_reasoning.clear();
        self.pending_approval = None;
        self.active_subagents.clear();
        self.subagent_order.clear();
        self.checkpoints.clear();
        self.emitted_message_count = 0;
        self.usage_used = 0;
        self.busy = false;
        self.scroll_to_bottom();
        self.push_notice("Started a fresh session.", false);
    }

    /// Loads persisted child sub-agent transcripts for the active chat without overwriting
    /// any live running sub-agent state.
    pub fn load_persisted_subagents(&mut self) {
        let children = self.store.list_children(&self.project_id, &self.chat.id);
        for child in children {
            let Some(meta) = child.subagent.clone() else {
                continue;
            };
            let call_id = meta.call_id.clone();
            if let Some(existing) = self.active_subagents.get_mut(&call_id) {
                existing.child_chat_id = Some(child.id.clone());
                if existing.is_running() {
                    continue;
                }
            }
            if !self.subagent_order.contains(&call_id) {
                self.subagent_order.push(call_id.clone());
            }
            let (prompt, steps, result) = extract_subagent_steps_from_chat(&child);
            self.active_subagents.insert(
                call_id.clone(),
                ActiveSubagent {
                    id: call_id,
                    child_chat_id: Some(child.id),
                    role: meta.role,
                    title: child.title,
                    prompt,
                    model: meta.model,
                    status: meta.status.unwrap_or_else(|| "done".into()),
                    started_at: None,
                    elapsed_ms: meta.elapsed_ms.unwrap_or(0),
                    tokens: meta.total_tokens.unwrap_or(0),
                    steps,
                    live_text: None,
                    result,
                },
            );
        }
    }

    pub fn open_agents_overlay(&mut self) {
        self.load_persisted_subagents();
        let selected = self.subagent_order.len().saturating_sub(1);
        self.overlay = Some(Overlay::Agents {
            selected,
            detail: None,
        });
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
            });
        }
        turns
    }

    /// Rewinds (in-place with optional checkpoint restore) or forks from a prior user turn at `msg_idx`.
    pub fn rewind_to_turn(&mut self, msg_idx: usize, in_place: bool, prefill_composer: bool) -> bool {
        if msg_idx >= self.chat.messages.len() {
            return false;
        }
        let prompt = extract_user_text(&self.chat.messages[msg_idx]["content"]);
        if in_place {
            // Restore checkpoints from newest back to `msg_idx`.
            let mut restored_files = 0usize;
            let mut removed_files = 0usize;
            while let Some(last) = self.checkpoints.last() {
                if last.turn_message_index < msg_idx {
                    break;
                }
                let ckpt = self.checkpoints.pop().unwrap();
                match ckpt.restore() {
                    Ok(rep) => {
                        restored_files += rep.restored.len();
                        removed_files += rep.removed.len();
                    }
                    Err(e) => {
                        self.push_notice(format!("Checkpoint restore warning: {e:#}"), true);
                    }
                }
            }
            self.chat.messages.truncate(msg_idx);
            if let Some(comp) = &self.chat.compaction
                && comp.before_index > msg_idx
            {
                self.chat.compaction = None;
            }
            let _ = self.store.save(&mut self.chat);
            self.notices.retain(|n| n.after_message <= msg_idx);
            let file_note = if restored_files + removed_files > 0 {
                format!(" (reverted {restored_files} modified, {removed_files} created file(s))")
            } else {
                String::new()
            };
            self.push_notice(format!("Rewound chat to message #{msg_idx}{file_note}."), false);
        } else {
            let mut forked = self.chat.fork(msg_idx);
            match self.store.save(&mut forked) {
                Ok(()) => {
                    self.chat = forked;
                    self.notices.clear();
                    self.checkpoints.clear();
                    self.active_subagents.clear();
                    self.subagent_order.clear();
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
            self.composer.text = prompt;
            self.composer.cursor = self.composer.text.len();
            self.on_composer_edited();
        }
        self.scroll_to_bottom();
        true
    }

    /// Reverts the most recent turn's file checkpoint (`/undo`).
    pub fn undo_last_checkpoint(&mut self) -> bool {
        if self.busy {
            self.push_notice("Wait for the current turn to finish before running `/undo`.", true);
            return false;
        }
        let Some(ckpt) = self.checkpoints.pop() else {
            self.push_notice("No turn file checkpoints to undo in this session.", false);
            return false;
        };
        match ckpt.restore() {
            Ok(report) => {
                let mut parts = Vec::new();
                if !report.restored.is_empty() {
                    parts.push(format!("restored {} file(s)", report.restored.len()));
                }
                if !report.removed.is_empty() {
                    parts.push(format!("removed {} created file(s)", report.removed.len()));
                }
                let detail = if parts.is_empty() {
                    "no changes".to_string()
                } else {
                    parts.join(", ")
                };
                self.push_notice(
                    format!("Undid turn \"{}\": {detail}.", truncate_inline(&ckpt.label, 48)),
                    false,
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
        let items = self.store.list(&self.project_id);
        let selected = items
            .iter()
            .position(|c| c.id == self.chat.id)
            .unwrap_or(0);
        self.overlay = Some(Overlay::Sessions { items, selected });
    }

    pub fn open_models_overlay(&mut self) -> CommandAction {
        let items = self.connection.available_models.clone();
        let selected = items
            .iter()
            .position(|m| m.id == self.connection.model)
            .unwrap_or(0);
        self.overlay = Some(Overlay::Models {
            items,
            selected,
            loading: true,
            error: None,
        });
        CommandAction::RefreshModels
    }

    pub fn open_skills_overlay(&mut self) {
        self.refresh_skills();
        self.overlay = Some(Overlay::Skills {
            items: self.skills.clone(),
            selected: 0,
        });
    }

    pub fn switch_to_session(&mut self, id: &str) {
        if self.busy {
            self.sessions.stop(&self.chat.id);
        }
        match self.store.load(&self.project_id, id) {
            Ok(loaded) => {
                self.chat = loaded;
                self.notices.clear();
                self.streaming_content.clear();
                self.streaming_reasoning.clear();
                self.pending_approval = None;
                self.active_subagents.clear();
                self.subagent_order.clear();
                self.checkpoints.clear();
                self.emitted_message_count = 0;
                self.busy = false;
                self.usage_used = 0;
                self.load_persisted_subagents();
                self.scroll_to_bottom();
                self.push_notice(format!("Resumed session \"{}\".", self.chat.title), false);
            }
            Err(err) => {
                self.push_notice(format!("Couldn't open session: {err:#}"), true);
            }
        }
    }

    pub fn select_model(&mut self, model: ModelInfo) {
        self.connection.model = model.id.clone();
        if let Some(ctx) = model.context_window {
            self.connection.context_window = ctx;
            self.usage_size = ctx;
        }
        self.push_notice(format!("Switched model to `{}`.", model.id), false);
    }

    /// Processes a submitted input line starting with `/`.
    pub fn handle_slash_command(&mut self, input: &str) -> CommandAction {
        let trimmed = input.trim();
        let without_slash = trimmed.trim_start_matches('/');
        let (cmd, rest) = match without_slash.split_once(char::is_whitespace) {
            Some((c, r)) => (c.trim(), r.trim()),
            None => (without_slash.trim(), ""),
        };

        match cmd {
            "help" | "?" => {
                self.overlay = Some(Overlay::Help);
                CommandAction::None
            }
            "agents" | "subagents" => {
                self.open_agents_overlay();
                CommandAction::None
            }
            "diff" => {
                let args: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
                CommandAction::GitDiff { args }
            }
            "undo" => {
                if self.undo_last_checkpoint() {
                    CommandAction::RefreshGit
                } else {
                    CommandAction::None
                }
            }
            "rewind" => {
                self.open_rewind_overlay();
                CommandAction::None
            }
            "copy" => CommandAction::CopyLastResponse,
            "check" => {
                if rest.is_empty() {
                    match &self.post_edit_check {
                        Some(c) => self.push_notice(
                            format!("Post-edit checker: `{c}` (run `/check off` to disable)."),
                            false,
                        ),
                        None => self.push_notice(
                            "Post-edit checker: off (use `/check cargo check --message-format=short` to enable).",
                            false,
                        ),
                    }
                } else if matches!(rest.to_ascii_lowercase().as_str(), "off" | "none" | "disable") {
                    self.post_edit_check = None;
                    self.push_notice("Post-edit checker disabled.", false);
                } else {
                    self.post_edit_check = Some(rest.to_string());
                    self.push_notice(format!("Post-edit checker set to `{rest}`."), false);
                }
                CommandAction::None
            }
            "quit" | "exit" | "q" => CommandAction::Quit,
            "new" | "clear" => {
                self.start_new_chat();
                CommandAction::None
            }
            "sessions" | "history" | "resume" => {
                self.open_sessions_overlay();
                CommandAction::None
            }
            "fork" | "branch" => {
                if self.busy {
                    self.push_notice("Wait for the current turn to finish before forking.", true);
                    return CommandAction::None;
                }
                if self.chat.messages.is_empty() {
                    self.push_notice("Nothing to fork yet.", false);
                    return CommandAction::None;
                }
                let count = self.chat.messages.len();
                let mut forked = self.chat.fork(count);
                match self.store.save(&mut forked) {
                    Ok(()) => {
                        self.chat = forked;
                        self.notices.clear();
                        self.push_notice(
                            format!("Forked into new branch \"{}\" ({count} messages).", self.chat.title),
                            false,
                        );
                    }
                    Err(e) => self.push_notice(format!("Fork failed: {e:#}"), true),
                }
                CommandAction::None
            }
            "compact" => {
                if self.busy {
                    self.push_notice("Wait for the current turn to finish before compacting.", true);
                    return CommandAction::None;
                }
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` first.", true);
                    return CommandAction::None;
                }
                self.push_notice("Compacting earlier turns…", false);
                CommandAction::Compact
            }
            "git" | "status" => {
                self.push_notice("Checking Git status…", false);
                CommandAction::GitStatus
            }
            "commit" | "git-commit" => {
                let message = (!rest.is_empty()).then(|| rest.to_string());
                if message.is_some() {
                    self.push_notice("Staging and committing changes…", false);
                } else {
                    self.push_notice("Drafting commit message and committing changes…", false);
                }
                CommandAction::GitCommit { message }
            }
            "push" | "git-push" => {
                self.push_notice("Pushing current branch…", false);
                CommandAction::GitPush
            }
            "pr" | "git-pr" => {
                let (draft, title_raw) = if let Some(after) = rest.strip_prefix("--draft") {
                    (true, after.trim())
                } else if let Some(after) = rest.strip_prefix("-d ") {
                    (true, after.trim())
                } else {
                    (false, rest.trim())
                };
                let title = (!title_raw.is_empty()).then(|| title_raw.to_string());
                self.push_notice(
                    if draft {
                        "Preparing draft pull request…"
                    } else {
                        "Preparing pull request…"
                    },
                    false,
                );
                CommandAction::GitPr { title, draft }
            }
            "connect" => {
                let mut parts = rest.split_whitespace();
                let url = parts.next().map(str::to_string);
                let api_key = parts.next().map(str::to_string);
                if let Some(u) = &url {
                    self.push_notice(format!("Connecting to {u}…"), false);
                } else {
                    self.push_notice("Scanning local model servers…", false);
                }
                CommandAction::Connect { url, api_key }
            }
            "model" | "models" => {
                if !rest.is_empty() {
                    let info = self
                        .connection
                        .available_models
                        .iter()
                        .find(|m| m.id == rest)
                        .cloned()
                        .unwrap_or(ModelInfo {
                            id: rest.to_string(),
                            context_window: None,
                        });
                    self.select_model(info);
                    CommandAction::None
                } else {
                    self.open_models_overlay()
                }
            }
            "approvals" | "approve" => {
                match rest.to_ascii_lowercase().as_str() {
                    "" => {
                        self.push_notice(
                            format!(
                                "Current approval policy: {} (use `/approvals commands|everything|never`).",
                                approval_label(self.approvals)
                            ),
                            false,
                        );
                    }
                    "commands" | "cmd" => {
                        self.approvals = ApprovalPolicy::Commands;
                        self.push_notice("Approval policy set to `commands` (ask before shell commands).", false);
                    }
                    "everything" | "all" => {
                        self.approvals = ApprovalPolicy::Everything;
                        self.push_notice("Approval policy set to `everything` (ask before edits and commands).", false);
                    }
                    "never" | "auto" | "yolo" => {
                        self.approvals = ApprovalPolicy::Never;
                        self.push_notice("Approval policy set to `never` (auto-run tools).", false);
                    }
                    other => {
                        self.push_notice(
                            format!("Unknown approval policy `{other}`. Use `commands`, `everything`, or `never`."),
                            true,
                        );
                    }
                }
                CommandAction::None
            }
            "thinking" | "reasoning" => {
                self.show_thinking = !self.show_thinking;
                self.push_notice(
                    if self.show_thinking {
                        "Reasoning blocks: visible."
                    } else {
                        "Reasoning blocks: collapsed."
                    },
                    false,
                );
                CommandAction::None
            }
            "tools" => {
                self.expand_tools = !self.expand_tools;
                self.push_notice(
                    if self.expand_tools {
                        "Tool output cards: expanded (full output)."
                    } else {
                        "Tool output cards: compact."
                    },
                    false,
                );
                CommandAction::None
            }
            "attach" => {
                self.attach_image(rest);
                CommandAction::None
            }
            "detach" => {
                let n = self.pending_images.len();
                self.pending_images.clear();
                self.push_notice(
                    if n == 0 {
                        "No pending image attachments.".into()
                    } else {
                        format!("Cleared {n} pending image attachment(s).")
                    },
                    false,
                );
                CommandAction::None
            }
            "mcp" => {
                self.overlay = Some(Overlay::Mcp);
                CommandAction::None
            }
            "config" => {
                let path = EntropyConfig::global_path();
                if rest.eq_ignore_ascii_case("show") {
                    let loc = path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "(unknown)".into());
                    self.push_notice(
                        format!(
                            "Config: {loc} · url={} · model={} · approvals={} · mcp={} · custom_tools={}",
                            self.connection.base_url,
                            if self.connection.model.is_empty() { "(none)" } else { &self.connection.model },
                            approval_label(self.approvals),
                            self.config.mcp.len(),
                            self.config.tools.len(),
                        ),
                        false,
                    );
                } else if let Some(path) = path {
                    let mut to_save = EntropyConfig::load_file(&path).unwrap_or_default();
                    if !self.connection.base_url.is_empty() {
                        to_save.base_url = Some(self.connection.base_url.clone());
                    }
                    if !self.connection.model.is_empty() {
                        to_save.model = Some(self.connection.model.clone());
                    }
                    to_save.approvals = Some(
                        match self.approvals {
                            ApprovalPolicy::Commands => "commands",
                            ApprovalPolicy::Everything => "everything",
                            ApprovalPolicy::Never => "never",
                        }
                        .to_string(),
                    );
                    to_save.show_thinking = Some(self.show_thinking);
                    to_save.expand_tools = Some(self.expand_tools);
                    to_save.post_edit_check = self.post_edit_check.clone();
                    match to_save.save_file(&path) {
                        Ok(()) => self.push_notice(
                            format!("Saved defaults to {}.", path.display()),
                            false,
                        ),
                        Err(e) => self.push_notice(format!("Couldn't save config: {e:#}"), true),
                    }
                } else {
                    self.push_notice("Couldn't determine home directory for config.toml.", true);
                }
                CommandAction::None
            }
            "skills" => {
                self.open_skills_overlay();
                CommandAction::None
            }
            other => {
                self.refresh_skills();
                let slug = skills::slugify(other);
                if let Some(skill) = self.skills.iter().find(|s| s.name == slug).cloned() {
                    let prompt = skills::format_skill_prompt(&skill, rest);
                    CommandAction::SendPrompt(prompt)
                } else {
                    self.push_notice(
                        format!("Unknown command `/{other}`. Type `/help` for commands or `/skills` for skills."),
                        true,
                    );
                    CommandAction::None
                }
            }
        }
    }

    /// Applies a `TuiEvent` from background tasks.
    pub fn apply_event(&mut self, event: TuiEvent) {
        match event {
            TuiEvent::Harness(he) => match he {
                HarnessEvent::Message { chat, message } if chat == self.chat.id => {
                    self.streaming_content.clear();
                    self.streaming_reasoning.clear();
                    if message["role"].as_str() == Some("tool")
                        && let Some(id) = message["tool_call_id"].as_str()
                    {
                        self.live_tool_outputs.remove(id);
                    }
                    self.chat.messages.push(message);
                    if self.auto_follow {
                        self.scroll_from_bottom = 0;
                    }
                }
                HarnessEvent::Delta { chat, content, reasoning } if chat == self.chat.id => {
                    self.streaming_content = content;
                    self.streaming_reasoning = reasoning;
                    if self.auto_follow {
                        self.scroll_from_bottom = 0;
                    }
                }
                HarnessEvent::ToolOutput { chat, call, chunk } if chat == self.chat.id => {
                    let entry = self.live_tool_outputs.entry(call).or_default();
                    entry.push_str(&chunk);
                    // Keep the most recent ~16 KiB of live streaming output per call.
                    const MAX_LIVE: usize = 16_384;
                    if entry.len() > MAX_LIVE {
                        let mut cut = entry.len() - MAX_LIVE;
                        while cut < entry.len() && !entry.is_char_boundary(cut) {
                            cut += 1;
                        }
                        entry.drain(..cut);
                    }
                    if self.auto_follow {
                        self.scroll_from_bottom = 0;
                    }
                }
                HarnessEvent::Approval { chat, call, name, arguments } if chat == self.chat.id => {
                    self.pending_approval = Some(PendingApproval {
                        chat,
                        call,
                        name,
                        arguments,
                    });
                }
                HarnessEvent::Usage { chat, used, size } if chat == self.chat.id => {
                    self.usage_used = used;
                    self.usage_size = size;
                }
                HarnessEvent::Notice { chat, text } if chat == self.chat.id => {
                    self.push_notice(text, false);
                }
                HarnessEvent::State { chat, busy, error } if chat == self.chat.id => {
                    self.busy = busy;
                    if !busy {
                        self.streaming_content.clear();
                        self.streaming_reasoning.clear();
                        self.pending_approval = None;
                    }
                    if let Some(err) = error {
                        self.push_notice(err, true);
                    }
                }
                _ => {}
            },
            TuiEvent::Subagent(se) => match se {
                SubagentEvent::Started {
                    id,
                    child_chat,
                    role,
                    title,
                    prompt,
                    model_label,
                    ..
                } => {
                    if !self.subagent_order.contains(&id) {
                        self.subagent_order.push(id.clone());
                    }
                    self.active_subagents.insert(
                        id.clone(),
                        ActiveSubagent {
                            id,
                            child_chat_id: child_chat,
                            role,
                            title,
                            prompt,
                            model: model_label,
                            status: "running".into(),
                            started_at: Some(Instant::now()),
                            elapsed_ms: 0,
                            tokens: 0,
                            steps: Vec::new(),
                            live_text: None,
                            result: None,
                        },
                    );
                }
                SubagentEvent::StepStarted { id, step_id, verb, subject } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.steps.push(SubagentStep {
                            step_id,
                            verb,
                            subject,
                            status: "running".into(),
                            output: String::new(),
                        });
                    }
                }
                SubagentEvent::StepFinished {
                    id,
                    step_id,
                    failed,
                    full_output,
                    ..
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        if let Some(step) = sub.steps.iter_mut().find(|s| s.step_id == step_id) {
                            step.status = if failed { "failed" } else { "done" }.into();
                            step.output = full_output;
                        }
                    }
                }
                SubagentEvent::Usage { id, usage } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.tokens = usage.total_tokens;
                    }
                }
                SubagentEvent::LiveText { id, text } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.live_text = Some(text);
                    }
                }
                SubagentEvent::Completed {
                    id,
                    result,
                    usage,
                    child_chat,
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = "done".into();
                        sub.live_text = None;
                        sub.result = Some(result);
                        if let Some(u) = usage {
                            sub.tokens = u.total_tokens;
                        }
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                    }
                }
                SubagentEvent::Cancelled {
                    id,
                    reason,
                    usage,
                    child_chat,
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = "cancelled".into();
                        sub.live_text = None;
                        sub.result = Some(reason);
                        if let Some(u) = usage {
                            sub.tokens = u.total_tokens;
                        }
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                    }
                }
                SubagentEvent::Failed {
                    id,
                    error,
                    usage,
                    child_chat,
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = format!("failed: {error}");
                        sub.live_text = None;
                        sub.result = Some(error);
                        if let Some(u) = usage {
                            sub.tokens = u.total_tokens;
                        }
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                    }
                }
            },
            TuiEvent::GitUpdated(git) => {
                self.git = git;
            }
            TuiEvent::GitActionFinished { message, is_error } => {
                self.push_notice(message, is_error);
            }
            TuiEvent::DiffLoaded { title, result } => match result {
                Ok(diff) => {
                    if diff.trim().is_empty() {
                        self.push_notice("Working tree has no diff.", false);
                    } else {
                        let lines = diff.lines().map(str::to_string).collect();
                        self.overlay = Some(Overlay::Diff {
                            title,
                            lines,
                            scroll: 0,
                        });
                    }
                }
                Err(e) => self.push_notice(format!("Diff failed: {e}"), true),
            },
            TuiEvent::ShellFinished {
                command,
                output,
                is_error,
            } => {
                let text = format!("$ {command}\n{output}");
                self.push_notice(text, is_error);
            }
            TuiEvent::FilesIndexed(files) => {
                self.workspace_files = files;
            }
            TuiEvent::McpReady(mgr) => {
                self.mcp_statuses = mgr.statuses().to_vec();
                let connected = self.mcp_statuses.iter().filter(|s| s.connected).count();
                let tool_count = mgr.tool_count();
                self.mcp_manager = Some(mgr);
                if connected > 0 {
                    self.push_notice(
                        format!("MCP ready: {connected} server(s), {tool_count} tool(s). Run `/mcp` to inspect."),
                        false,
                    );
                } else if !self.mcp_statuses.is_empty() {
                    self.push_notice(
                        "Some configured MCP servers failed to connect. Run `/mcp` for details.",
                        true,
                    );
                }
            }
            TuiEvent::Connected(conn) => {
                let was_warning = conn.startup_warning.clone();
                let reachable = conn.reachable;
                let summary = if reachable && !conn.model.is_empty() {
                    format!(
                        "Connected to {} ({}) · model `{}`.",
                        conn.source_label, conn.base_url, conn.model
                    )
                } else {
                    was_warning.unwrap_or_else(|| format!("Updated endpoint to {}.", conn.base_url))
                };
                self.usage_size = conn.context_window;
                self.connection = conn;
                self.push_notice(summary, !reachable);
            }
            TuiEvent::ModelsLoaded(res) => match res {
                Ok(models) => {
                    self.connection.reachable = true;
                    self.connection.available_models = models.clone();
                    if self.connection.model.is_empty()
                        && let Some(first) = models.first()
                    {
                        self.connection.model = first.id.clone();
                        if let Some(ctx) = first.context_window {
                            self.connection.context_window = ctx;
                            self.usage_size = ctx;
                        }
                    }
                    if let Some(Overlay::Models { items, selected, loading, error }) = &mut self.overlay {
                        *items = models;
                        *selected = items
                            .iter()
                            .position(|m| m.id == self.connection.model)
                            .unwrap_or(0);
                        *loading = false;
                        *error = None;
                    }
                }
                Err(err) => {
                    self.connection.reachable = false;
                    if let Some(Overlay::Models { loading, error, .. }) = &mut self.overlay {
                        *loading = false;
                        *error = Some(err);
                    } else {
                        self.push_notice(format!("Model refresh failed: {err}"), true);
                    }
                }
            },
            TuiEvent::CompactFinished { chat_id, result } => {
                if chat_id != self.chat.id {
                    return;
                }
                match result {
                    Ok(Some(_)) => {
                        if let Ok(reloaded) = self.store.load(&self.project_id, &chat_id) {
                            self.chat = reloaded;
                        }
                        self.push_notice("Compacted earlier turns into a summary checkpoint.", false);
                    }
                    Ok(None) => {
                        self.push_notice("Conversation is already compact enough.", false);
                    }
                    Err(e) => {
                        self.push_notice(format!("Compaction failed: {e}"), true);
                    }
                }
            }
            TuiEvent::TurnFinished {
                chat_id,
                error,
                checkpoint,
            } => {
                if chat_id == self.chat.id {
                    self.busy = false;
                    self.streaming_content.clear();
                    self.streaming_reasoning.clear();
                    self.live_tool_outputs.clear();
                    self.pending_approval = None;
                    if let Some(ckpt) = checkpoint {
                        self.checkpoints.push(ckpt);
                    }
                    if let Ok(reloaded) = self.store.load(&self.project_id, &chat_id) {
                        self.chat = reloaded;
                    }
                    self.load_persisted_subagents();
                    if let Some(err) = error {
                        self.push_notice(err, true);
                    }
                }
            }
        }
    }

    pub fn answer_approval(&mut self, allow: bool, auto_allow_rest: bool) {
        if let Some(pending) = self.pending_approval.take() {
            if auto_allow_rest {
                self.approvals = ApprovalPolicy::Never;
                self.push_notice("Approval policy switched to `never` for subsequent turns.", false);
            }
            self.sessions.answer(&pending.chat, &pending.call, allow);
        }
    }

    pub fn steer_running_turn(&mut self, text: &str) -> bool {
        let msg = json!({ "role": "user", "content": text });
        if self.sessions.steer(&self.chat.id, msg) {
            self.push_notice(format!("Queued mid-turn steer: {}", truncate_inline(text, 70)), false);
            true
        } else {
            false
        }
    }

    pub fn queue_follow_up(&mut self, text: &str) -> bool {
        let msg = json!({ "role": "user", "content": text });
        if self.sessions.follow_up(&self.chat.id, msg) {
            self.push_notice(
                format!("Queued follow-up (runs after current turn): {}", truncate_inline(text, 64)),
                false,
            );
            true
        } else {
            false
        }
    }
}

fn extract_user_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                    && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn extract_subagent_steps_from_chat(child: &Chat) -> (String, Vec<SubagentStep>, Option<String>) {
    let mut prompt = String::new();
    let mut steps: Vec<SubagentStep> = Vec::new();
    let mut result: Option<String> = None;

    for msg in &child.messages {
        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                if prompt.is_empty() {
                    prompt = extract_user_text(&msg["content"]);
                }
            }
            "assistant" => {
                if let Some(calls) = msg["tool_calls"].as_array() {
                    for c in calls {
                        let step_id = c["id"].as_str().unwrap_or("").to_string();
                        let name = c["function"]["name"].as_str().unwrap_or("tool");
                        let raw_args = c["function"]["arguments"].as_str().unwrap_or("");
                        let args: Value = serde_json::from_str(raw_args).unwrap_or_default();
                        let verb = match name {
                            "read" => "Read",
                            "glob" | "grep" => "Search",
                            other => other,
                        }
                        .to_string();
                        let subject = args["path"]
                            .as_str()
                            .or_else(|| args["pattern"].as_str())
                            .unwrap_or("")
                            .to_string();
                        steps.push(SubagentStep {
                            step_id,
                            verb,
                            subject,
                            status: "done".into(),
                            output: String::new(),
                        });
                    }
                }
                if let Some(text) = msg["content"].as_str()
                    && !text.trim().is_empty()
                {
                    result = Some(text.trim().to_string());
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                let content = msg["content"].as_str().unwrap_or("");
                if let Some(step) = steps.iter_mut().find(|s| s.step_id == call_id) {
                    step.status = if content.starts_with("Error:") {
                        "failed"
                    } else {
                        "done"
                    }
                    .into();
                    step.output = content.to_string();
                }
            }
            _ => {}
        }
    }

    (prompt, steps, result)
}

pub fn approval_label(policy: ApprovalPolicy) -> &'static str {
    match policy {
        ApprovalPolicy::Commands => "ask:cmd",
        ApprovalPolicy::Everything => "ask:all",
        ApprovalPolicy::Never => "auto",
    }
}

pub fn truncate_inline(s: &str, max_chars: usize) -> String {
    let single = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if single.chars().count() <= max_chars {
        single
    } else {
        let cut: String = single.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> AppState {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("entropy-tui-state-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::create_dir_all(&root);
        let store = ChatStore::at(root.join("chats"));
        let chat = Chat::new("p1");
        let conn = Connection {
            base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: vec![ModelInfo {
                id: "qwen3-coder".into(),
                context_window: Some(65_536),
            }],
            source_label: "test".into(),
            reachable: true,
            startup_warning: None,
        };
        AppState::new(
            root,
            store,
            conn,
            EntropyConfig::default(),
            ApprovalPolicy::Commands,
            WorkspaceCapabilities {
                edits: true,
                bash: true,
                subagents: true,
            },
            chat,
        )
    }

    #[test]
    fn composer_handles_utf8_cursor_and_history() {
        let mut c = Composer::default();
        c.insert_str("café");
        c.move_left();
        c.insert_char('!');
        assert_eq!(c.text, "caf!é");
        c.backspace();
        assert_eq!(c.text, "café");

        let sent = c.take_and_record();
        assert_eq!(sent, "café");
        assert!(c.text.is_empty());

        c.history_prev();
        assert_eq!(c.text, "café");
        c.history_next();
        assert!(c.text.is_empty());
    }

    #[test]
    fn slash_commands_update_state_cleanly() {
        let mut state = test_state();
        assert!(matches!(state.handle_slash_command("/approvals never"), CommandAction::None));
        assert_eq!(state.approvals, ApprovalPolicy::Never);

        assert!(matches!(state.handle_slash_command("/thinking"), CommandAction::None));
        assert!(state.show_thinking);

        assert!(matches!(state.handle_slash_command("/model gemma-4"), CommandAction::None));
        assert_eq!(state.connection.model, "gemma-4");

        assert!(matches!(state.handle_slash_command("/help"), CommandAction::None));
        assert!(matches!(state.overlay, Some(Overlay::Help)));

        assert!(matches!(
            state.handle_slash_command("/connect"),
            CommandAction::Connect { url: None, api_key: None }
        ));
        assert!(matches!(
            state.handle_slash_command("/connect http://127.0.0.1:1234/v1 sk-abc"),
            CommandAction::Connect { url: Some(ref u), api_key: Some(ref k) }
                if u == "http://127.0.0.1:1234/v1" && k == "sk-abc"
        ));
        assert!(matches!(
            state.handle_slash_command("/commit Fix bug"),
            CommandAction::GitCommit { message: Some(ref m) } if m == "Fix bug"
        ));
        assert!(matches!(
            state.handle_slash_command("/commit"),
            CommandAction::GitCommit { message: None }
        ));
        assert!(matches!(state.handle_slash_command("/push"), CommandAction::GitPush));
        assert!(matches!(
            state.handle_slash_command("/pr --draft Add TUI"),
            CommandAction::GitPr { title: Some(ref t), draft: true } if t == "Add TUI"
        ));
        assert!(matches!(state.handle_slash_command("/agents"), CommandAction::None));
        assert!(matches!(state.overlay, Some(Overlay::Agents { detail: None, .. })));
        assert!(matches!(
            state.handle_slash_command("/diff --stat"),
            CommandAction::GitDiff { ref args } if args == &vec!["--stat".to_string()]
        ));
        assert!(matches!(state.handle_slash_command("/copy"), CommandAction::CopyLastResponse));
        assert!(matches!(
            state.handle_slash_command("/check cargo check --message-format=short"),
            CommandAction::None
        ));
        assert_eq!(
            state.post_edit_check.as_deref(),
            Some("cargo check --message-format=short")
        );
        assert!(matches!(state.handle_slash_command("/check off"), CommandAction::None));
        assert!(state.post_edit_check.is_none());

        let _ = std::fs::remove_dir_all(&state.workspace_root);
    }

    #[test]
    fn undo_and_rewind_restore_checkpoints_and_branch_cleanly() {
        let mut state = test_state();
        let file_path = state.workspace_root.join("demo.txt");
        std::fs::write(&file_path, "v1\n").unwrap();

        state.chat.messages.push(json!({"role": "user", "content": "First turn"}));
        state.chat.messages.push(json!({"role": "assistant", "content": "First reply"}));

        let rec = entropy::CheckpointRecorder::new(0, "First turn");
        rec.record_before_write(&file_path);
        std::fs::write(&file_path, "v2\n").unwrap();
        state.checkpoints.push(rec.finish().unwrap());

        assert_eq!(state.last_assistant_response().as_deref(), Some("First reply"));

        // `/undo` reverts file to v1.
        assert!(state.undo_last_checkpoint());
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "v1\n");

        // Rewind fork creates a branch and prefills composer.
        state.chat.messages.push(json!({"role": "user", "content": "Second turn"}));
        state.chat.messages.push(json!({"role": "assistant", "content": "Second reply"}));
        let turns = state.collect_rewind_turns();
        assert_eq!(turns.len(), 2);
        assert!(state.rewind_to_turn(turns[1].message_index, false, true));
        assert_eq!(state.chat.messages.len(), 2);
        assert_eq!(state.composer.text, "Second turn");
        assert!(state.chat.parent_id.is_some());

        let _ = std::fs::remove_dir_all(&state.workspace_root);
    }

    #[test]
    fn slash_autosuggest_filters_commands_and_subargs() {
        let mut state = test_state();
        state.overlay = None;

        // Typing `/` lists all built-in commands.
        state.composer.insert_str("/");
        let all = state.slash_suggestions();
        assert!(all.len() >= 10);

        // Filtering `/co` prioritizes prefix matches (`/connect`, `/compact`).
        state.composer.insert_str("co");
        let co = state.slash_suggestions();
        assert_eq!(co[0].label, "/connect");
        assert!(co.iter().any(|s| s.label == "/compact"));

        // Navigating and Tab-completing `/approvals` opens policy sub-suggestions.
        state.composer.clear();
        state.composer.insert_str("/app");
        let chosen = state.apply_slash_suggestion().unwrap();
        assert_eq!(chosen.insert, "/approvals ");
        assert!(chosen.needs_more_input);
        let modes = state.slash_suggestions();
        assert_eq!(modes.len(), 3);
        assert!(modes.iter().any(|m| m.insert == "/approvals never"));

        // Sub-suggestions for `/model ` list loaded models.
        state.composer.clear();
        state.composer.insert_str("/model ");
        let models = state.slash_suggestions();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].insert, "/model qwen3-coder");

        // `@file` autocomplete matches workspace files and replaces only the `@query` token.
        state.workspace_files = vec![
            "Cargo.toml".into(),
            "crates/entropy/src/engine.rs".into(),
            "crates/entropy-tui/src/ui.rs".into(),
        ];
        state.composer.clear();
        state.composer.insert_str("Inspect @eng");
        let files = state.at_suggestions();
        assert_eq!(files, vec!["crates/entropy/src/engine.rs"]);
        assert!(state.apply_at_suggestion());
        assert_eq!(state.composer.text, "Inspect @crates/entropy/src/engine.rs ");

        let _ = std::fs::remove_dir_all(&state.workspace_root);
    }
}
