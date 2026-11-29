//! TUI application state, multi-line composer, overlays, and slash-command controller.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use entropy::{
    ApprovalPolicy, BUILTIN_PROVIDERS, Chat, ChatStore, ChatSummary, ContextBudget, EntropyConfig,
    EventSink, GitSummary, HarnessEvent, ImageAttachment, LspManager, MAX_IMAGES_PER_MESSAGE,
    McpManager, McpServerStatus, ModelInfo, ReasoningEffort, SandboxMode, SandboxedShellRunner,
    SessionManager, Skill, SubagentEvent, SubagentObserver, TurnCheckpoint, TurnMetrics,
    WireProtocol, context, files, find_provider_preset, format_usd, skills,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::connect::{Connection, ConnectionSpec};

/// Internal events fed from background harness tasks into the TUI loop.
#[derive(Debug)]
pub enum TuiEvent {
    Harness(HarnessEvent),
    Subagent(SubagentEvent),
    ModelsLoaded(Result<Vec<ModelInfo>, String>),
    Connected(Connection),
    SkillsLoaded(Vec<Skill>),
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

impl PendingApproval {
    /// Returns a clean session-allow target for `[p]`: a command prefix (e.g. `"cargo fmt"`)
    /// for simple `bash` calls, or the tool name for non-bash tools.
    pub fn suggested_prefix(&self) -> Option<String> {
        if self.name == "bash" {
            let cmd = entropy::extract_bash_command(&self.arguments);
            entropy::suggest_command_prefix(&cmd)
        } else {
            Some(self.name.clone())
        }
    }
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

/// A prompt submitted by the user before the backend connection finished initializing.
#[derive(Debug, Clone)]
pub struct QueuedPrompt {
    pub text: String,
    pub images: Vec<ImageAttachment>,
}

/// One selectable entry in the `/provider` switcher overlay (profiles, local servers, cloud APIs).
#[derive(Debug, Clone)]
pub struct ProviderOption {
    /// Target identifier passed to `ConnectionSpec::from_connect_target` (e.g. `"local"`, `"openrouter"`, `"claude"`).
    pub target: String,
    /// Display name.
    pub label: String,
    /// Group badge: `"Profile"`, `"Local"`, or `"API"`.
    pub category: &'static str,
    /// Endpoint URL or configured model hint.
    pub detail: String,
    /// Auth / availability badge (e.g. `"✓ key set"`, `"set OPENAI_API_KEY"`, `"local"`).
    pub status: String,
    pub key_ready: bool,
    pub is_active: bool,
}

/// Interactive modal overlays triggered by slash commands or hotkeys.
#[derive(Debug, Clone)]
pub enum Overlay {
    Sessions {
        items: Vec<ChatSummary>,
        filter: String,
        selected: usize,
    },
    Models {
        items: Vec<ModelInfo>,
        filter: String,
        selected: usize,
        loading: bool,
        error: Option<String>,
    },
    Providers {
        items: Vec<ProviderOption>,
        filter: String,
        selected: usize,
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
    Shortcuts {
        scroll: usize,
    },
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

    /// Moves cursor up one logical line, preserving visual column. Returns `false` if already on line 0.
    pub fn move_up(&mut self) -> bool {
        let before = &self.text[..self.cursor];
        let Some(cur_line_start) = before.rfind('\n').map(|i| i + 1) else {
            return false;
        };
        let target_col = unicode_width::UnicodeWidthStr::width(&self.text[cur_line_start..self.cursor]);
        let prev_line_end = cur_line_start - 1;
        let prev_line_start = self.text[..prev_line_end].rfind('\n').map_or(0, |i| i + 1);
        self.cursor = byte_offset_for_col(&self.text[prev_line_start..prev_line_end], target_col)
            + prev_line_start;
        true
    }

    /// Moves cursor down one logical line, preserving visual column. Returns `false` if already on last line.
    pub fn move_down(&mut self) -> bool {
        let after = &self.text[self.cursor..];
        let Some(rel_nl) = after.find('\n') else {
            return false;
        };
        let before = &self.text[..self.cursor];
        let cur_line_start = before.rfind('\n').map_or(0, |i| i + 1);
        let target_col = unicode_width::UnicodeWidthStr::width(&self.text[cur_line_start..self.cursor]);
        let next_line_start = self.cursor + rel_nl + 1;
        let next_line_end = self.text[next_line_start..]
            .find('\n')
            .map_or(self.text.len(), |r| next_line_start + r);
        self.cursor = byte_offset_for_col(&self.text[next_line_start..next_line_end], target_col)
            + next_line_start;
        true
    }

    pub fn move_word_left(&mut self) {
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
        self.cursor = idx;
    }

    pub fn move_word_right(&mut self) {
        let mut idx = self.cursor;
        while idx < self.text.len() {
            let n = next_char_boundary(&self.text, idx);
            if !self.text[idx..n].chars().all(char::is_whitespace) {
                break;
            }
            idx = n;
        }
        while idx < self.text.len() {
            let n = next_char_boundary(&self.text, idx);
            if self.text[idx..n].chars().all(char::is_whitespace) {
                break;
            }
            idx = n;
        }
        self.cursor = idx;
    }

    pub fn kill_to_end(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        let after = &self.text[self.cursor..];
        let end = match after.find('\n') {
            Some(0) => self.cursor + 1,
            Some(rel) => self.cursor + rel,
            None => self.text.len(),
        };
        self.text.drain(self.cursor..end);
        self.history_idx = None;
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
    #[allow(dead_code)]
    pub fn cursor_line_col(&self) -> (usize, usize) {
        let before = &self.text[..self.cursor];
        let line = before.matches('\n').count();
        let line_start = before.rfind('\n').map_or(0, |i| i + 1);
        let col = unicode_width::UnicodeWidthStr::width(&before[line_start..]);
        (line, col)
    }

    /// Computes visually wrapped rows and the `(row, col)` cursor position for a composer box of `width` columns.
    pub fn wrapped_layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let max_w = width.max(1);
        let mut rows: Vec<String> = Vec::new();
        let mut cur_row = String::new();
        let mut cur_w = 0usize;
        let mut cursor_pos: Option<(usize, usize)> = None;

        for (byte_idx, ch) in self.text.char_indices() {
            if byte_idx == self.cursor {
                cursor_pos = Some((rows.len(), cur_w));
            }
            if ch == '\n' {
                rows.push(std::mem::take(&mut cur_row));
                cur_w = 0;
                continue;
            }
            let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
            if cur_w + cw > max_w && !cur_row.is_empty() {
                rows.push(std::mem::take(&mut cur_row));
                cur_w = 0;
                if byte_idx == self.cursor {
                    cursor_pos = Some((rows.len(), 0));
                }
            }
            cur_row.push(ch);
            cur_w += cw;
        }
        if cursor_pos.is_none() {
            cursor_pos = Some((rows.len(), cur_w));
        }
        rows.push(cur_row);
        (rows, cursor_pos.unwrap_or((0, 0)))
    }
}

fn byte_offset_for_col(line: &str, target_col: usize) -> usize {
    let mut col = 0usize;
    for (idx, ch) in line.char_indices() {
        let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if col + cw > target_col {
            return idx;
        }
        col += cw;
    }
    line.len()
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

#[cfg(target_os = "macos")]
const PROVIDER_CMD_DESC: &str = "Switch local server, cloud API provider, or profile (Opt+P)";
#[cfg(not(target_os = "macos"))]
const PROVIDER_CMD_DESC: &str = "Switch local server, cloud API provider, or profile (Alt+P)";

#[cfg(target_os = "macos")]
const MODEL_CMD_DESC: &str = "Pick or switch the active model (Opt+M)";
#[cfg(not(target_os = "macos"))]
const MODEL_CMD_DESC: &str = "Pick or switch the active model (Alt+M)";

const BUILTIN_SLASH_COMMANDS: &[(&str, &str, &str, bool)] = &[
    ("provider", "[name]", PROVIDER_CMD_DESC, false),
    ("model", "[id]", MODEL_CMD_DESC, false),
    ("plan", "", "Toggle read-only Plan mode vs Build mode (Shift+Tab)", false),
    ("context", "", "Show live context token breakdown & thresholds", false),
    ("connect", "[target] [key]", "Connect to local, preset (openai/anthropic/openrouter/...), profile, or URL", false),
    ("agents", "", "Inspect, navigate, or cancel sub-agents (Ctrl+A)", false),
    ("diff", "[args]", "Show colored working-tree git diff", false),
    ("undo", "", "Revert file edits from the last agent turn", false),
    ("rewind", "", "Rewind or fork from any prior user turn (Esc Esc)", false),
    ("check", "[cmd|lsp|auto|off]", "Set post-edit checker (e.g. `lsp`, `auto`, or `cargo check`)", false),
    ("sessions", "", "Browse, resume, or delete saved sessions (Ctrl+S)", false),
    ("continue", "", "Resume an interrupted turn (replays safe read-only calls)", false),
    ("new", "", "Start a fresh session", false),
    ("fork", "", "Branch the current chat into a new session", false),
    ("compact", "[focus]", "Compact earlier turns into a summary checkpoint (optional focus)", false),
    ("copy", "", "Copy last assistant response to clipboard (Ctrl+O)", false),
    ("commit", "[message]", "Stage all & commit (auto-drafts message if omitted)", false),
    ("push", "", "Push current branch to remote (auto-sets upstream)", false),
    ("pr", "[--draft] [title]", "Push & open a GitHub PR via `gh` (or show open PR)", false),
    ("git", "", "Show Git working tree status and current PR", false),
    ("approvals", "<mode>", "Set approvals: commands | everything | never", true),
    ("sandbox", "<mode>", "Set OS shell sandbox: workspace | workspace-net | off", true),
    ("attach", "<path>", "Attach a PNG/JPEG/WebP/GIF image to next message", true),
    ("detach", "", "Clear pending image attachments", false),
    ("tools", "", "Toggle expanded vs compact tool output (Ctrl+E)", false),
    ("mcp", "", "Inspect connected MCP servers and custom tools", false),
    ("config", "[save|project|show]", "Save defaults globally or pin provider/model to .entropy/config.toml", false),
    ("skills", "", "Browse discovered SKILL.md skills", false),
    ("think", "<level>", "Set model reasoning budget: auto | off | low | medium | high", true),
    ("thinking", "", "Toggle reasoning visibility (Ctrl+T)", false),
    ("keys", "", "Open keyboard shortcuts viewer (? or F1)", false),
    ("help", "", "Show slash commands", false),
    ("quit", "", "Exit Entropy", false),
];

const APPROVAL_OPTIONS: &[(&str, &str)] = &[
    ("commands", "Ask before shell commands (auto-allows safe read/test commands)"),
    ("everything", "Ask before both file edits and shell commands"),
    ("never", "Auto-run all tools (destructive safety denylist still enforced)"),
    ("show", "Show active policy, [permissions] rules, and session-allowed prefixes"),
    ("reset", "Clear session-allowed command prefixes and tool overrides"),
];

const SANDBOX_OPTIONS: &[(&str, &str)] = &[
    ("workspace", "OS sandbox: workspace+temp writes only, no outbound network"),
    ("workspace-net", "OS sandbox: workspace+temp writes only, network allowed"),
    ("off", "Host shell without OS sandbox wrapper"),
];

const CONFIG_OPTIONS: &[(&str, &str)] = &[
    ("save", "Save current defaults to ~/.config/entropy/config.toml"),
    ("project", "Pin active profile/provider/model to .entropy/config.toml (no secrets)"),
    ("show", "Show active endpoint, profile, approvals, and extensions"),
];

const THINK_OPTIONS: &[(&str, &str)] = &[
    ("auto", "Use model/server default reasoning behavior"),
    ("off", "Disable thinking tokens where supported (fast local replies)"),
    ("low", "Light reasoning budget (Anthropic 2k / OpenAI low)"),
    ("medium", "Balanced reasoning budget (Anthropic 8k / OpenAI medium)"),
    ("high", "Deep reasoning budget (Anthropic 16k / OpenAI high)"),
];

/// Action returned by `AppState::handle_slash_command` for the async runtime loop to execute.
#[derive(Debug)]
pub enum CommandAction {
    None,
    SendPrompt(String),
    ContinueTurn,
    RefreshModels,
    Connect(ConnectionSpec),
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
    Compact {
        focus: Option<String>,
    },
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
    pub build_capabilities: WorkspaceCapabilities,
    pub plan_mode: bool,
    pub approvals: ApprovalPolicy,
    pub sandbox: SandboxMode,
    pub skills: Vec<Skill>,
    pub workspace_files: Vec<String>,
    pub git: Option<GitSummary>,
    pub mcp_manager: Option<Arc<McpManager>>,
    pub mcp_statuses: Vec<McpServerStatus>,

    pub chat: Chat,
    pub notices: Vec<NoticeEntry>,
    pub busy: bool,
    pub turn_started_at: Option<Instant>,
    pub queued_prompt: Option<QueuedPrompt>,
    pub streaming_content: String,
    pub streaming_reasoning: String,
    pub live_tool_outputs: HashMap<String, String>,
    pub usage_used: u64,
    pub usage_size: u64,
    pub usage_cached: u64,
    pub usage_cache_write: u64,
    pub last_turn_metrics: Option<TurnMetrics>,
    pub session_metrics: TurnMetrics,
    pub session_turns: usize,
    pub pending_approval: Option<PendingApproval>,
    pub pending_images: Vec<ImageAttachment>,
    pub active_subagents: HashMap<String, ActiveSubagent>,
    pub subagent_order: Vec<String>,
    pub checkpoints: Vec<TurnCheckpoint>,
    pub post_edit_check: Option<String>,
    pub lsp_manager: Option<Arc<LspManager>>,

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
        let usage_size = connection.context_window;
        let show_thinking = config.show_thinking.unwrap_or(false);
        let expand_tools = config.expand_tools.unwrap_or(false);
        let post_edit_check = config
            .post_edit_check
            .clone()
            .filter(|s| !s.trim().is_empty());
        let sandbox = config.sandbox_mode().unwrap_or(SandboxMode::Off);
        let plan_mode = !capabilities.edits && !capabilities.bash;

        let mut notices = Vec::new();
        if let Some(warn) = &connection.startup_warning {
            notices.push(NoticeEntry {
                after_message: initial_chat.messages.len(),
                is_error: !connection.reachable,
                text: warn.clone(),
            });
        }

        let has_existing_messages = !initial_chat.messages.is_empty();
        let lsp_auto = entropy::is_lsp_post_edit_mode(post_edit_check.as_deref());
        let lsp_manager = if lsp_auto || !config.lsp.is_empty() {
            let mgr = LspManager::new(&workspace_root, config.lsp.clone(), lsp_auto);
            mgr.is_active().then(|| Arc::new(mgr))
        } else {
            None
        };

        let mut state = Self {
            workspace_root,
            project_name,
            project_id,
            store,
            sessions: Arc::new(SessionManager::new()),
            connection,
            config,
            capabilities,
            build_capabilities: capabilities,
            plan_mode,
            approvals,
            sandbox,
            // Skills are discovered asynchronously in the background after first render so TUI launch is instant.
            skills: Vec::new(),
            workspace_files: Vec::new(),
            git: None,
            mcp_manager: None,
            mcp_statuses: Vec::new(),
            chat: initial_chat,
            notices,
            busy: false,
            turn_started_at: None,
            queued_prompt: None,
            streaming_content: String::new(),
            streaming_reasoning: String::new(),
            live_tool_outputs: HashMap::new(),
            usage_used: 0,
            usage_size,
            usage_cached: 0,
            usage_cache_write: 0,
            last_turn_metrics: None,
            session_metrics: TurnMetrics::default(),
            session_turns: 0,
            pending_approval: None,
            pending_images: Vec::new(),
            active_subagents: HashMap::new(),
            subagent_order: Vec::new(),
            checkpoints: Vec::new(),
            post_edit_check,
            lsp_manager,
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
        if has_existing_messages {
            state.hydrate_loaded_session();
        }
        state
    }

    /// Reconciles orphaned sub-agents, restores persisted per-turn file checkpoints, and flags
    /// any dangling tool calls left behind by a previous unexpected termination.
    pub fn hydrate_loaded_session(&mut self) {
        let orphaned_subs = self
            .store
            .reconcile_orphaned_subagents(&self.project_id, &self.chat.id);
        self.checkpoints = self.store.load_checkpoints(&self.project_id, &self.chat.id);
        self.load_persisted_subagents();

        let dangling = self.chat.dangling_tool_calls();
        if !dangling.is_empty() {
            let n = dangling.len();
            let s = if n == 1 { "" } else { "s" };
            if dangling.iter().all(|d| d.at_tail) {
                self.push_notice(
                    format!(
                        "Previous turn was interrupted mid-tool-call ({n} call{s}). Run `/continue` to resume or send a new message."
                    ),
                    false,
                );
            } else {
                self.push_notice(
                    format!(
                        "Detected {n} interrupted tool call{s} in session history; will reconcile automatically on the next turn."
                    ),
                    false,
                );
            }
        } else if orphaned_subs > 0 {
            self.push_notice(
                format!(
                    "Marked {orphaned_subs} interrupted sub-agent run{} from an earlier session.",
                    if orphaned_subs == 1 { "" } else { "s" }
                ),
                false,
            );
        }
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
                "sandbox" => {
                    return SANDBOX_OPTIONS
                        .iter()
                        .filter(|(mode, _)| arg_q.is_empty() || mode.contains(&arg_q))
                        .map(|(mode, desc)| SlashSuggestion {
                            insert: format!("/sandbox {mode}"),
                            label: format!("/sandbox {mode}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some("Sandbox".into()),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "config" => {
                    return CONFIG_OPTIONS
                        .iter()
                        .filter(|(opt, _)| arg_q.is_empty() || opt.contains(&arg_q))
                        .map(|(opt, desc)| SlashSuggestion {
                            insert: format!("/config {opt}"),
                            label: format!("/config {opt}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some("Config".into()),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "think" | "effort" => {
                    return THINK_OPTIONS
                        .iter()
                        .filter(|(opt, _)| arg_q.is_empty() || opt.contains(&arg_q))
                        .map(|(opt, desc)| SlashSuggestion {
                            insert: format!("/think {opt}"),
                            label: format!("/think {opt}"),
                            arg_hint: String::new(),
                            description: (*desc).to_string(),
                            badge: Some(
                                if *opt == self.connection.reasoning_effort.config_value() {
                                    "Active".into()
                                } else {
                                    "Think".into()
                                },
                            ),
                            needs_more_input: false,
                        })
                        .collect();
                }
                "connect" | "provider" | "providers" | "profile" => {
                    let prefix_cmd = if cmd == "connect" { "/connect" } else { "/provider" };
                    let mut out = Vec::new();
                    for opt in self.provider_options() {
                        let hay = format!("{} {} {}", opt.target, opt.label, opt.detail).to_ascii_lowercase();
                        if arg_q.is_empty() || hay.contains(&arg_q) {
                            out.push(SlashSuggestion {
                                insert: format!("{prefix_cmd} {}", opt.target),
                                label: format!("{prefix_cmd} {}", opt.target),
                                arg_hint: String::new(),
                                description: format!("{} · {}", opt.label, opt.status),
                                badge: Some(if opt.is_active {
                                    "Active".into()
                                } else {
                                    opt.category.into()
                                }),
                                needs_more_input: false,
                            });
                        }
                    }
                    return out;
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
        self.sessions.file_tracker().clear();
        self.emitted_message_count = 0;
        self.usage_used = 0;
        self.usage_cached = 0;
        self.usage_cache_write = 0;
        self.last_turn_metrics = None;
        self.session_metrics = TurnMetrics::default();
        self.session_turns = 0;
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
            let _ = self
                .store
                .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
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
        let selected = build_session_tree(&items, "")
            .iter()
            .position(|row| row.summary.id == self.chat.id)
            .unwrap_or(0);
        self.overlay = Some(Overlay::Sessions {
            items,
            filter: String::new(),
            selected,
        });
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
        });
    }

    /// Builds the ordered list of switchable targets for `/provider` (profiles, local auto/servers, cloud APIs).
    pub fn provider_options(&self) -> Vec<ProviderOption> {
        let mut out = Vec::new();

        // 1. User-defined `[profiles.<name>]` from global + project config.toml.
        for (name, prof) in &self.config.profiles {
            let preset = prof.provider.as_deref().and_then(find_provider_preset);
            let env_name = prof
                .api_key_env
                .as_deref()
                .or_else(|| preset.and_then(|p| p.api_key_env));
            let has_key = prof.api_key.as_deref().is_some_and(|k| !k.trim().is_empty())
                || env_name.is_some_and(|e| std::env::var(e).is_ok_and(|v| !v.trim().is_empty()));
            let is_local = preset.is_some_and(|p| p.is_local)
                || (env_name.is_none()
                    && prof.base_url.as_deref().is_some_and(|u| {
                        u.contains("127.0.0.1") || u.contains("localhost")
                    }));
            let status = if is_local {
                "local".into()
            } else if has_key {
                "✓ key set".into()
            } else if let Some(env) = env_name {
                format!("set {env}")
            } else {
                "configured".into()
            };
            let detail = match (&prof.model, &prof.provider, &prof.base_url) {
                (Some(m), Some(p), _) => format!("{p} · {m}"),
                (Some(m), None, Some(u)) => format!("{m} · {u}"),
                (Some(m), None, None) => m.clone(),
                (None, Some(p), _) => p.clone(),
                (None, None, Some(u)) => u.clone(),
                (None, None, None) => "profile".into(),
            };
            let is_active = self.connection.profile.as_deref() == Some(name.as_str());
            out.push(ProviderOption {
                target: name.clone(),
                label: name.clone(),
                category: "Profile",
                detail,
                status,
                key_ready: is_local || has_key || env_name.is_none(),
                is_active,
            });
        }

        // 2. Local auto-discovery shortcut.
        out.push(ProviderOption {
            target: "local".into(),
            label: "Auto-detect local servers".into(),
            category: "Local",
            detail: "Agent Superviser, llama-server, LM Studio, Ollama, oMLX".into(),
            status: "auto".into(),
            key_ready: true,
            is_active: false,
        });

        // 3. Built-in local & cloud presets.
        for preset in BUILTIN_PROVIDERS {
            let has_key = preset.api_key_env.is_some_and(|env| {
                std::env::var(env).is_ok_and(|v| !v.trim().is_empty())
            });
            let status = if preset.is_local {
                "local".into()
            } else if has_key {
                "✓ key set".into()
            } else if let Some(env) = preset.api_key_env {
                format!("set {env}")
            } else {
                "ready".into()
            };
            let is_active = self.connection.profile.is_none()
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
                label: preset.label.to_string(),
                category: if preset.is_local { "Local" } else { "API" },
                detail,
                status,
                key_ready: preset.is_local || has_key,
                is_active,
            });
        }

        out
    }

    /// Toggles read-only Plan mode (disables `edit`/`write`/`bash` tools and shrinks tool schema tokens).
    pub fn toggle_plan_mode(&mut self) {
        self.plan_mode = !self.plan_mode;
        if self.plan_mode {
            self.capabilities.edits = false;
            self.capabilities.bash = false;
            self.push_notice(
                "Switched to Plan mode (read-only: `read`, `glob`, `grep`, `subagent`; fewer schema tokens). Press Shift+Tab or `/plan` to return to Build mode.",
                false,
            );
        } else {
            self.capabilities = self.build_capabilities;
            self.push_notice("Switched to Build mode (edits & commands enabled).", false);
        }
    }

    /// Saves the active provider/profile/model choice to `<workspace>/.entropy/config.toml`
    /// without ever writing raw API keys to disk.
    pub fn save_project_config(&mut self) {
        let path = EntropyConfig::project_path(&self.workspace_root);
        let mut proj = EntropyConfig::load_file(&path).unwrap_or_default();
        // Clear previous endpoint overrides so the newly pinned target is unambiguous.
        proj.profile = None;
        proj.provider = None;
        proj.base_url = None;
        proj.api_key = None;
        proj.api_key_env = None;

        if let Some(profile) = &self.connection.profile {
            proj.profile = Some(profile.clone());
        } else if let Some(provider) = &self.connection.provider {
            proj.provider = Some(provider.clone());
            if let Some(env) = &self.connection.api_key_env {
                proj.api_key_env = Some(env.clone());
            }
        } else if !self.connection.base_url.is_empty() {
            proj.base_url = Some(self.connection.base_url.clone());
            if let Some(env) = &self.connection.api_key_env {
                proj.api_key_env = Some(env.clone());
            }
        }
        if !self.connection.model.is_empty() {
            proj.model = Some(self.connection.model.clone());
        }
        proj.context_window = Some(self.connection.context_window);
        if self.connection.reasoning_effort != ReasoningEffort::Auto {
            proj.reasoning_effort = Some(self.connection.reasoning_effort);
        } else {
            proj.reasoning_effort = None;
        }

        match proj.save_file(&path) {
            Ok(()) => self.push_notice(
                format!(
                    "Pinned project config to {} (no raw API keys written).",
                    path.display()
                ),
                false,
            ),
            Err(e) => self.push_notice(format!("Couldn't save project config: {e:#}"), true),
        }
    }

    /// Computes a local, zero-LLM-call context token breakdown for `/context`.
    pub fn context_breakdown(&self) -> String {
        let budget = ContextBudget::for_window_and_wire(
            self.connection.context_window,
            self.connection.wire,
        );
        let active = context::active_messages(&self.chat);
        let mut prompt_cfg = entropy::PromptConfig::local(
            &self.project_name,
            self.workspace_root.clone(),
            "shell",
        );
        prompt_cfg.edits = self.capabilities.edits;
        prompt_cfg.commands = self.capabilities.bash;
        prompt_cfg.subagents = self.capabilities.subagents;
        let system_val = json!({ "role": "system", "content": entropy::prompt::build(&prompt_cfg) });
        let sys_toks = context::estimate_value_tokens(&system_val);
        let msg_toks: u64 = active.iter().map(context::estimate_value_tokens).sum();
        let tool_toks: u64 = if self.plan_mode { 360 } else { 620 }
            + self.mcp_manager.as_ref().map_or(0, |m| {
                let n = m.tool_count();
                if n > entropy::LAZY_MCP_THRESHOLD { 120 } else { (n as u64) * 90 }
            });
        let est_total = sys_toks + msg_toks + tool_toks;
        let used = self.usage_used.max(est_total);
        let pct = ((used as f64 / budget.context_window as f64) * 100.0).round() as u64;
        let mode = if self.plan_mode { "Plan (read-only)" } else { "Build" };
        let compacted = self
            .chat
            .compaction
            .as_ref()
            .map_or("none".to_string(), |c| {
                let mut note = format!("compacted first {} msgs", c.before_index);
                if !c.modified_files.is_empty() || !c.read_files.is_empty() {
                    note.push_str(&format!(
                        " ({} modified, {} read files tracked)",
                        c.modified_files.len(),
                        c.read_files.len()
                    ));
                }
                note
            });
        let profile_note = self
            .connection
            .profile
            .as_deref()
            .map(|p| format!(" · profile `{p}`"))
            .unwrap_or_default();
        let prune_note = if self.chat.prune_state.pruned_count() > 0 {
            format!(
                " · pruned: {} tool outputs (epoch {})",
                self.chat.prune_state.pruned_count(),
                self.chat.prune_state.epoch
            )
        } else {
            String::new()
        };
        let cache_line = if self.usage_cached > 0 || self.usage_cache_write > 0 {
            let hit_note = if self.usage_used > 0 && self.usage_cached > 0 {
                let pct_hit = ((self.usage_cached.min(self.usage_used) as f64
                    / self.usage_used as f64)
                    * 100.0)
                    .round() as u64;
                format!("{pct_hit}% hit ({} cached)", self.usage_cached)
            } else {
                format!("{} cached", self.usage_cached)
            };
            let write_note = if self.usage_cache_write > 0 {
                format!(" · {} written", self.usage_cache_write)
            } else {
                String::new()
            };
            format!("\nCache: {hit_note}{write_note}")
        } else {
            String::new()
        };
        let subagent_line = self
            .config
            .resolve_subagent_endpoint(&self.connection.endpoint())
            .map(|sub| {
                format!(
                    "\nSubagent: {} ({} · think: {} · max_steps: {})",
                    sub.model,
                    sub.wire_protocol().label(),
                    sub.reasoning_effort.config_value(),
                    self.config
                        .subagent
                        .max_steps
                        .unwrap_or(entropy::MAX_SUBAGENT_STEPS)
                )
            })
            .unwrap_or_default();
        let telemetry_line = if let Some(last) = &self.last_turn_metrics {
            let mut parts = vec![
                format!("LLM {}", fmt_duration_ms(last.llm_ms)),
                format!("tools {}", fmt_duration_ms(last.tool_ms)),
                format!(
                    "{} step{}",
                    last.steps,
                    if last.steps == 1 { "" } else { "s" }
                ),
            ];
            if let Some(tps) = last.tokens_per_sec() {
                parts.push(format!("{tps:.0} tok/s"));
            }
            if let Some(usd) = last.estimated_cost_usd {
                parts.push(format!("~{}", format_usd(usd)));
            }
            let mut line = format!(
                "\nLast turn: {} ({})",
                fmt_duration_ms(last.elapsed_ms),
                parts.join(" · ")
            );
            if self.session_turns > 1 {
                let mut sess_parts = vec![
                    format!("{} turns", self.session_turns),
                    format!("LLM {}", fmt_duration_ms(self.session_metrics.llm_ms)),
                    format!("tools {}", fmt_duration_ms(self.session_metrics.tool_ms)),
                ];
                if let Some(hit) = self.session_metrics.cache_hit_percent() {
                    sess_parts.push(format!("{hit}% cached"));
                }
                if let Some(usd) = self.session_metrics.estimated_cost_usd {
                    sess_parts.push(format!("~{}", format_usd(usd)));
                }
                line.push_str(&format!(
                    "\nSession: {} ({})",
                    fmt_duration_ms(self.session_metrics.elapsed_ms),
                    sess_parts.join(" · ")
                ));
            }
            line
        } else {
            String::new()
        };
        format!(
            "Context: ~{used}/{} tok ({pct}%) · mode: {mode} · think: {} · sandbox: {}{profile_note}\n\
             Endpoint: {} ({} · {}) · model: {}{subagent_line}\n\
             Breakdown: system ~{sys_toks} · tools ~{tool_toks} · active msgs ({}) ~{msg_toks}{cache_line}{telemetry_line}\n\
             Thresholds: prune @ {} ({:.0}% → {:.0}%) · auto-compact @ {} ({:.0}%) · history: {compacted}{prune_note}",
            budget.context_window,
            self.connection.reasoning_effort.config_value(),
            self.sandbox.config_value(),
            self.connection.source_label,
            self.connection.base_url,
            self.connection.wire.label(),
            if self.connection.model.is_empty() { "(none)" } else { &self.connection.model },
            active.len(),
            budget.prune_threshold(),
            budget.prune_ratio * 100.0,
            budget.prune_target_ratio * 100.0,
            budget.compact_threshold(),
            budget.compact_ratio * 100.0,
        )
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
                self.usage_cached = 0;
                self.usage_cache_write = 0;
                self.last_turn_metrics = None;
                self.session_metrics = TurnMetrics::default();
                self.session_turns = 0;
                self.hydrate_loaded_session();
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
            "help" => {
                self.overlay = Some(Overlay::Help);
                CommandAction::None
            }
            "keys" | "shortcuts" | "keybindings" | "?" => {
                self.overlay = Some(Overlay::Shortcuts { scroll: 0 });
                CommandAction::None
            }
            "plan" => {
                self.toggle_plan_mode();
                CommandAction::None
            }
            "build" => {
                if self.plan_mode {
                    self.toggle_plan_mode();
                } else {
                    self.push_notice("Already in Build mode.", false);
                }
                CommandAction::None
            }
            "context" | "ctx" => {
                let report = self.context_breakdown();
                self.push_notice(report, false);
                CommandAction::None
            }
            "provider" | "providers" | "profile" | "profiles" => {
                if rest.is_empty() {
                    self.open_providers_overlay();
                    CommandAction::None
                } else {
                    let mut parts = rest.split_whitespace();
                    let target = parts.next();
                    let api_key = parts.next();
                    let spec = ConnectionSpec::from_connect_target(&self.config, target, api_key);
                    self.connection.connecting = true;
                    let label = spec
                        .label
                        .clone()
                        .or_else(|| target.map(str::to_string))
                        .unwrap_or_else(|| "local servers".into());
                    self.push_notice(format!("Switching to {label}…"), false);
                    CommandAction::Connect(spec)
                }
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
                            format!("Post-edit checker: `{c}` (run `/check off` to disable, `/check lsp` for LSP diagnostics, or `/check auto` to auto-detect)."),
                            false,
                        ),
                        None => self.push_notice(
                            "Post-edit checker: off (use `/check lsp`, `/check auto`, or `/check cargo check --message-format=short`).",
                            false,
                        ),
                    }
                } else if matches!(rest.to_ascii_lowercase().as_str(), "off" | "none" | "disable") {
                    self.post_edit_check = None;
                    self.lsp_manager = (!self.config.lsp.is_empty()).then(|| {
                        Arc::new(LspManager::new(
                            &self.workspace_root,
                            self.config.lsp.clone(),
                            false,
                        ))
                    });
                    self.push_notice("Post-edit checker disabled.", false);
                } else if rest.eq_ignore_ascii_case("lsp") {
                    self.post_edit_check = Some("lsp".to_string());
                    self.lsp_manager = Some(Arc::new(LspManager::new(
                        &self.workspace_root,
                        self.config.lsp.clone(),
                        true,
                    )));
                    self.push_notice(
                        "Post-edit checker set to lightweight LSP diagnostics (lazy-starts installed language servers on edit).",
                        false,
                    );
                } else if rest.eq_ignore_ascii_case("auto") {
                    match entropy::detect_post_edit_check(&self.workspace_root) {
                        Some(detected) => {
                            self.post_edit_check = Some(detected.clone());
                            self.push_notice(
                                format!("Post-edit checker auto-detected: `{detected}`."),
                                false,
                            );
                        }
                        None => {
                            self.push_notice(
                                "No project checker auto-detected (pass a custom command like `/check pytest`).",
                                true,
                            );
                        }
                    }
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
            "continue" => {
                if self.busy {
                    self.push_notice("A turn is already running.", false);
                    return CommandAction::None;
                }
                if self.chat.messages.is_empty() {
                    self.push_notice("Nothing to continue yet.", false);
                    return CommandAction::None;
                }
                CommandAction::ContinueTurn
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
                let focus = (!rest.trim().is_empty()).then(|| rest.trim().to_string());
                if focus.is_some() {
                    self.push_notice("Compacting earlier turns with custom focus…", false);
                } else {
                    self.push_notice("Compacting earlier turns…", false);
                }
                CommandAction::Compact { focus }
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
                let target = parts.next();
                let api_key = parts.next();
                let spec = ConnectionSpec::from_connect_target(&self.config, target, api_key);
                self.connection.connecting = true;
                if let Some(t) = target {
                    self.push_notice(format!("Connecting to {t}…"), false);
                } else {
                    self.push_notice("Scanning local model servers…", false);
                }
                CommandAction::Connect(spec)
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
            "sandbox" => {
                if rest.is_empty() {
                    self.push_notice(
                        format!(
                            "OS shell sandbox: {} (use `/sandbox workspace|workspace-net|off`).",
                            self.sandbox.config_value()
                        ),
                        false,
                    );
                } else if let Some(mode) = SandboxMode::parse(rest) {
                    if mode.is_enabled()
                        && let Err(err) = SandboxedShellRunner::check_available()
                    {
                        self.push_notice(err, true);
                    } else {
                        self.sandbox = mode;
                        let desc = match mode {
                            SandboxMode::Off => "off (host shell)",
                            SandboxMode::Workspace => "workspace (writes confined to workspace+temp, credentials hidden, network blocked)",
                            SandboxMode::WorkspaceNet => "workspace-net (writes confined to workspace+temp, credentials hidden, network allowed)",
                        };
                        self.push_notice(format!("OS shell sandbox set to `{desc}`."), false);
                    }
                } else {
                    self.push_notice(
                        format!("Unknown sandbox mode `{rest}`. Use `workspace`, `workspace-net`, or `off`."),
                        true,
                    );
                }
                CommandAction::None
            }
            "approvals" | "approve" => {
                match rest.to_ascii_lowercase().as_str() {
                    "" | "show" => {
                        let prefixes = self.sessions.session_allowed_prefixes();
                        let tools = self.sessions.session_allowed_tools();
                        let sess_note = if prefixes.is_empty() && tools.is_empty() {
                            "none".to_string()
                        } else {
                            let mut parts = Vec::new();
                            if !prefixes.is_empty() {
                                parts.push(format!("prefixes=[{}]", prefixes.join(", ")));
                            }
                            if !tools.is_empty() {
                                parts.push(format!("tools=[{}]", tools.join(", ")));
                            }
                            parts.join(", ")
                        };
                        self.push_notice(
                            format!(
                                "Approvals: {} · safe-read auto={} · danger-deny={} · config allow={} deny={} · session: {sess_note}\nUse `/approvals commands|everything|never|reset`.",
                                approval_label(self.approvals),
                                if self.config.permissions.default_allow_safe { "on" } else { "off" },
                                if self.config.permissions.default_deny_dangerous { "on" } else { "off" },
                                self.config.permissions.allow_commands.len(),
                                self.config.permissions.deny_commands.len(),
                            ),
                            false,
                        );
                    }
                    "commands" | "cmd" => {
                        self.approvals = ApprovalPolicy::Commands;
                        self.sessions.set_auto_allow_session(false);
                        self.push_notice(
                            "Approval policy set to `commands` (safe read/test commands auto-allowed; other shell commands ask).",
                            false,
                        );
                    }
                    "everything" | "all" => {
                        self.approvals = ApprovalPolicy::Everything;
                        self.sessions.set_auto_allow_session(false);
                        self.push_notice(
                            "Approval policy set to `everything` (ask before edits and commands).",
                            false,
                        );
                    }
                    "never" | "auto" | "yolo" => {
                        self.approvals = ApprovalPolicy::Never;
                        self.push_notice(
                            "Approval policy set to `never` (auto-run tools; destructive safety rules remain active).",
                            false,
                        );
                    }
                    "reset" | "clear" => {
                        self.sessions.clear_session_approvals();
                        self.push_notice(
                            "Cleared session-allowed command prefixes and tool overrides.",
                            false,
                        );
                    }
                    other => {
                        self.push_notice(
                            format!("Unknown approval policy `{other}`. Use `commands`, `everything`, `never`, `show`, or `reset`."),
                            true,
                        );
                    }
                }
                CommandAction::None
            }
            "think" | "effort" => {
                if rest.is_empty() {
                    self.push_notice(
                        format!(
                            "Reasoning budget: `{}`. Use `/think auto|off|low|medium|high`.",
                            self.connection.reasoning_effort.config_value()
                        ),
                        false,
                    );
                } else if let Some(effort) = ReasoningEffort::parse(rest) {
                    self.connection.reasoning_effort = effort;
                    self.push_notice(
                        format!("Reasoning budget set to `{}`.", effort.config_value()),
                        false,
                    );
                } else {
                    self.push_notice(
                        "Usage: `/think auto|off|low|medium|high`.",
                        true,
                    );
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
                    let prof = self
                        .connection
                        .profile
                        .as_deref()
                        .unwrap_or("(none)");
                    self.push_notice(
                        format!(
                            "Config: {loc} · profile={prof} · url={} · model={} · approvals={} · profiles={} · mcp={} · custom_tools={} · hooks={}",
                            self.connection.base_url,
                            if self.connection.model.is_empty() { "(none)" } else { &self.connection.model },
                            approval_label(self.approvals),
                            self.config.profiles.len(),
                            self.config.mcp.len(),
                            self.config.tools.len(),
                            self.config.hooks.len(),
                        ),
                        false,
                    );
                } else if matches!(rest.to_ascii_lowercase().as_str(), "project" | "save-project") {
                    self.save_project_config();
                } else if let Some(path) = path {
                    let mut to_save = EntropyConfig::load_file(&path).unwrap_or_default();
                    if let Some(profile) = &self.connection.profile {
                        to_save.profile = Some(profile.clone());
                    } else if let Some(provider) = &self.connection.provider {
                        to_save.provider = Some(provider.clone());
                        to_save.base_url = None;
                    } else if !self.connection.base_url.is_empty() {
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
                    to_save.sandbox = Some(self.sandbox.config_value().to_string());
                    to_save.reasoning_effort =
                        (self.connection.reasoning_effort != ReasoningEffort::Auto)
                            .then_some(self.connection.reasoning_effort);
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
                HarnessEvent::Usage { chat, used, size, cached, cache_write, .. }
                    if chat == self.chat.id =>
                {
                    self.usage_used = used;
                    self.usage_size = size;
                    if cached > 0 || cache_write > 0 {
                        self.usage_cached = cached;
                        self.usage_cache_write = cache_write;
                    }
                }
                HarnessEvent::Metrics { chat, metrics } if chat == self.chat.id => {
                    self.session_metrics.accumulate(&metrics);
                    self.session_turns = self.session_turns.saturating_add(1);
                    self.last_turn_metrics = Some(metrics);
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
                    if let Some(sub) = self.active_subagents.get_mut(&id)
                        && let Some(step) = sub.steps.iter_mut().find(|s| s.step_id == step_id)
                    {
                        step.status = if failed { "failed" } else { "done" }.into();
                        step.output = full_output;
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
            TuiEvent::SkillsLoaded(skills) => {
                self.skills = skills;
            }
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
                let had_prior = !self.connection.base_url.is_empty() || !self.chat.messages.is_empty();
                let summary = if reachable && !conn.model.is_empty() {
                    Some(format!(
                        "Connected to {} ({}) · model `{}`.",
                        conn.source_label, conn.base_url, conn.model
                    ))
                } else {
                    was_warning.or_else(|| Some(format!("Updated endpoint to {}.", conn.base_url)))
                };
                self.usage_size = conn.context_window;
                self.connection = conn;
                // Keep initial empty-chat startup ultra-clean when background discovery succeeds quietly;
                // always surface warnings, offline status, or explicit reconnect notices.
                if let Some(msg) = summary
                    && (!reachable || had_prior || self.connection.startup_warning.is_some())
                {
                    self.push_notice(msg, !reachable);
                }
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
                    if let Some(Overlay::Models { items, filter, selected, loading, error }) = &mut self.overlay {
                        *items = models;
                        let filtered = filtered_models(items, filter);
                        *selected = filtered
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
                    self.turn_started_at = None;
                    self.streaming_content.clear();
                    self.streaming_reasoning.clear();
                    self.live_tool_outputs.clear();
                    self.pending_approval = None;
                    if let Some(ckpt) = checkpoint {
                        self.checkpoints.push(ckpt);
                        let _ = self.store.save_checkpoints(
                            &self.project_id,
                            &self.chat.id,
                            &self.checkpoints,
                        );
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
                self.sessions.set_auto_allow_session(true);
                self.push_notice(
                    "Auto-allowing remaining tool calls for this session (destructive safety rules remain active).",
                    false,
                );
            }
            self.sessions.answer(&pending.chat, &pending.call, allow);
        }
    }

    /// Approves the pending call AND grants a session-scoped prefix/tool override (`[p]`).
    pub fn answer_approval_allow_prefix(&mut self) {
        if let Some(pending) = self.pending_approval.take() {
            if pending.name == "bash" {
                let cmd = entropy::extract_bash_command(&pending.arguments);
                if let Some(prefix) = entropy::suggest_command_prefix(&cmd) {
                    self.sessions.allow_command_prefix(prefix.clone());
                    self.push_notice(
                        format!("Allowed `{prefix} …` for this session (`/approvals reset` to clear)."),
                        false,
                    );
                }
            } else {
                self.sessions.allow_tool(pending.name.clone());
                self.push_notice(
                    format!("Allowed tool `{}` for this session (`/approvals reset` to clear).", pending.name),
                    false,
                );
            }
            self.sessions.answer(&pending.chat, &pending.call, true);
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

/// Formats a duration in milliseconds compactly (`320ms`, `4.2s`, `1m 12s`).
pub fn fmt_duration_ms(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1_000.0)
    } else {
        let total_secs = ms / 1_000;
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        format!("{mins}m {secs:02}s")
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

pub fn filtered_models<'a>(items: &'a [ModelInfo], filter: &str) -> Vec<&'a ModelInfo> {
    let q = filter.trim().to_ascii_lowercase();
    if q.is_empty() {
        return items.iter().collect();
    }
    let mut prefix = Vec::new();
    let mut contains = Vec::new();
    for m in items {
        let lower = m.id.to_ascii_lowercase();
        if lower.starts_with(&q) {
            prefix.push(m);
        } else if lower.contains(&q) {
            contains.push(m);
        }
    }
    prefix.extend(contains);
    prefix
}

/// One flattened row in the Pi-style hierarchical `/sessions` tree view.
#[derive(Debug, Clone)]
pub struct SessionTreeRow<'a> {
    pub summary: &'a ChatSummary,
    /// Unicode tree connector prefix (e.g. `""`, `"├─ "`, `"│  └─ "`).
    pub prefix: String,
    pub depth: usize,
    /// True if `summary.parent_id` points to a deleted session.
    pub orphaned_branch: bool,
}

/// Builds a Pi-style hierarchical session tree ordered by most recent branch activity,
/// retaining parent ancestors when a search filter is active.
pub fn build_session_tree<'a>(items: &'a [ChatSummary], filter: &str) -> Vec<SessionTreeRow<'a>> {
    let by_id: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();

    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut roots: Vec<(usize, bool)> = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        if let Some(pid) = item.parent_id.as_deref() {
            if let Some(&p_idx) = by_id.get(pid)
                && p_idx != idx
                && !creates_cycle(items, &by_id, idx, p_idx)
            {
                children.entry(p_idx).or_default().push(idx);
            } else {
                roots.push((idx, true));
            }
        } else {
            roots.push((idx, false));
        }
    }

    // Order each subtree and root list by most recent activity in that subtree.
    let mut max_updated: HashMap<usize, u64> = HashMap::new();
    for idx in 0..items.len() {
        compute_subtree_updated(idx, items, &children, &mut max_updated, &mut HashSet::new());
    }
    for kids in children.values_mut() {
        kids.sort_by_key(|&k| std::cmp::Reverse(*max_updated.get(&k).unwrap_or(&items[k].updated)));
    }
    roots.sort_by_key(|&(r, _)| std::cmp::Reverse(*max_updated.get(&r).unwrap_or(&items[r].updated)));

    // When filtering, retain any node that matches OR has a matching descendant.
    let q = filter.trim().to_ascii_lowercase();
    let visible: Option<HashSet<usize>> = if q.is_empty() {
        None
    } else {
        let mut vis = HashSet::new();
        for &(r, _) in &roots {
            mark_matching_subtree(r, items, &children, &q, &mut vis, &mut HashSet::new());
        }
        Some(vis)
    };

    let mut out = Vec::new();
    let mut visited = HashSet::new();
    for (r_idx, orphaned) in roots {
        if let Some(vis) = &visible
            && !vis.contains(&r_idx)
        {
            continue;
        }
        visit_tree(
            r_idx,
            0,
            String::new(),
            String::new(),
            orphaned,
            items,
            &children,
            visible.as_ref(),
            &mut visited,
            &mut out,
        );
    }
    out
}

fn creates_cycle(
    items: &[ChatSummary],
    by_id: &HashMap<&str, usize>,
    node: usize,
    mut parent: usize,
) -> bool {
    let mut hops = 0usize;
    while hops < items.len() {
        if parent == node {
            return true;
        }
        let Some(next_pid) = items[parent].parent_id.as_deref() else {
            return false;
        };
        let Some(&next_idx) = by_id.get(next_pid) else {
            return false;
        };
        parent = next_idx;
        hops += 1;
    }
    true
}

fn compute_subtree_updated(
    idx: usize,
    items: &[ChatSummary],
    children: &HashMap<usize, Vec<usize>>,
    memo: &mut HashMap<usize, u64>,
    seen: &mut HashSet<usize>,
) -> u64 {
    if let Some(&v) = memo.get(&idx) {
        return v;
    }
    if !seen.insert(idx) {
        return items[idx].updated;
    }
    let mut best = items[idx].updated;
    if let Some(kids) = children.get(&idx) {
        for &k in kids {
            best = best.max(compute_subtree_updated(k, items, children, memo, seen));
        }
    }
    memo.insert(idx, best);
    best
}

fn mark_matching_subtree(
    idx: usize,
    items: &[ChatSummary],
    children: &HashMap<usize, Vec<usize>>,
    q: &str,
    visible: &mut HashSet<usize>,
    seen: &mut HashSet<usize>,
) -> bool {
    if !seen.insert(idx) {
        return visible.contains(&idx);
    }
    let self_matches = items[idx].title.to_ascii_lowercase().contains(q)
        || items[idx].id.to_ascii_lowercase().contains(q);
    let mut any_child = false;
    if let Some(kids) = children.get(&idx) {
        for &k in kids {
            if mark_matching_subtree(k, items, children, q, visible, seen) {
                any_child = true;
            }
        }
    }
    if self_matches || any_child {
        visible.insert(idx);
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_tree<'a>(
    idx: usize,
    depth: usize,
    prefix: String,
    child_indent: String,
    orphaned_branch: bool,
    items: &'a [ChatSummary],
    children: &HashMap<usize, Vec<usize>>,
    visible: Option<&HashSet<usize>>,
    visited: &mut HashSet<usize>,
    out: &mut Vec<SessionTreeRow<'a>>,
) {
    if !visited.insert(idx) {
        return;
    }
    out.push(SessionTreeRow {
        summary: &items[idx],
        prefix,
        depth,
        orphaned_branch,
    });
    let Some(raw_kids) = children.get(&idx) else {
        return;
    };
    let kids: Vec<usize> = raw_kids
        .iter()
        .copied()
        .filter(|k| visible.is_none_or(|v| v.contains(k)))
        .collect();
    let total = kids.len();
    for (pos, k) in kids.into_iter().enumerate() {
        let is_last = pos + 1 == total;
        let branch_prefix = format!("{child_indent}{}", if is_last { "└─ " } else { "├─ " });
        let next_indent = format!("{child_indent}{}", if is_last { "   " } else { "│  " });
        visit_tree(
            k,
            depth + 1,
            branch_prefix,
            next_indent,
            false,
            items,
            children,
            visible,
            visited,
            out,
        );
    }
}

pub fn filtered_sessions<'a>(items: &'a [ChatSummary], filter: &str) -> Vec<&'a ChatSummary> {
    build_session_tree(items, filter)
        .into_iter()
        .map(|row| row.summary)
        .collect()
}

pub fn filtered_providers<'a>(
    items: &'a [ProviderOption],
    filter: &str,
) -> Vec<&'a ProviderOption> {
    let q = filter.trim().to_ascii_lowercase();
    if q.is_empty() {
        return items.iter().collect();
    }
    items
        .iter()
        .filter(|p| {
            p.target.to_ascii_lowercase().contains(&q)
                || p.label.to_ascii_lowercase().contains(&q)
                || p.detail.to_ascii_lowercase().contains(&q)
                || p.category.to_ascii_lowercase().contains(&q)
        })
        .collect()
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
            profile: None,
            provider: Some("llama-server".into()),
            wire: WireProtocol::OpenAiCompletions,
            reasoning_effort: ReasoningEffort::Auto,
            api_key_env: None,
            reachable: true,
            connecting: false,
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

        // Multiline cursor movement & word jump.
        c.insert_str("line one\nsecond line");
        assert!(c.move_up());
        assert_eq!(c.cursor_line_col().0, 0);
        assert!(!c.move_up()); // Already on line 0.
        assert!(c.move_down());
        assert_eq!(c.cursor_line_col().0, 1);
        assert!(!c.move_down()); // Already on last line.
        c.move_home();
        c.move_word_right();
        c.kill_to_end();
        assert_eq!(c.text, "line one\nsecond");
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
            CommandAction::Connect(ref spec) if spec.url.is_none() && spec.api_key.is_none()
        ));
        assert!(matches!(
            state.handle_slash_command("/connect http://127.0.0.1:1234/v1 sk-abc"),
            CommandAction::Connect(ref spec)
                if spec.url.as_deref() == Some("http://127.0.0.1:1234/v1")
                    && spec.api_key.as_deref() == Some("sk-abc")
        ));
        assert!(matches!(
            state.handle_slash_command("/connect openrouter sk-or-test"),
            CommandAction::Connect(ref spec)
                if spec.provider.as_deref() == Some("openrouter")
                    && spec.url.as_deref() == Some("https://openrouter.ai/api/v1")
                    && spec.api_key.as_deref() == Some("sk-or-test")
        ));
        assert!(matches!(state.handle_slash_command("/provider"), CommandAction::None));
        assert!(matches!(state.overlay, Some(Overlay::Providers { .. })));
        state.overlay = None;

        // `/plan` toggles read-only Plan mode and back to Build mode.
        assert!(!state.plan_mode);
        assert!(matches!(state.handle_slash_command("/plan"), CommandAction::None));
        assert!(state.plan_mode && !state.capabilities.edits && !state.capabilities.bash);
        assert!(matches!(state.handle_slash_command("/build"), CommandAction::None));
        assert!(!state.plan_mode && state.capabilities.edits && state.capabilities.bash);

        // `/context` emits a local breakdown without error.
        let before = state.notices.len();
        assert!(matches!(state.handle_slash_command("/context"), CommandAction::None));
        assert_eq!(state.notices.len(), before + 1);
        assert!(state.notices.last().unwrap().text.contains("Thresholds:"));

        // `/config project` pins provider/model into `.entropy/config.toml` without raw secrets.
        state.connection.api_key = "sk-secret-do-not-write".into();
        state.connection.provider = Some("openrouter".into());
        state.connection.api_key_env = Some("OPENROUTER_API_KEY".into());
        assert!(matches!(state.handle_slash_command("/config project"), CommandAction::None));
        let proj_raw = std::fs::read_to_string(EntropyConfig::project_path(&state.workspace_root)).unwrap();
        assert!(proj_raw.contains("provider = \"openrouter\""));
        assert!(!proj_raw.contains("sk-secret-do-not-write"));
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
        assert!(matches!(state.handle_slash_command("/check lsp"), CommandAction::None));
        assert_eq!(state.post_edit_check.as_deref(), Some("lsp"));
        assert!(state.lsp_manager.is_some());

        // `/think` sets reasoning effort and shows up in `/context` + `/think ` suggestions.
        assert!(matches!(state.handle_slash_command("/think high"), CommandAction::None));
        assert_eq!(state.connection.reasoning_effort, ReasoningEffort::High);
        state.usage_used = 10_000;
        state.usage_cached = 8_000;
        let ctx_text = state.context_breakdown();
        assert!(ctx_text.contains("think: high"), "{ctx_text}");
        assert!(ctx_text.contains("80% hit"), "{ctx_text}");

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

        // Filtering `/co` prioritizes prefix matches (`/context`, `/connect`, `/compact`, `/config`).
        state.composer.insert_str("co");
        let co = state.slash_suggestions();
        assert!(co.iter().any(|s| s.label == "/connect"));
        assert!(co.iter().any(|s| s.label == "/compact"));
        assert!(co.iter().any(|s| s.label == "/context"));

        // Navigating and Tab-completing `/approvals` opens policy sub-suggestions.
        state.composer.clear();
        state.composer.insert_str("/app");
        let chosen = state.apply_slash_suggestion().unwrap();
        assert_eq!(chosen.insert, "/approvals ");
        assert!(chosen.needs_more_input);
        let modes = state.slash_suggestions();
        assert_eq!(modes.len(), 5);
        assert!(modes.iter().any(|m| m.insert == "/approvals never"));
        assert!(modes.iter().any(|m| m.insert == "/approvals reset"));

        // Pressing `[p]` on a pending `bash` approval records its prefix in SessionManager,
        // and `/approvals reset` clears it.
        state.pending_approval = Some(PendingApproval {
            chat: state.chat.id.clone(),
            call: "c1".into(),
            name: "bash".into(),
            arguments: r#"{"command":"cargo fmt --all"}"#.into(),
        });
        assert_eq!(
            state.pending_approval.as_ref().and_then(PendingApproval::suggested_prefix).as_deref(),
            Some("cargo fmt")
        );
        state.answer_approval_allow_prefix();
        assert_eq!(state.sessions.session_allowed_prefixes(), vec!["cargo fmt"]);
        assert!(matches!(state.handle_slash_command("/approvals reset"), CommandAction::None));
        assert!(state.sessions.session_allowed_prefixes().is_empty());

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

    #[test]
    fn builds_hierarchical_session_tree_with_orphans_and_filtering() {
        let items = vec![
            ChatSummary {
                id: "root_a".into(),
                title: "Refactor engine".into(),
                updated: 100,
                parent_id: None,
                forked_at: None,
                message_count: 6,
            },
            ChatSummary {
                id: "child_a1".into(),
                title: "Try async streaming".into(),
                updated: 300,
                parent_id: Some("root_a".into()),
                forked_at: Some(4),
                message_count: 10,
            },
            ChatSummary {
                id: "grandchild_a1".into(),
                title: "Add Anthropic caching".into(),
                updated: 350,
                parent_id: Some("child_a1".into()),
                forked_at: Some(8),
                message_count: 14,
            },
            ChatSummary {
                id: "root_b".into(),
                title: "Write docs".into(),
                updated: 200,
                parent_id: None,
                forked_at: None,
                message_count: 2,
            },
            ChatSummary {
                id: "orphan_c".into(),
                title: "Old experiment".into(),
                updated: 50,
                parent_id: Some("deleted_parent".into()),
                forked_at: Some(2),
                message_count: 4,
            },
        ];

        let tree = build_session_tree(&items, "");
        assert_eq!(tree.len(), 5);
        // `root_a` tree has latest descendant updated=350, so it floats to the top!
        assert_eq!(tree[0].summary.id, "root_a");
        assert_eq!(tree[0].depth, 0);
        assert_eq!(tree[1].summary.id, "child_a1");
        assert_eq!(tree[1].prefix, "└─ ");
        assert_eq!(tree[2].summary.id, "grandchild_a1");
        assert_eq!(tree[2].prefix, "   └─ ");
        assert_eq!(tree[3].summary.id, "root_b");
        assert_eq!(tree[4].summary.id, "orphan_c");
        assert!(tree[4].orphaned_branch);

        // Filtering for grandchild retains its ancestor chain cleanly!
        let filtered = build_session_tree(&items, "anthropic");
        let ids: Vec<&str> = filtered.iter().map(|r| r.summary.id.as_str()).collect();
        assert_eq!(ids, vec!["root_a", "child_a1", "grandchild_a1"]);
    }

    #[test]
    fn persisted_checkpoints_survive_session_reload_and_continue_command_works() {
        let mut state = test_state();
        let file = state.workspace_root.join("persisted.txt");
        std::fs::write(&file, "before\n").unwrap();

        let rec = entropy::CheckpointRecorder::new(0, "Edit persisted.txt");
        rec.record_before_write(&file);
        std::fs::write(&file, "after\n").unwrap();
        let ckpt = rec.finish().unwrap();

        state.chat.messages = vec![
            json!({"role": "user", "content": "Edit persisted.txt"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c_tail", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            }),
        ];
        state.store.save(&mut state.chat).unwrap();
        state
            .store
            .save_checkpoints(&state.project_id, &state.chat.id, std::slice::from_ref(&ckpt))
            .unwrap();

        let chat_id = state.chat.id.clone();
        state.start_new_chat();
        assert!(state.checkpoints.is_empty());

        // Switching back hydrates persisted checkpoints and notices the interrupted tail call.
        state.switch_to_session(&chat_id);
        assert_eq!(state.checkpoints.len(), 1);
        assert!(
            state
                .notices
                .iter()
                .any(|n| n.text.contains("/continue")),
            "expected /continue recovery hint in notices: {:?}",
            state.notices
        );
        assert!(matches!(
            state.handle_slash_command("/continue"),
            CommandAction::ContinueTurn
        ));

        // Undoing restores the file and clears the persisted checkpoint file on disk.
        assert!(state.undo_last_checkpoint());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "before\n");
        assert!(state.store.load_checkpoints(&state.project_id, &chat_id).is_empty());

        let _ = std::fs::remove_dir_all(&state.workspace_root);
    }

    #[test]
    fn context_breakdown_surfaces_turn_and_session_latency_and_cost() {
        let mut state = test_state();
        let chat_id = state.chat.id.clone();
        state.apply_event(TuiEvent::Harness(HarnessEvent::Metrics {
            chat: chat_id.clone(),
            metrics: TurnMetrics {
                steps: 2,
                tool_calls: 1,
                elapsed_ms: 4_200,
                llm_ms: 3_500,
                tool_ms: 700,
                prompt_tokens: 10_000,
                completion_tokens: 175,
                cached_tokens: 8_000,
                cache_write_tokens: 0,
                estimated_cost_usd: Some(0.0042),
            },
        }));
        let single = state.context_breakdown();
        assert!(single.contains("Last turn: 4.2s"), "missing last turn line:\n{single}");
        assert!(single.contains("LLM 3.5s"), "missing LLM ms:\n{single}");
        assert!(single.contains("tools 700ms"), "missing tools ms:\n{single}");
        assert!(single.contains("50 tok/s"), "missing tok/s:\n{single}");
        assert!(single.contains("~$0.0042"), "missing cost:\n{single}");
        assert!(!single.contains("\nSession:"));

        // Second turn surfaces cumulative Session summary too.
        state.apply_event(TuiEvent::Harness(HarnessEvent::Metrics {
            chat: chat_id,
            metrics: TurnMetrics {
                steps: 1,
                tool_calls: 0,
                elapsed_ms: 1_800,
                llm_ms: 1_800,
                tool_ms: 0,
                prompt_tokens: 10_000,
                completion_tokens: 100,
                cached_tokens: 9_000,
                cache_write_tokens: 0,
                estimated_cost_usd: Some(0.0038),
            },
        }));
        let multi = state.context_breakdown();
        assert!(multi.contains("\nSession: 6.0s (2 turns"), "missing session line:\n{multi}");
        assert!(multi.contains("85% cached"), "missing session cache pct:\n{multi}");
        assert!(multi.contains("~$0.0080"), "missing cumulative cost:\n{multi}");

        let _ = std::fs::remove_dir_all(&state.workspace_root);
    }
}
