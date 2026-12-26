//! Multi-thread lifecycle, background thread state parking/restoring, and background event routing.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use entropy::{
    Chat, HarnessEvent, ImageAttachment, SubagentEvent, TokenUsage, TurnCheckpoint, TurnMetrics,
};
use serde_json::json;

use crate::connect::Connection;

use super::events::{
    MAX_TRACKED_BASH_COMMANDS, MAX_TRACKED_BASH_OUTPUT_BYTES, classify_bash_tool_result,
    push_capped_utf8_tail,
};
use super::{
    ActiveSubagent, AppState, BashCommandStatus, MAX_PERSISTED_CHECKPOINTS,
    MAX_SUBAGENT_STEP_OUTPUT_BYTES, NoticeEntry, Overlay, PendingApproval, PendingQuestionState,
    QueuedPrompt, SubagentStep, TrackedBashCommand, compute_approval_diff_preview_with_rules,
    truncate_inline,
};

/// Live execution status of an open thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadStatus {
    /// Waiting for user tool approval or `ask_user` clarification input.
    AskingInput,
    /// Actively running a turn, streaming, running tools, or waiting on sub-agents.
    Working,
    /// Open and idle, ready for the next prompt.
    Idle,
}

/// Aggregate thread counts displayed in the prompt status bar and Threads overview header.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThreadCounts {
    pub total: usize,
    pub working: usize,
    pub asking: usize,
    pub idle: usize,
}

/// Read-only summary of one open thread for the Threads overview overlay.
#[derive(Debug, Clone)]
pub struct ThreadOverviewItem {
    pub id: String,
    pub title: String,
    pub status: ThreadStatus,
    pub is_active: bool,
    pub activity_detail: String,
    pub harness_label: String,
    pub elapsed_secs: Option<u64>,
    pub has_error: bool,
    pub unread: bool,
}

/// Parked live state of an open background thread (any open thread other than the foreground `self.chat`).
pub struct BackgroundThread {
    pub chat: Chat,
    pub connection: Connection,
    pub active_turn_id: u64,
    pub busy: bool,
    pub busy_label: Option<String>,
    pub turn_started_at: Option<Instant>,
    pub step_started_at: Option<Instant>,
    pub turn_may_have_mutated_files: bool,
    pub last_turn_may_have_mutated_files: bool,
    pub turn_used_subagent: bool,
    pub streaming_content: String,
    pub streaming_reasoning: String,
    pub live_tool_outputs: HashMap<String, String>,
    pub tool_started_at: HashMap<String, Instant>,
    pub tool_durations_ms: HashMap<String, u64>,
    pub pending_approval: Option<PendingApproval>,
    pub approval_feedback: Option<String>,
    pub pending_question: Option<PendingQuestionState>,
    pub queued_prompt: Option<QueuedPrompt>,
    pub queued_compact: Option<Option<String>>,
    pub queued_turn_items: Vec<(bool, String)>,
    pub notices: Vec<NoticeEntry>,
    pub active_subagents: HashMap<String, ActiveSubagent>,
    pub subagent_order: Vec<String>,
    pub bash_commands: HashMap<String, TrackedBashCommand>,
    pub bash_command_order: Vec<String>,
    pub bash_command_seq: u64,
    pub checkpoints: Vec<TurnCheckpoint>,
    pub redo_checkpoints: Vec<TurnCheckpoint>,
    pub usage_used: u64,
    pub usage_size: u64,
    pub usage_cached: u64,
    pub usage_cache_write: u64,
    pub last_turn_metrics: Option<TurnMetrics>,
    pub session_metrics: TurnMetrics,
    pub session_turns: usize,
    pub subagent_usage: TokenUsage,
    pub subagent_cost_usd: Option<f64>,
    pub folded_turns: HashSet<usize>,
    pub expanded_tool_calls: HashSet<String>,
    pub pending_images: Vec<ImageAttachment>,
    pub composer_draft: String,
    pub last_error: Option<String>,
    pub unread: bool,
}

impl BackgroundThread {
    pub fn status(&self) -> ThreadStatus {
        if self.pending_approval.is_some() || self.pending_question.is_some() {
            ThreadStatus::AskingInput
        } else if self.busy || self.active_subagents.values().any(ActiveSubagent::is_running) {
            ThreadStatus::Working
        } else {
            ThreadStatus::Idle
        }
    }

    pub fn activity_detail(&self) -> String {
        if let Some(q) = &self.pending_question {
            let preview = q
                .active_question()
                .map(|item| truncate_inline(&item.question, 36))
                .unwrap_or_else(|| "clarification needed".into());
            return format!("clarify: {preview}");
        }
        if let Some(p) = &self.pending_approval {
            return format!("approve {} ({})", p.name, truncate_inline(p.summary(), 28));
        }
        if let Some(label) = &self.busy_label {
            return label.clone();
        }
        if self.busy {
            if !self.streaming_content.is_empty() {
                return "writing…".into();
            }
            if !self.streaming_reasoning.is_empty() {
                return "thinking…".into();
            }
            let running_subs = self
                .active_subagents
                .values()
                .filter(|s| s.is_running())
                .count();
            if running_subs > 0 {
                return format!(
                    "running ({running_subs} sub-agent{})",
                    if running_subs == 1 { "" } else { "s" }
                );
            }
            return "working…".into();
        }
        if let Some(err) = &self.last_error {
            return format!("error: {}", truncate_inline(err, 36));
        }
        if self.chat.messages.is_empty() {
            "empty thread".into()
        } else {
            format!("{} msgs", self.chat.messages.len())
        }
    }
}

fn format_connection_harness_label(conn: &Connection) -> String {
    if let Some(ext) = conn.external_harness.as_deref() {
        let tag = match ext.kind {
            entropy::ExternalHarnessKind::Acp => {
                let bin = std::path::Path::new(&ext.command)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&ext.command);
                format!("ACP ({bin})")
            }
            entropy::ExternalHarnessKind::ClaudeCode => "Claude CLI".to_string(),
            entropy::ExternalHarnessKind::Codex => "Codex CLI".to_string(),
        };
        if !conn.model.is_empty() && !conn.model.eq_ignore_ascii_case("default") {
            format!("{tag} · {}", conn.model)
        } else {
            tag
        }
    } else if !conn.model.is_empty() {
        format!("{} · {}", conn.source_label, conn.model)
    } else if !conn.source_label.is_empty() {
        conn.source_label.clone()
    } else {
        "Entropy".to_string()
    }
}

impl AppState {
    /// Allocates a globally unique turn ID for the foreground thread so concurrent background
    /// threads never collide on `turn_id`.
    pub fn allocate_turn_id(&mut self) -> u64 {
        self.next_turn_id = self.next_turn_id.wrapping_add(1).max(1);
        self.active_turn_id = self.next_turn_id;
        self.active_turn_id
    }

    /// Ensures `self.chat.id` is present in `self.open_thread_order` and not duplicated in
    /// `self.background_threads`.
    pub(crate) fn sync_active_thread_registration(&mut self) {
        self.background_threads.remove(&self.chat.id);
        if !self.open_thread_order.iter().any(|id| id == &self.chat.id) {
            self.open_thread_order.push(self.chat.id.clone());
        }
        self.open_thread_order
            .retain(|id| id == &self.chat.id || self.background_threads.contains_key(id));
    }

    /// Live status of the currently focused foreground thread.
    pub fn active_thread_status(&self) -> ThreadStatus {
        if self.pending_approval.is_some() || self.pending_question.is_some() {
            ThreadStatus::AskingInput
        } else if self.busy || self.active_subagents.values().any(ActiveSubagent::is_running) {
            ThreadStatus::Working
        } else {
            ThreadStatus::Idle
        }
    }

    /// Total number of open threads (foreground + parked background threads).
    pub fn open_thread_count(&self) -> usize {
        1 + self.background_threads.len()
    }

    /// Returns `true` if any parked background thread is currently working (used to keep UI
    /// spinner animations alive even when the foreground thread is idle).
    pub fn has_working_background_threads(&self) -> bool {
        self.background_threads
            .values()
            .any(|bg| bg.status() == ThreadStatus::Working)
    }

    /// Returns `true` if any parked background thread is currently busy or asking for input.
    pub fn has_active_background_threads(&self) -> bool {
        self.background_threads
            .values()
            .any(|bg| bg.status() != ThreadStatus::Idle)
    }

    /// Computes aggregate counts (`total`, `working`, `asking`, `idle`) across all open threads.
    pub fn thread_counts(&self) -> ThreadCounts {
        let mut counts = ThreadCounts::default();
        let mut tally = |status: ThreadStatus| {
            counts.total += 1;
            match status {
                ThreadStatus::AskingInput => counts.asking += 1,
                ThreadStatus::Working => counts.working += 1,
                ThreadStatus::Idle => counts.idle += 1,
            }
        };
        tally(self.active_thread_status());
        for bg in self.background_threads.values() {
            tally(bg.status());
        }
        counts
    }

    /// Returns ordered summaries for every open thread (for `Overlay::Threads`).
    pub fn open_thread_summaries(&self) -> Vec<ThreadOverviewItem> {
        let mut out = Vec::with_capacity(1 + self.background_threads.len());
        let mut seen = HashSet::new();

        for id in &self.open_thread_order {
            if !seen.insert(id.clone()) {
                continue;
            }
            if id == &self.chat.id {
                out.push(self.active_thread_overview_item());
            } else if let Some(bg) = self.background_threads.get(id) {
                out.push(Self::background_thread_overview_item(bg));
            }
        }
        if !seen.contains(&self.chat.id) {
            out.push(self.active_thread_overview_item());
        }
        for (id, bg) in &self.background_threads {
            if !seen.contains(id) {
                out.push(Self::background_thread_overview_item(bg));
            }
        }
        out
    }

    fn active_thread_overview_item(&self) -> ThreadOverviewItem {
        let status = self.active_thread_status();
        let activity_detail = if let Some(q) = &self.pending_question {
            let preview = q
                .active_question()
                .map(|item| truncate_inline(&item.question, 36))
                .unwrap_or_else(|| "clarification needed".into());
            format!("clarify: {preview}")
        } else if let Some(p) = &self.pending_approval {
            format!("approve {} ({})", p.name, truncate_inline(p.summary(), 28))
        } else if let Some(act) = self.main_agent_activity() {
            act.header_label().unwrap_or_else(|| "working…".into())
        } else if self.chat.messages.is_empty() {
            "empty thread".into()
        } else {
            format!("{} msgs", self.chat.messages.len())
        };
        ThreadOverviewItem {
            id: self.chat.id.clone(),
            title: self.chat.title.clone(),
            status,
            is_active: true,
            activity_detail,
            harness_label: format_connection_harness_label(&self.connection),
            elapsed_secs: self.turn_started_at.map(|t| t.elapsed().as_secs()),
            has_error: false,
            unread: false,
        }
    }

    fn background_thread_overview_item(bg: &BackgroundThread) -> ThreadOverviewItem {
        ThreadOverviewItem {
            id: bg.chat.id.clone(),
            title: bg.chat.title.clone(),
            status: bg.status(),
            is_active: false,
            activity_detail: bg.activity_detail(),
            harness_label: format_connection_harness_label(&bg.connection),
            elapsed_secs: bg.turn_started_at.map(|t| t.elapsed().as_secs()),
            has_error: bg.last_error.is_some(),
            unread: bg.unread,
        }
    }

    /// Returns whether the active foreground thread is worth keeping open in the background
    /// (has messages, is busy, has a composer draft, or already has sibling threads open).
    fn active_thread_should_park(&self) -> bool {
        !self.chat.messages.is_empty()
            || self.busy
            || self.pending_approval.is_some()
            || self.pending_question.is_some()
            || !self.composer.text.trim().is_empty()
            || !self.pending_images.is_empty()
            || self.active_subagents.values().any(ActiveSubagent::is_running)
    }

    /// Parks the currently active foreground thread into `self.background_threads` WITHOUT
    /// stopping its running turn or sub-agents.
    pub(crate) fn park_active_thread(&mut self) {
        self.sync_active_thread_registration();
        let composer_draft = self.composer.expanded_text();
        self.composer.clear();
        self.on_composer_edited();

        let dummy_chat = Chat::new(&self.project_id);
        let parked_chat = std::mem::replace(&mut self.chat, dummy_chat);
        let parked_id = parked_chat.id.clone();

        let bg = BackgroundThread {
            chat: parked_chat,
            connection: self.connection.clone(),
            active_turn_id: self.active_turn_id,
            busy: self.busy,
            busy_label: self.busy_label.take(),
            turn_started_at: self.turn_started_at.take(),
            step_started_at: self.step_started_at.take(),
            turn_may_have_mutated_files: std::mem::take(&mut self.turn_may_have_mutated_files),
            last_turn_may_have_mutated_files: std::mem::take(
                &mut self.last_turn_may_have_mutated_files,
            ),
            turn_used_subagent: std::mem::take(&mut self.turn_used_subagent),
            streaming_content: std::mem::take(&mut self.streaming_content),
            streaming_reasoning: std::mem::take(&mut self.streaming_reasoning),
            live_tool_outputs: std::mem::take(&mut self.live_tool_outputs),
            tool_started_at: std::mem::take(&mut self.tool_started_at),
            tool_durations_ms: std::mem::take(&mut self.tool_durations_ms),
            pending_approval: self.pending_approval.take(),
            approval_feedback: self.approval_feedback.take(),
            pending_question: self.pending_question.take(),
            queued_prompt: self.queued_prompt.take(),
            queued_compact: self.queued_compact.take(),
            queued_turn_items: std::mem::take(&mut self.queued_turn_items),
            notices: std::mem::take(&mut self.notices),
            active_subagents: std::mem::take(&mut self.active_subagents),
            subagent_order: std::mem::take(&mut self.subagent_order),
            bash_commands: std::mem::take(&mut self.bash_commands),
            bash_command_order: std::mem::take(&mut self.bash_command_order),
            bash_command_seq: std::mem::take(&mut self.bash_command_seq),
            checkpoints: std::mem::take(&mut self.checkpoints),
            redo_checkpoints: std::mem::take(&mut self.redo_checkpoints),
            usage_used: std::mem::take(&mut self.usage_used),
            usage_size: self.usage_size,
            usage_cached: std::mem::take(&mut self.usage_cached),
            usage_cache_write: std::mem::take(&mut self.usage_cache_write),
            last_turn_metrics: self.last_turn_metrics.take(),
            session_metrics: std::mem::take(&mut self.session_metrics),
            session_turns: std::mem::take(&mut self.session_turns),
            subagent_usage: std::mem::take(&mut self.subagent_usage),
            subagent_cost_usd: self.subagent_cost_usd.take(),
            folded_turns: std::mem::take(&mut self.folded_turns),
            expanded_tool_calls: std::mem::take(&mut self.expanded_tool_calls),
            pending_images: std::mem::take(&mut self.pending_images),
            composer_draft,
            last_error: None,
            unread: false,
        };
        self.background_threads.insert(parked_id, bg);
        self.clear_foreground_ephemeral_ui();
    }

    /// Restores a parked [`BackgroundThread`] into the foreground `AppState` fields.
    pub(crate) fn restore_background_thread(&mut self, bg: BackgroundThread) {
        self.chat = bg.chat;
        self.connection = bg.connection;
        self.active_turn_id = bg.active_turn_id;
        self.busy = bg.busy;
        self.busy_label = bg.busy_label;
        self.turn_started_at = bg.turn_started_at;
        self.step_started_at = bg.step_started_at;
        self.turn_may_have_mutated_files = bg.turn_may_have_mutated_files;
        self.last_turn_may_have_mutated_files = bg.last_turn_may_have_mutated_files;
        self.turn_used_subagent = bg.turn_used_subagent;
        self.streaming_content = bg.streaming_content;
        self.streaming_reasoning = bg.streaming_reasoning;
        self.streaming_content_gen = self.streaming_content_gen.wrapping_add(1);
        self.streaming_content_epoch = self.streaming_content_epoch.wrapping_add(1);
        self.streaming_reasoning_gen = self.streaming_reasoning_gen.wrapping_add(1);
        self.streaming_reasoning_epoch = self.streaming_reasoning_epoch.wrapping_add(1);
        self.live_tool_outputs = bg.live_tool_outputs;
        self.live_tool_output_gen = self.live_tool_output_gen.wrapping_add(1);
        self.tool_started_at = bg.tool_started_at;
        self.tool_durations_ms = bg.tool_durations_ms;
        self.pending_approval = bg.pending_approval;
        self.approval_feedback = bg.approval_feedback;
        self.pending_question = bg.pending_question;
        self.queued_prompt = bg.queued_prompt;
        self.queued_compact = bg.queued_compact;
        self.queued_turn_items = bg.queued_turn_items;
        self.notices = bg.notices;
        self.notices_gen = self.notices_gen.wrapping_add(1);
        self.active_subagents = bg.active_subagents;
        self.subagent_order = bg.subagent_order;
        self.bash_commands = bg.bash_commands;
        self.bash_command_order = bg.bash_command_order;
        self.bash_command_seq = bg.bash_command_seq;
        self.checkpoints = bg.checkpoints;
        self.redo_checkpoints = bg.redo_checkpoints;
        self.usage_used = bg.usage_used;
        self.usage_size = bg.usage_size;
        self.usage_cached = bg.usage_cached;
        self.usage_cache_write = bg.usage_cache_write;
        self.last_turn_metrics = bg.last_turn_metrics;
        self.session_metrics = bg.session_metrics;
        self.session_turns = bg.session_turns;
        self.subagent_usage = bg.subagent_usage;
        self.subagent_cost_usd = bg.subagent_cost_usd;
        self.folded_turns = bg.folded_turns;
        self.expanded_tool_calls = bg.expanded_tool_calls;
        self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
        self.pending_images = bg.pending_images;
        self.composer.clear();
        if !bg.composer_draft.is_empty() {
            self.composer.insert_str(&bg.composer_draft);
        }
        self.on_composer_edited();
        self.clear_foreground_ephemeral_ui();
        self.sync_active_thread_registration();
        // If this idle thread has an interrupted dangling tool call (e.g. from disk before it was
        // parked) and no `/continue` hint yet, surface the recovery notice just like a fresh resume.
        if !self.busy {
            if self.checkpoints.is_empty() {
                self.checkpoints = self.store.load_checkpoints(&self.project_id, &self.chat.id);
            }
            let dangling = self.chat.active_dangling_tool_calls();
            if !dangling.is_empty()
                && !self.notices.iter().any(|n| n.text.contains("/continue"))
            {
                let n = dangling.len();
                let s = if n == 1 { "" } else { "s" };
                self.push_notice(
                    format!(
                        "Previous turn was interrupted mid-tool-call ({n} call{s}). Run `/continue` to resume or send a new message."
                    ),
                    false,
                );
            }
        }
        self.scroll_to_bottom();
    }

    /// Clears non-thread-owned ephemeral UI caches when swapping the foreground thread.
    fn clear_foreground_ephemeral_ui(&mut self) {
        self.diff_cache.borrow_mut().clear();
        self.agent_detail_cache.borrow_mut().clear();
        self.command_detail_cache.borrow_mut().clear();
        self.copy_filter_cache.borrow_mut().valid = false;
        self.session_tree_cache.borrow_mut().valid = false;
        self.close_transcript_search();
        self.clear_selection();
        self.transcript_hit_rows.borrow_mut().clear();
        self.cache_warm_in_flight = false;
        self.warm_seq = self.warm_seq.wrapping_add(1);
        self.welcome_anim_remaining = 0;
        self.welcome_anim_paused = false;
        self.invalidate_transcript_cache();
        self.emitted_message_count = 0;
    }

    /// Opens a fresh thread alongside any existing open threads (parking the current thread even
    /// when empty if `always_keep_current` is `true`, e.g. pressing `n` inside `/threads`).
    pub fn open_new_thread(&mut self, always_keep_current: bool) {
        self.sync_active_thread_registration();
        if always_keep_current || self.active_thread_should_park() {
            self.park_active_thread();
            self.chat = Chat::new(&self.project_id);
            self.active_turn_id = 0;
            self.busy = false;
            self.usage_size = self.connection.context_window;
            self.sync_active_thread_registration();
        } else {
            // Current thread is completely empty & idle: replace in place so we don't leave a
            // zombie empty thread behind on `/new`.
            let old_id = self.chat.id.clone();
            self.chat = Chat::new(&self.project_id);
            self.open_thread_order.retain(|id| id != &old_id);
            self.reset_transient_session_state(true, true);
            self.emitted_message_count = 0;
            self.compact_seq = self.compact_seq.wrapping_add(1);
            self.active_turn_id = 0;
            self.busy = false;
            self.sync_active_thread_registration();
        }
        self.scroll_to_bottom();
        let count = self.open_thread_count();
        if count > 1 {
            self.set_info_toast(format!("Opened new thread ({count} threads open)."));
        } else {
            self.set_info_toast("Started a fresh session.");
        }
    }

    /// Switches to thread `id` (restoring its live parked state if already open, or loading from
    /// disk and parking the current thread so background turns continue uninterrupted).
    pub fn switch_to_thread_or_session(&mut self, id: &str) {
        if id == self.chat.id {
            return;
        }
        self.sync_active_thread_registration();
        if self.background_threads.contains_key(id) {
            if self.active_thread_should_park() || self.open_thread_order.len() > 1 {
                self.park_active_thread();
            } else {
                let old_id = self.chat.id.clone();
                self.open_thread_order.retain(|tid| tid != &old_id);
            }
            if let Some(bg) = self.background_threads.remove(id) {
                self.restore_background_thread(bg);
                self.set_info_toast(format!("Switched to \"{}\".", self.chat.title));
            }
            return;
        }
        match self.store.load(&self.project_id, id) {
            Ok(loaded) => {
                let keep_old = self.active_thread_should_park();
                if keep_old {
                    self.park_active_thread();
                } else {
                    let old_id = self.chat.id.clone();
                    self.open_thread_order.retain(|tid| tid != &old_id);
                }
                self.chat = loaded;
                self.active_turn_id = 0;
                self.compact_seq = self.compact_seq.wrapping_add(1);
                if keep_old {
                    // Fresh foreground state without wiping global session approvals of parked threads.
                    self.busy = false;
                    self.usage_size = self.connection.context_window;
                    self.clear_foreground_ephemeral_ui();
                } else {
                    self.reset_transient_session_state(true, true);
                    self.emitted_message_count = 0;
                    self.busy = false;
                }
                self.sync_active_thread_registration();
                self.hydrate_loaded_session();
                self.scroll_to_bottom();
                self.push_notice(format!("Resumed session \"{}\".", self.chat.title), false);
            }
            Err(err) => {
                self.push_notice(format!("Couldn't open session: {err:#}"), true);
            }
        }
    }

    /// Stops a running turn on thread `id` (foreground or background) without closing the thread.
    pub fn stop_thread(&mut self, id: &str) -> bool {
        let is_running = if id == self.chat.id {
            self.busy
        } else {
            self.background_threads.get(id).is_some_and(|bg| bg.busy)
        };
        if !is_running {
            return false;
        }
        self.sessions.stop(id);
        self.sessions.cancel_all_subagents_for_chat(id);
        self.set_info_toast("Stopping thread…");
        true
    }

    /// Returns the live status of thread `id` if it is currently open.
    pub fn open_thread_status(&self, id: &str) -> Option<ThreadStatus> {
        if id == self.chat.id {
            Some(self.active_thread_status())
        } else {
            self.background_threads.get(id).map(BackgroundThread::status)
        }
    }

    /// Closes open thread `id` (removing it from open threads; persisted history stays on disk).
    /// Returns `Err("running")` if the thread is busy/asking for input and `!force`.
    pub fn close_thread(&mut self, id: &str, force: bool) -> Result<String, &'static str> {
        let Some(status) = self.open_thread_status(id) else {
            return Err("not_found");
        };
        if status != ThreadStatus::Idle && !force {
            return Err("running");
        }
        self.sessions.stop(id);
        self.sessions.cancel_all_subagents_for_chat(id);
        self.invalidate_external_harness_for_chat(id);

        if id != self.chat.id {
            let title = self
                .background_threads
                .remove(id)
                .map(|bg| bg.chat.title)
                .unwrap_or_else(|| "thread".into());
            self.open_thread_order.retain(|tid| tid != id);
            return Ok(title);
        }

        let closed_title = self.chat.title.clone();
        self.open_thread_order.retain(|tid| tid != id);
        if let Some(next_id) = self
            .open_thread_order
            .iter()
            .find(|tid| self.background_threads.contains_key(tid.as_str()))
            .cloned()
            && let Some(next_bg) = self.background_threads.remove(&next_id)
        {
            self.restore_background_thread(next_bg);
        } else {
            // Closing the sole open thread resets to a fresh empty thread.
            self.chat = Chat::new(&self.project_id);
            self.reset_transient_session_state(true, true);
            self.emitted_message_count = 0;
            self.active_turn_id = 0;
            self.busy = false;
            self.open_thread_order.clear();
            self.sync_active_thread_registration();
            self.scroll_to_bottom();
        }
        Ok(closed_title)
    }

    /// Archives open thread `id` (`archived = true` persisted to disk) and closes it from open threads.
    /// Returns `Err("running")` if the thread is busy/asking for input and `!force`.
    pub fn archive_thread(&mut self, id: &str, force: bool) -> Result<String, &'static str> {
        let Some(status) = self.open_thread_status(id) else {
            return Err("not_found");
        };
        if status != ThreadStatus::Idle && !force {
            return Err("running");
        }

        // Persist `archived = true` on disk before removing from open threads.
        if id == self.chat.id {
            self.chat.archived = true;
            if !self.chat.messages.is_empty() {
                let _ = self.store.save(&mut self.chat);
            } else {
                let _ = self.store.set_archived(&self.project_id, id, true);
            }
        } else if let Some(bg) = self.background_threads.get_mut(id) {
            bg.chat.archived = true;
            if !bg.chat.messages.is_empty() {
                let _ = self.store.save(&mut bg.chat);
            } else {
                let _ = self.store.set_archived(&self.project_id, id, true);
            }
        }

        self.close_thread(id, true)
    }

    /// Unarchives a persisted thread on disk and opens/switches to it.
    pub fn unarchive_and_open_thread(&mut self, id: &str) {
        let _ = self.store.set_archived(&self.project_id, id, false);
        self.switch_to_thread_or_session(id);
        self.chat.archived = false;
    }

    /// Lists archived persisted sessions for the active project.
    pub fn archived_sessions(&self) -> Vec<entropy::ChatSummary> {
        self.store
            .list(&self.project_id)
            .into_iter()
            .filter(|c| c.archived)
            .collect()
    }

    /// Opens the interactive Threads overview overlay (`Opt+T` / `Alt+T` / `/threads`).
    pub fn open_threads_overlay(&mut self) {
        self.sync_active_thread_registration();
        self.transcript_selection = None;
        self.overlay_scroll = 0;
        let summaries = self.open_thread_summaries();
        let selected = summaries
            .iter()
            .position(|t| t.status == ThreadStatus::AskingInput && !t.is_active)
            .or_else(|| summaries.iter().position(|t| t.is_active))
            .unwrap_or(0);
        let archived = self.archived_sessions();
        self.overlay = Some(Overlay::Threads {
            selected,
            tab: 0,
            archived,
            confirm_action: None,
        });
    }

    pub(crate) fn invalidate_external_harness_for_chat(&self, chat_id: &str) {
        let rt = Arc::clone(&self.external_harness);
        let cid = chat_id.to_string();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                rt.invalidate_chat(&cid).await;
            });
        }
    }

    /// Routes a `HarnessEvent` targeting a parked background thread.
    pub(crate) fn apply_background_harness_event(&mut self, turn_id: u64, he: HarnessEvent) {
        let chat_id = match &he {
            HarnessEvent::Message { chat, .. }
            | HarnessEvent::Delta { chat, .. }
            | HarnessEvent::ToolOutput { chat, .. }
            | HarnessEvent::Approval { chat, .. }
            | HarnessEvent::UserQuestion { chat, .. }
            | HarnessEvent::UserQuestionResolved { chat, .. }
            | HarnessEvent::Usage { chat, .. }
            | HarnessEvent::Metrics { chat, .. }
            | HarnessEvent::Notice { chat, .. }
            | HarnessEvent::Tasks { chat, .. }
            | HarnessEvent::State { chat, .. } => chat.clone(),
        };
        let Some(bg) = self.background_threads.get_mut(&chat_id) else {
            return;
        };
        if turn_id != 0 && turn_id != bg.active_turn_id {
            return;
        }
        let mut toast_msg: Option<(String, bool)> = None;
        match he {
            HarnessEvent::Message { message, .. } => {
                bg.streaming_content.clear();
                bg.streaming_reasoning.clear();
                bg.step_started_at = None;
                let role = message["role"].as_str().unwrap_or("");
                if role == "assistant"
                    && let Some(calls) = message["tool_calls"].as_array()
                {
                    let now = Instant::now();
                    for c in calls {
                        let id_opt = c["id"].as_str();
                        if let Some(id) = id_opt {
                            bg.tool_started_at.entry(id.to_string()).or_insert(now);
                        }
                        if let Some(name) = c["function"]["name"].as_str() {
                            if name == "subagent" {
                                bg.turn_used_subagent = true;
                            }
                            if entropy::kind(name) != entropy::Kind::Reads || name == "subagent" {
                                bg.turn_may_have_mutated_files = true;
                            }
                            if name == "bash"
                                && let Some(id) = id_opt
                                && !bg.bash_commands.contains_key(id)
                            {
                                let raw_args = c["function"]["arguments"].as_str().unwrap_or("");
                                let command = entropy::extract_bash_command(raw_args);
                                if !command.trim().is_empty() {
                                    let parsed =
                                        serde_json::from_str::<serde_json::Value>(raw_args).ok();
                                    let cwd = parsed.as_ref().and_then(|v| {
                                        v["cwd"]
                                            .as_str()
                                            .or_else(|| v["workdir"].as_str())
                                            .map(str::trim)
                                            .filter(|s| !s.is_empty())
                                            .map(str::to_string)
                                    });
                                    let description = parsed.as_ref().and_then(|v| {
                                        v["description"]
                                            .as_str()
                                            .map(str::trim)
                                            .filter(|s| !s.is_empty())
                                            .map(str::to_string)
                                    });
                                    bg.bash_command_seq = bg.bash_command_seq.wrapping_add(1);
                                    let seq = bg.bash_command_seq;
                                    let id_owned = id.to_string();
                                    bg.bash_commands.insert(
                                        id_owned.clone(),
                                        TrackedBashCommand {
                                            id: id_owned.clone(),
                                            command,
                                            cwd,
                                            description,
                                            status: BashCommandStatus::Running,
                                            started_at: now,
                                            elapsed_ms: 0,
                                            output: String::new(),
                                            exit_summary: None,
                                            seq,
                                        },
                                    );
                                    bg.bash_command_order.push(id_owned);
                                    while bg.bash_command_order.len() > MAX_TRACKED_BASH_COMMANDS {
                                        let Some(pos) =
                                            bg.bash_command_order.iter().position(|cid| {
                                                bg.bash_commands.get(cid).is_none_or(|b| {
                                                    b.status != BashCommandStatus::Running
                                                })
                                            })
                                        else {
                                            break;
                                        };
                                        let evicted = bg.bash_command_order.remove(pos);
                                        bg.bash_commands.remove(&evicted);
                                    }
                                }
                            }
                        }
                    }
                } else if role == "tool"
                    && let Some(id) = message["tool_call_id"].as_str()
                {
                    bg.live_tool_outputs.remove(id);
                    if let Some(started) = bg.tool_started_at.remove(id) {
                        bg.tool_durations_ms
                            .insert(id.to_string(), started.elapsed().as_millis() as u64);
                    }
                    if let Some(cmd) = bg.bash_commands.get_mut(id) {
                        cmd.elapsed_ms = cmd.started_at.elapsed().as_millis() as u64;
                        let result_text = message["content"].as_str().unwrap_or("");
                        let (status, exit_summary) = classify_bash_tool_result(result_text);
                        cmd.status = status;
                        cmd.exit_summary = exit_summary;
                        if cmd.output.trim().is_empty() && !result_text.trim().is_empty() {
                            let cleaned = entropy::clean_ansi_and_cr(result_text);
                            push_capped_utf8_tail(
                                &mut cmd.output,
                                &cleaned,
                                MAX_TRACKED_BASH_OUTPUT_BYTES,
                            );
                        }
                    }
                } else if role == "user" && !bg.queued_turn_items.is_empty() {
                    bg.queued_turn_items.remove(0);
                }
                bg.chat.messages.push(message);
            }
            HarnessEvent::Delta {
                content, reasoning, ..
            } => {
                if bg.step_started_at.is_none() && (!content.is_empty() || !reasoning.is_empty()) {
                    bg.step_started_at = Some(Instant::now());
                }
                bg.streaming_content = content;
                bg.streaming_reasoning = reasoning;
            }
            HarnessEvent::ToolOutput { call, chunk, .. } => {
                if let Some(cmd) = bg.bash_commands.get_mut(&call) {
                    let cleaned = entropy::clean_ansi_and_cr(&chunk);
                    push_capped_utf8_tail(
                        &mut cmd.output,
                        &cleaned,
                        MAX_TRACKED_BASH_OUTPUT_BYTES,
                    );
                }
                let entry = bg.live_tool_outputs.entry(call).or_default();
                push_capped_utf8_tail(entry, &chunk, 16_384);
            }
            HarnessEvent::Approval {
                chat,
                call,
                name,
                arguments,
            } => {
                let path_rules = self.config.permissions.path_boundary_rules();
                let diff_preview = compute_approval_diff_preview_with_rules(
                    &self.workspace_root,
                    &name,
                    &arguments,
                    Some(&path_rules),
                );
                let title = truncate_inline(&bg.chat.title, 28);
                bg.pending_approval = Some(PendingApproval::new(
                    chat,
                    call,
                    name.clone(),
                    arguments,
                    diff_preview,
                ));
                bg.unread = true;
                toast_msg = Some((
                    format!(
                        "Thread \"{title}\" needs approval ({name}) · press {} to switch",
                        crate::ui::ALT_T_LABEL
                    ),
                    true,
                ));
            }
            HarnessEvent::UserQuestion {
                chat,
                request_id,
                questions,
            } => {
                let title = truncate_inline(&bg.chat.title, 28);
                bg.pending_question = Some(PendingQuestionState::new(chat, request_id, questions));
                bg.unread = true;
                toast_msg = Some((
                    format!(
                        "Thread \"{title}\" is asking a question · press {} to switch",
                        crate::ui::ALT_T_LABEL
                    ),
                    true,
                ));
            }
            HarnessEvent::UserQuestionResolved { chat, request_id } => {
                if bg
                    .pending_question
                    .as_ref()
                    .is_some_and(|q| q.chat == chat && q.request_id == request_id)
                {
                    bg.pending_question = None;
                }
            }
            HarnessEvent::Usage {
                used,
                size,
                cached,
                cache_write,
                estimated,
                ..
            } => {
                bg.usage_used = used;
                bg.usage_size = size;
                if !estimated || cached > 0 || cache_write > 0 {
                    bg.usage_cached = cached;
                    bg.usage_cache_write = cache_write;
                }
            }
            HarnessEvent::Metrics { metrics, .. } => {
                bg.session_metrics.accumulate(&metrics);
                bg.session_turns = bg.session_turns.saturating_add(1);
                bg.last_turn_metrics = Some(metrics);
                bg.chat.session_prompt_tokens = bg.session_metrics.prompt_tokens;
                bg.chat.session_completion_tokens = bg.session_metrics.completion_tokens;
            }
            HarnessEvent::Notice { text, .. } => {
                bg.notices.push(NoticeEntry {
                    after_message: bg.chat.messages.len(),
                    is_error: false,
                    text,
                });
            }
            HarnessEvent::Tasks { tasks, .. } => {
                bg.chat.tasks = tasks;
            }
            HarnessEvent::State { busy, error, .. } => {
                bg.busy = busy;
                if !busy {
                    bg.streaming_content.clear();
                    bg.streaming_reasoning.clear();
                    bg.pending_approval = None;
                    bg.approval_feedback = None;
                    bg.pending_question = None;
                }
                if let Some(err) = error {
                    bg.last_error = Some(err.clone());
                    bg.notices.push(NoticeEntry {
                        after_message: bg.chat.messages.len(),
                        is_error: true,
                        text: err,
                    });
                }
            }
        }
        if let Some((msg, is_warn)) = toast_msg {
            if is_warn {
                self.set_warn_toast(msg);
            } else {
                self.set_info_toast(msg);
            }
        }
    }

    pub(crate) fn apply_background_approval_pending(
        &mut self,
        turn_id: u64,
        chat: String,
        call: String,
        name: String,
        arguments: String,
    ) {
        let Some(bg) = self.background_threads.get_mut(&chat) else {
            return;
        };
        if turn_id != 0 && turn_id != bg.active_turn_id {
            return;
        }
        let title = truncate_inline(&bg.chat.title, 28);
        bg.pending_approval = Some(PendingApproval::new(
            chat,
            call,
            name.clone(),
            arguments,
            Vec::new(),
        ));
        bg.unread = true;
        self.set_warn_toast(format!(
            "Thread \"{title}\" needs approval ({name}) · press {} to switch",
            crate::ui::ALT_T_LABEL
        ));
    }

    pub(crate) fn apply_background_approval_diff(
        &mut self,
        turn_id: u64,
        chat: String,
        call: String,
        diff_preview: Vec<String>,
    ) {
        if let Some(bg) = self.background_threads.get_mut(&chat)
            && (turn_id == 0 || turn_id == bg.active_turn_id)
            && let Some(pending) = bg.pending_approval.as_mut()
            && pending.call == call
        {
            pending.diff_preview = diff_preview;
        }
    }

    pub(crate) fn apply_background_turn_finished(
        &mut self,
        turn_project_id: &str,
        chat_id: &str,
        turn_id: u64,
        error: Option<String>,
        checkpoint: Option<TurnCheckpoint>,
        finished_chat: Option<Box<Chat>>,
    ) -> bool {
        if turn_project_id != self.project_id {
            return false;
        }
        let Some(bg) = self.background_threads.get_mut(chat_id) else {
            return false;
        };
        if turn_id != 0 && turn_id != bg.active_turn_id {
            return false;
        }
        bg.busy = false;
        bg.busy_label = None;
        bg.turn_started_at = None;
        bg.step_started_at = None;
        bg.streaming_content.clear();
        bg.streaming_reasoning.clear();
        bg.live_tool_outputs.clear();
        bg.tool_started_at.clear();
        for cmd in bg.bash_commands.values_mut() {
            if cmd.status == BashCommandStatus::Running {
                cmd.elapsed_ms = cmd.started_at.elapsed().as_millis() as u64;
                cmd.status = BashCommandStatus::Cancelled;
                if cmd.exit_summary.is_none() {
                    cmd.exit_summary = Some("stopped".into());
                }
            }
        }
        bg.queued_turn_items.clear();
        bg.pending_approval = None;
        bg.approval_feedback = None;
        bg.pending_question = None;
        bg.last_turn_may_have_mutated_files = std::mem::take(&mut bg.turn_may_have_mutated_files);
        bg.turn_used_subagent = false;

        if let Some(ckpt) = checkpoint {
            bg.checkpoints.push(ckpt);
            if bg.checkpoints.len() > MAX_PERSISTED_CHECKPOINTS {
                let excess = bg.checkpoints.len() - MAX_PERSISTED_CHECKPOINTS;
                bg.checkpoints.drain(..excess);
            }
            bg.redo_checkpoints.clear();
            let store = self.store.clone();
            let proj = turn_project_id.to_string();
            let cid = chat_id.to_string();
            let ckpts = bg.checkpoints.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || {
                    let _ = store.save_checkpoints(&proj, &cid, &ckpts);
                });
            } else {
                let _ = store.save_checkpoints(&proj, &cid, &ckpts);
            }
        }
        if let Some(reloaded) = finished_chat.map(|b| *b) {
            bg.chat = reloaded;
        }
        let title = truncate_inline(&bg.chat.title, 28);
        bg.unread = true;
        if let Some(err) = error {
            bg.last_error = Some(err.clone());
            bg.notices.push(NoticeEntry {
                after_message: bg.chat.messages.len(),
                is_error: true,
                text: err,
            });
            self.set_warn_toast(format!(
                "Thread \"{title}\" finished with error · press {} to view",
                crate::ui::ALT_T_LABEL
            ));
        } else {
            bg.last_error = None;
            self.set_info_toast(format!(
                "Thread \"{title}\" finished · press {} to switch",
                crate::ui::ALT_T_LABEL
            ));
        }
        true
    }

    pub(crate) fn apply_background_subagent_event(&mut self, se: SubagentEvent) {
        match se {
            SubagentEvent::Started {
                id,
                parent_chat,
                child_chat,
                role,
                title,
                prompt,
                model_label,
                ..
            } => {
                let Some(bg) = self.background_threads.get_mut(&parent_chat) else {
                    return;
                };
                bg.turn_used_subagent = true;
                bg.turn_may_have_mutated_files = true;
                if !bg.subagent_order.contains(&id) {
                    bg.subagent_order.push(id.clone());
                }
                bg.active_subagents.insert(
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
                        ..ActiveSubagent::default()
                    },
                );
            }
            SubagentEvent::StepStarted {
                id,
                step_id,
                verb,
                subject,
            } => {
                for bg in self.background_threads.values_mut() {
                    if let Some(sub) = bg.active_subagents.get_mut(&id) {
                        sub.steps.push(SubagentStep {
                            step_id,
                            verb,
                            subject,
                            status: "running".into(),
                            output: String::new(),
                        });
                        break;
                    }
                }
            }
            SubagentEvent::StepFinished {
                id,
                step_id,
                failed,
                full_output,
                ..
            } => {
                for bg in self.background_threads.values_mut() {
                    if let Some(sub) = bg.active_subagents.get_mut(&id)
                        && let Some(step) = sub
                            .steps
                            .iter_mut()
                            .rev()
                            .find(|s| s.step_id == step_id)
                    {
                        step.status = if failed { "failed" } else { "done" }.into();
                        step.output = entropy::clip(&full_output, MAX_SUBAGENT_STEP_OUTPUT_BYTES);
                        break;
                    }
                }
            }
            SubagentEvent::Completed {
                id,
                result,
                child_chat,
                patch_path,
                ..
            } => {
                for bg in self.background_threads.values_mut() {
                    if let Some(sub) = bg.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = "done".into();
                        sub.patch_path =
                            patch_path.filter(|p| entropy::is_worktree_patch_file(p));
                        sub.refresh_patch_exists();
                        sub.result = Some(result);
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                        break;
                    }
                }
            }
            SubagentEvent::Cancelled {
                id,
                reason,
                child_chat,
                ..
            } => {
                for bg in self.background_threads.values_mut() {
                    if let Some(sub) = bg.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = "cancelled".into();
                        sub.result = Some(reason);
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                        break;
                    }
                }
            }
            SubagentEvent::Failed {
                id,
                error,
                child_chat,
                ..
            } => {
                for bg in self.background_threads.values_mut() {
                    if let Some(sub) = bg.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = "failed".into();
                        sub.result = Some(error);
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                        break;
                    }
                }
            }
            _ => {}
        }
    }

    /// Ensures the active chat's title is synced when a first user message is submitted so
    /// background threads show a descriptive title right away in `/threads` even before `save_async` finishes.
    pub fn ensure_chat_title_from_prompt(&mut self, prompt: &str) {
        if self.chat.title == "New chat" {
            let trimmed = prompt.trim();
            if !trimmed.is_empty() {
                let first_line = trimmed.lines().next().unwrap_or(trimmed).trim();
                let derived: String = first_line.chars().take(60).collect();
                if !derived.is_empty() {
                    self.chat.title = derived;
                }
            }
        }
        let _ = json!(null);
    }
}
