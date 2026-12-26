//! Active turn registry, cancellation, mid-turn steering/follow-ups, and tool approval state.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::bail;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch};

use crate::tools::{BackgroundProcessManager, FileReadTracker};
use super::{EventSink, HarnessEvent, PendingUserQuestion, ToolCall, UserQuestionItem};

struct RunningTurn {
    project: String,
    started_at: Instant,
    stop: watch::Sender<bool>,
    steer_tx: mpsc::UnboundedSender<Value>,
    follow_up_tx: mpsc::UnboundedSender<Value>,
}

struct PendingApprovalEntry {
    chat: String,
    call: ToolCall,
    tx: oneshot::Sender<bool>,
}

struct PendingQuestionEntry {
    request: PendingUserQuestion,
    tx: oneshot::Sender<String>,
}

#[derive(Default)]
struct ChatApprovalOverrides {
    prefixes: Vec<String>,
    tools: Vec<String>,
    auto_allow: bool,
}

/// Manages active turns, cancellation, Pi-style mid-turn steering, queued follow-ups,
/// per-subagent cancellation, and tool approvals (including dynamic session allowlists).
#[derive(Default)]
pub struct SessionManager {
    running: Mutex<HashMap<String, RunningTurn>>,
    deleted: Mutex<HashSet<String>>,
    approvals: Mutex<HashMap<String, PendingApprovalEntry>>,
    pending_questions: Mutex<HashMap<String, PendingQuestionEntry>>,
    subagent_cancels: Mutex<HashMap<String, watch::Sender<bool>>>,
    chat_approvals: Mutex<HashMap<String, ChatApprovalOverrides>>,
    session_allow_prefixes: Mutex<Vec<String>>,
    session_allow_tools: Mutex<Vec<String>>,
    session_auto_allow: Mutex<bool>,
    file_tracker: Arc<FileReadTracker>,
    background_processes: Arc<BackgroundProcessManager>,
}

impl SessionManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn busy(&self, chat: &str) -> bool {
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(chat)
    }

    pub fn busy_since(&self, chat: &str) -> Option<Instant> {
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat)
            .map(|turn| turn.started_at)
    }

    /// Registers a new running turn and returns `(stop_rx, steer_rx, follow_up_rx)`.
    pub fn begin_turn(
        &self,
        chat_id: &str,
        project_id: &str,
    ) -> anyhow::Result<(
        watch::Receiver<bool>,
        mpsc::UnboundedReceiver<Value>,
        mpsc::UnboundedReceiver<Value>,
    )> {
        let (stop, stop_rx) = watch::channel(false);
        let (steer_tx, steer_rx) = mpsc::unbounded_channel();
        let (follow_up_tx, follow_up_rx) = mpsc::unbounded_channel();
        {
            let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
            if running.contains_key(chat_id) {
                bail!("The agent is still working on this chat.");
            }
            running.insert(
                chat_id.to_string(),
                RunningTurn {
                    project: project_id.to_string(),
                    started_at: Instant::now(),
                    stop,
                    steer_tx,
                    follow_up_tx,
                },
            );
            // Clear any prior tombstone atomically under the same `running -> deleted` lock order
            // used by `stop_and_delete` / `stop_project` so a concurrent delete can't be erased.
            self.deleted
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(chat_id);
        }
        Ok((stop_rx, steer_rx, follow_up_rx))
    }

    /// Atomically checks for any late `steer` / `follow_up` messages under the `running` lock.
    /// If none are queued, closes both receivers under the lock so no concurrent `steer()` or
    /// `follow_up()` call can return `true` after the turn decides to exit.
    pub(crate) fn try_finish_or_drain(
        &self,
        steer_rx: &mut mpsc::UnboundedReceiver<Value>,
        follow_up_rx: &mut mpsc::UnboundedReceiver<Value>,
    ) -> Vec<Value> {
        let _running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending = Vec::new();
        while let Ok(msg) = steer_rx.try_recv() {
            pending.push(msg);
        }
        while let Ok(msg) = follow_up_rx.try_recv() {
            pending.push(msg);
        }
        if pending.is_empty() {
            steer_rx.close();
            follow_up_rx.close();
        }
        pending
    }

    pub fn end_turn(&self, chat_id: &str) {
        let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        running.remove(chat_id);
        self.deleted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(chat_id);
        self.approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, entry| entry.chat != chat_id);
        self.pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, entry| entry.request.chat != chat_id);
        let sub_prefix = format!("{chat_id}:");
        self.subagent_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| !k.starts_with(&sub_prefix));
    }

    /// Queues a steering user message into an already-running turn (Pi-style steering).
    /// Steering messages are checked between tool calls in a batch and skip remaining unexecuted calls.
    /// Returns `true` if the chat was running and accepted the steering message.
    pub fn steer(&self, chat_id: &str, message: Value) -> bool {
        let running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(turn) = running.get(chat_id) {
            turn.steer_tx.send(message).is_ok()
        } else {
            false
        }
    }

    /// Queues a follow-up user message that is drained ONLY after the current turn finishes
    /// its tool work (`reply.calls.is_empty()`).
    pub fn follow_up(&self, chat_id: &str, message: Value) -> bool {
        let running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(turn) = running.get(chat_id) {
            turn.follow_up_tx.send(message).is_ok()
        } else {
            false
        }
    }

    fn subagent_cancel_key(chat_id: &str, subagent_id: &str) -> String {
        format!("{chat_id}:{subagent_id}")
    }

    /// Registers a per-subagent cancel token and returns its receiver.
    pub fn register_subagent_cancel(&self, subagent_id: &str) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        self.subagent_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(subagent_id.to_string(), tx);
        rx
    }

    /// Registers a chat-scoped per-subagent cancel token (`"{chat_id}:{subagent_id}"`) so
    /// identical tool-call IDs across concurrent chats cannot collide.
    pub fn register_subagent_cancel_for_chat(
        &self,
        chat_id: &str,
        subagent_id: &str,
    ) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        self.subagent_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(Self::subagent_cancel_key(chat_id, subagent_id), tx);
        rx
    }

    /// Cancels an individual running sub-agent without stopping the parent turn.
    /// Checks exact key first, then falls back to a unique `"{chat_id}:{subagent_id}"` chat-scoped
    /// match when unambiguous (splitting on the first `:` so `::`-namespaced nested sub-agent IDs
    /// like `chat1:parent::child` cannot collide with a top-level `child`).
    pub fn cancel_subagent(&self, subagent_id: &str) -> bool {
        let guard = self.subagent_cancels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = guard.get(subagent_id) {
            return tx.send(true).is_ok();
        }
        let mut matches = guard
            .iter()
            .filter(|(key, _)| key.split_once(':').is_some_and(|(_, id)| id == subagent_id))
            .map(|(_, tx)| tx);
        let Some(first) = matches.next() else {
            return false;
        };
        if matches.next().is_some() {
            return false;
        }
        first.send(true).is_ok()
    }

    /// Cancels an individual running sub-agent scoped to `chat_id`.
    pub fn cancel_subagent_for_chat(&self, chat_id: &str, subagent_id: &str) -> bool {
        let key = Self::subagent_cancel_key(chat_id, subagent_id);
        if let Some(tx) = self
            .subagent_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            tx.send(true).is_ok()
        } else {
            false
        }
    }

    /// Cancels every active sub-agent registered under `chat_id` without stopping the parent turn.
    /// Returns the number of sub-agents signalled.
    pub fn cancel_all_subagents_for_chat(&self, chat_id: &str) -> usize {
        let prefix = format!("{chat_id}:");
        let guard = self.subagent_cancels.lock().unwrap_or_else(|e| e.into_inner());
        let mut cancelled = 0usize;
        for (key, tx) in guard.iter() {
            if key.starts_with(&prefix) && !*tx.borrow() && tx.send(true).is_ok() {
                cancelled += 1;
            }
        }
        cancelled
    }

    /// Cancels every currently active sub-agent across all sessions. Returns the count signalled.
    pub fn cancel_all_subagents(&self) -> usize {
        let guard = self.subagent_cancels.lock().unwrap_or_else(|e| e.into_inner());
        let mut cancelled = 0usize;
        for tx in guard.values() {
            if !*tx.borrow() && tx.send(true).is_ok() {
                cancelled += 1;
            }
        }
        cancelled
    }

    /// Unregisters a completed/cancelled sub-agent cancel token.
    pub fn unregister_subagent_cancel(&self, subagent_id: &str) {
        self.subagent_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(subagent_id);
    }

    /// Unregisters a completed/cancelled chat-scoped sub-agent cancel token.
    pub fn unregister_subagent_cancel_for_chat(&self, chat_id: &str, subagent_id: &str) {
        let key = Self::subagent_cancel_key(chat_id, subagent_id);
        self.subagent_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }

    pub fn stop(&self, chat: &str) {
        if let Some(turn) = self
            .running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat)
        {
            let _ = turn.stop.send(true);
        }
    }

    pub fn stop_and_delete(&self, chat: &str) {
        let running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(turn) = running.get(chat) {
            self.deleted
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(chat.to_string());
            let _ = turn.stop.send(true);
        }
        drop(running);
        self.chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(chat);
        self.pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, entry| entry.request.chat != chat);
    }

    pub fn stop_project(&self, project: &str) {
        let running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        let mut deleted = self.deleted.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed_chats = Vec::new();
        for (chat, turn) in running.iter() {
            if turn.project == project {
                deleted.insert(chat.clone());
                removed_chats.push(chat.clone());
                let _ = turn.stop.send(true);
            }
        }
        drop(deleted);
        drop(running);
        if !removed_chats.is_empty() {
            let mut approvals = self
                .chat_approvals
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for chat in &removed_chats {
                approvals.remove(chat);
            }
            drop(approvals);
            self.pending_questions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|_, entry| !removed_chats.iter().any(|c| c == &entry.request.chat));
        }
    }

    pub fn stop_all(&self) {
        for turn in self.running.lock().unwrap_or_else(|e| e.into_inner()).values() {
            let _ = turn.stop.send(true);
        }
        self.pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.cancel_all_subagents();
    }

    pub fn is_deleted(&self, chat: &str) -> bool {
        self.deleted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(chat)
    }

    pub fn answer(&self, chat: &str, call: &str, allow: bool) {
        let _ = self.answer_checked(chat, call, allow);
    }

    /// Resolves a pending approval for `(chat, call)` and returns `true` if one was waiting.
    pub fn answer_checked(&self, chat: &str, call: &str, allow: bool) -> bool {
        if let Some(entry) = self
            .approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&format!("{chat}:{call}"))
        {
            let _ = entry.tx.send(allow);
            true
        } else {
            false
        }
    }

    /// Resolves a pending approval for `(chat, call)` and applies optional session-scoped
    /// allow overrides **only** if that exact approval was actually pending.
    pub fn answer_checked_with_overrides(
        &self,
        chat: &str,
        call: &str,
        allow: bool,
        allow_prefix: Option<String>,
        allow_tool: Option<String>,
        auto_allow_session: bool,
    ) -> bool {
        let Some(entry) = self
            .approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&format!("{chat}:{call}"))
        else {
            return false;
        };
        if allow && entry.call.name != crate::SANDBOX_RETRY_TOOL_NAME {
            if let Some(prefix) = allow_prefix {
                self.allow_command_prefix_for_chat(chat, prefix);
            }
            if let Some(tool) = allow_tool {
                self.allow_tool_for_chat(chat, tool);
            }
            if auto_allow_session {
                self.set_auto_allow_session_for_chat(chat, true);
            }
        }
        let _ = entry.tx.send(allow);
        true
    }

    /// Returns any tool calls currently awaiting interactive approval for `chat`.
    pub fn pending_approvals(&self, chat: &str) -> Vec<ToolCall> {
        self.approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|entry| entry.chat == chat)
            .map(|entry| entry.call.clone())
            .collect()
    }

    /// Resolves a pending `ask_user` interactive clarification request by `request_id` with a
    /// JSON response string. Returns `true` if a waiting request was found and notified.
    pub fn answer_user_question(&self, request_id: &str, response_json: String) -> bool {
        if let Some(entry) = self
            .pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(request_id)
        {
            let _ = entry.tx.send(response_json);
            true
        } else {
            false
        }
    }

    /// Dismisses/skips a pending `ask_user` clarification request by `request_id`.
    pub fn skip_user_question(&self, request_id: &str) -> bool {
        self.answer_user_question(request_id, r#"{"skipped":true}"#.to_string())
    }

    /// Returns all currently pending `ask_user` clarification requests for `chat`, ordered by `request_id`.
    pub fn pending_user_questions(&self, chat: &str) -> Vec<PendingUserQuestion> {
        let mut out: Vec<PendingUserQuestion> = self
            .pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|entry| entry.request.chat == chat)
            .map(|entry| entry.request.clone())
            .collect();
        out.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        out
    }

    /// Returns all currently pending `ask_user` clarification requests across all active chats.
    pub fn all_pending_user_questions(&self) -> Vec<PendingUserQuestion> {
        let mut out: Vec<PendingUserQuestion> = self
            .pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|entry| entry.request.clone())
            .collect();
        out.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        out
    }

    /// Emits [`HarnessEvent::UserQuestion`] and waits until answered via [`Self::answer_user_question`],
    /// skipped via [`Self::skip_user_question`], or cancelled via `stopped`. Always removes the
    /// pending entry and emits [`HarnessEvent::UserQuestionResolved`] via a drop guard.
    pub async fn wait_user_question(
        &self,
        sink: &dyn EventSink,
        chat: &str,
        questions: Vec<UserQuestionItem>,
        stopped: &mut watch::Receiver<bool>,
    ) -> String {
        if *stopped.borrow() {
            return r#"{"cancelled":true}"#.to_string();
        }
        static REQ_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = REQ_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let request_id = format!("ask-{chat}-{seq}");

        struct QuestionGuard<'a> {
            questions: &'a Mutex<HashMap<String, PendingQuestionEntry>>,
            sink: &'a dyn EventSink,
            chat: String,
            request_id: String,
        }
        impl Drop for QuestionGuard<'_> {
            fn drop(&mut self) {
                self.questions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&self.request_id);
                self.sink.emit(HarnessEvent::UserQuestionResolved {
                    chat: self.chat.clone(),
                    request_id: self.request_id.clone(),
                });
            }
        }

        let (tx, rx) = oneshot::channel();
        self.pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                request_id.clone(),
                PendingQuestionEntry {
                    request: PendingUserQuestion {
                        chat: chat.to_string(),
                        request_id: request_id.clone(),
                        questions: questions.clone(),
                    },
                    tx,
                },
            );
        let _guard = QuestionGuard {
            questions: &self.pending_questions,
            sink,
            chat: chat.to_string(),
            request_id: request_id.clone(),
        };
        sink.emit(HarnessEvent::UserQuestion {
            chat: chat.to_string(),
            request_id,
            questions,
        });
        tokio::select! {
            ans = rx => ans.unwrap_or_else(|_| r#"{"skipped":true}"#.to_string()),
            _ = crate::wait_cancelled(stopped) => r#"{"cancelled":true}"#.to_string(),
        }
    }

    /// Grants a chat-scoped `bash` command prefix override (e.g. `"cargo fmt"`, `"git add"`).
    /// Takes effect immediately for remaining calls in `chat` without leaking to other chats.
    pub fn allow_command_prefix_for_chat(&self, chat: &str, prefix: impl Into<String>) {
        let prefix = prefix.into().trim().to_string();
        if prefix.is_empty() {
            return;
        }
        let mut guard = self
            .chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(chat.to_string()).or_default();
        if !entry.prefixes.contains(&prefix) {
            entry.prefixes.push(prefix);
        }
    }

    /// Grants a chat-scoped override for a specific non-bash tool name (e.g. an MCP/custom tool).
    pub fn allow_tool_for_chat(&self, chat: &str, tool_name: impl Into<String>) {
        let name = tool_name.into().trim().to_string();
        if name.is_empty() || name == crate::SANDBOX_RETRY_TOOL_NAME {
            return;
        }
        let mut guard = self
            .chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(chat.to_string()).or_default();
        if !entry.tools.contains(&name) {
            entry.tools.push(name);
        }
    }

    /// Enables or disables immediate auto-allow strictly for `chat`.
    /// Hard safety deny rules in [`crate::ApprovalRules`] still apply.
    pub fn set_auto_allow_session_for_chat(&self, chat: &str, enabled: bool) {
        let mut guard = self
            .chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if enabled {
            guard.entry(chat.to_string()).or_default().auto_allow = true;
        } else if let Some(entry) = guard.get_mut(chat) {
            entry.auto_allow = false;
        }
    }

    pub fn is_auto_allow_session_for_chat(&self, chat: &str) -> bool {
        if *self.session_auto_allow.lock().unwrap_or_else(|e| e.into_inner()) {
            return true;
        }
        self.chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat)
            .is_some_and(|entry| entry.auto_allow)
    }

    pub fn session_allowed_prefixes_for_chat(&self, chat: &str) -> Vec<String> {
        let mut out = self
            .session_allow_prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(entry) = self
            .chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat)
        {
            for p in &entry.prefixes {
                if !out.contains(p) {
                    out.push(p.clone());
                }
            }
        }
        out
    }

    pub fn session_allowed_tools_for_chat(&self, chat: &str) -> Vec<String> {
        let mut out = self
            .session_allow_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(entry) = self
            .chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat)
        {
            for t in &entry.tools {
                if !out.contains(t) {
                    out.push(t.clone());
                }
            }
        }
        out
    }

    /// Clears chat-scoped command prefixes, tool overrides, and auto-allow for `chat`.
    pub fn clear_session_approvals_for_chat(&self, chat: &str) {
        self.chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(chat);
        self.pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, entry| entry.request.chat != chat);
    }

    /// Grants a session-scoped `bash` command prefix override (e.g. `"cargo fmt"`, `"git add"`).
    /// Takes effect immediately for remaining calls in the current turn and future turns.
    pub fn allow_command_prefix(&self, prefix: impl Into<String>) {
        let prefix = prefix.into().trim().to_string();
        if prefix.is_empty() {
            return;
        }
        let mut guard = self
            .session_allow_prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.contains(&prefix) {
            guard.push(prefix);
        }
    }

    /// Grants a session-scoped override for a specific non-bash tool name (e.g. an MCP/custom tool).
    pub fn allow_tool(&self, tool_name: impl Into<String>) {
        let name = tool_name.into().trim().to_string();
        if name.is_empty() || name == crate::SANDBOX_RETRY_TOOL_NAME {
            return;
        }
        let mut guard = self
            .session_allow_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.contains(&name) {
            guard.push(name);
        }
    }

    /// Enables or disables immediate session-wide auto-allow (e.g. when pressing `[a]` mid-turn).
    /// When disabling (`enabled == false`), also clears any per-chat `[a]` auto-allow flags so
    /// tightening approvals via `/approvals`, `/minimal off`, `/config edit`, or `/trust` takes
    /// effect immediately. Hard safety deny rules in [`crate::ApprovalRules`] still apply.
    pub fn set_auto_allow_session(&self, enabled: bool) {
        *self.session_auto_allow.lock().unwrap_or_else(|e| e.into_inner()) = enabled;
        if !enabled {
            let mut chats = self
                .chat_approvals
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for entry in chats.values_mut() {
                entry.auto_allow = false;
            }
        }
    }

    pub fn is_auto_allow_session(&self) -> bool {
        *self.session_auto_allow.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn session_allowed_prefixes(&self) -> Vec<String> {
        self.session_allow_prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn session_allowed_tools(&self) -> Vec<String> {
        self.session_allow_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Clears all session-scoped command prefixes, tool overrides, and session auto-allow
    /// (both global and per-chat).
    pub fn clear_session_approvals(&self) {
        self.chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.session_allow_prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.session_allow_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        *self.session_auto_allow.lock().unwrap_or_else(|e| e.into_inner()) = false;
    }

    /// Returns the shared session [`FileReadTracker`] for cross-turn stale-file detection.
    pub fn file_tracker(&self) -> Arc<FileReadTracker> {
        self.file_tracker.clone()
    }

    /// Returns the session-scoped [`BackgroundProcessManager`] shared across turns.
    pub fn background_processes(&self) -> Arc<BackgroundProcessManager> {
        self.background_processes.clone()
    }

    /// Registers a pending interactive tool approval request, emits [`HarnessEvent::Approval`],
    /// and waits until answered via [`SessionManager::answer`] / [`SessionManager::answer_checked_with_overrides`]
    /// or cancelled via `stopped`.
    pub async fn wait_approval(
        &self,
        sink: &dyn EventSink,
        chat: &str,
        call: &ToolCall,
        stopped: &mut watch::Receiver<bool>,
    ) -> bool {
        struct ApprovalGuard<'a> {
            approvals: &'a Mutex<HashMap<String, PendingApprovalEntry>>,
            key: String,
        }
        impl Drop for ApprovalGuard<'_> {
            fn drop(&mut self) {
                self.approvals
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&self.key);
            }
        }

        if *stopped.borrow() {
            return false;
        }
        let (answer, answered) = oneshot::channel();
        let key = format!("{chat}:{}", call.id);
        self.approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
            key.clone(),
            PendingApprovalEntry {
                chat: chat.to_string(),
                call: call.clone(),
                tx: answer,
            },
        );
        let _guard = ApprovalGuard {
            approvals: &self.approvals,
            key,
        };
        sink.emit(HarnessEvent::Approval {
            chat: chat.to_string(),
            call: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        });
        tokio::select! {
            answer = answered => answer.unwrap_or(false),
            _ = stopped.wait_for(|s| *s) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestNoopSink;
    impl EventSink for TestNoopSink {
        fn emit(&self, _event: HarnessEvent) {}
    }

    #[tokio::test]
    async fn session_approval_overrides_are_isolated_per_chat() {
        let mgr = Arc::new(SessionManager::new());
        let call = ToolCall {
            id: "c1".into(),
            name: "bash".into(),
            arguments: r#"{"command":"cargo fmt"}"#.into(),
        };
        let (_stop_tx, mut stop_rx) = watch::channel(false);

        let mgr_wait = mgr.clone();
        let call_wait = call.clone();
        let waiter = tokio::spawn(async move {
            mgr_wait
                .wait_approval(&TestNoopSink, "chat-a", &call_wait, &mut stop_rx)
                .await
        });
        while mgr.pending_approvals("chat-a").is_empty() {
            tokio::task::yield_now().await;
        }
        assert!(mgr.answer_checked_with_overrides(
            "chat-a",
            "c1",
            true,
            Some("cargo fmt".into()),
            Some("mcp:demo".into()),
            true,
        ));
        assert!(waiter.await.unwrap());

        assert!(mgr.is_auto_allow_session_for_chat("chat-a"));
        assert_eq!(mgr.session_allowed_prefixes_for_chat("chat-a"), vec!["cargo fmt"]);
        assert_eq!(mgr.session_allowed_tools_for_chat("chat-a"), vec!["mcp:demo"]);

        // Chat B must never inherit Chat A's `[a]` / `[p]` overrides.
        assert!(!mgr.is_auto_allow_session_for_chat("chat-b"));
        assert!(mgr.session_allowed_prefixes_for_chat("chat-b").is_empty());
        assert!(mgr.session_allowed_tools_for_chat("chat-b").is_empty());

        mgr.clear_session_approvals_for_chat("chat-a");
        assert!(!mgr.is_auto_allow_session_for_chat("chat-a"));
        assert!(mgr.session_allowed_prefixes_for_chat("chat-a").is_empty());
    }

    #[test]
    fn stop_all_cancels_registered_subagents() {
        let mgr = SessionManager::new();
        let rx_chat = mgr.register_subagent_cancel_for_chat("chat-1", "review_1");
        let rx_global = mgr.register_subagent_cancel("oracle_1");
        assert!(!*rx_chat.borrow());
        assert!(!*rx_global.borrow());

        mgr.stop_all();
        assert!(*rx_chat.borrow(), "stop_all must cancel chat-scoped sub-agents");
        assert!(*rx_global.borrow(), "stop_all must cancel global sub-agents");
    }
}

