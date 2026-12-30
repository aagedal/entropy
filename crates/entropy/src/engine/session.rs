//! Active turn registry, cancellation, mid-turn steering/follow-ups, and tool approval state.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::bail;
use serde_json::Value;
use tokio::sync::{Notify, Semaphore, mpsc, oneshot, watch};

use crate::tools::{BackgroundProcessManager, FileReadTracker, SwarmBoard};
use super::{EventSink, HarnessEvent, PendingUserQuestion, ToolCall, UserQuestionItem};

/// Lifecycle state of an asynchronous background sub-agent spawned in swarm mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundSubagentStatus {
    Running,
    Done,
    Cancelled,
}

impl BackgroundSubagentStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Done => "done",
            Self::Cancelled => "cancelled",
        }
    }
}

struct BackgroundSubagentEntry {
    id: String,
    chat_id: String,
    role: String,
    mode: String,
    started_at: Instant,
    status: BackgroundSubagentStatus,
    output: Option<String>,
    delivered: bool,
    steer_tx: mpsc::UnboundedSender<String>,
    cancel_tx: watch::Sender<bool>,
}

/// Maximum completed background sub-agent entries retained per chat so `status`-only polling
/// cannot accumulate unbounded outputs in RAM.
const MAX_RETAINED_DONE_BG_SUBAGENTS_PER_CHAT: usize = 32;

/// Manages asynchronous background sub-agents spawned via `subagent(background: true)` so a
/// coordinator can poll `status`, `wait` (`any`/`all`/`<id>`), `steer` mid-flight, or `cancel`.
#[derive(Default)]
pub struct BackgroundSubagentManager {
    entries: Mutex<HashMap<String, BackgroundSubagentEntry>>,
    semaphores: Mutex<HashMap<String, (usize, Arc<Semaphore>)>>,
    notify: Arc<Notify>,
    seq: AtomicU64,
}

impl BackgroundSubagentManager {
    pub fn new() -> Self {
        Self::default()
    }

    fn key(chat_id: &str, id: &str) -> String {
        format!("{chat_id}:{id}")
    }

    /// Registers a new background sub-agent and returns `(id, steer_rx, cancel_rx)`.
    pub fn register(
        &self,
        chat_id: &str,
        role: &str,
        mode: &str,
    ) -> (
        String,
        mpsc::UnboundedReceiver<String>,
        watch::Receiver<bool>,
    ) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("bg-{seq}");
        let (steer_tx, steer_rx) = mpsc::unbounded_channel();
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(
            Self::key(chat_id, &id),
            BackgroundSubagentEntry {
                id: id.clone(),
                chat_id: chat_id.to_string(),
                role: role.to_string(),
                mode: mode.to_string(),
                started_at: Instant::now(),
                status: BackgroundSubagentStatus::Running,
                output: None,
                delivered: false,
                steer_tx,
                cancel_tx,
            },
        );
        (id, steer_rx, cancel_rx)
    }

    /// Returns a per-chat concurrency semaphore sized to `max_concurrency` (rebuilt if the
    /// configured limit changes).
    pub(crate) fn concurrency_semaphore(&self, chat_id: &str, max_concurrency: usize) -> Arc<Semaphore> {
        let limit = max_concurrency.max(1);
        let mut guard = self.semaphores.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cur_limit, sem)) = guard.get(chat_id)
            && *cur_limit == limit
        {
            return Arc::clone(sem);
        }
        let sem = Arc::new(Semaphore::new(limit));
        guard.insert(chat_id.to_string(), (limit, Arc::clone(&sem)));
        sem
    }

    /// Returns the number of currently running background sub-agents for `chat_id`.
    pub(crate) fn running_count_for_chat(&self, chat_id: &str) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .values()
            .filter(|e| e.chat_id == chat_id && e.status == BackgroundSubagentStatus::Running)
            .count()
    }

    /// Marks a background sub-agent completed/cancelled and wakes any `wait` calls.
    pub fn finish(&self, chat_id: &str, id: &str, output: String, cancelled: bool) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let finished_key = Self::key(chat_id, id);
        if let Some(entry) = guard.get_mut(&finished_key) {
            entry.status = if cancelled {
                BackgroundSubagentStatus::Cancelled
            } else {
                BackgroundSubagentStatus::Done
            };
            entry.output = Some(output);
        }
        // Evict oldest completed entries for this chat if past the retention cap so unwaited
        // `status`-only background workers cannot accumulate unbounded outputs in RAM.
        // Always evict already-delivered entries before undelivered ones, and never evict the
        // just-finished worker ahead of other candidates.
        let mut completed: Vec<(bool, bool, Instant, String)> = guard
            .iter()
            .filter(|(_, e)| {
                e.chat_id == chat_id && e.status != BackgroundSubagentStatus::Running
            })
            .map(|(k, e)| (!e.delivered, k == &finished_key, e.started_at, k.clone()))
            .collect();
        if completed.len() > MAX_RETAINED_DONE_BG_SUBAGENTS_PER_CHAT {
            completed.sort_by_key(|(undelivered, is_just_finished, t, _)| {
                (*undelivered, *is_just_finished, *t)
            });
            let excess = completed.len() - MAX_RETAINED_DONE_BG_SUBAGENTS_PER_CHAT;
            for (_, _, _, key) in completed.into_iter().take(excess) {
                guard.remove(&key);
            }
        }
        drop(guard);
        self.notify.notify_waiters();
    }

    /// Queues a mid-flight steering message for a running background sub-agent.
    pub fn steer(&self, chat_id: &str, id: &str, message: String) -> Result<String, String> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.get(&Self::key(chat_id, id)) else {
            return Err(format!("Error: unknown background sub-agent `{id}`."));
        };
        if entry.status != BackgroundSubagentStatus::Running {
            return Err(format!(
                "Error: background sub-agent `{id}` is already {} and cannot be steered.",
                entry.status.label()
            ));
        }
        entry
            .steer_tx
            .send(message)
            .map_err(|_| format!("Error: background sub-agent `{id}` is no longer accepting steers."))?;
        Ok(format!(
            "Queued mid-flight steer for background sub-agent `{id}` ({}).",
            entry.role
        ))
    }

    /// Atomically drains any pending non-empty coordinator steers under the `entries` lock.
    /// If none are queued, closes `steer_rx` under the lock so no concurrent `steer()` call can
    /// return `Ok("Queued mid-flight steer...")` after the worker decides to exit.
    pub(crate) fn try_close_or_drain_steers(
        &self,
        steer_rx: &mut mpsc::UnboundedReceiver<String>,
    ) -> Vec<String> {
        let _guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending = Vec::new();
        while let Ok(msg) = steer_rx.try_recv() {
            let s = msg.trim();
            if !s.is_empty() {
                pending.push(s.to_string());
            }
        }
        if pending.is_empty() {
            steer_rx.close();
        }
        pending
    }

    /// Closes `steer_rx` under the `entries` lock and drains any non-empty steers that were
    /// already acknowledged before closing (used when entering synthesis).
    pub(crate) fn close_and_drain_steers(
        &self,
        steer_rx: &mut mpsc::UnboundedReceiver<String>,
    ) -> Vec<String> {
        let _guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        steer_rx.close();
        let mut pending = Vec::new();
        while let Ok(msg) = steer_rx.try_recv() {
            let s = msg.trim();
            if !s.is_empty() {
                pending.push(s.to_string());
            }
        }
        pending
    }

    /// Closes `steer_rx` under the `entries` lock without draining (used when committing to
    /// immediate exit/teardown where no further steers will be processed).
    pub(crate) fn close_steers(&self, steer_rx: &mut mpsc::UnboundedReceiver<String>) {
        let _guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        steer_rx.close();
    }

    /// Cancels a running background sub-agent.
    pub fn cancel(&self, chat_id: &str, id: &str) -> Result<String, String> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.get(&Self::key(chat_id, id)) else {
            return Err(format!("Error: unknown background sub-agent `{id}`."));
        };
        if entry.status != BackgroundSubagentStatus::Running {
            return Ok(format!(
                "Background sub-agent `{id}` is already {}.",
                entry.status.label()
            ));
        }
        let _ = entry.cancel_tx.send(true);
        Ok(format!("Cancelled background sub-agent `{id}`."))
    }

    /// Cancels a running background sub-agent scoped to `chat_id`, returning `true` when a live
    /// running worker was signalled.
    pub fn cancel_running_for_chat(&self, chat_id: &str, id: &str) -> bool {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.get(&Self::key(chat_id, id)) else {
            return false;
        };
        entry.status == BackgroundSubagentStatus::Running
            && !*entry.cancel_tx.borrow()
            && entry.cancel_tx.send(true).is_ok()
    }

    /// Cancels a running background sub-agent by bare ID when unambiguously unique across chats.
    pub fn cancel_by_id(&self, id: &str) -> bool {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut matches = guard.values().filter(|entry| {
            entry.id == id
                && entry.status == BackgroundSubagentStatus::Running
                && !*entry.cancel_tx.borrow()
        });
        let Some(first) = matches.next() else {
            return false;
        };
        if matches.next().is_some() {
            return false;
        }
        first.cancel_tx.send(true).is_ok()
    }

    /// Returns the IDs of all still-running background sub-agents belonging to `chat_id`.
    pub fn running_ids_for_chat(&self, chat_id: &str) -> Vec<String> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .values()
            .filter(|e| e.chat_id == chat_id && e.status == BackgroundSubagentStatus::Running)
            .map(|e| e.id.clone())
            .collect()
    }

    pub fn cancel_for_chat(&self, chat_id: &str) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut count = 0usize;
        for entry in guard.values() {
            if entry.chat_id == chat_id
                && entry.status == BackgroundSubagentStatus::Running
                && !*entry.cancel_tx.borrow()
                && entry.cancel_tx.send(true).is_ok()
            {
                count += 1;
            }
        }
        count
    }

    /// Cancels and removes all background sub-agent entries belonging to a deleted chat.
    pub fn cancel_and_prune_for_chat(&self, chat_id: &str) -> usize {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut count = 0usize;
        guard.retain(|_, entry| {
            if entry.chat_id == chat_id {
                if entry.status == BackgroundSubagentStatus::Running
                    && entry.cancel_tx.send(true).is_ok()
                {
                    count += 1;
                }
                false
            } else {
                true
            }
        });
        drop(guard);
        self.semaphores
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(chat_id);
        self.notify.notify_waiters();
        count
    }

    /// Prunes already-delivered entries for `chat_id` once no background sub-agents remain running
    /// so long-running sessions do not accumulate unbounded sub-agent outputs in RAM.
    pub fn prune_delivered_if_idle(&self, chat_id: &str) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let any_running = guard
            .values()
            .any(|e| e.chat_id == chat_id && e.status == BackgroundSubagentStatus::Running);
        if !any_running {
            guard.retain(|_, e| !(e.chat_id == chat_id && e.delivered));
        }
    }

    pub fn cancel_all(&self) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut count = 0usize;
        for entry in guard.values() {
            if entry.status == BackgroundSubagentStatus::Running
                && entry.cancel_tx.send(true).is_ok()
            {
                count += 1;
            }
        }
        count
    }

    /// Formats a status overview for one or all background sub-agents in `chat_id`.
    pub fn status_report(&self, chat_id: &str, id: Option<&str>) -> String {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(target) = id.map(str::trim).filter(|s| !s.is_empty()) {
            let Some(e) = guard.get(&Self::key(chat_id, target)) else {
                return format!("Error: unknown background sub-agent `{target}`.");
            };
            let elapsed = e.started_at.elapsed().as_secs();
            let mut out = format!(
                "Sub-agent `{}` (role={}, mode={}, status={}, elapsed={}s)",
                e.id,
                e.role,
                e.mode,
                e.status.label(),
                elapsed
            );
            if let Some(body) = &e.output {
                out.push_str("\n\n");
                out.push_str(body);
            }
            return out;
        }
        let mut rows: Vec<&BackgroundSubagentEntry> = guard
            .values()
            .filter(|e| e.chat_id == chat_id)
            .collect();
        if rows.is_empty() {
            return "No background sub-agents in this session.".into();
        }
        rows.sort_by(|a, b| a.id.cmp(&b.id));
        let mut out = format!("Background sub-agents ({}):\n", rows.len());
        for e in rows {
            out.push_str(&format!(
                "- `{}` [{}] role={} mode={} elapsed={}s{}\n",
                e.id,
                e.status.label(),
                e.role,
                e.mode,
                e.started_at.elapsed().as_secs(),
                if e.delivered { " (collected)" } else { "" }
            ));
        }
        out.trim_end().to_string()
    }

    /// Waits for a specific background sub-agent, `"any"` (first finished), or `"all"`.
    pub async fn wait(
        &self,
        chat_id: &str,
        target: Option<&str>,
        timeout: Duration,
        mut cancel: watch::Receiver<bool>,
    ) -> String {
        let mode = target
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("any");
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            // Pin and register the waiter BEFORE locking `self.entries` so a `finish()` ->
            // `notify_waiters()` call racing between lock release and `select!` is never lost.
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
                if mode.eq_ignore_ascii_case("any") {
                    let mut ready: Vec<&mut BackgroundSubagentEntry> = guard
                        .values_mut()
                        .filter(|e| {
                            e.chat_id == chat_id
                                && e.status != BackgroundSubagentStatus::Running
                                && !e.delivered
                        })
                        .collect();
                    if !ready.is_empty() {
                        ready.sort_by(|a, b| a.id.cmp(&b.id));
                        let mut parts = Vec::with_capacity(ready.len());
                        for e in ready {
                            e.delivered = true;
                            parts.push(format!(
                                "[Sub-agent `{}` ({}, {})]\n{}",
                                e.id,
                                e.role,
                                e.status.label(),
                                e.output.as_deref().unwrap_or("(no output)")
                            ));
                        }
                        return parts.join("\n\n---\n\n");
                    }
                    let any_running = guard.values().any(|e| {
                        e.chat_id == chat_id && e.status == BackgroundSubagentStatus::Running
                    });
                    if !any_running {
                        return "No running or uncollected background sub-agents.".into();
                    }
                } else if mode.eq_ignore_ascii_case("all") {
                    let has_any = guard.values().any(|e| e.chat_id == chat_id);
                    if !has_any {
                        return "No background sub-agents in this session.".into();
                    }
                    let still_running = guard.values().any(|e| {
                        e.chat_id == chat_id && e.status == BackgroundSubagentStatus::Running
                    });
                    if !still_running {
                        let mut items: Vec<&mut BackgroundSubagentEntry> = guard
                            .values_mut()
                            .filter(|e| e.chat_id == chat_id && !e.delivered)
                            .collect();
                        if items.is_empty() {
                            return "All background sub-agents were already collected.".into();
                        }
                        items.sort_by(|a, b| a.id.cmp(&b.id));
                        let mut parts = Vec::with_capacity(items.len());
                        for e in items {
                            e.delivered = true;
                            parts.push(format!(
                                "[Sub-agent `{}` ({}, {})]\n{}",
                                e.id,
                                e.role,
                                e.status.label(),
                                e.output.as_deref().unwrap_or("(no output)")
                            ));
                        }
                        return parts.join("\n\n---\n\n");
                    }
                } else {
                    let Some(e) = guard.get_mut(&Self::key(chat_id, mode)) else {
                        return format!("Error: unknown background sub-agent `{mode}`.");
                    };
                    if e.status != BackgroundSubagentStatus::Running {
                        e.delivered = true;
                        return format!(
                            "[Sub-agent `{}` ({}, {})]\n{}",
                            e.id,
                            e.role,
                            e.status.label(),
                            e.output.as_deref().unwrap_or("(no output)")
                        );
                    }
                }
            }
            tokio::select! {
                biased;
                _ = crate::wait_cancelled(&mut cancel) => {
                    return "Stopped by user.".into();
                }
                _ = tokio::time::sleep_until(deadline) => {
                    return format!(
                        "Timed out waiting after {}s.\n{}",
                        timeout.as_secs(),
                        self.status_report(chat_id, None)
                    );
                }
                _ = notified => {}
            }
        }
    }
}

struct RunningTurn {
    project: String,
    started_at: Instant,
    stop: watch::Sender<bool>,
    steer_tx: mpsc::UnboundedSender<Value>,
    follow_up_tx: mpsc::UnboundedSender<Value>,
    /// Set by [`SessionManager::discard_queued_follow_ups`]: queued follow-ups still waiting in the
    /// channel are dropped instead of being appended to the chat when the turn winds down.
    discard_follow_ups: bool,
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
    chat_projects: Mutex<HashMap<String, String>>,
    deleted: Mutex<HashSet<String>>,
    approvals: Mutex<HashMap<String, PendingApprovalEntry>>,
    pending_questions: Mutex<HashMap<String, PendingQuestionEntry>>,
    subagent_cancels: Mutex<HashMap<String, watch::Sender<bool>>>,
    chat_approvals: Mutex<HashMap<String, ChatApprovalOverrides>>,
    session_allow_prefixes: Mutex<Vec<String>>,
    session_allow_tools: Mutex<Vec<String>>,
    session_auto_allow: Mutex<bool>,
    file_tracker: Arc<FileReadTracker>,
    chat_file_trackers: Mutex<HashMap<String, Arc<FileReadTracker>>>,
    background_processes: Arc<BackgroundProcessManager>,
    swarm_board: Arc<SwarmBoard>,
    background_subagents: Arc<BackgroundSubagentManager>,
}

impl SessionManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the shared session coordination board (`SwarmBoard`).
    pub fn swarm_board(&self) -> Arc<SwarmBoard> {
        Arc::clone(&self.swarm_board)
    }

    /// Returns the shared background sub-agent lifecycle manager.
    pub fn background_subagents(&self) -> Arc<BackgroundSubagentManager> {
        Arc::clone(&self.background_subagents)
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
                    discard_follow_ups: false,
                },
            );
            // Clear any prior tombstone atomically under the same `running -> deleted` lock order
            // used by `stop_and_delete` / `stop_project` so a concurrent delete can't be erased.
            self.deleted
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(chat_id);
            self.chat_projects
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(chat_id.to_string(), project_id.to_string());
        }
        Ok((stop_rx, steer_rx, follow_up_rx))
    }

    /// Atomically checks for any late `steer` / `follow_up` messages under the `running` lock.
    /// If none are queued, closes both receivers under the lock so no concurrent `steer()` or
    /// `follow_up()` call can return `true` after the turn decides to exit.
    /// Follow-ups withdrawn via [`Self::discard_queued_follow_ups`] are drained and dropped.
    pub(crate) fn try_finish_or_drain(
        &self,
        chat_id: &str,
        steer_rx: &mut mpsc::UnboundedReceiver<Value>,
        follow_up_rx: &mut mpsc::UnboundedReceiver<Value>,
    ) -> Vec<Value> {
        let running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        let discard_follow_ups = running
            .get(chat_id)
            .is_some_and(|turn| turn.discard_follow_ups);
        let mut pending = Vec::new();
        while let Ok(msg) = steer_rx.try_recv() {
            pending.push(msg);
        }
        while let Ok(msg) = follow_up_rx.try_recv() {
            if !discard_follow_ups {
                pending.push(msg);
            }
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
        let live_bg_ids = self.background_subagents.running_ids_for_chat(chat_id);
        self.subagent_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| {
                let Some(sub_id) = k.strip_prefix(&sub_prefix) else {
                    return true;
                };
                // Retain cancel handles belonging to still-running background sub-agents (and
                // their `::`-namespaced nested children) so they remain individually cancellable
                // after the parent turn finishes.
                live_bg_ids.iter().any(|bg_id| {
                    sub_id == bg_id
                        || sub_id
                            .strip_prefix(bg_id.as_str())
                            .is_some_and(|rest| rest.starts_with("::"))
                })
            });
        self.background_subagents.prune_delivered_if_idle(chat_id);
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

    /// Withdraws every follow-up still queued for the running turn on `chat_id`: from now on the
    /// turn drops (instead of appending) any follow-up it has not consumed yet. Used by the TUI's
    /// "send now" action, which re-sends those follow-ups merged into a single new message once
    /// the stopped turn has finished. Returns `false` when no turn is running for `chat_id`.
    pub fn discard_queued_follow_ups(&self, chat_id: &str) -> bool {
        let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(turn) = running.get_mut(chat_id) {
            turn.discard_follow_ups = true;
            true
        } else {
            false
        }
    }

    /// Whether queued follow-ups for the running turn on `chat_id` were withdrawn.
    pub(crate) fn follow_ups_discarded(&self, chat_id: &str) -> bool {
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat_id)
            .is_some_and(|turn| turn.discard_follow_ups)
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
        if let Some(first) = matches.next() {
            if matches.next().is_some() {
                return false;
            }
            return first.send(true).is_ok();
        }
        drop(guard);
        self.background_subagents.cancel_by_id(subagent_id)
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
            return tx.send(true).is_ok();
        }
        self.background_subagents
            .cancel_running_for_chat(chat_id, subagent_id)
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
        drop(guard);
        cancelled + self.background_subagents.cancel_for_chat(chat_id)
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
        drop(guard);
        cancelled + self.background_subagents.cancel_all()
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
        self.background_subagents.cancel_for_chat(chat);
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
        self.chat_projects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(chat);
        self.chat_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(chat);
        self.clear_file_tracker_for_chat(chat);
        self.pending_questions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, entry| entry.request.chat != chat);
        self.cancel_all_subagents_for_chat(chat);
        self.background_subagents.cancel_and_prune_for_chat(chat);
        self.swarm_board.clear(chat);
    }

    pub fn stop_project(&self, project: &str) {
        let mut removed_chats: HashSet<String> = HashSet::new();
        {
            let running = self.running.lock().unwrap_or_else(|e| e.into_inner());
            let mut deleted = self.deleted.lock().unwrap_or_else(|e| e.into_inner());
            for (chat, turn) in running.iter() {
                if turn.project == project {
                    deleted.insert(chat.clone());
                    removed_chats.insert(chat.clone());
                    let _ = turn.stop.send(true);
                }
            }
            // Also include idle chats previously registered under `project` so still-running
            // background sub-agents, approvals, file trackers, and swarm boards are cleaned up.
            let mut chat_projects = self
                .chat_projects
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            chat_projects.retain(|chat, proj| {
                if proj == project {
                    deleted.insert(chat.clone());
                    removed_chats.insert(chat.clone());
                    false
                } else {
                    true
                }
            });
        }
        if !removed_chats.is_empty() {
            let mut approvals = self
                .chat_approvals
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for chat in &removed_chats {
                approvals.remove(chat);
            }
            drop(approvals);
            for chat in &removed_chats {
                self.clear_file_tracker_for_chat(chat);
            }
            self.pending_questions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|_, entry| !removed_chats.contains(&entry.request.chat));
            for chat in &removed_chats {
                self.cancel_all_subagents_for_chat(chat);
                self.background_subagents.cancel_and_prune_for_chat(chat);
                self.swarm_board.clear(chat);
            }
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
            biased;
            _ = crate::wait_cancelled(stopped) => r#"{"cancelled":true}"#.to_string(),
            ans = rx => ans.unwrap_or_else(|_| {
                if *stopped.borrow() {
                    r#"{"cancelled":true}"#.to_string()
                } else {
                    r#"{"skipped":true}"#.to_string()
                }
            }),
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

    /// Returns the shared unscoped [`FileReadTracker`] for single-session callers.
    ///
    /// Multi-thread frontends should prefer [`Self::file_tracker_for_chat`] so stale-edit stamps,
    /// read-range deduplication, and lazily-loaded instructions stay isolated per chat.
    pub fn file_tracker(&self) -> Arc<FileReadTracker> {
        self.file_tracker.clone()
    }

    /// Returns (creating lazily if absent) the chat-scoped [`FileReadTracker`] for `chat_id`.
    pub fn file_tracker_for_chat(&self, chat_id: &str) -> Arc<FileReadTracker> {
        let mut guard = self
            .chat_file_trackers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard
            .entry(chat_id.to_string())
            .or_insert_with(|| Arc::new(FileReadTracker::new()))
            .clone()
    }

    /// Clears and removes the chat-scoped [`FileReadTracker`] for `chat_id` without affecting
    /// other chats.
    pub fn clear_file_tracker_for_chat(&self, chat_id: &str) {
        let removed = self
            .chat_file_trackers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(chat_id);
        if let Some(tracker) = removed {
            tracker.clear();
        }
    }

    /// Clears cached read ranges and lazily-loaded subdirectory instructions for `chat_id` while
    /// preserving content freshness stamps (call after compaction).
    pub fn clear_file_tracker_caches_for_chat(&self, chat_id: &str) {
        let tracker = self
            .chat_file_trackers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat_id)
            .cloned();
        if let Some(tracker) = tracker {
            tracker.clear_read_ranges();
            tracker.clear_loaded_instructions();
        }
    }

    /// Clears the unscoped [`FileReadTracker`] and removes/clears every per-chat tracker
    /// (e.g. on workspace switch).
    pub fn clear_all_file_trackers(&self) {
        self.file_tracker.clear();
        let drained: Vec<Arc<FileReadTracker>> = self
            .chat_file_trackers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, t)| t)
            .collect();
        for tracker in drained {
            tracker.clear();
        }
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

    #[tokio::test]
    async fn background_subagent_manager_steers_waits_and_cancels() {
        let mgr = SessionManager::new();
        let bg = mgr.background_subagents();
        let (id1, mut steer1, cancel1) = bg.register("c1", "explorer", "read_only");
        let (id2, _steer2, cancel2) = bg.register("c1", "builder", "worktree");

        let status = bg.status_report("c1", None);
        assert!(status.contains(&id1) && status.contains(&id2), "{status}");

        let steered = bg.steer("c1", &id1, "focus on auth.rs".into()).unwrap();
        assert!(steered.contains("Queued mid-flight steer"), "{steered}");
        assert_eq!(steer1.try_recv().unwrap(), "focus on auth.rs");

        let bg_clone = Arc::clone(&bg);
        let id1_clone = id1.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            bg_clone.finish("c1", &id1_clone, "Found auth bug".into(), false);
        });
        let (_tx, rx) = watch::channel(false);
        let any_out = bg
            .wait("c1", Some("any"), Duration::from_secs(2), rx.clone())
            .await;
        assert!(any_out.contains("Found auth bug"), "{any_out}");
        assert!(!*cancel1.borrow());

        let cancelled = bg.cancel("c1", &id2).unwrap();
        assert!(cancelled.contains("Cancelled"), "{cancelled}");
        assert!(*cancel2.borrow());
        bg.finish("c1", &id2, "Stopped by user.".into(), true);

        let all_out = bg.wait("c1", Some("all"), Duration::from_secs(1), rx).await;
        assert!(all_out.contains("Stopped by user."), "{all_out}");
    }

    #[test]
    fn file_trackers_are_isolated_per_chat_and_cleaned_up() {
        let mgr = SessionManager::new();
        let file = std::path::Path::new("/tmp/entropy-session-isolation-sample.rs");
        let tracker_a = mgr.file_tracker_for_chat("chat-a");
        let tracker_b = mgr.file_tracker_for_chat("chat-b");

        assert!(!Arc::ptr_eq(&tracker_a, &tracker_b));
        assert!(Arc::ptr_eq(&tracker_a, &mgr.file_tracker_for_chat("chat-a")));

        tracker_a.record(file, b"v1");
        tracker_b.record(file, b"v1");
        assert!(!tracker_a.is_fresh(file, b"v2"));
        assert!(!tracker_b.is_fresh(file, b"v2"));

        // Clearing caches for chat-a preserves freshness stamps on both chats.
        mgr.clear_file_tracker_caches_for_chat("chat-a");
        assert!(!tracker_a.is_fresh(file, b"v2"));
        assert!(!tracker_b.is_fresh(file, b"v2"));

        // Clearing chat-a clears its tracker and removes it without affecting chat-b.
        mgr.clear_file_tracker_for_chat("chat-a");
        assert!(tracker_a.is_empty());
        assert!(!tracker_b.is_empty());
        assert!(!tracker_b.is_fresh(file, b"v2"));

        // `stop_and_delete` drops and clears chat-b's tracker too.
        mgr.stop_and_delete("chat-b");
        assert!(tracker_b.is_empty());

        // `clear_all_file_trackers` clears both legacy unscoped and all per-chat trackers.
        mgr.file_tracker().record(file, b"legacy");
        let tracker_c = mgr.file_tracker_for_chat("chat-c");
        tracker_c.record(file, b"v3");
        mgr.clear_all_file_trackers();
        assert!(mgr.file_tracker().is_empty());
        assert!(tracker_c.is_empty());
    }

    #[tokio::test]
    async fn background_subagent_finish_evicts_delivered_entries_before_undelivered() {
        let mgr = BackgroundSubagentManager::new();
        // Start long-running worker bg-1 first (oldest started_at).
        let (id_long, _cancel_long, _steer_long) = mgr.register("chat-1", "research", "long");

        let (_cancel_tx, cancel_rx) = watch::channel(false);
        // Start, finish, and deliver 32 subsequent shorter workers while bg-1 is still running.
        for i in 0..MAX_RETAINED_DONE_BG_SUBAGENTS_PER_CHAT {
            let (id, _c, _s) = mgr.register("chat-1", "research", &format!("short-{i}"));
            mgr.finish("chat-1", &id, format!("out-{i}"), false);
            let waited = mgr
                .wait(
                    "chat-1",
                    Some(id.as_str()),
                    std::time::Duration::from_secs(1),
                    cancel_rx.clone(),
                )
                .await;
            assert!(waited.contains(&format!("out-{i}")), "{waited}");
        }

        // Now bg-1 finishes; it must NOT be evicted ahead of the 32 already-delivered entries!
        mgr.finish("chat-1", &id_long, "LONG_WORKER_RESULT".into(), false);
        let waited_long = mgr
            .wait(
                "chat-1",
                Some(id_long.as_str()),
                std::time::Duration::from_secs(1),
                cancel_rx,
            )
            .await;
        assert!(
            waited_long.contains("LONG_WORKER_RESULT"),
            "just-finished undelivered worker must not be evicted: {waited_long}"
        );
    }
}

