//! Saved conversations (`Chat`), compaction checkpoints, and branching (`fork`).
//!
//! `Chat.messages` always preserves the full user-visible transcript in OpenAI message format
//! (without the system prompt, which is built fresh per request). When context compaction runs,
//! a [`Compaction`] checkpoint is stored alongside the messages so the UI keeps the full history
//! while subsequent model requests start from the summary plus newer messages.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::checkpoint::TurnCheckpoint;
use crate::context::PruneState;
use crate::engine::ToolCall;
use crate::models::ExternalHarnessKind;
use crate::tools::ReplayPolicy;

/// Maximum number of per-turn file checkpoints persisted per chat.
const MAX_PERSISTED_CHECKPOINTS: usize = 50;

/// An unanswered assistant `tool_call` left behind when a process died or exited mid-turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DanglingToolCall {
    /// Index of the `role: "assistant"` message containing this tool call.
    pub assistant_index: usize,
    /// The tool call that lacks a matching `role: "tool"` result.
    pub call: ToolCall,
    /// `true` when this assistant turn is at the tail of the chat (no subsequent user/assistant
    /// message follows it), meaning `ReplayPolicy::Safe` calls can be replayed on resume.
    pub at_tail: bool,
}

/// Summary of crash-recovery reconciliation performed on a chat (and its sub-agents).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReconcileReport {
    /// Total synthetic interrupted `role: "tool"` receipts inserted.
    pub repaired_calls: usize,
    /// Subset of `repaired_calls` whose tool had [`ReplayPolicy::Unsafe`].
    pub interrupted_unsafe_calls: usize,
    /// Persisted child sub-agent chats stuck in `"running"` that were marked `"interrupted"`.
    pub orphaned_subagents: usize,
}

impl ReconcileReport {
    pub fn is_empty(&self) -> bool {
        self.repaired_calls == 0 && self.orphaned_subagents == 0
    }

    /// Subset of `repaired_calls` whose tool had [`ReplayPolicy::Safe`].
    pub fn interrupted_safe_calls(&self) -> usize {
        self.repaired_calls
            .saturating_sub(self.interrupted_unsafe_calls)
    }

    /// Formats a concise user-facing recovery summary when an interrupted turn was reconciled,
    /// including a `/continue` hint when an active `/goal` was interrupted.
    pub fn summary(&self, has_active_goal: bool) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mut parts = Vec::new();
        if self.repaired_calls > 0 {
            let noun = if self.repaired_calls == 1 {
                "tool call"
            } else {
                "tool calls"
            };
            if self.interrupted_unsafe_calls > 0 {
                parts.push(format!(
                    "{} interrupted {noun} settled ({} side-effecting)",
                    self.repaired_calls, self.interrupted_unsafe_calls
                ));
            } else {
                parts.push(format!("{} interrupted {noun} settled", self.repaired_calls));
            }
        }
        if self.orphaned_subagents > 0 {
            let noun = if self.orphaned_subagents == 1 {
                "sub-agent"
            } else {
                "sub-agents"
            };
            parts.push(format!("{} orphaned {noun} marked interrupted", self.orphaned_subagents));
        }
        if has_active_goal {
            Some(format!(
                "Recovered interrupted /goal run ({}) — run /continue to resume.",
                parts.join(", ")
            ))
        } else {
            Some(format!(
                "Recovered interrupted run ({}) — run /continue to resume.",
                parts.join(", ")
            ))
        }
    }
}

/// Formats the model-facing interrupted receipt for a dangling tool call based on its [`ReplayPolicy`].
pub fn interrupted_tool_receipt(name: &str, policy: ReplayPolicy) -> String {
    match policy {
        ReplayPolicy::Safe => format!(
            "Interrupted: this read-only `{name}` call did not complete before process termination. Re-run if still needed."
        ),
        ReplayPolicy::Unsafe => format!(
            "Interrupted: this `{name}` call was cut off by process termination and may have partially executed. Inspect workspace/system state before retrying."
        ),
    }
}

/// A saved conversation compaction checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compaction {
    /// Messages strictly before this index in [`Chat::messages`] are replaced by `summary`
    /// when building requests for the model.
    pub before_index: usize,
    /// Structured summary covering earlier turns.
    pub summary: String,
    /// Seconds since 1970 when compaction ran.
    pub created: u64,
    /// Cumulative sorted list of files read (and not modified) across compacted turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_files: Vec<String>,
    /// Cumulative sorted list of files written or edited across compacted turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified_files: Vec<String>,
    /// Snapshot of [`Chat::tasks`] captured when this compaction ran so `active[0]` remains
    /// byte-for-byte immutable across subsequent task updates (preserving prompt/KV caches).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tasks: Vec<TaskItem>,
    /// Verbatim (bounded) originating user request pinned across compactions so core constraints
    /// never drift or vanish in lossy summaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_user_prompt: Option<String>,
    /// Explicit user corrections and mid-session constraints extracted from compacted user turns
    /// (e.g. "don't use regex", "keep X unchanged") so local models never revert user overrides
    /// after compaction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub user_constraints: Vec<String>,
}

/// Status of one item in a session's shared task checklist.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    #[default]
    #[serde(alias = "todo", alias = "open")]
    Pending,
    #[serde(alias = "active", alias = "working")]
    InProgress,
    #[serde(alias = "completed", alias = "complete")]
    Done,
    #[serde(alias = "failed", alias = "stuck")]
    Blocked,
}

impl TaskStatus {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Pending => "[ ]",
            Self::InProgress => "[>]",
            Self::Done => "[x]",
            Self::Blocked => "[!]",
        }
    }

    pub fn acp_status(self) -> &'static str {
        match self {
            Self::Done => "completed",
            Self::InProgress => "in_progress",
            Self::Pending | Self::Blocked => "pending",
        }
    }
}

/// One step in a chat's structured task checklist (shared between agent & user and preserved
/// across conversation compaction).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskItem {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub status: TaskStatus,
}

/// Output format for full-session transcript exports (`/export`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Markdown,
    Json,
}

impl ExportFormat {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "md" | "markdown" => Some(Self::Markdown),
            "json" => Some(Self::Json),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Json => "json",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Markdown => "Markdown",
            Self::Json => "JSON",
        }
    }
}

/// Formats a Unix timestamp (seconds since 1970-01-01 UTC) as ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`.
fn format_unix_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    // Howard Hinnant's civil-from-days algorithm (proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Returns a Markdown code fence of at least 3 backticks that does not collide with `body`.
fn safe_markdown_fence(body: &str) -> String {
    let mut max_run = 0usize;
    let mut run = 0usize;
    for ch in body.chars() {
        if ch == '`' {
            run += 1;
            max_run = max_run.max(run);
        } else {
            run = 0;
        }
    }
    "`".repeat(max_run.max(2) + 1)
}

fn mask_json_value(val: &mut Value, masker: &crate::secrets::SecretMasker) {
    match val {
        Value::String(s) => {
            if let std::borrow::Cow::Owned(masked) = masker.mask(s) {
                *s = masked;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                mask_json_value(item, masker);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                mask_json_value(v, masker);
            }
        }
        _ => {}
    }
}

/// Formats a task checklist compactly for tool receipts, compaction summaries, and `/tasks`.
pub fn format_task_list(tasks: &[TaskItem]) -> String {
    if tasks.is_empty() {
        return "No active tasks.".into();
    }
    let done = tasks.iter().filter(|t| t.status == TaskStatus::Done).count();
    let mut out = format!("Tasks ({done}/{} done):\n", tasks.len());
    for (idx, item) in tasks.iter().enumerate() {
        let label = item.id.trim();
        let display_id = if label.is_empty() {
            (idx + 1).to_string()
        } else {
            label.to_string()
        };
        out.push_str(&format!(
            "{}. {} {}\n",
            display_id,
            item.status.symbol(),
            item.title
        ));
    }
    out.trim_end().to_string()
}

/// Metadata linking a persisted sub-agent transcript back to its parent chat and tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentMeta {
    pub parent_chat: String,
    pub call_id: String,
    pub role: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_context_tokens: Option<u64>,
}

/// Remote session metadata persisted on a [`Chat`] when turns were run through an external CLI
/// harness (ACP, Claude Code CLI, or Codex CLI), allowing `/resume` to reattach to the harness's
/// native session/thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalSessionMeta {
    pub kind: ExternalHarnessKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    pub session_id: String,
}

/// One conversation with the agent about a project, as the model sees it (OpenAI messages,
/// without the system prompt, which is made fresh for each request).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chat {
    pub id: String,
    pub project: String,
    pub title: String,
    /// Seconds since 1970.
    pub created: u64,
    pub updated: u64,
    /// Parent chat id when forked from an earlier chat (Pi-style branching).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    /// Message index in the parent chat where this branch diverged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_at: Option<usize>,
    /// When set, this chat is a persisted read-only sub-agent transcript linked to a parent chat.
    /// Serialized even when `None` (`"subagent":null`, placed before `"messages"`) so the 8 KiB
    /// header prefix fast-path identifies top-level chats without scanning multi-MB transcripts.
    #[serde(default)]
    pub subagent: Option<SubagentMeta>,
    /// Optional external CLI harness session handle for resuming remote ACP/Claude/Codex sessions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_session: Option<ExternalSessionMeta>,
    /// Shared task checklist tracked via the `tasks` tool (persisted & preserved across compaction).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tasks: Vec<TaskItem>,
    /// Active autonomous `/goal` objective persisted with the session until verified complete or cleared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal: Option<String>,
    /// Cumulative estimated cloud USD cost across turns in this session (persisted across resumes).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub session_cost_usd: f64,
    /// Cumulative prompt tokens across turns in this session (persisted across resumes).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub session_prompt_tokens: u64,
    /// Cumulative completion tokens across turns in this session (persisted across resumes).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub session_completion_tokens: u64,
    pub messages: Vec<Value>,
    /// Latest compaction checkpoint, if this chat was compacted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<Compaction>,
    /// In-thread `/clear` boundary: messages strictly before this index are kept in the
    /// transcript for scrollback, but omitted from model requests (non-destructive context reset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_before_index: Option<usize>,
    /// Persistent Stage 1 pruning epoch state so KV-cache prefixes stay stable across turns.
    #[serde(default, skip_serializing_if = "PruneState::is_empty")]
    pub prune_state: PruneState,
    /// Step-0 system prompt frozen at the start of the active KV-cache epoch so mid-session
    /// mode/tool toggles emit append-only deltas instead of invalidating the cached prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_system_prompt: Option<String>,
    /// Most recent full system prompt already communicated to the model (either via
    /// `frozen_system_prompt` or via append-only `<runtime_update>` deltas).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_system_prompt: Option<String>,
    /// Model / tools / wire-system-prompt fingerprint of the last request prefix, used to warn
    /// before an in-session change forces a full reprocess (see [`crate::reprocess_notice`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_fingerprint: Option<crate::engine::PrefixFingerprint>,
    /// Whether the user archived this thread from the multi-thread overview.
    #[serde(default, skip_serializing_if = "is_false")]
    pub archived: bool,
    /// Pre-execution fingerprints for in-flight `write`/`edit`/`apply_patch` calls (keyed by
    /// tool-call id) so an interrupted call can be reconciled as applied / not applied. Cleared
    /// once the tool batch finishes or the interruption is reconciled.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub pending_edits: std::collections::BTreeMap<String, crate::edit_journal::PendingEdit>,
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_f64(v: &f64) -> bool {
    *v <= 0.0
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub updated: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_at: Option<usize>,
    #[serde(default)]
    pub message_count: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub archived: bool,
}

/// One ranked full-text search hit across a project's persisted sessions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatSearchHit {
    pub chat_id: String,
    pub title: String,
    pub updated: u64,
    pub message_count: usize,
    pub match_count: usize,
    /// Origin of the highest-ranked excerpt (`"title"`, `"summary"`, `"user"`, `"assistant"`, `"tool"`).
    pub role: String,
    /// Compact centered excerpt around the matched query text.
    pub snippet: String,
}

/// Filesystem store for chats under `<data_dir>/chats/<project>/<id>.json`.
#[derive(Debug, Clone)]
pub struct ChatStore {
    root: PathBuf,
}

impl ChatStore {
    /// Creates a store rooted at `data_dir` (chats are stored in `data_dir/chats`).
    pub fn in_data_dir(data_dir: impl Into<PathBuf>) -> Self {
        Self { root: data_dir.into().join("chats") }
    }

    /// Creates a store whose chats live directly inside `chats_dir/<project>/`.
    pub fn at(chats_dir: impl Into<PathBuf>) -> Self {
        Self { root: chats_dir.into() }
    }

    /// Returns the filesystem root directory containing per-project chat folders.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Default standalone Entropy chat store under the platform application-data directory.
    pub fn default_store() -> anyhow::Result<Self> {
        let dirs = directories::ProjectDirs::from("me", "aagedal", "Entropy")
            .ok_or_else(|| anyhow::anyhow!("couldn't determine user data directory"))?;
        Ok(Self::in_data_dir(dirs.data_dir()))
    }

    fn folder(&self, project: &str) -> anyhow::Result<PathBuf> {
        anyhow::ensure!(valid_id(project), "bad project id");
        Ok(self.root.join(project))
    }

    /// Returns `true` if a persisted chat file exists on disk for `(project, id)`.
    pub fn exists(&self, project: &str, id: &str) -> bool {
        valid_id(id)
            && self
                .folder(project)
                .ok()
                .is_some_and(|dir| dir.join(format!("{id}.json")).is_file())
    }

    pub fn load(&self, project: &str, id: &str) -> anyhow::Result<Chat> {
        anyhow::ensure!(valid_id(id), "bad chat id");
        let path = self.folder(project)?.join(format!("{id}.json"));
        let bytes = std::fs::read(&path)
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    fn prepare_chat_for_save(&self, chat: &mut Chat) -> anyhow::Result<PathBuf> {
        anyhow::ensure!(valid_id(&chat.id), "bad chat id");
        let dir = self.folder(&chat.project)?;
        chat.updated = now();
        if chat.title == "New chat"
            && let Some(first) = chat
                .messages
                .iter()
                .find(|m| m["role"] == "user")
                .and_then(|m| user_message_title_source(&m["content"]))
        {
            chat.title = title(&first);
        }
        Ok(dir.join(format!("{}.json", chat.id)))
    }

    pub fn save(&self, chat: &mut Chat) -> anyhow::Result<()> {
        let path = self.prepare_chat_for_save(chat)?;
        let gate = chat_write_gate(&path);
        let my_seq = gate.reserve_seq();
        let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.deleted || my_seq < guard.last_seq {
            return Ok(());
        }
        guard.last_seq = my_seq;
        if let Some(archived) = guard.archived_override {
            chat.archived = archived;
        }
        guard.absorb_metrics(
            chat.session_prompt_tokens,
            chat.session_completion_tokens,
            chat.session_cost_usd,
        );
        chat.session_prompt_tokens = chat.session_prompt_tokens.max(guard.max_prompt_tokens);
        chat.session_completion_tokens = chat
            .session_completion_tokens
            .max(guard.max_completion_tokens);
        chat.session_cost_usd = chat.session_cost_usd.max(guard.max_cost_usd);
        write_private_json(&path, chat)?;
        Ok(())
    }

    /// Async variant of [`Self::save`] that updates `chat.updated` (and derives a title when
    /// still `"New chat"`) on the caller's `&mut Chat`, serializes directly into a single
    /// contiguous JSON buffer (avoiding an expensive deep clone of every `serde_json::Value`
    /// node), and offloads atomic temp-file write, `sync_all`, and rename onto Tokio's blocking
    /// pool so async worker threads are never stalled by `fsync`.
    ///
    /// Coordinates per-chat write ordering via a monotonic sequence counter so an older queued
    /// `save_async` task cannot clobber a newer save, a concurrent `update_session_metrics` flush,
    /// or a concurrent `delete`.
    pub async fn save_async(&self, chat: &mut Chat) -> anyhow::Result<()> {
        let path = self.prepare_chat_for_save(chat)?;
        let gate = chat_write_gate(&path);
        let my_seq = gate.reserve_seq();
        // Sync monotonic session metrics before serializing (no I/O under the lock) so
        // subsequent turns don't repeatedly re-parse and re-serialize the full transcript JSON.
        {
            let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.deleted {
                return Ok(());
            }
            if let Some(archived) = guard.archived_override {
                chat.archived = archived;
            }
            guard.absorb_metrics(
                chat.session_prompt_tokens,
                chat.session_completion_tokens,
                chat.session_cost_usd,
            );
            chat.session_prompt_tokens = chat.session_prompt_tokens.max(guard.max_prompt_tokens);
            chat.session_completion_tokens = chat
                .session_completion_tokens
                .max(guard.max_completion_tokens);
            chat.session_cost_usd = chat.session_cost_usd.max(guard.max_cost_usd);
        }
        let (snap_prompt, snap_completion, snap_cost, snap_archived) = (
            chat.session_prompt_tokens,
            chat.session_completion_tokens,
            chat.session_cost_usd,
            chat.archived,
        );
        let bytes = if tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
        {
            tokio::task::block_in_place(|| serialize_chat_bytes(chat))?
        } else {
            serialize_chat_bytes(chat)?
        };
        tokio::task::spawn_blocking(move || {
            let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.deleted || my_seq < guard.last_seq {
                return Ok(());
            }
            guard.last_seq = my_seq;
            guard.absorb_metrics(snap_prompt, snap_completion, snap_cost);
            // Fallback only for a genuine concurrent `update_session_metrics` or `set_archived`
            // race between serialization and acquiring the write lock above.
            let desired_archived = guard.archived_override;
            let need_archive_override =
                desired_archived.is_some_and(|want| want != snap_archived);
            let final_bytes = if need_archive_override
                || guard.max_prompt_tokens > snap_prompt
                || guard.max_completion_tokens > snap_completion
                || guard.max_cost_usd > snap_cost + f64::EPSILON
            {
                if let Ok(mut parsed) = serde_json::from_slice::<Chat>(&bytes) {
                    if let Some(want) = desired_archived {
                        parsed.archived = want;
                    }
                    parsed.session_prompt_tokens =
                        parsed.session_prompt_tokens.max(guard.max_prompt_tokens);
                    parsed.session_completion_tokens = parsed
                        .session_completion_tokens
                        .max(guard.max_completion_tokens);
                    parsed.session_cost_usd = parsed.session_cost_usd.max(guard.max_cost_usd);
                    serde_json::to_vec(&parsed).unwrap_or(bytes)
                } else {
                    bytes
                }
            } else {
                bytes
            };
            crate::fs_util::atomic_write_private(&path, &final_bytes).map_err(anyhow::Error::from)
        })
        .await
        .map_err(|e| anyhow::anyhow!("chat save task failed: {e}"))?
    }

    /// Atomically updates only the session token/cost metrics on an already-persisted chat file.
    ///
    /// Acquires the per-chat write lock and re-reads the latest on-disk chat before writing so
    /// a background metrics flush (e.g., on `TurnFinished`) can never race with and clobber
    /// messages written by a subsequent turn, `/clear`, `/rewind`, or `delete`.
    pub fn update_session_metrics(
        &self,
        project: &str,
        id: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        cost_usd: f64,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(valid_id(id), "bad chat id");
        let path = self.folder(project)?.join(format!("{id}.json"));
        let gate = chat_write_gate(&path);
        let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.deleted {
            return Ok(());
        }
        guard.absorb_metrics(prompt_tokens, completion_tokens, cost_usd);
        let raw = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(anyhow::anyhow!("{}: {e}", path.display())),
        };
        let mut on_disk: Chat = serde_json::from_slice(&raw)?;
        let new_prompt = on_disk.session_prompt_tokens.max(guard.max_prompt_tokens);
        let new_completion = on_disk
            .session_completion_tokens
            .max(guard.max_completion_tokens);
        let new_cost = on_disk.session_cost_usd.max(guard.max_cost_usd);
        if on_disk.session_prompt_tokens == new_prompt
            && on_disk.session_completion_tokens == new_completion
            && (on_disk.session_cost_usd - new_cost).abs() <= f64::EPSILON
        {
            return Ok(());
        }
        on_disk.session_prompt_tokens = new_prompt;
        on_disk.session_completion_tokens = new_completion;
        on_disk.session_cost_usd = new_cost;
        write_private_json(&path, &on_disk)?;
        Ok(())
    }

    /// Atomically updates the `archived` flag on a persisted chat file without clobbering
    /// concurrent saves or metrics flushes.
    pub fn set_archived(&self, project: &str, id: &str, archived: bool) -> anyhow::Result<()> {
        anyhow::ensure!(valid_id(id), "bad chat id");
        let path = self.folder(project)?.join(format!("{id}.json"));
        let gate = chat_write_gate(&path);
        let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.deleted {
            return Ok(());
        }
        match std::fs::read(&path) {
            Ok(raw) => {
                let mut on_disk: Chat = serde_json::from_slice(&raw)?;
                if on_disk.archived != archived {
                    on_disk.archived = archived;
                    on_disk.updated = now();
                    write_private_json(&path, &on_disk)?;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(anyhow::anyhow!("{}: {e}", path.display())),
        }
        guard.archived_override = Some(archived);
        Ok(())
    }

    /// A project's top-level chats (excluding sub-agent child transcripts), most recently updated first.
    ///
    /// Uses a lightweight header deserializer that aborts immediately on sub-agent files (before
    /// lexing their `messages` array) and counts top-level `messages` without allocating full
    /// `serde_json::Value` trees.
    pub fn list(&self, project: &str) -> Vec<ChatSummary> {
        use std::io::Read as _;

        let Ok(dir) = self.folder(project) else {
            return Vec::new();
        };
        // Reuse a single scratch buffer across files and parse via `from_slice` (3-4x faster than
        // byte-by-byte `from_reader(BufReader)`), checking the 8 KiB prefix first so multi-MB
        // sub-agent transcripts are skipped without reading them to EOF.
        let mut buf: Vec<u8> = Vec::with_capacity(16 * 1024);
        let mut chats: Vec<ChatSummary> = Vec::new();
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if !is_chat_json_path(&path) {
                continue;
            }
            let Ok(mut file) = std::fs::File::open(&path) else {
                continue;
            };
            buf.clear();
            let mut prefix = [0u8; CHILD_HEADER_PREFIX_BYTES];
            let mut filled = 0usize;
            let mut hit_eof = false;
            while filled < prefix.len() {
                match file.read(&mut prefix[filled..]) {
                    Ok(0) => {
                        hit_eof = true;
                        break;
                    }
                    Ok(n) => filled += n,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        filled = 0;
                        hit_eof = true;
                        break;
                    }
                }
            }
            if filled == 0 {
                continue;
            }
            if scan_child_header_prefix(&prefix[..filled])
                .is_some_and(|h| h.subagent.is_some())
            {
                continue;
            }
            buf.extend_from_slice(&prefix[..filled]);
            if !hit_eof && file.read_to_end(&mut buf).is_err() {
                continue;
            }
            if let Ok(c) = serde_json::from_slice::<ChatListHeader>(&buf) {
                chats.push(ChatSummary {
                    id: c.id,
                    title: c.title,
                    updated: c.updated,
                    parent_id: c.parent_id,
                    forked_at: c.forked_at,
                    message_count: c.messages,
                    archived: c.archived,
                });
            }
        }
        chats.sort_by_key(|c| std::cmp::Reverse(c.updated));
        chats
    }

    /// Full-text case-insensitive search across all top-level saved sessions for `project`.
    ///
    /// Multi-word queries require all terms to appear in a session (prioritizing exact phrase and
    /// single-message matches over cross-message matches, then higher match count and recency).
    pub fn search(&self, project: &str, query: &str, limit: usize) -> Vec<ChatSearchHit> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Vec::new();
        }
        let Ok(dir) = self.folder(project) else {
            return Vec::new();
        };
        let phrase = trimmed.to_ascii_lowercase();
        let terms: Vec<String> = trimmed
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if terms.is_empty() {
            return Vec::new();
        }

        let prefilter_terms: Vec<&str> = terms
            .iter()
            .map(String::as_str)
            .filter(|t| !t.chars().any(|c| c == '"' || c == '\\' || c.is_control()))
            .collect();

        let mut ranked: Vec<(u8, usize, u64, ChatSearchHit)> = Vec::new();
        let mut raw_buf: Vec<u8> = Vec::with_capacity(32 * 1024);
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if !is_chat_json_path(&path) {
                continue;
            }
            // Skip sub-agent transcripts via the 8 KiB prefix header and reuse the opened handle
            // + scratch buffer when reading the full file so we avoid extra allocations/opens.
            let Ok(mut file) = std::fs::File::open(&path) else {
                continue;
            };
            if read_child_parent_header(&mut file)
                .is_some_and(|header| header.subagent.is_some())
            {
                continue;
            }
            raw_buf.clear();
            if std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(0)).is_err()
                || std::io::Read::read_to_end(&mut file, &mut raw_buf).is_err()
            {
                continue;
            }
            let Ok(raw) = std::str::from_utf8(&raw_buf) else {
                continue;
            };
            // Fast pre-filter on raw JSON bytes before paying full `Chat` deserialization cost.
            // Skip terms containing characters that JSON escapes (`"`, `\`, or control chars) so
            // queries like `"error"` or `src\main.rs` are never falsely dropped.
            if !prefilter_terms.is_empty()
                && !prefilter_terms
                    .iter()
                    .all(|t| find_ascii_case_insensitive(raw, t).is_some())
            {
                continue;
            }
            let Ok(chat) = serde_json::from_slice::<Chat>(&raw_buf) else {
                continue;
            };
            if chat.subagent.is_some() {
                continue;
            }

            let mut seen_terms = vec![false; terms.len()];
            let mut match_count = 0usize;
            let mut best_tier: u8 = 0; // 3=title/exact-phrase, 2=single-field all terms, 1=partial field
            let mut best_role = String::new();
            let mut best_snippet = String::new();

            let mut inspect = |role: &str, text: &str, is_title: bool| {
                if text.trim().is_empty() {
                    return;
                }
                let mut hit_any = false;
                let mut all_here = true;
                let mut first_matched_term: Option<&str> = None;
                for (i, term) in terms.iter().enumerate() {
                    if find_ascii_case_insensitive(text, term.as_str()).is_some() {
                        seen_terms[i] = true;
                        hit_any = true;
                        if first_matched_term.is_none() {
                            first_matched_term = Some(term.as_str());
                        }
                    } else {
                        all_here = false;
                    }
                }
                if !hit_any {
                    return;
                }
                match_count += 1;
                let exact = find_ascii_case_insensitive(text, &phrase).is_some();
                let tier = if exact && is_title {
                    4
                } else if exact {
                    3
                } else if all_here {
                    2
                } else {
                    1
                };
                if tier > best_tier {
                    best_tier = tier;
                    best_role = role.to_string();
                    let anchor = if exact {
                        phrase.as_str()
                    } else {
                        first_matched_term.unwrap_or(terms[0].as_str())
                    };
                    best_snippet = build_search_snippet(text, anchor, 140);
                }
            };

            inspect("title", &chat.title, true);
            if let Some(comp) = &chat.compaction {
                inspect("summary", &comp.summary, false);
            }
            for msg in &chat.messages {
                let role = msg["role"].as_str().unwrap_or("message");
                let text = extract_searchable_message_text(&msg["content"]);
                inspect(role, &text, false);
            }

            if seen_terms.iter().all(|&b| b) && match_count > 0 {
                let hit = ChatSearchHit {
                    chat_id: chat.id,
                    title: chat.title,
                    updated: chat.updated,
                    message_count: chat.messages.len(),
                    match_count,
                    role: best_role,
                    snippet: best_snippet,
                };
                ranked.push((best_tier, match_count, hit.updated, hit));
            }
        }

        ranked.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
        });
        ranked
            .into_iter()
            .take(limit.min(50))
            .map(|(_, _, _, hit)| hit)
            .collect()
    }

    /// Lists all persisted sub-agent child transcripts belonging to `parent_chat`, oldest first.
    ///
    /// Reads only a lightweight prefix/header per file first (stopping before `messages` on
    /// newly saved chats and skipping `messages` without allocating `serde_json::Value` trees on
    /// legacy chats) so large unrelated top-level chats never stall turn startup.
    pub fn list_children(&self, project: &str, parent_chat: &str) -> Vec<Chat> {
        use std::io::{Seek as _, SeekFrom};

        let Ok(dir) = self.folder(project) else {
            return Vec::new();
        };
        let mut children: Vec<Chat> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| is_chat_json_path(&e.path()))
            .filter_map(|e| {
                let mut file = std::fs::File::open(e.path()).ok()?;
                let header = read_child_parent_header(&mut file)?;
                let matches = header
                    .subagent
                    .as_ref()
                    .is_some_and(|m| m.parent_chat == parent_chat);
                if !matches {
                    return None;
                }
                file.seek(SeekFrom::Start(0)).ok()?;
                serde_json::from_reader::<_, Chat>(std::io::BufReader::new(file)).ok()
            })
            .filter(|c| {
                c.subagent
                    .as_ref()
                    .is_some_and(|m| m.parent_chat == parent_chat)
            })
            .collect();
        children.sort_by_key(|c| (c.created, c.id.clone()));
        children
    }

    /// Marks any persisted child sub-agent chats for `parent_chat` that were left in `"running"`
    /// or `"synthesizing"` state (e.g. after a crash or unclean exit) as `"interrupted"`, repairs
    /// any dangling tool calls in their transcripts, and saves them back to disk.
    ///
    /// Checks the child header prefix first so completed/interrupted children are skipped without
    /// seeking to byte 0 or deserializing their full `Chat` transcript.
    pub fn reconcile_orphaned_subagents(&self, project: &str, parent_chat: &str) -> usize {
        use std::io::{Seek as _, SeekFrom};

        let Ok(dir) = self.folder(project) else {
            return 0;
        };
        let mut repaired = 0usize;
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if !is_chat_json_path(&path) {
                continue;
            }
            let Ok(mut file) = std::fs::File::open(&path) else {
                continue;
            };
            let Some(header) = read_child_parent_header(&mut file) else {
                continue;
            };
            let Some(meta) = header.subagent.as_ref() else {
                continue;
            };
            if meta.parent_chat != parent_chat {
                continue;
            }
            // Only children still in an active state (or legacy children with missing status)
            // require full transcript inspection and repair.
            let needs_check = matches!(
                meta.status.as_deref(),
                None | Some("running" | "synthesizing")
            );
            if !needs_check {
                continue;
            }
            if file.seek(SeekFrom::Start(0)).is_err() {
                continue;
            }
            let Ok(mut child) =
                serde_json::from_reader::<_, Chat>(std::io::BufReader::new(file))
            else {
                continue;
            };
            let was_running = child
                .subagent
                .as_ref()
                .is_some_and(|m| matches!(m.status.as_deref(), Some("running" | "synthesizing")));
            let transcript_report = child.reconcile_interrupted();
            if was_running {
                if let Some(meta) = &mut child.subagent {
                    meta.status = Some("interrupted".to_string());
                }
                repaired += 1;
            }
            if was_running || !transcript_report.is_empty() {
                let _ = self.save(&mut child);
            }
        }
        repaired
    }

    /// Async wrapper around [`Self::reconcile_orphaned_subagents`] that offloads directory scanning
    /// and JSON transcript reads/writes onto Tokio's blocking pool so turn startup never stalls
    /// async worker threads.
    pub async fn reconcile_orphaned_subagents_async(
        &self,
        project: &str,
        parent_chat: &str,
    ) -> usize {
        let store = self.clone();
        let project = project.to_string();
        let parent_chat = parent_chat.to_string();
        tokio::task::spawn_blocking(move || store.reconcile_orphaned_subagents(&project, &parent_chat))
            .await
            .unwrap_or(0)
    }

    /// Finds the persisted sub-agent child chat for a given `(parent_chat, call_id)`.
    pub fn find_child_by_call(&self, project: &str, parent_chat: &str, call_id: &str) -> Option<Chat> {
        use std::io::{Seek as _, SeekFrom};

        let dir = self.folder(project).ok()?;
        let mut matches: Vec<Chat> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| is_chat_json_path(&e.path()))
            .filter_map(|e| {
                let mut file = std::fs::File::open(e.path()).ok()?;
                let header = read_child_parent_header(&mut file)?;
                let meta = header.subagent.as_ref()?;
                if meta.parent_chat != parent_chat || meta.call_id != call_id {
                    return None;
                }
                file.seek(SeekFrom::Start(0)).ok()?;
                serde_json::from_reader::<_, Chat>(std::io::BufReader::new(file)).ok()
            })
            .filter(|c| {
                c.subagent
                    .as_ref()
                    .is_some_and(|m| m.parent_chat == parent_chat && m.call_id == call_id)
            })
            .collect();
        matches.sort_by_key(|c| (c.created, c.id.clone()));
        matches.into_iter().next()
    }

    /// Loads persisted per-turn file checkpoints for `chat_id` (empty if none exist or unreadable).
    ///
    /// On non-`NotFound` read or JSON parse errors, logs a warning and backs up corrupt sidecar
    /// files (`*.checkpoints.json.corrupt.<ts>`) so subsequent `save_checkpoints` calls do not
    /// silently overwrite and permanently destroy `/undo` history.
    pub fn load_checkpoints(&self, project: &str, chat_id: &str) -> Vec<TurnCheckpoint> {
        if !valid_id(chat_id) {
            return Vec::new();
        }
        let Ok(dir) = self.folder(project) else {
            return Vec::new();
        };
        let path = dir.join(format!("{chat_id}.checkpoints.json"));
        let raw = match std::fs::read_to_string(&path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to read checkpoints sidecar"
                );
                if err.kind() == std::io::ErrorKind::InvalidData {
                    backup_corrupt_checkpoints_file(&path);
                }
                return Vec::new();
            }
        };
        match serde_json::from_str::<Vec<TurnCheckpoint>>(&raw) {
            Ok(ckpts) => ckpts,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "corrupt checkpoints sidecar; backing up before resetting"
                );
                backup_corrupt_checkpoints_file(&path);
                Vec::new()
            }
        }
    }

    /// Persists per-turn file checkpoints for `chat_id` (retaining at most the newest 50 turns).
    /// Removes the checkpoint file if `checkpoints` is empty.
    pub fn save_checkpoints(
        &self,
        project: &str,
        chat_id: &str,
        checkpoints: &[TurnCheckpoint],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(valid_id(chat_id), "bad chat id");
        let dir = self.folder(project)?;
        let path = dir.join(format!("{chat_id}.checkpoints.json"));
        if checkpoints.is_empty() {
            let _ = std::fs::remove_file(path);
            return Ok(());
        }
        let start = checkpoints.len().saturating_sub(MAX_PERSISTED_CHECKPOINTS);
        let slice = &checkpoints[start..];
        write_private_json(&path, slice)?;
        Ok(())
    }

    /// Deletes any persisted checkpoint file for `chat_id`.
    pub fn delete_checkpoints(&self, project: &str, chat_id: &str) {
        if valid_id(chat_id)
            && let Ok(dir) = self.folder(project)
        {
            let _ = std::fs::remove_file(dir.join(format!("{chat_id}.checkpoints.json")));
        }
    }

    pub fn delete(&self, project: &str, id: &str) -> anyhow::Result<()> {
        anyhow::ensure!(valid_id(id), "bad chat id");
        let dir = self.folder(project)?;
        let main_path = dir.join(format!("{id}.json"));
        {
            let gate = chat_write_gate(&main_path);
            let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
            let had_pending_write = gate.next_seq.load(std::sync::atomic::Ordering::Acquire) > 1;
            match std::fs::remove_file(&main_path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && had_pending_write => {}
                Err(e) => return Err(e.into()),
            }
            guard.deleted = true;
            guard.archived_override = None;
            guard.last_seq = u64::MAX;
        }
        let _ = std::fs::remove_file(dir.join(format!("{id}.checkpoints.json")));
        // Also remove persisted child sub-agent transcripts belonging to this chat using only
        // the 8 KiB prefix header instead of deserializing entire multi-MB child transcripts.
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if !is_chat_json_path(&path) {
                continue;
            }
            let Ok(mut file) = std::fs::File::open(&path) else {
                continue;
            };
            let Some(header) = read_child_parent_header(&mut file) else {
                continue;
            };
            if header
                .subagent
                .as_ref()
                .is_some_and(|meta| meta.parent_chat == id)
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && valid_id(stem)
            {
                drop(file);
                let child_gate = chat_write_gate(&path);
                let mut child_guard = child_gate.state.lock().unwrap_or_else(|e| e.into_inner());
                child_guard.deleted = true;
                child_guard.last_seq = u64::MAX;
                let _ = std::fs::remove_file(&path);
                drop(child_guard);
                let _ = std::fs::remove_file(dir.join(format!("{stem}.checkpoints.json")));
            }
        }
        Ok(())
    }

    /// Removes all of a project's chats (when the project is deleted).
    pub fn delete_all(&self, project: &str) {
        if let Ok(dir) = self.folder(project) {
            tombstone_chat_write_gates_under(&dir);
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Creates and saves a branched copy of `id` containing messages `..keep_count`.
    pub fn fork(&self, project: &str, id: &str, keep_count: usize) -> anyhow::Result<Chat> {
        let source = self.load(project, id)?;
        let mut forked = source.fork(keep_count);
        self.save(&mut forked)?;
        Ok(forked)
    }

    /// Searches across all persisted project folders under `self.root` for a chat with `id`.
    ///
    /// Used to gracefully recover or fork sessions whose original workspace directory was moved
    /// or deleted (so `project_id_for_path(new_cwd)` no longer matches the original project slug).
    pub fn find_by_id(&self, id: &str) -> anyhow::Result<Option<(String, Chat)>> {
        anyhow::ensure!(valid_id(id), "bad chat id");
        let entries = match std::fs::read_dir(&self.root) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let mut proj_names: Vec<String> = Vec::new();
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() {
                continue;
            }
            if let Some(name) = entry.file_name().to_str()
                && valid_id(name)
            {
                proj_names.push(name.to_string());
            }
        }
        proj_names.sort();
        for proj in proj_names {
            let candidate = self.root.join(&proj).join(format!("{id}.json"));
            if candidate.is_file()
                && let Ok(chat) = self.load(&proj, id)
            {
                return Ok(Some((proj, chat)));
            }
        }
        Ok(None)
    }

    /// Forks the full history of `source` into `target_project` without mutating or deleting the
    /// original session under its source project.
    pub fn fork_into_project(&self, source: &Chat, target_project: &str) -> anyhow::Result<Chat> {
        anyhow::ensure!(valid_id(target_project), "bad project id");
        let mut forked = source.fork(source.messages.len());
        forked.project = target_project.to_string();
        forked.frozen_system_prompt = None;
        forked.last_system_prompt = None;
        self.save(&mut forked)?;
        Ok(forked)
    }
}

impl Chat {
    pub fn new(project: &str) -> Self {
        let mut id = [0u8; 8];
        getrandom::fill(&mut id).expect("system randomness");
        let now = now();
        Self {
            id: hex::encode(id),
            project: project.to_string(),
            title: "New chat".into(),
            created: now,
            updated: now,
            messages: Vec::new(),
            compaction: None,
            clear_before_index: None,
            prune_state: PruneState::default(),
            frozen_system_prompt: None,
            last_system_prompt: None,
            prefix_fingerprint: None,
            parent_id: None,
            forked_at: None,
            subagent: None,
            external_session: None,
            tasks: Vec::new(),
            goal: None,
            session_cost_usd: 0.0,
            session_prompt_tokens: 0,
            session_completion_tokens: 0,
            archived: false,
            pending_edits: Default::default(),
        }
    }

    /// Creates a new persisted child chat representing one read-only sub-agent run.
    pub fn new_subagent(
        project: &str,
        parent_chat: &str,
        call_id: &str,
        role: &str,
        title_text: &str,
        model: &str,
    ) -> Self {
        let mut chat = Self::new(project);
        chat.title = if title_text.trim().is_empty() {
            format!("[{role}] Sub-agent")
        } else {
            title(title_text)
        };
        chat.subagent = Some(SubagentMeta {
            parent_chat: parent_chat.to_string(),
            call_id: call_id.to_string(),
            role: role.to_string(),
            model: model.to_string(),
            mode: None,
            status: Some("running".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            elapsed_ms: None,
            patch_path: None,
            context_window: None,
            last_context_tokens: None,
        });
        chat
    }

    /// Creates a new chat branching from `self` with the first `keep_count` messages.
    /// If `self` had a compaction checkpoint strictly within `keep_count`, it is preserved.
    pub fn fork(&self, keep_count: usize) -> Self {
        let keep = keep_count.min(self.messages.len());
        let mut forked = Self::new(&self.project);
        forked.messages = self.messages[..keep].to_vec();
        forked.parent_id = Some(self.id.clone());
        forked.forked_at = Some(keep);
        if let Some(comp) = &self.compaction
            && comp.before_index <= keep
        {
            forked.compaction = Some(comp.clone());
        }
        if let Some(clear_idx) = self.clear_before_index
            && clear_idx <= keep
        {
            forked.clear_before_index = Some(clear_idx);
        }
        forked.prune_state = self.prune_state.clone();
        let active_start = forked.active_start_index();
        forked
            .prune_state
            .retain_existing_calls(&forked.messages[active_start..]);
        let truncated_had_delta = self.messages[keep..]
            .iter()
            .any(|m| m.get("entropy_runtime_delta").is_some());
        if keep > active_start && !truncated_had_delta {
            forked.frozen_system_prompt = self.frozen_system_prompt.clone();
            forked.last_system_prompt = self.last_system_prompt.clone();
        }
        forked.tasks = self.tasks.clone();
        forked.goal = self.goal.clone();
        if self.title != "New chat" {
            forked.title = format!("{} (branch)", self.title.trim_end_matches(" (branch)"));
        }
        forked
    }

    /// Non-destructively resets model context at the current end of `self.messages` while
    /// preserving all prior messages for UI scrollback and thread identity (`/clear`).
    pub fn clear_context(&mut self) {
        let boundary = self.messages.len();
        self.clear_before_index = Some(boundary);
        if self
            .compaction
            .as_ref()
            .is_some_and(|c| c.before_index <= boundary)
        {
            self.compaction = None;
        }
        self.prune_state.reset();
        self.frozen_system_prompt = None;
        self.last_system_prompt = None;
    }

    /// The system prompt [`Self::sync_system_prompt_for_turn`] would send for
    /// `current_system_prompt`, without recording anything: the frozen prompt while an
    /// append-only delta suffices, otherwise `current_system_prompt` (a full prefix refresh).
    pub fn wire_system_prompt_preview<'a>(&'a self, current_system_prompt: &'a str) -> &'a str {
        let active = &self.messages[self.active_start_index()..];
        let Some(frozen) = self.frozen_system_prompt.as_deref() else {
            return current_system_prompt;
        };
        if !active
            .iter()
            .any(|m| m["role"].as_str() == Some("assistant"))
        {
            return current_system_prompt;
        }
        let prev = self.last_system_prompt.as_deref().unwrap_or(frozen);
        let tail_is_user = active
            .last()
            .is_some_and(|m| m["role"].as_str() == Some("user"));
        if prev == current_system_prompt
            || (tail_is_user
                && crate::prompt::compute_prompt_delta(prev, current_system_prompt).is_some())
        {
            frozen
        } else {
            current_system_prompt
        }
    }

    /// Resolves the wire system prompt for the upcoming turn while keeping Message 0 byte-for-byte
    /// frozen across mid-session mode/tool changes (emitting an append-only `<runtime_update>`
    /// delta on the latest user message instead of invalidating local/cloud prompt caches).
    pub fn sync_system_prompt_for_turn(&mut self, current_system_prompt: &str) -> String {
        let active_start = self.active_start_index();
        let has_prior_assistant = self.messages[active_start..]
            .iter()
            .any(|m| m["role"].as_str() == Some("assistant"));

        if !has_prior_assistant || self.frozen_system_prompt.is_none() {
            self.frozen_system_prompt = Some(current_system_prompt.to_string());
            self.last_system_prompt = Some(current_system_prompt.to_string());
            return current_system_prompt.to_string();
        }

        let frozen = self
            .frozen_system_prompt
            .as_deref()
            .unwrap_or(current_system_prompt);
        let prev = self.last_system_prompt.as_deref().unwrap_or(frozen);
        if prev == current_system_prompt {
            return frozen.to_string();
        }

        // Only attach `<runtime_update>` when the newest active message is a fresh user turn;
        // never retroactively mutate an earlier already-answered user message (e.g. `/continue`
        // or crash-resume where the tail is an assistant/tool message).
        if let Some(delta) = crate::prompt::compute_prompt_delta(prev, current_system_prompt)
            && let Some(user_msg) = self.messages[active_start..]
                .last_mut()
                .filter(|m| m["role"].as_str() == Some("user"))
            && let Some(obj) = user_msg.as_object_mut()
        {
            let merged = match obj.get("entropy_runtime_delta").and_then(Value::as_str) {
                Some(existing) if !existing.trim().is_empty() => format!("{existing}\n\n{delta}"),
                _ => delta,
            };
            obj.insert("entropy_runtime_delta".into(), Value::String(merged));
            let frozen_owned = frozen.to_string();
            self.last_system_prompt = Some(current_system_prompt.to_string());
            return frozen_owned;
        }

        // Change was too large (e.g., switching to/from `--minimal` or replacing SYSTEM.md)
        // or no user message exists to carry a delta: refresh the frozen prefix cleanly.
        self.frozen_system_prompt = Some(current_system_prompt.to_string());
        self.last_system_prompt = Some(current_system_prompt.to_string());
        current_system_prompt.to_string()
    }

    /// Lowest message index visible to the model (respecting both `/clear` and compaction).
    pub fn active_start_index(&self) -> usize {
        let cleared = self
            .clear_before_index
            .unwrap_or(0)
            .min(self.messages.len());
        let compacted = self
            .compaction
            .as_ref()
            .map_or(0, |c| c.before_index)
            .min(self.messages.len());
        cleared.max(compacted)
    }

    /// Records a new compaction checkpoint replacing messages before `before_index`.
    pub fn set_compaction(&mut self, before_index: usize, summary: String) {
        self.set_compaction_with_files(before_index, summary, Vec::new(), Vec::new());
    }

    /// Records a new compaction checkpoint along with cumulative read/modified file lists.
    pub fn set_compaction_with_files(
        &mut self,
        before_index: usize,
        summary: String,
        read_files: Vec<String>,
        modified_files: Vec<String>,
    ) {
        let clamped = before_index.min(self.messages.len());
        let clear_start = self.clear_before_index.unwrap_or(0).min(clamped);
        let prev_comp = self
            .compaction
            .as_ref()
            .filter(|c| self.clear_before_index.is_none() || c.before_index > clear_start);
        let prev_pinned = prev_comp.and_then(|c| c.pinned_user_prompt.as_deref());
        let prev_constraints: &[String] =
            prev_comp.map_or(&[], |c| c.user_constraints.as_slice());
        let constraints_scan_start = prev_comp
            .map(|c| c.before_index.min(clamped))
            .unwrap_or(clear_start)
            .max(clear_start);
        let pinned_user_prompt =
            extract_pinned_user_prompt(&self.messages, clear_start, clamped, prev_pinned);
        let user_constraints = extract_user_constraints(
            &self.messages,
            constraints_scan_start,
            clamped,
            pinned_user_prompt.as_deref(),
            prev_constraints,
        );
        self.compaction = Some(Compaction {
            before_index: clamped,
            summary,
            created: now(),
            read_files,
            modified_files,
            tasks: self.tasks.clone(),
            pinned_user_prompt,
            user_constraints,
        });
        // Preserve already-pruned call IDs still present in the retained tail so compaction never
        // un-prunes large tool outputs; reset cleanly when no pruned calls remain in the tail.
        self.prune_state
            .retain_existing_calls(&self.messages[clamped..]);
        if self.prune_state.pruned_count() == 0 {
            self.prune_state.reset();
        }
        // Stage 2 compaction already resets the KV-cache prefix, so allow the next turn to
        // refresh the frozen system prompt cleanly without carrying stale deltas.
        self.frozen_system_prompt = None;
        self.last_system_prompt = None;
    }

    /// Inspects `self.messages` for any assistant `tool_calls` that are missing matching
    /// `role: "tool"` results in the contiguous tool-result run immediately following them.
    pub fn dangling_tool_calls(&self) -> Vec<DanglingToolCall> {
        self.dangling_tool_calls_from(0)
    }

    /// Inspects only the active context slice (`self.active_start_index()..`) for dangling
    /// assistant `tool_calls`, so pre-`/clear` and pre-compaction history is never replayed.
    pub fn active_dangling_tool_calls(&self) -> Vec<DanglingToolCall> {
        self.dangling_tool_calls_from(self.active_start_index())
    }

    fn dangling_tool_calls_from(&self, start_index: usize) -> Vec<DanglingToolCall> {
        let mut out = Vec::new();
        let len = self.messages.len();
        let mut i = start_index.min(len);
        while i < len {
            let calls = extract_tool_calls_from_message(&self.messages[i]);
            if calls.is_empty() {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut answered: HashSet<&str> = HashSet::new();
            while j < len && self.messages[j]["role"].as_str() == Some("tool") {
                if let Some(id) = self.messages[j]["tool_call_id"].as_str() {
                    answered.insert(id);
                }
                j += 1;
            }
            let at_tail = j == len;
            for call in calls {
                if !answered.contains(call.id.as_str()) {
                    out.push(DanglingToolCall {
                        assistant_index: i,
                        call,
                        at_tail,
                    });
                }
            }
            i = j;
        }
        out
    }

    /// Model-facing receipt for an interrupted dangling `call`: for `write`/`edit`/`apply_patch`
    /// calls with a recorded [`crate::edit_journal::PendingEdit`], reports whether the change was
    /// applied by comparing current file content to the recorded states; otherwise the generic
    /// [`interrupted_tool_receipt`].
    pub fn interrupted_receipt_for(&self, call: &ToolCall, policy: ReplayPolicy) -> String {
        self.pending_edits
            .get(&call.id)
            .and_then(|edit| edit.interrupted_receipt(&call.name))
            .unwrap_or_else(|| interrupted_tool_receipt(&call.name, policy))
    }

    /// Repairs any dangling assistant `tool_calls` using the default built-in argument-aware
    /// [`crate::tools::replay_policy_for_args`].
    pub fn reconcile_interrupted(&mut self) -> ReconcileReport {
        self.reconcile_interrupted_with_call(|call| {
            crate::tools::replay_policy_for_args(&call.name, &call.arguments)
        })
    }

    /// Repairs any dangling assistant `tool_calls` in `self.messages` by inserting synthetic
    /// interrupted `role: "tool"` receipts right after each incomplete tool-result block
    /// (before any subsequent user/assistant message) so every wire adapter receives a valid
    /// transcript. Adjusts `compaction.before_index` if insertions occur before it.
    pub fn reconcile_interrupted_with<F>(&mut self, policy_for: F) -> ReconcileReport
    where
        F: Fn(&str) -> ReplayPolicy,
    {
        self.reconcile_interrupted_with_call(|call| policy_for(&call.name))
    }

    /// Like [`Chat::reconcile_interrupted_with`], passing the full [`ToolCall`] (name + arguments)
    /// so argument-dependent policies such as `read_only` sub-agents are classified accurately.
    pub fn reconcile_interrupted_with_call<F>(&mut self, policy_for: F) -> ReconcileReport
    where
        F: Fn(&ToolCall) -> ReplayPolicy,
    {
        if !has_dangling_tool_calls(&self.messages) {
            return ReconcileReport::default();
        }

        let mut report = ReconcileReport::default();
        let mut rebuilt = Vec::with_capacity(self.messages.len());
        let mut new_before_index = self.compaction.as_ref().map(|c| c.before_index);
        let orig_before = new_before_index.unwrap_or(0);
        let orig_clear = self.clear_before_index;
        let mut inserted_before_clear = 0usize;
        let len = self.messages.len();
        let mut i = 0usize;
        let mut inserted_before_compaction = 0usize;

        while i < len {
            let calls = extract_tool_calls_from_message(&self.messages[i]);
            rebuilt.push(self.messages[i].clone());
            if calls.is_empty() {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut answered: HashSet<String> = HashSet::new();
            while j < len && self.messages[j]["role"].as_str() == Some("tool") {
                if let Some(id) = self.messages[j]["tool_call_id"].as_str() {
                    answered.insert(id.to_string());
                }
                rebuilt.push(self.messages[j].clone());
                j += 1;
            }
            for call in calls {
                if !answered.contains(&call.id) {
                    let policy = policy_for(&call);
                    if policy == ReplayPolicy::Unsafe {
                        report.interrupted_unsafe_calls += 1;
                    }
                    report.repaired_calls += 1;
                    if j <= orig_before {
                        inserted_before_compaction += 1;
                    }
                    if let Some(oc) = orig_clear
                        && j <= oc
                    {
                        inserted_before_clear += 1;
                    }
                    rebuilt.push(json!({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": self.interrupted_receipt_for(&call, policy),
                    }));
                }
            }
            i = j;
        }

        self.pending_edits.clear();
        if report.repaired_calls > 0 {
            self.messages = rebuilt;
            if let Some(comp) = &mut self.compaction
                && let Some(orig) = new_before_index.take()
            {
                comp.before_index = (orig + inserted_before_compaction).min(self.messages.len());
            }
            if let Some(orig_c) = orig_clear {
                self.clear_before_index = Some((orig_c + inserted_before_clear).min(self.messages.len()));
            }
        }
        report
    }

    /// Builds a clean default filename for `/export`, e.g. `entropy-export-fix-bug-a1b2c3d4.md`.
    pub fn default_export_filename(&self, format: ExportFormat) -> String {
        let slug: String = self
            .title
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let mut collapsed = String::new();
        let mut prev_dash = true;
        for ch in slug.chars() {
            if ch == '-' {
                if !prev_dash && collapsed.len() < 36 {
                    collapsed.push('-');
                }
                prev_dash = true;
            } else if collapsed.len() < 36 {
                collapsed.push(ch);
                prev_dash = false;
            }
        }
        let trimmed = collapsed.trim_matches('-');
        let short_id: String = self.id.chars().take(8).collect();
        if trimmed.is_empty() {
            format!("entropy-export-{short_id}.{}", format.extension())
        } else {
            format!("entropy-export-{trimmed}-{short_id}.{}", format.extension())
        }
    }

    /// Exports the full session transcript (including turns prior to compaction or `/clear`) as
    /// formatted Markdown, optionally redacting configured secrets via `masker`.
    pub fn export_markdown(&self, masker: Option<&crate::secrets::SecretMasker>) -> String {
        let mask = |raw: &str| -> String {
            match masker {
                Some(m) => m.mask(raw).into_owned(),
                None => raw.to_string(),
            }
        };

        let mut out = String::new();
        out.push_str(&format!("# {}\n\n", mask(&self.title)));
        out.push_str(&format!("- **Session ID:** `{}`\n", self.id));
        out.push_str(&format!("- **Project:** `{}`\n", self.project));
        out.push_str(&format!("- **Created:** {}\n", format_unix_utc(self.created)));
        out.push_str(&format!("- **Updated:** {}\n", format_unix_utc(self.updated)));
        out.push_str(&format!("- **Messages:** {}\n", self.messages.len()));
        if let Some(parent) = &self.parent_id {
            out.push_str(&format!("- **Parent session:** `{parent}`\n"));
        }
        if self.session_prompt_tokens > 0 || self.session_completion_tokens > 0 {
            out.push_str(&format!(
                "- **Tokens:** {} prompt / {} completion\n",
                self.session_prompt_tokens, self.session_completion_tokens
            ));
        }
        if self.session_cost_usd > 0.0 {
            out.push_str(&format!(
                "- **Estimated cost:** {}\n",
                crate::models::format_usd(self.session_cost_usd)
            ));
        }
        if let Some(goal) = self.goal.as_deref().filter(|g| !g.trim().is_empty()) {
            out.push_str(&format!("- **Goal:** {}\n", mask(goal.trim())));
        }

        if !self.tasks.is_empty() {
            out.push_str("\n## Tasks\n\n");
            for item in &self.tasks {
                out.push_str(&format!(
                    "- {} {}\n",
                    item.status.symbol(),
                    mask(&item.title)
                ));
            }
        }

        if let Some(comp) = &self.compaction {
            out.push_str(&format!(
                "\n## Latest Compaction Summary (before message #{})\n\n{}\n",
                comp.before_index,
                mask(comp.summary.trim())
            ));
        }

        out.push_str("\n---\n\n");

        // Map `tool_call_id -> tool_name` so `role: "tool"` messages show their tool name cleanly.
        let mut tool_names: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for msg in &self.messages {
            if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    if let (Some(id), Some(name)) = (
                        call.get("id").and_then(Value::as_str),
                        call.pointer("/function/name").and_then(Value::as_str),
                    ) {
                        tool_names.insert(id.to_string(), name.to_string());
                    }
                }
            }
        }

        for (idx, msg) in self.messages.iter().enumerate() {
            if self.clear_before_index == Some(idx) && idx > 0 {
                out.push_str("---\n\n*Context cleared here (`/clear`)*\n\n---\n\n");
            }
            let role = msg["role"].as_str().unwrap_or("unknown");
            match role {
                "user" => {
                    out.push_str("## User\n\n");
                    match &msg["content"] {
                        Value::String(s) => {
                            out.push_str(&mask(s));
                            out.push_str("\n\n");
                        }
                        Value::Array(parts) => {
                            for part in parts {
                                match part.get("type").and_then(Value::as_str) {
                                    Some("text" | "input_text") => {
                                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                                            out.push_str(&mask(t));
                                            out.push_str("\n\n");
                                        }
                                    }
                                    Some("image_url" | "input_image" | "image") => {
                                        out.push_str("_[Image attachment]_\n\n");
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
                "assistant" => {
                    out.push_str("## Assistant\n\n");
                    if let Some(reasoning) = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        let masked = mask(reasoning);
                        out.push_str("<details>\n<summary>Thinking</summary>\n\n");
                        out.push_str(&masked);
                        out.push_str("\n\n</details>\n\n");
                    }
                    if let Some(content) = msg.get("content").and_then(Value::as_str)
                        && !content.trim().is_empty()
                    {
                        out.push_str(&mask(content));
                        out.push_str("\n\n");
                    }
                    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array)
                        && !calls.is_empty()
                    {
                        for call in calls {
                            let name = call
                                .pointer("/function/name")
                                .and_then(Value::as_str)
                                .unwrap_or("tool");
                            let args_raw = call
                                .pointer("/function/arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}");
                            let pretty_args = serde_json::from_str::<Value>(args_raw)
                                .ok()
                                .and_then(|v| serde_json::to_string_pretty(&v).ok())
                                .unwrap_or_else(|| args_raw.to_string());
                            let masked_args = mask(&pretty_args);
                            let fence = safe_markdown_fence(&masked_args);
                            out.push_str(&format!(
                                "### Tool Call: `{name}`\n\n{fence}json\n{masked_args}\n{fence}\n\n"
                            ));
                        }
                    }
                }
                "tool" => {
                    let call_id = msg.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
                    let name = tool_names
                        .get(call_id)
                        .map(String::as_str)
                        .unwrap_or("tool");
                    let body = match &msg["content"] {
                        Value::String(s) => mask(s),
                        Value::Array(parts) => {
                            let mut segments = Vec::new();
                            for part in parts {
                                match part.get("type").and_then(Value::as_str) {
                                    Some("text" | "input_text") => {
                                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                                            segments.push(mask(t));
                                        }
                                    }
                                    Some("image_url" | "input_image" | "image") => {
                                        segments.push("[Image attachment]".to_string());
                                    }
                                    _ => {}
                                }
                            }
                            if segments.is_empty() {
                                mask(&msg["content"].to_string())
                            } else {
                                segments.join("\n")
                            }
                        }
                        other => mask(&other.to_string()),
                    };
                    let fence = safe_markdown_fence(&body);
                    out.push_str(&format!(
                        "### Tool Result: `{name}`\n\n{fence}text\n{body}\n{fence}\n\n"
                    ));
                }
                other => {
                    let body = match &msg["content"] {
                        Value::String(s) => mask(s),
                        v => mask(&v.to_string()),
                    };
                    out.push_str(&format!("## {other}\n\n{body}\n\n"));
                }
            }
        }

        out
    }

    /// Exports the full session transcript (including turns prior to compaction or `/clear`) as
    /// pretty-printed JSON, optionally redacting configured secrets via `masker`.
    pub fn export_json(
        &self,
        masker: Option<&crate::secrets::SecretMasker>,
    ) -> anyhow::Result<String> {
        let mut payload = json!({
            "schema_version": 1,
            "id": self.id,
            "project": self.project,
            "title": self.title,
            "created": self.created,
            "created_utc": format_unix_utc(self.created),
            "updated": self.updated,
            "updated_utc": format_unix_utc(self.updated),
            "parent_id": self.parent_id,
            "forked_at": self.forked_at,
            "goal": self.goal,
            "tasks": self.tasks,
            "session_cost_usd": self.session_cost_usd,
            "session_prompt_tokens": self.session_prompt_tokens,
            "session_completion_tokens": self.session_completion_tokens,
            "clear_before_index": self.clear_before_index,
            "compaction": self.compaction,
            "messages": self.messages,
        });
        if let Some(m) = masker {
            mask_json_value(&mut payload, m);
        }
        let mut s = serde_json::to_string_pretty(&payload)?;
        s.push('\n');
        Ok(s)
    }

    /// Exports the full session transcript in `format`, optionally masking secrets.
    pub fn export(
        &self,
        format: ExportFormat,
        masker: Option<&crate::secrets::SecretMasker>,
    ) -> anyhow::Result<String> {
        match format {
            ExportFormat::Markdown => Ok(self.export_markdown(masker)),
            ExportFormat::Json => self.export_json(masker),
        }
    }

    /// Atomically writes an exported full-session transcript to `path` with owner-only (`0o600`)
    /// permissions and parent-directory fsync, returning the number of bytes written.
    pub fn export_to_file(
        &self,
        path: &Path,
        format: ExportFormat,
        masker: Option<&crate::secrets::SecretMasker>,
    ) -> anyhow::Result<usize> {
        let content = self.export(format, masker)?;
        crate::fs_util::atomic_write_private(path, content.as_bytes())?;
        Ok(content.len())
    }

    /// Convenience wrappers matching the legacy `Chat::load`/`save`/`list`/`delete`/`delete_all` API
    /// when given a data directory.
    pub fn load_in(data_dir: &Path, project: &str, id: &str) -> anyhow::Result<Self> {
        ChatStore::in_data_dir(data_dir).load(project, id)
    }

    pub fn save_in(&mut self, data_dir: &Path) -> anyhow::Result<()> {
        ChatStore::in_data_dir(data_dir).save(self)
    }

    pub fn list_in(data_dir: &Path, project: &str) -> Vec<ChatSummary> {
        ChatStore::in_data_dir(data_dir).list(project)
    }

    pub fn delete_in(data_dir: &Path, project: &str, id: &str) -> anyhow::Result<()> {
        ChatStore::in_data_dir(data_dir).delete(project, id)
    }

    pub fn delete_all_in(data_dir: &Path, project: &str) {
        ChatStore::in_data_dir(data_dir).delete_all(project);
    }
}

pub(crate) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn is_chat_json_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name.strip_suffix(".json").is_some_and(valid_id)
}

/// Extracts parsed [`ToolCall`]s from an assistant message's `tool_calls` array.
pub(crate) fn extract_tool_calls_from_message(msg: &Value) -> Vec<ToolCall> {
    if msg["role"].as_str() != Some("assistant") {
        return Vec::new();
    }
    let Some(calls) = msg["tool_calls"].as_array() else {
        return Vec::new();
    };
    calls
        .iter()
        .filter_map(|c| {
            let id = c["id"].as_str()?.trim();
            if id.is_empty() {
                return None;
            }
            let name = c["function"]["name"].as_str().unwrap_or("").to_string();
            let arguments = match &c["function"]["arguments"] {
                Value::String(s) => s.clone(),
                other if !other.is_null() => other.to_string(),
                _ => String::new(),
            };
            Some(ToolCall {
                id: id.to_string(),
                name,
                arguments,
            })
        })
        .collect()
}

/// Fast read-only scan checking whether any assistant message has an unanswered `tool_call`.
/// Avoids allocating `rebuilt` or cloning `serde_json::Value` messages on clean transcripts.
fn has_dangling_tool_calls(messages: &[Value]) -> bool {
    let len = messages.len();
    let mut i = 0usize;
    while i < len {
        if messages[i]["role"].as_str() != Some("assistant") {
            i += 1;
            continue;
        }
        let Some(calls) = messages[i]["tool_calls"].as_array() else {
            i += 1;
            continue;
        };
        let mut call_ids = calls
            .iter()
            .filter_map(|c| c["id"].as_str().map(str::trim).filter(|s| !s.is_empty()))
            .peekable();
        if call_ids.peek().is_none() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        let mut answered: HashSet<&str> = HashSet::new();
        while j < len && messages[j]["role"].as_str() == Some("tool") {
            if let Some(id) = messages[j]["tool_call_id"].as_str() {
                answered.insert(id);
            }
            j += 1;
        }
        if call_ids.any(|id| !answered.contains(id)) {
            return true;
        }
        i = j;
    }
    false
}

fn backup_corrupt_checkpoints_file(path: &Path) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CORRUPT_SEQ: AtomicU64 = AtomicU64::new(1);

    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let ts = now();
    let mut backup = path.with_file_name(format!("{file_name}.corrupt.{ts}"));
    if backup.exists() {
        let seq = CORRUPT_SEQ.fetch_add(1, Ordering::Relaxed);
        backup = path.with_file_name(format!("{file_name}.corrupt.{ts}.{seq}"));
    }
    if let Err(err) = std::fs::rename(path, &backup) {
        tracing::warn!(
            path = %path.display(),
            backup = %backup.display(),
            error = %err,
            "failed to back up corrupt checkpoints sidecar"
        );
    }
}

/// Maximum prefix scanned for top-level `"subagent"` before falling back to full streaming parse.
const CHILD_HEADER_PREFIX_BYTES: usize = 8 * 1024;

/// Lightweight header used by [`ChatStore::list_children`], [`ChatStore::reconcile_orphaned_subagents`],
/// and [`ChatStore::find_child_by_call`] to inspect `subagent` metadata without allocating JSON trees.
#[derive(Deserialize)]
struct ChildParentHeader {
    #[serde(default)]
    subagent: Option<SubagentHeader>,
}

#[derive(Deserialize)]
struct SubagentHeader {
    parent_chat: String,
    #[serde(default)]
    call_id: String,
    #[serde(default)]
    status: Option<String>,
}

/// Scans top-level JSON keys from a small prefix buffer so newly saved subagent chats (which
/// serialize `subagent` before `messages`) return immediately without ever reading or lexing
/// multi-MB `messages`. Returns `None` when the prefix is inconclusive (e.g. legacy files where
/// `subagent` follows `messages`, or headers larger than 8 KiB) so the caller falls back to full
/// streaming deserialization.
fn scan_child_header_prefix(slice: &[u8]) -> Option<ChildParentHeader> {
    let skip_ws = |mut pos: usize| -> usize {
        while pos < slice.len() && matches!(slice[pos], b' ' | b'\t' | b'\r' | b'\n') {
            pos += 1;
        }
        pos
    };
    let mut pos = skip_ws(0);
    if slice.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;
    loop {
        pos = skip_ws(pos);
        match slice.get(pos) {
            Some(b'}') => return Some(ChildParentHeader { subagent: None }),
            Some(b'"') => {}
            _ => return None,
        }
        let mut key_stream = serde_json::Deserializer::from_slice(&slice[pos..]).into_iter::<String>();
        let key = key_stream.next()?.ok()?;
        pos += key_stream.byte_offset();
        pos = skip_ws(pos);
        if slice.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        pos = skip_ws(pos);
        if pos >= slice.len() {
            return None;
        }
        if key == "subagent" {
            let mut val_stream = serde_json::Deserializer::from_slice(&slice[pos..])
                .into_iter::<Option<SubagentHeader>>();
            let subagent = val_stream.next()?.ok()?;
            return Some(ChildParentHeader { subagent });
        }
        if key == "messages" {
            // `subagent` did not appear before `messages`; fall back so legacy files with
            // `subagent` serialized after `messages` are still discovered accurately.
            return None;
        }
        let mut val_stream = serde_json::Deserializer::from_slice(&slice[pos..])
            .into_iter::<serde::de::IgnoredAny>();
        val_stream.next()?.ok()?;
        pos += val_stream.byte_offset();
        pos = skip_ws(pos);
        match slice.get(pos) {
            Some(b',') => pos += 1,
            Some(b'}') => return Some(ChildParentHeader { subagent: None }),
            _ => return None,
        }
    }
}

fn read_child_parent_header(file: &mut std::fs::File) -> Option<ChildParentHeader> {
    use std::io::{Read as _, Seek as _, SeekFrom};

    let mut prefix = [0u8; CHILD_HEADER_PREFIX_BYTES];
    let mut filled = 0usize;
    while filled < prefix.len() {
        match file.read(&mut prefix[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    if let Some(header) = scan_child_header_prefix(&prefix[..filled]) {
        return Some(header);
    }
    file.seek(SeekFrom::Start(0)).ok()?;
    serde_json::from_reader::<_, ChildParentHeader>(std::io::BufReader::new(file)).ok()
}

/// Lightweight header representation used by [`ChatStore::list`] to avoid allocating full
/// `serde_json::Value` trees for every message in every chat file on disk.
#[derive(Deserialize)]
struct ChatListHeader {
    id: String,
    title: String,
    updated: u64,
    #[serde(default)]
    parent_id: Option<String>,
    #[serde(default)]
    forked_at: Option<usize>,
    /// Rejects non-null `subagent` fields immediately during header parsing (before `messages` is
    /// lexed), avoiding reading sub-agent transcripts to EOF only to discard them.
    #[serde(default, rename = "subagent", deserialize_with = "reject_non_null_subagent")]
    _subagent: (),
    #[serde(default, deserialize_with = "deserialize_array_len")]
    messages: usize,
    #[serde(default)]
    archived: bool,
}

fn reject_non_null_subagent<'de, D>(deserializer: D) -> Result<(), D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<serde::de::IgnoredAny>::deserialize(deserializer)?;
    if opt.is_some() {
        return Err(serde::de::Error::custom("subagent transcript skipped"));
    }
    Ok(())
}

fn deserialize_array_len<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct LenVisitor;
    impl<'de> serde::de::Visitor<'de> for LenVisitor {
        type Value = usize;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON array of messages")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<usize, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut count = 0usize;
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                count += 1;
            }
            Ok(count)
        }
    }
    deserializer.deserialize_seq(LenVisitor)
}

#[derive(Default)]
struct ChatWriteState {
    last_seq: u64,
    deleted: bool,
    archived_override: Option<bool>,
    max_prompt_tokens: u64,
    max_completion_tokens: u64,
    max_cost_usd: f64,
}

impl ChatWriteState {
    fn has_sticky_state(&self) -> bool {
        self.deleted
            || self.archived_override.is_some()
            || self.max_prompt_tokens > 0
            || self.max_completion_tokens > 0
            || self.max_cost_usd > 0.0
    }

    fn absorb_metrics(&mut self, prompt: u64, completion: u64, cost_usd: f64) {
        self.max_prompt_tokens = self.max_prompt_tokens.max(prompt);
        self.max_completion_tokens = self.max_completion_tokens.max(completion);
        if cost_usd.is_finite() {
            self.max_cost_usd = self.max_cost_usd.max(cost_usd);
        }
    }
}

struct ChatWriteGate {
    next_seq: std::sync::atomic::AtomicU64,
    state: std::sync::Mutex<ChatWriteState>,
}

impl ChatWriteGate {
    fn new() -> Self {
        Self {
            next_seq: std::sync::atomic::AtomicU64::new(1),
            state: std::sync::Mutex::new(ChatWriteState::default()),
        }
    }

    fn reserve_seq(&self) -> u64 {
        self.next_seq
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    }
}

fn chat_write_gates_table()
-> &'static std::sync::Mutex<std::collections::HashMap<PathBuf, std::sync::Arc<ChatWriteGate>>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    // Retain strong `Arc<ChatWriteGate>` entries (pruned when exceeding 256 idle paths) so
    // monotonic `last_seq` and `max_*` metrics survive between `update_session_metrics` and a
    // subsequent `save_async` call on the same chat file.
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<ChatWriteGate>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn chat_write_gate(path: &Path) -> std::sync::Arc<ChatWriteGate> {
    use std::sync::Arc;
    let table = chat_write_gates_table();
    let mut map = table.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = map.get(path) {
        return Arc::clone(existing);
    }
    if map.len() >= 256 {
        map.retain(|_, v| {
            Arc::strong_count(v) > 1
                || v.state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .has_sticky_state()
        });
        // Hard safety cap so unbounded long-running processes cannot leak memory forever.
        if map.len() >= 4096 {
            map.retain(|_, v| {
                Arc::strong_count(v) > 1
                    || v.state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .deleted
            });
        }
    }
    let gate = Arc::new(ChatWriteGate::new());
    map.insert(path.to_path_buf(), Arc::clone(&gate));
    gate
}

/// Tombstones every tracked and on-disk chat write gate inside `dir` so any in-flight `save_async`
/// or `update_session_metrics` task on the blocking pool observes `deleted = true` instead of
/// recreating `dir` after `delete_all`.
fn tombstone_chat_write_gates_under(dir: &Path) {
    use std::sync::Arc;
    let mut gates: Vec<Arc<ChatWriteGate>> = {
        let map = chat_write_gates_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter(|(p, _)| p.starts_with(dir))
            .map(|(_, g)| Arc::clone(g))
            .collect()
    };
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if is_chat_json_path(&path) {
            gates.push(chat_write_gate(&path));
        }
    }
    for gate in gates {
        let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.deleted = true;
        guard.last_seq = u64::MAX;
    }
}

fn serialize_chat_bytes(chat: &Chat) -> serde_json::Result<Vec<u8>> {
    // Pre-size serialization buffer proportionally to message count to avoid repeated
    // power-of-two reallocations on long transcripts.
    let cap = (chat.messages.len().saturating_mul(512)).clamp(4 * 1024, 2 * 1024 * 1024);
    let mut buf = Vec::with_capacity(cap);
    serde_json::to_writer(&mut buf, chat)?;
    Ok(buf)
}

fn write_private_json<T: Serialize + ?Sized>(path: &Path, value: &T) -> anyhow::Result<()> {
    let mut bytes = Vec::with_capacity(4 * 1024);
    serde_json::to_writer(&mut bytes, value)?;
    crate::fs_util::atomic_write_private(path, &bytes).map_err(anyhow::Error::from)
}

/// Deterministic alphanumeric project ID derived from a workspace folder path (for standalone CLI/TUI).
pub fn project_id_for_path(path: &Path) -> String {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in canonical.to_string_lossy().as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("p{hash:016x}")
}

/// Maximum characters preserved verbatim for a pinned originating user prompt across compactions.
const MAX_PINNED_USER_PROMPT_CHARS: usize = 1_500;

fn is_synthetic_harness_user_message(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.starts_with("Your previous response ")
        || trimmed.starts_with("Your previous message wrote a tool call")
        || trimmed.starts_with("Your previous tool call repeated degenerately")
        || trimmed.starts_with("Your previous reasoning repeated degenerately")
        || trimmed.starts_with("You stated your next action without invoking a tool")
        || trimmed.starts_with("[Previous reasoning ended here")
        || trimmed.starts_with("A project `stop` verification hook failed")
        || trimmed.starts_with("You marked the goal complete, but ")
        || trimmed.starts_with("Goal mode is active — do not stop early.")
}

/// Extracts the verbatim (bounded) originating user prompt to pin across compactions:
/// - For a mid-turn split (`messages[clamped]` is not `user`), pins the most recent genuine user
///   prompt before `clamped` so the active task's exact constraints stay anchored.
/// - For a clean turn boundary, pins the first genuine user prompt before `clamped` (falling back
///   to any previously pinned prompt).
fn extract_pinned_user_prompt(
    messages: &[Value],
    clear_start: usize,
    clamped: usize,
    previous_pinned: Option<&str>,
) -> Option<String> {
    let end = clamped.min(messages.len());
    let start = clear_start.min(end);
    let is_split_turn = end < messages.len() && messages[end]["role"].as_str() != Some("user");
    let extract_text = |msg: &Value| -> Option<String> {
        if msg["role"].as_str() != Some("user") {
            return None;
        }
        let text = match &msg["content"] {
            Value::String(s) => s.trim().to_string(),
            Value::Array(parts) => parts
                .iter()
                .filter(|p| {
                    !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                        && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
                        && matches!(p.get("type").and_then(Value::as_str), Some("text" | "input_text"))
                })
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if text.is_empty() || is_synthetic_harness_user_message(&text) {
            return None;
        }
        Some(crate::tools::clip(&text, MAX_PINNED_USER_PROMPT_CHARS))
    };

    let found = if is_split_turn {
        messages[start..end].iter().rev().find_map(extract_text)
    } else {
        messages[start..end].iter().find_map(extract_text)
    };
    found.or_else(|| {
        previous_pinned
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| crate::tools::clip(s, MAX_PINNED_USER_PROMPT_CHARS))
    })
}

const MAX_USER_CONSTRAINTS: usize = 8;
const MAX_SINGLE_CONSTRAINT_CHARS: usize = 200;
const MAX_TOTAL_CONSTRAINTS_CHARS: usize = 1_200;

/// Returns `true` when a user turn contains explicit correction or constraint phrasing worth
/// pinning verbatim across compactions so local models do not revert user overrides.
fn looks_like_user_constraint(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const MARKERS: &[&str] = &[
        "don't ",
        "dont ",
        "do not ",
        "never ",
        "avoid ",
        "instead",
        "actually,",
        "actually ",
        "no, ",
        "nope,",
        "stop ",
        "must ",
        "always ",
        "only use ",
        "keep ",
        "without ",
        "make sure ",
        "please don't",
        "not ",
        "revert ",
        "prefer ",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn truncate_constraint(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let mut out: String = prefix.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    } else {
        prefix
    }
}

fn normalize_inline(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Extracts concise, deduplicated user corrections/constraints from compacted user turns
/// (preserving prior constraints, keeping the most recent overrides when full, and skipping
/// the already-pinned originating prompt).
fn extract_user_constraints(
    messages: &[Value],
    scan_start: usize,
    clamped: usize,
    pinned_prompt: Option<&str>,
    previous: &[String],
) -> Vec<String> {
    let end = clamped.min(messages.len());
    let start = scan_start.min(end);
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut total_chars = 0usize;

    let mut push_item = |raw: &str| {
        let cleaned = normalize_inline(raw);
        if cleaned.is_empty() {
            return;
        }
        let clipped = truncate_constraint(&cleaned, MAX_SINGLE_CONSTRAINT_CHARS);
        let key = clipped.to_ascii_lowercase();
        if !seen.insert(key) {
            return;
        }
        let clipped_chars = clipped.chars().count();
        out.push(clipped);
        total_chars += clipped_chars;
        // Evict oldest constraints when full so newer user overrides always win.
        while (out.len() > MAX_USER_CONSTRAINTS || total_chars > MAX_TOTAL_CONSTRAINTS_CHARS)
            && out.len() > 1
        {
            let removed = out.remove(0);
            total_chars = total_chars.saturating_sub(removed.chars().count());
            seen.remove(&removed.to_ascii_lowercase());
        }
    };

    for prev in previous {
        push_item(prev);
    }

    let pinned_norm = pinned_prompt
        .map(|s| normalize_inline(s).to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    for msg in &messages[start..end] {
        if msg["role"].as_str() != Some("user") {
            continue;
        }
        let text = match &msg["content"] {
            Value::String(s) => s.trim().to_string(),
            Value::Array(parts) => parts
                .iter()
                .filter(|p| {
                    !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                        && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
                        && matches!(p.get("type").and_then(Value::as_str), Some("text" | "input_text"))
                })
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if text.is_empty() || is_synthetic_harness_user_message(&text) {
            continue;
        }
        if let Some(pinned) = pinned_norm.as_deref() {
            let norm = normalize_inline(&text).to_ascii_lowercase();
            let norm_clipped =
                normalize_inline(&crate::tools::clip(&text, MAX_PINNED_USER_PROMPT_CHARS))
                    .to_ascii_lowercase();
            if norm == pinned || norm_clipped == pinned {
                continue;
            }
        }
        if looks_like_user_constraint(&text) {
            push_item(&text);
        }
    }
    out
}

/// Extracts the human-readable title seed from a user message's `content` (string or multimodal array).
pub fn user_message_title_source(content: &Value) -> Option<String> {
    match content {
        Value::String(s) => (!s.trim().is_empty()).then(|| s.clone()),
        Value::Array(parts) => {
            let text: String = parts
                .iter()
                .filter(|p| {
                    !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                        && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
                        && matches!(p.get("type").and_then(Value::as_str), Some("text" | "input_text"))
                })
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if !text.is_empty() {
                return Some(text);
            }
            let image_count = parts
                .iter()
                .filter(|p| matches!(p.get("type").and_then(Value::as_str), Some("image_url" | "input_image" | "image")))
                .count();
            if image_count == 1 {
                Some("Image".into())
            } else if image_count > 1 {
                Some(format!("{image_count} images"))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A chat's title: the start of its first message, on one line.
fn title(message: &str) -> String {
    let line = message.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= 60 {
        return line;
    }
    let cut: String = line.chars().take(57).collect();
    format!("{}…", cut.rsplit_once(' ').map_or(cut.as_str(), |(start, _)| start))
}

/// Extracts plain searchable text from a chat message `content` field, skipping
/// base64 image URLs and binary payloads.
fn extract_searchable_message_text(content: &Value) -> std::borrow::Cow<'_, str> {
    match content {
        Value::String(s) => std::borrow::Cow::Borrowed(s.as_str()),
        Value::Array(parts) => std::borrow::Cow::Owned(
            parts
                .iter()
                .filter_map(|part| {
                    let kind = part.get("type").and_then(Value::as_str);
                    if matches!(kind, Some("image_url" | "input_image" | "image")) {
                        return None;
                    }
                    part.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| part.get("content").and_then(Value::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                })
                .collect::<Vec<_>>()
                .join(" "),
        ),
        _ => std::borrow::Cow::Borrowed(""),
    }
}

/// Zero-allocation ASCII case-insensitive substring search returning the matching byte offset.
fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let n = needle.as_bytes();
    if n.is_empty() {
        return Some(0);
    }
    let h = haystack.as_bytes();
    if n.len() > h.len() {
        return None;
    }
    let first_lo = n[0].to_ascii_lowercase();
    let first_hi = n[0].to_ascii_uppercase();
    let limit = h.len() - n.len();
    let mut i = 0usize;
    while i <= limit {
        let b = h[i];
        if (b == first_lo || b == first_hi) && h[i..i + n.len()].eq_ignore_ascii_case(n) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Builds a single-line UTF-8-safe snippet of up to `max_chars` characters centered
/// around the first case-insensitive occurrence of `anchor` in `text`.
///
/// Locates the match byte offset on `&text` first and normalizes only a bounded byte window
/// around the match so large tool outputs (100 KiB+) do not allocate full `Vec<char>` copies.
fn build_search_snippet(text: &str, anchor: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let match_byte = find_ascii_case_insensitive(text, anchor)
        .or_else(|| {
            anchor
                .split_whitespace()
                .next()
                .and_then(|tok| find_ascii_case_insensitive(text, tok))
        })
        .unwrap_or(0);

    let window_margin = max_chars.saturating_mul(8).max(512);
    let win_start = floor_char_boundary(text, match_byte.saturating_sub(window_margin));
    let win_end = ceil_char_boundary(
        text,
        match_byte
            .saturating_add(anchor.len())
            .saturating_add(window_margin),
    );
    let has_before = text[..win_start].chars().any(|c| !c.is_whitespace());
    let has_after = text[win_end..].chars().any(|c| !c.is_whitespace());

    let normalized = text[win_start..win_end]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let chars: Vec<char> = normalized.chars().collect();
    if chars.len() <= max_chars && !has_before && !has_after {
        return normalized;
    }
    let anchor_norm = anchor.split_whitespace().collect::<Vec<_>>().join(" ");
    let match_char_idx = find_ascii_case_insensitive(&normalized, &anchor_norm)
        .or_else(|| {
            anchor_norm
                .split_whitespace()
                .next()
                .and_then(|tok| find_ascii_case_insensitive(&normalized, tok))
        })
        .map(|byte_idx| normalized[..byte_idx].chars().count())
        .unwrap_or(0);
    let anchor_chars = anchor_norm.chars().count();
    let half = max_chars.saturating_sub(anchor_chars) / 2;
    let mut start = match_char_idx.saturating_sub(half);
    if start + max_chars > chars.len() {
        start = chars.len().saturating_sub(max_chars);
    }
    let end = (start + max_chars).min(chars.len());
    let slice: String = chars[start..end].iter().collect();
    let prefix = if start > 0 || has_before { "…" } else { "" };
    let suffix = if end < chars.len() || has_after { "…" } else { "" };
    format!("{prefix}{}{suffix}", slice.trim())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chats_are_saved_listed_forked_and_titled() {
        let root = std::env::temp_dir().join(format!("entropy-chats-{}", std::process::id()));
        let store = ChatStore::in_data_dir(&root);
        let mut chat = Chat::new("ab12");
        chat.messages.push(json!({"role": "user", "content": "Fix the   failing test in\nsrc/lib.rs please, it has been red since the refactor last week"}));
        chat.messages.push(json!({"role": "assistant", "content": "Looking into it."}));
        chat.messages.push(json!({"role": "user", "content": "Try a different approach"}));
        store.save(&mut chat).unwrap();
        assert_eq!(chat.title, "Fix the failing test in src/lib.rs please, it has been…");

        // Fork keeps messages up to the branch point and tracks parent.
        let forked = store.fork("ab12", &chat.id, 2).unwrap();
        assert_eq!(forked.messages.len(), 2);
        assert_eq!(forked.parent_id.as_deref(), Some(chat.id.as_str()));
        assert_eq!(forked.forked_at, Some(2));
        assert!(forked.title.ends_with("(branch)"));

        assert_eq!(store.list("ab12").len(), 2);
        assert_eq!(store.load("ab12", &chat.id).unwrap().messages.len(), 3);
        assert!(store.load("ab12", "../x").is_err() && store.load("../x", "ab").is_err());

        store.delete("ab12", &forked.id).unwrap();
        assert_eq!(store.list("ab12").len(), 1);
        store.delete_all("ab12");
        assert!(store.list("ab12").is_empty());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn multimodal_messages_derive_chat_titles() {
        let with_text = json!([
            {"type": "text", "text": "Why is this button misaligned?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]);
        assert_eq!(
            user_message_title_source(&with_text).as_deref(),
            Some("Why is this button misaligned?")
        );
        let one_image = json!([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]);
        assert_eq!(user_message_title_source(&one_image).as_deref(), Some("Image"));
    }

    #[test]
    fn subagent_child_chats_persist_and_stay_out_of_top_level_list() {
        let root = std::env::temp_dir().join(format!("entropy-subchats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut parent = Chat::new("p1");
        parent.messages.push(json!({"role": "user", "content": "Inspect workspace"}));
        store.save(&mut parent).unwrap();

        let mut child = Chat::new_subagent("p1", &parent.id, "call_1", "Explore", "Find tests", "qwen3-coder");
        child.messages.push(json!({"role": "user", "content": "Locate tests"}));
        child.messages.push(json!({"role": "assistant", "content": "Found 4 test files."}));
        store.save(&mut child).unwrap();

        // Top-level list only contains the parent chat.
        let top = store.list("p1");
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].id, parent.id);

        // Child listing returns linked sub-agent chats.
        let children = store.list_children("p1", &parent.id);
        assert_eq!(children.len(), 1);
        let meta = children[0].subagent.as_ref().unwrap();
        assert_eq!(meta.parent_chat, parent.id);
        assert_eq!(meta.call_id, "call_1");
        assert_eq!(meta.role, "Explore");
        assert_eq!(meta.model, "qwen3-coder");
        assert!(store.find_child_by_call("p1", &parent.id, "call_1").is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_state_persists_resets_on_compaction_and_trims_on_fork() {
        let root = std::env::temp_dir().join(format!("entropy-prune-persist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut chat = Chat::new("p1");
        let make_call = |id: &str| {
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": id, "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            })
        };
        chat.messages = vec![
            json!({"role": "user", "content": "one"}),
            make_call("c1"),
            json!({"role": "tool", "tool_call_id": "c1", "content": "x".repeat(1000)}),
            make_call("c2"),
            json!({"role": "tool", "tool_call_id": "c2", "content": "y".repeat(1000)}),
            make_call("c3"),
            json!({"role": "tool", "tool_call_id": "c3", "content": "recent"}),
        ];
        let mut active = crate::context::active_messages(&chat);
        let pruned = crate::context::emergency_prune_tool_outputs(&mut active, &mut chat.prune_state);
        assert_eq!(pruned, 2);
        store.save(&mut chat).unwrap();

        let reloaded = store.load("p1", &chat.id).unwrap();
        assert_eq!(reloaded.prune_state.pruned_count(), 2);
        assert_eq!(reloaded.prune_state.epoch, 1);

        // Forking before `c2` retains only `c1` in prune_state.
        let forked = reloaded.fork(3);
        assert_eq!(forked.prune_state.pruned_count(), 1);

        // Compaction retains pruned IDs still in the tail (`c2`) and resets once none remain.
        let mut compacted = reloaded;
        compacted.set_compaction(3, "Summary".into());
        assert_eq!(compacted.prune_state.pruned_count(), 1);
        compacted.set_compaction(7, "Full summary".into());
        assert!(compacted.prune_state.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn detects_and_reconciles_dangling_tool_calls_with_replay_policy() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "check and run"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"a.rs"}"#}},
                    {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}
                ]
            }),
            // Only c1 finished before crash; c2 is missing, and a new user prompt follows.
            json!({"role": "tool", "tool_call_id": "c1", "content": "fn main() {}"}),
            json!({"role": "user", "content": "what happened?"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c3", "type": "function", "function": {"name": "grep", "arguments": r#"{"pattern":"foo"}"#}}
                ]
            }),
        ];
        chat.set_compaction(3, "Earlier summary".into());

        let dangling = chat.dangling_tool_calls();
        assert_eq!(dangling.len(), 2);
        assert_eq!(dangling[0].call.id, "c2");
        assert!(!dangling[0].at_tail);
        assert_eq!(dangling[1].call.id, "c3");
        assert!(dangling[1].at_tail);

        let report = chat.reconcile_interrupted();
        assert_eq!(report.repaired_calls, 2);
        assert_eq!(report.interrupted_unsafe_calls, 1);
        assert!(chat.dangling_tool_calls().is_empty());
        // Synthetic receipt for `c2` inserted right after `c1`, BEFORE the follow-up user message.
        assert_eq!(chat.messages[3]["role"], "tool");
        assert_eq!(chat.messages[3]["tool_call_id"], "c2");
        assert!(chat.messages[3]["content"].as_str().unwrap().contains("may have partially executed"));
        // Compaction `before_index` shifted by +1 because c2 was inserted before index 3.
        assert_eq!(chat.compaction.as_ref().unwrap().before_index, 4);
        assert_eq!(chat.messages[4]["role"], "user");
        // Synthetic receipt for `c3` (safe read-only) appended at tail.
        assert_eq!(chat.messages[6]["role"], "tool");
        assert_eq!(chat.messages[6]["tool_call_id"], "c3");
        assert!(chat.messages[6]["content"].as_str().unwrap().contains("read-only"));
    }

    #[test]
    fn persists_checkpoints_reconciles_orphaned_subagents_and_skips_sidecars_in_list() {
        let root = std::env::temp_dir().join(format!("entropy-durable-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut parent = Chat::new("p1");
        parent.messages.push(json!({"role": "user", "content": "Refactor module"}));
        parent.messages.push(json!({"role": "assistant", "content": "Done."}));
        store.save(&mut parent).unwrap();

        let mut files = std::collections::BTreeMap::new();
        files.insert(PathBuf::from("/tmp/demo.rs"), Some(b"fn old() {}".to_vec()));
        let ckpt = TurnCheckpoint {
            turn_message_index: 0,
            label: "Refactor module".into(),
            files,
            git_tree_before: None,
            git_repo_root: None,
        };
        store
            .save_checkpoints("p1", &parent.id, std::slice::from_ref(&ckpt))
            .unwrap();

        let loaded_ckpts = store.load_checkpoints("p1", &parent.id);
        assert_eq!(loaded_ckpts, vec![ckpt]);

        // Orphaned running sub-agent with a dangling tool call gets marked interrupted.
        let mut child = Chat::new_subagent("p1", &parent.id, "call_sub", "Explore", "Scan", "local");
        child.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "s1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }));
        store.save(&mut child).unwrap();

        assert_eq!(store.reconcile_orphaned_subagents("p1", &parent.id), 1);
        let reloaded_child = store.find_child_by_call("p1", &parent.id, "call_sub").unwrap();
        assert_eq!(
            reloaded_child.subagent.as_ref().unwrap().status.as_deref(),
            Some("interrupted")
        );
        assert!(reloaded_child.dangling_tool_calls().is_empty());

        // `list` uses lightweight header parsing, counts messages, and ignores `.checkpoints.json`.
        let list = store.list("p1");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, parent.id);
        assert_eq!(list[0].message_count, 2);

        // Deleting the chat cleans up its checkpoint sidecar.
        store.delete("p1", &parent.id).unwrap();
        assert!(store.load_checkpoints("p1", &parent.id).is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn search_ranks_title_phrase_and_cross_message_hits_and_skips_subagents_and_images() {
        let root = std::env::temp_dir().join(format!("entropy-search-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        // Chat 1: exact phrase in title (should rank #1).
        let mut c1 = Chat::new("proj");
        c1.messages.push(json!({"role": "user", "content": "Fix Landlock sandbox fallback on Linux"}));
        c1.messages.push(json!({"role": "assistant", "content": "Checking crates/entropy/src/sandbox.rs."}));
        store.save(&mut c1).unwrap();

        // Chat 2: multi-word terms split across messages (cross-message AND match).
        let mut c2 = Chat::new("proj");
        c2.messages.push(json!({"role": "user", "content": "Investigate sandbox rules on Ubuntu"}));
        c2.messages.push(json!({"role": "assistant", "content": "The fallback path uses landlock ABI v3."}));
        store.save(&mut c2).unwrap();

        // Chat 3: hit inside compaction summary + base64 image containing fake substring.
        let mut c3 = Chat::new("proj");
        c3.messages.push(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Look at this screenshot"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,landlockfallbackBASE64"}}
            ]
        }));
        c3.compaction = Some(Compaction {
            before_index: 4,
            summary: "Decided on Landlock fallback for Linux kernels >= 5.13.".into(),
            created: 1,
            read_files: Vec::new(),
            modified_files: Vec::new(),
            tasks: Vec::new(),
            pinned_user_prompt: None,
            user_constraints: Vec::new(),
        });
        store.save(&mut c3).unwrap();

        // Sub-agent child chat should never show up in top-level search hits.
        let mut child = Chat::new_subagent("proj", &c1.id, "call_1", "Explore", "Landlock fallback", "local");
        child.messages.push(json!({"role": "assistant", "content": "Landlock sandbox fallback"}));
        store.save(&mut child).unwrap();

        let hits = store.search("proj", "landlock fallback", 10);
        assert_eq!(hits.len(), 3, "expected 3 top-level chats, got: {hits:?}");
        assert_eq!(
            hits[0].chat_id, c3.id,
            "exact phrase match in compaction summary should rank ahead of non-adjacent matches"
        );
        assert_eq!(hits[0].role, "summary");
        // Verify all three top-level chats matched and subagent was excluded.
        let ids: Vec<&str> = hits.iter().map(|h| h.chat_id.as_str()).collect();
        assert!(!ids.contains(&child.id.as_str()));

        // Base64-only payload should not produce a match.
        assert!(store.search("proj", "landlockfallbackBASE64", 10).is_empty());

        // Exact title phrase ranks above body-only hit.
        let title_hits = store.search("proj", "Landlock sandbox", 10);
        assert_eq!(title_hits.len(), 2);
        assert_eq!(title_hits[0].chat_id, c1.id);
        assert_eq!(title_hits[0].role, "title");

        // Blank query returns empty.
        assert!(store.search("proj", "   ", 10).is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn reconcile_orphaned_subagents_async_offloads_and_repairs() {
        let root = std::env::temp_dir().join(format!("entropy-orphan-async-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut parent = Chat::new("p1");
        parent.messages.push(json!({"role": "user", "content": "Run check"}));
        store.save(&mut parent).unwrap();

        let mut child = Chat::new_subagent("p1", &parent.id, "call_async", "Explore", "Scan", "local");
        child.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "s_async", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }));
        store.save(&mut child).unwrap();

        let count = store
            .reconcile_orphaned_subagents_async("p1", &parent.id)
            .await;
        assert_eq!(count, 1);
        let reloaded = store.find_child_by_call("p1", &parent.id, "call_async").unwrap();
        assert_eq!(
            reloaded.subagent.as_ref().unwrap().status.as_deref(),
            Some("interrupted")
        );
        assert!(reloaded.dangling_tool_calls().is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn search_matches_queries_containing_json_escaped_quotes_and_backslashes() {
        let root = std::env::temp_dir().join(format!("entropy-search-esc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut c1 = Chat::new("proj");
        c1.messages.push(json!({
            "role": "user",
            "content": r#"Inspect "error" handling in src\main.rs with regex \d+."#
        }));
        store.save(&mut c1).unwrap();

        let quote_hits = store.search("proj", r#""error""#, 10);
        assert_eq!(quote_hits.len(), 1);
        assert_eq!(quote_hits[0].chat_id, c1.id);

        let backslash_hits = store.search("proj", r"src\main.rs", 10);
        assert_eq!(backslash_hits.len(), 1);
        assert_eq!(backslash_hits[0].chat_id, c1.id);

        let regex_hits = store.search("proj", r"regex \d+", 10);
        assert_eq!(regex_hits.len(), 1);
        assert_eq!(regex_hits[0].chat_id, c1.id);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn chat_serializes_metadata_before_messages_and_scans_prefix_for_new_and_legacy_headers() {
        use std::io::Seek as _;

        let root = std::env::temp_dir().join(format!("entropy-header-prefix-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut child = Chat::new_subagent("p1", "parent01", "call_big", "Explore", "Big scan", "local");
        child.messages.push(json!({
            "role": "assistant",
            "content": "x".repeat(120_000),
        }));
        store.save(&mut child).unwrap();

        let child_path = root.join("chats/p1").join(format!("{}.json", child.id));
        let raw = std::fs::read_to_string(&child_path).unwrap();
        let sub_pos = raw.find("\"subagent\"").expect("missing subagent field");
        let msg_pos = raw.find("\"messages\"").expect("missing messages field");
        assert!(
            sub_pos < msg_pos,
            "expected subagent ({sub_pos}) before messages ({msg_pos})"
        );

        let mut f = std::fs::File::open(&child_path).unwrap();
        let header = read_child_parent_header(&mut f).expect("prefix scan should parse header");
        let meta = header.subagent.expect("subagent metadata expected");
        assert_eq!(meta.parent_chat, "parent01");
        assert_eq!(meta.call_id, "call_big");
        assert_eq!(meta.status.as_deref(), Some("running"));
        let pos = f.stream_position().unwrap() as usize;
        assert!(
            pos <= CHILD_HEADER_PREFIX_BYTES,
            "header scan read {pos} bytes (should stop in prefix before 120KB messages)"
        );

        // Legacy-order file where `subagent` appears AFTER large `messages` must still parse.
        let legacy_path = root.join("chats/p1/legacy01.json");
        let legacy_json = json!({
            "id": "legacy01",
            "project": "p1",
            "title": "Legacy child",
            "created": 100,
            "updated": 100,
            "messages": [{"role": "assistant", "content": "y".repeat(20_000)}],
            "subagent": {
                "parent_chat": "parent01",
                "call_id": "call_legacy",
                "role": "Explore",
                "model": "local",
                "status": "completed"
            }
        });
        std::fs::write(&legacy_path, serde_json::to_string(&legacy_json).unwrap()).unwrap();
        let mut lf = std::fs::File::open(&legacy_path).unwrap();
        let legacy_header = read_child_parent_header(&mut lf).expect("legacy fallback should parse");
        let legacy_meta = legacy_header.subagent.expect("legacy subagent expected");
        assert_eq!(legacy_meta.parent_chat, "parent01");
        assert_eq!(legacy_meta.call_id, "call_legacy");
        assert_eq!(legacy_meta.status.as_deref(), Some("completed"));
        assert!(store.find_child_by_call("p1", "parent01", "call_legacy").is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reconcile_orphaned_subagents_skips_completed_and_interrupted_children() {
        let root = std::env::temp_dir().join(format!("entropy-orphan-skip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut parent = Chat::new("p1");
        store.save(&mut parent).unwrap();

        // Completed child: must be skipped without rewriting.
        let mut completed = Chat::new_subagent("p1", &parent.id, "call_done", "Explore", "Done", "local");
        completed.subagent.as_mut().unwrap().status = Some("completed".into());
        store.save(&mut completed).unwrap();
        let completed_path = root.join("chats/p1").join(format!("{}.json", completed.id));
        let completed_before = std::fs::read(&completed_path).unwrap();

        // Already-interrupted child: must also be skipped without rewriting.
        let mut interrupted = Chat::new_subagent("p1", &parent.id, "call_int", "Explore", "Int", "local");
        interrupted.subagent.as_mut().unwrap().status = Some("interrupted".into());
        store.save(&mut interrupted).unwrap();
        let interrupted_path = root.join("chats/p1").join(format!("{}.json", interrupted.id));
        let interrupted_before = std::fs::read(&interrupted_path).unwrap();

        // Synthesizing child with dangling tool call: must be reconciled and marked interrupted.
        let mut synth = Chat::new_subagent("p1", &parent.id, "call_synth", "Explore", "Synth", "local");
        synth.subagent.as_mut().unwrap().status = Some("synthesizing".into());
        synth.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }));
        store.save(&mut synth).unwrap();

        // Legacy child with `status: None` and dangling tool call: must still repair transcript.
        let mut legacy = Chat::new_subagent("p1", &parent.id, "call_none", "Explore", "Legacy", "local");
        legacy.subagent.as_mut().unwrap().status = None;
        legacy.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }));
        store.save(&mut legacy).unwrap();

        assert_eq!(store.reconcile_orphaned_subagents("p1", &parent.id), 1);
        assert_eq!(std::fs::read(&completed_path).unwrap(), completed_before);
        assert_eq!(std::fs::read(&interrupted_path).unwrap(), interrupted_before);

        let synth_after = store.find_child_by_call("p1", &parent.id, "call_synth").unwrap();
        assert_eq!(synth_after.subagent.as_ref().unwrap().status.as_deref(), Some("interrupted"));
        assert!(synth_after.dangling_tool_calls().is_empty());

        let legacy_after = store.find_child_by_call("p1", &parent.id, "call_none").unwrap();
        assert!(legacy_after.dangling_tool_calls().is_empty());

        // Second pass finds nothing left to repair.
        assert_eq!(store.reconcile_orphaned_subagents("p1", &parent.id), 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reconcile_interrupted_fast_path_leaves_clean_chat_unchanged() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "hi"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "assistant", "content": "done"}),
        ];
        chat.set_compaction(2, "Summary".into());
        let before = chat.messages.clone();

        let report = chat.reconcile_interrupted();
        assert!(report.is_empty());
        assert_eq!(chat.messages, before);
        assert_eq!(chat.compaction.as_ref().unwrap().before_index, 2);
    }

    #[test]
    fn reconcile_interrupted_reports_edit_status_from_recorded_fingerprints() {
        let dir = std::env::temp_dir().join(format!("entropy-reconcile-edit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f.txt"), "old\n").unwrap();
        let args = json!({"path": "f.txt", "content": "new\n"}).to_string();
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "w1", "type": "function", "function": {"name": "write", "arguments": args}},
                {"id": "b1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"make\"}"}},
            ]}),
            json!({"role": "user", "content": "later message"}),
        ];
        chat.pending_edits.insert(
            "w1".into(),
            crate::edit_journal::record_for_call("write", &args, &dir).unwrap(),
        );

        let report = chat.reconcile_interrupted();
        assert_eq!(report.repaired_calls, 2);
        let content = |id: &str| {
            chat.messages
                .iter()
                .find(|m| m["tool_call_id"] == id)
                .and_then(|m| m["content"].as_str())
                .unwrap()
                .to_string()
        };
        assert!(content("w1").contains("NOT applied"), "{}", content("w1"));
        assert!(content("b1").contains("may have partially executed"), "{}", content("b1"));
        assert!(chat.pending_edits.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn save_async_updates_metadata_derives_title_and_persists() {
        let root = std::env::temp_dir().join(format!("entropy-save-async-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut chat = Chat::new("p1");
        chat.updated = 0;
        chat.messages.push(json!({"role": "user", "content": "Investigate async chat persistence"}));
        store.save_async(&mut chat).await.unwrap();

        assert!(chat.updated > 0);
        assert_eq!(chat.title, "Investigate async chat persistence");
        let loaded = store.load("p1", &chat.id).unwrap();
        assert_eq!(loaded.title, chat.title);
        assert_eq!(loaded.updated, chat.updated);
        assert_eq!(loaded.messages.len(), 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_checkpoints_backs_up_corrupt_sidecar_instead_of_silently_losing_it() {
        let root = std::env::temp_dir().join(format!("entropy-corrupt-ckpt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChatStore::in_data_dir(&root);

        let mut chat = Chat::new("p1");
        store.save(&mut chat).unwrap();
        let sidecar = root.join("chats/p1").join(format!("{}.checkpoints.json", chat.id));
        let corrupt_payload = "{not valid json [[[";
        std::fs::write(&sidecar, corrupt_payload).unwrap();

        // Loading corrupt sidecar returns empty AND moves corrupt file to a `.corrupt.*` backup.
        let loaded = store.load_checkpoints("p1", &chat.id);
        assert!(loaded.is_empty());
        assert!(!sidecar.exists(), "corrupt sidecar should be moved aside");

        let backups: Vec<PathBuf> = std::fs::read_dir(root.join("chats/p1"))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&format!("{}.checkpoints.json.corrupt.", chat.id)))
            })
            .collect();
        assert_eq!(backups.len(), 1, "expected exactly one corrupt backup file");
        assert_eq!(std::fs::read_to_string(&backups[0]).unwrap(), corrupt_payload);

        // Saving new checkpoints succeeds while preserving the corrupt backup file.
        let mut files = std::collections::BTreeMap::new();
        files.insert(PathBuf::from("/tmp/a.rs"), Some(b"ok".to_vec()));
        let fresh = TurnCheckpoint {
            turn_message_index: 0,
            label: "fresh".into(),
            files,
            git_tree_before: None,
            git_repo_root: None,
        };
        store
            .save_checkpoints("p1", &chat.id, std::slice::from_ref(&fresh))
            .unwrap();
        assert_eq!(store.load_checkpoints("p1", &chat.id), vec![fresh]);
        assert!(backups[0].exists(), "backup must remain preserved after save_checkpoints");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_search_snippet_handles_large_text_and_multibyte_utf8() {
        let padding = "αβγ─ ".repeat(20_000); // > 160 KiB multi-byte UTF-8
        let middle = format!("{padding}IMPORTANT_NEEDLE_TOKEN{padding}");
        let snip = build_search_snippet(&middle, "important_needle_token", 120);
        assert!(snip.contains("IMPORTANT_NEEDLE_TOKEN"), "snippet: {snip}");
        assert!(snip.starts_with('…') && snip.ends_with('…'), "snippet: {snip}");
        assert!(snip.chars().count() <= 122, "snippet too long: {}", snip.chars().count());

        let at_start = format!("TargetStartToken {padding}");
        let start_snip = build_search_snippet(&at_start, "targetstarttoken", 80);
        assert!(start_snip.starts_with("TargetStartToken"), "snippet: {start_snip}");
        assert!(start_snip.ends_with('…'), "snippet: {start_snip}");

        let at_end = format!("{padding} TargetEndToken");
        let end_snip = build_search_snippet(&at_end, "targetendtoken", 80);
        assert!(end_snip.starts_with('…'), "snippet: {end_snip}");
        assert!(end_snip.ends_with("TargetEndToken"), "snippet: {end_snip}");

        assert_eq!(build_search_snippet("short text", "short", 0), "");
        assert_eq!(build_search_snippet("  hello   \n  world ", "world", 50), "hello world");
    }

    #[test]
    fn top_level_chat_hits_prefix_header_fast_path_and_goal_nudges_are_synthetic() {
        let mut chat = Chat::new("Top-level chat");
        chat.messages.push(json!({"role": "user", "content": "x".repeat(20_000)}));
        let serialized = serde_json::to_string(&chat).unwrap();
        let prefix_len = serialized.len().min(8192);
        let parsed = scan_child_header_prefix(&serialized.as_bytes()[..prefix_len])
            .expect("top-level chat must resolve via 8 KiB prefix fast-path");
        assert!(parsed.subagent.is_none());

        assert!(is_synthetic_harness_user_message(
            "You marked the goal complete, but tests still fail."
        ));
        assert!(is_synthetic_harness_user_message(
            "Goal mode is active — do not stop early. Keep working."
        ));
    }

    #[test]
    fn compaction_after_clear_does_not_leak_pre_clear_user_prompt() {
        let mut chat = Chat::new("Clear isolation");
        chat.messages.push(json!({"role": "user", "content": "Secret pre-clear prompt"}));
        chat.messages.push(json!({"role": "assistant", "content": "Old answer"}));
        chat.clear_context();
        chat.messages.push(json!({"role": "user", "content": "Fresh post-clear prompt"}));
        chat.messages.push(json!({"role": "assistant", "content": "Fresh answer"}));
        chat.messages.push(json!({"role": "user", "content": "Follow-up"}));

        chat.set_compaction_with_files(4, "Summary".into(), vec![], vec![]);
        assert_eq!(
            chat.compaction
                .as_ref()
                .and_then(|c| c.pinned_user_prompt.as_deref()),
            Some("Fresh post-clear prompt")
        );
    }

    #[test]
    fn update_session_metrics_preserves_newer_messages_on_disk() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-chat-metrics-race-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ChatStore::at(&dir);
        let mut chat = Chat::new("Race test");
        chat.project = "proj1".into();
        chat.messages.push(json!({"role": "user", "content": "turn 1"}));
        store.save(&mut chat).unwrap();

        // Simulate next turn saving a second message before TurnFinished metrics flush runs.
        let mut newer = chat.clone();
        newer.messages.push(json!({"role": "user", "content": "turn 2"}));
        store.save(&mut newer).unwrap();

        // Detached metrics update must update tokens/cost without clobbering turn 2.
        store
            .update_session_metrics("proj1", &chat.id, 1200, 400, 0.05)
            .unwrap();

        let reloaded = store.load("proj1", &chat.id).unwrap();
        assert_eq!(reloaded.messages.len(), 2);
        assert_eq!(reloaded.messages[1]["content"], "turn 2");
        assert_eq!(reloaded.session_prompt_tokens, 1200);
        assert_eq!(reloaded.session_completion_tokens, 400);
        assert!((reloaded.session_cost_usd - 0.05).abs() < 1e-9);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn save_async_preserves_higher_concurrent_session_metrics() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-chat-async-metrics-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ChatStore::at(&dir);
        let mut chat = Chat::new("Async metrics test");
        chat.project = "proj1".into();
        chat.messages.push(json!({"role": "user", "content": "turn 1"}));
        store.save(&mut chat).unwrap();

        store
            .update_session_metrics("proj1", &chat.id, 3000, 900, 0.12)
            .unwrap();

        // Now save a chat clone whose in-memory metrics are still 0 — `save_async` must retain
        // the higher monotonic totals tracked in the per-chat write gate.
        chat.messages.push(json!({"role": "user", "content": "turn 2"}));
        store.save_async(&mut chat).await.unwrap();

        let reloaded = store.load("proj1", &chat.id).unwrap();
        assert_eq!(reloaded.messages.len(), 2);
        assert_eq!(reloaded.session_prompt_tokens, 3000);
        assert_eq!(reloaded.session_completion_tokens, 900);
        assert!((reloaded.session_cost_usd - 0.12).abs() < 1e-9);

        // Synchronous `save` must likewise retain higher monotonic metrics tracked in the write gate.
        let mut stale_sync = Chat::new("Async metrics test");
        stale_sync.id = chat.id.clone();
        stale_sync.project = "proj1".into();
        stale_sync.messages = chat.messages.clone();
        stale_sync.messages.push(json!({"role": "user", "content": "turn 3"}));
        store.save(&mut stale_sync).unwrap();

        let reloaded_sync = store.load("proj1", &chat.id).unwrap();
        assert_eq!(reloaded_sync.messages.len(), 3);
        assert_eq!(reloaded_sync.session_prompt_tokens, 3000);
        assert_eq!(reloaded_sync.session_completion_tokens, 900);
        assert!((reloaded_sync.session_cost_usd - 0.12).abs() < 1e-9);
        // `save_async` must also sync monotonic metrics back onto `&mut Chat` before serializing.
        assert_eq!(chat.session_prompt_tokens, 3000);
        assert_eq!(chat.session_completion_tokens, 900);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn delete_tombstone_prevents_resurrection_from_late_saves_or_metrics() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-chat-delete-tombstone-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ChatStore::at(&dir);
        let mut chat = Chat::new("Delete tombstone test");
        chat.project = "proj1".into();
        chat.messages.push(json!({"role": "user", "content": "hi"}));
        store.save(&mut chat).unwrap();

        store.delete("proj1", &chat.id).unwrap();
        assert!(store.load("proj1", &chat.id).is_err());

        // Late save / save_async / update_session_metrics on the deleted chat must be no-ops.
        chat.messages.push(json!({"role": "assistant", "content": "late"}));
        store.save_async(&mut chat).await.unwrap();
        store.save(&mut chat).unwrap();
        store
            .update_session_metrics("proj1", &chat.id, 500, 100, 0.02)
            .unwrap();
        assert!(
            store.load("proj1", &chat.id).is_err(),
            "deleted chat must never be resurrected on disk"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_markdown_and_json_include_full_history_and_redact_secrets() {
        let mut chat = Chat::new("proj1");
        chat.title = "Debug API auth".into();
        chat.goal = Some("Verify token handling".into());
        chat.tasks.push(TaskItem {
            id: "1".into(),
            title: "Check bearer token sk-ant-secret-1234567890".into(),
            status: TaskStatus::Done,
        });
        chat.messages.push(json!({
            "role": "user",
            "content": "Inspect key sk-ant-secret-1234567890"
        }));
        chat.messages.push(json!({
            "role": "assistant",
            "reasoning_content": "Let me inspect with ```bash``` fence",
            "content": "Checking file.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": { "name": "read", "arguments": "{\"path\":\"src/lib.rs\"}" }
            }]
        }));
        chat.messages.push(json!({
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "```rust\nconst K: &str = \"sk-ant-secret-1234567890\";\n```"
        }));
        // Compaction summary + full pre-compaction history are both included in export.
        chat.set_compaction(2, "Summary covering earlier turns".into());

        let masker = crate::secrets::SecretMasker::from_provider_env(
            &[],
            &[("API_KEY", "sk-ant-secret-1234567890")],
        );

        let md = chat.export_markdown(Some(&masker));
        assert!(md.contains("# Debug API auth"), "{md}");
        assert!(md.contains("Summary covering earlier turns"), "{md}");
        assert!(md.contains("Inspect key ⟦API_KEY: REDACTED:"), "{md}");
        assert!(md.contains("````text"), "fence must expand past triple backticks: {md}");
        assert!(
            !md.contains("sk-ant-secret-1234567890"),
            "secret must never leak in markdown export"
        );

        // After `/clear` + a follow-up turn, export still preserves all earlier messages and marks the boundary.
        chat.clear_context();
        chat.messages.push(json!({
            "role": "user",
            "content": "After clear"
        }));
        let md_after_clear = chat.export_markdown(Some(&masker));
        assert!(md_after_clear.contains("Context cleared here"), "{md_after_clear}");
        assert!(md_after_clear.contains("Inspect key ⟦API_KEY: REDACTED:"), "{md_after_clear}");
        assert!(md_after_clear.contains("After clear"), "{md_after_clear}");

        let raw_json = chat.export_json(Some(&masker)).unwrap();
        assert!(
            !raw_json.contains("sk-ant-secret-1234567890"),
            "secret must never leak in json export"
        );
        let parsed: Value = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["messages"].as_array().unwrap().len(), 4);
        assert_eq!(parsed["clear_before_index"], 3);

        let dir = std::env::temp_dir().join(format!("entropy-export-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out_path = dir.join(chat.default_export_filename(ExportFormat::Markdown));
        let written = chat
            .export_to_file(&out_path, ExportFormat::Markdown, Some(&masker))
            .unwrap();
        assert_eq!(written, md_after_clear.len());
        assert_eq!(std::fs::read_to_string(&out_path).unwrap(), md_after_clear);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_by_id_and_fork_into_project_recover_moved_workspace_session() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-chat-moved-cwd-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ChatStore::at(&dir);
        let mut orig = Chat::new("oldproject");
        orig.title = "Moved repo chat".into();
        orig.messages.push(json!({"role": "user", "content": "hello"}));
        orig.messages.push(json!({"role": "assistant", "content": "world"}));
        store.save(&mut orig).unwrap();

        let (found_proj, found_chat) = store
            .find_by_id(&orig.id)
            .unwrap()
            .expect("session should be discovered across projects");
        assert_eq!(found_proj, "oldproject");
        assert_eq!(found_chat.id, orig.id);

        let forked = store.fork_into_project(&found_chat, "newproject").unwrap();
        assert_eq!(forked.project, "newproject");
        assert_eq!(forked.parent_id.as_deref(), Some(orig.id.as_str()));
        assert_eq!(forked.messages.len(), 2);
        // Original session must remain intact under oldproject.
        let reloaded_orig = store.load("oldproject", &orig.id).unwrap();
        assert_eq!(reloaded_orig.messages.len(), 2);
        let reloaded_fork = store.load("newproject", &forked.id).unwrap();
        assert_eq!(reloaded_fork.messages.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_delete_does_not_poison_write_gate_and_delete_all_tombstones_gates() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-chat-gate-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ChatStore::at(&dir);
        let mut unsaved = Chat::new("proj");
        unsaved.messages.push(json!({"role": "user", "content": "hi"}));
        // Deleting an unsaved chat returns NotFound and must NOT permanently tombstone its gate.
        assert!(store.delete("proj", &unsaved.id).is_err());
        store.save(&mut unsaved).unwrap();
        assert!(store.load("proj", &unsaved.id).is_ok());

        // `delete_all` must tombstone tracked write gates so stale saves do not resurrect files.
        let gate_path = store.folder("proj").unwrap().join(format!("{}.json", unsaved.id));
        let gate = chat_write_gate(&gate_path);
        store.delete_all("proj");
        assert!(gate.state.lock().unwrap().deleted);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_markdown_summarizes_multimodal_tool_image_without_dumping_base64() {
        let mut chat = Chat::new("proj");
        chat.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_img",
                "type": "function",
                "function": {"name": "read", "arguments": "{\"path\":\"shot.png\"}"}
            }]
        }));
        chat.messages.push(json!({
            "role": "tool",
            "tool_call_id": "call_img",
            "content": [
                {"type": "text", "text": "Loaded image `shot.png` (100x100 PNG)"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA_SENSITIVE_BASE64_BLOB_ZZZZ"}}
            ]
        }));
        let md = chat.export_markdown(None);
        assert!(md.contains("Loaded image `shot.png` (100x100 PNG)"));
        assert!(md.contains("[Image attachment]"));
        assert!(!md.contains("AAAA_SENSITIVE_BASE64_BLOB_ZZZZ"));
        assert!(!md.contains("data:image/png;base64"));
    }

    #[tokio::test]
    async fn set_archived_survives_stale_concurrent_save_and_clears_on_unarchive() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-chat-archive-race-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ChatStore::at(&dir);
        let mut chat = Chat::new("proj");
        chat.messages.push(json!({"role": "user", "content": "hello"}));
        store.save(&mut chat).unwrap();

        // Simulate a stale in-flight turn clone that still has `archived = false`.
        let mut stale_turn_clone = chat.clone();
        stale_turn_clone
            .messages
            .push(json!({"role": "assistant", "content": "done"}));

        // User archives the thread before the dying turn flushes.
        store.set_archived("proj", &chat.id, true).unwrap();
        assert!(store.load("proj", &chat.id).unwrap().archived);

        // Stale sync and async saves must preserve `archived = true`.
        store.save_async(&mut stale_turn_clone).await.unwrap();
        let after_async = store.load("proj", &chat.id).unwrap();
        assert!(after_async.archived, "stale save_async must not clear archived flag");
        assert_eq!(after_async.messages.len(), 2);

        stale_turn_clone.archived = false;
        store.save(&mut stale_turn_clone).unwrap();
        assert!(
            store.load("proj", &chat.id).unwrap().archived,
            "stale sync save must not clear archived flag"
        );

        // Unarchiving clears the override so subsequent saves persist `archived = false`.
        store.set_archived("proj", &chat.id, false).unwrap();
        assert!(!store.load("proj", &chat.id).unwrap().archived);
        stale_turn_clone.archived = false;
        store.save(&mut stale_turn_clone).unwrap();
        assert!(!store.load("proj", &chat.id).unwrap().archived);

        // `exists()` reflects persistence lifecycle accurately.
        assert!(store.exists("proj", &chat.id));
        store.delete("proj", &chat.id).unwrap();
        assert!(!store.exists("proj", &chat.id));

        // Corrupt-file `set_archived` error must NOT poison `archived_override`.
        let mut chat2 = Chat::new("proj");
        chat2.messages.push(json!({"role": "user", "content": "hi"}));
        let corrupt_path = dir.join("proj").join(format!("{}.json", chat2.id));
        std::fs::write(&corrupt_path, b"{not valid json").unwrap();
        assert!(store.set_archived("proj", &chat2.id, true).is_err());
        chat2.archived = false;
        store.save(&mut chat2).unwrap();
        assert!(
            !store.load("proj", &chat2.id).unwrap().archived,
            "failed set_archived must not arm archived_override"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_markdown_includes_input_text_and_input_image_user_parts() {
        let mut chat = Chat::new("proj");
        chat.messages.push(json!({
            "role": "user",
            "content": [
                { "type": "input_text", "text": "Inspect this screenshot" },
                { "type": "input_image", "image_url": "data:image/png;base64,AAAA" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "BBBB" } }
            ]
        }));
        let md = chat.export_markdown(None);
        assert!(
            md.contains("Inspect this screenshot"),
            "export_markdown must include input_text parts:\n{md}"
        );
        assert_eq!(
            md.matches("_[Image attachment]_").count(),
            2,
            "export_markdown must include input_image and image parts:\n{md}"
        );
    }

    #[test]
    fn sync_system_prompt_freezes_prefix_and_emits_append_only_deltas() {
        let mut chat = Chat::new("proj");
        let build_prompt = "You are Entropy.\nTools: read, write, edit, bash.\nWorkspace: /repo.";
        let plan_prompt = "You are Entropy.\nTools: read.\nRead-only / Plan mode: file edits and shell commands are disabled.\nWorkspace: /repo.";

        // Turn 1: freezes the Build prompt with zero delta overhead.
        chat.messages.push(json!({"role": "user", "content": "Inspect lib.rs"}));
        let sys1 = chat.sync_system_prompt_for_turn(build_prompt);
        assert_eq!(sys1, build_prompt);
        assert!(chat.messages[0].get("entropy_runtime_delta").is_none());

        // Assistant responds on Turn 1.
        chat.messages.push(json!({"role": "assistant", "content": "Done."}));

        // Turn 2: user switches to Plan mode. Message 0 stays frozen; Turn 2 user carries delta.
        chat.messages.push(json!({"role": "user", "content": "Plan the refactor"}));
        let sys2 = chat.sync_system_prompt_for_turn(plan_prompt);
        assert_eq!(sys2, build_prompt, "Step-0 system prompt must stay byte-for-byte frozen");
        let wire2 = crate::context::active_messages(&chat);
        let u2_wire = wire2[2]["content"].as_str().unwrap();
        assert!(u2_wire.contains("<runtime_update>"), "{u2_wire}");
        assert!(u2_wire.contains("Read-only / Plan mode"), "{u2_wire}");
        assert!(u2_wire.ends_with("Plan the refactor"), "{u2_wire}");
        // Stored display content remains untouched for the TUI.
        assert_eq!(chat.messages[2]["content"], "Plan the refactor");

        // Turn 3: still in Plan mode -> no duplicate delta, prefix stays identical.
        chat.messages.push(json!({"role": "assistant", "content": "Here is the plan."}));
        chat.messages.push(json!({"role": "user", "content": "Looks good"}));
        let sys3 = chat.sync_system_prompt_for_turn(plan_prompt);
        assert_eq!(sys3, build_prompt);
        assert!(chat.messages[4].get("entropy_runtime_delta").is_none());

        // /clear resets the frozen prefix so the next turn picks up the current prompt cleanly.
        chat.clear_context();
        chat.messages.push(json!({"role": "user", "content": "Fresh task"}));
        let sys4 = chat.sync_system_prompt_for_turn(plan_prompt);
        assert_eq!(sys4, plan_prompt);
    }

    #[test]
    fn compaction_preserves_user_constraints_in_wire_summary() {
        let mut chat = Chat::new("proj");
        chat.messages.push(json!({"role": "user", "content": "Build a parser for log lines"}));
        chat.messages.push(json!({"role": "assistant", "content": "Using regex..."}));
        chat.messages.push(json!({"role": "user", "content": "No, don't use regex; keep it zero-alloc instead."}));
        chat.messages.push(json!({"role": "assistant", "content": "Switched to manual scanner."}));
        chat.messages.push(json!({"role": "user", "content": "Now add unit tests"}));

        chat.set_compaction_with_files(4, "Built zero-alloc log scanner.".into(), vec![], vec![]);
        let comp = chat.compaction.as_ref().unwrap();
        assert_eq!(comp.user_constraints.len(), 1);
        assert!(comp.user_constraints[0].contains("don't use regex"));

        let wire = crate::context::active_messages(&chat);
        let summary_text = wire[0]["content"].as_str().unwrap();
        assert!(summary_text.contains("<user_constraints>"), "{summary_text}");
        assert!(summary_text.contains("don't use regex"), "{summary_text}");

        // Repeated compactions with >200-char constraints must stay idempotent without nesting
        // omission markers or duplicating entries, and newer constraints evict oldest when full.
        let mut repeated = Chat::new("proj");
        let long_constraint = format!("Never use unsafe blocks because {}", "explanation ".repeat(30));
        repeated.messages.push(json!({"role": "user", "content": "Initial task"}));
        repeated.messages.push(json!({"role": "assistant", "content": "ok"}));
        repeated.messages.push(json!({"role": "user", "content": long_constraint}));
        repeated.messages.push(json!({"role": "assistant", "content": "ok"}));
        repeated.set_compaction_with_files(4, "s1".into(), vec![], vec![]);
        let first_pass = repeated.compaction.as_ref().unwrap().user_constraints.clone();
        assert_eq!(first_pass.len(), 1);
        assert!(first_pass[0].chars().count() <= 200);
        assert!(!first_pass[0].contains("omitted"));

        repeated.messages.push(json!({"role": "user", "content": "Always keep CLI flags backwards compatible."}));
        repeated.messages.push(json!({"role": "assistant", "content": "ok"}));
        repeated.set_compaction_with_files(6, "s2".into(), vec![], vec![]);
        let second_pass = repeated.compaction.as_ref().unwrap().user_constraints.clone();
        assert_eq!(second_pass.len(), 2, "must not duplicate long constraint: {second_pass:?}");
        assert_eq!(second_pass[0], first_pass[0]);

        // `sync_system_prompt_for_turn` must not retroactively mutate an earlier user turn
        // when the newest active message is an assistant message (e.g. `/continue`).
        let mut cont = Chat::new("proj");
        cont.messages.push(json!({"role": "user", "content": "Start"}));
        cont.messages.push(json!({"role": "assistant", "content": "Working..."}));
        cont.frozen_system_prompt = Some("SYS A".into());
        cont.last_system_prompt = Some("SYS A".into());
        let resolved = cont.sync_system_prompt_for_turn("SYS B");
        assert_eq!(resolved, "SYS B");
        assert!(
            cont.messages[0].get("entropy_runtime_delta").is_none(),
            "earlier user message must not be retroactively mutated on /continue"
        );
    }

    #[tokio::test]
    async fn set_archived_false_protects_against_later_stale_save() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-chat-unarchive-gate-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ChatStore::at(dir.clone());
        let mut chat = Chat::new("proj");
        chat.archived = true;
        store.save(&mut chat).unwrap();
        let mut stale_clone = chat.clone();

        store.set_archived("proj", &chat.id, false).unwrap();
        assert!(!store.load("proj", &chat.id).unwrap().archived);

        // A stale in-memory clone with `archived = true` saving AFTER unarchive must not
        // re-archive the thread on disk.
        stale_clone.messages.push(json!({"role": "user", "content": "hi"}));
        store.save_async(&mut stale_clone).await.unwrap();
        assert!(
            !store.load("proj", &chat.id).unwrap().archived,
            "stale save after set_archived(false) must not re-archive chat"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
