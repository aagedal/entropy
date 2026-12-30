//! Coding agent tools: `read`, `glob`, `grep`, `write`, `edit`, and sandboxed `bash`.
//!
//! Paths outside the project's folders are refused (with iterative symlink resolution so dangling
//! links cannot escape), and writes go only to writable folders. Shell execution is abstracted
//! behind [`CommandRunner`] so macOS Seatbelt, Linux VM (`container`), or test runners plug in
//! cleanly with zero platform coupling inside the harness.

mod apply_patch;
mod batch_query;
mod board;
mod compact_output;
mod git_read;
mod memory_tool;
mod outline;
mod process;
mod toolset;
mod web;
mod web_search;
mod workspace;
#[cfg(test)]
mod tests;

pub use apply_patch::{HunkLine, PatchHunk, PatchOp, apply_hunks_to_text, parse_patch};
pub use batch_query::BatchQueryProvider;
pub use board::{BoardEntry, BoardToolProvider, SwarmBoard};
pub use git_read::GitReadProvider;
pub use memory_tool::MemoryToolProvider;
pub use toolset::{ToolCategory, ToolId, ToolPreset, ToolSet, ToolSetConfig};

pub use compact_output::{clean_ansi_and_cr, compact_command_output};
#[cfg(any(target_os = "macos", target_os = "linux", test))]
pub(crate) use process::apply_noninteractive_env;
pub(crate) use process::{apply_noninteractive_git_ssh_env, interpolate_shell_template};
#[cfg(unix)]
pub(crate) use process::shell_single_quote;
pub(crate) use process::{
    bash_output_has_failure_footer, build_command_blocking, is_bash_failure_status_line,
    kill_process_group_async, spawn_tokio_command,
};
pub use process::{
    BackgroundProcessManager, BackgroundProcessSnapshot, CommandOutput, CommandRunner,
    CustomToolRegistry, DEFAULT_FOREGROUND_BACKGROUND_SECS, DEFAULT_IDLE_BACKGROUND_SECS,
    DEFAULT_TIMEOUT, ForegroundOutcome, HEADLESS_IDLE_BACKGROUND_SECS, LocalShellRunner,
    MAX_CONFIGURABLE_TIMEOUT, MAX_TIMEOUT, OUTPUT_HEAD, OUTPUT_TAIL, OutputCallback,
    PersistentShellRunner, ToolProvider, kill_process_group, run_process, run_process_streaming,
    run_process_with_stdin,
};
pub use web::{
    DEFAULT_WEB_FETCH_MAX_CHARS, HARD_WEB_FETCH_MAX_CHARS, WebFetchProvider, html_to_markdown,
    is_blocked_ip,
};
pub use web_search::{DEFAULT_WEB_SEARCH_MAX_CHARS, SearchHit, WebSearchProvider};
pub use workspace::{FileReadTracker, PostEditChecker, Workspace};

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use serde::{Deserialize, Serialize};

/// Characters of a tool result the model reads when no dynamic cap is supplied.
pub(super) const MAX_RESULT: usize = 30_000;

/// One folder visible to the workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceFolder {
    pub path: PathBuf,
    pub writable: bool,
}

/// What a tool does, for deciding whether to ask first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Reads,
    Changes,
    Runs,
}

pub fn kind(name: &str) -> Kind {
    match name {
        "write" | "edit" | "apply_patch" => Kind::Changes,
        "bash" => Kind::Runs,
        _ => Kind::Reads,
    }
}

/// Argument-aware variant of [`kind`] that classifies mutating `lsp` calls (`rename` and
/// `code_action` with `apply`) and `memory` writes as [`Kind::Changes`], while treating
/// `apply_patch(dry_run: true)` as [`Kind::Reads`].
pub fn kind_for_args(name: &str, raw_args: &str) -> Kind {
    if name == "lsp" && crate::lsp::is_lsp_mutating_args(raw_args) {
        return Kind::Changes;
    }
    if name == "apply_patch"
        && crate::wire::parse_tool_args_object(raw_args)
            .and_then(|v| v.get("dry_run").and_then(serde_json::Value::as_bool))
            == Some(true)
    {
        return Kind::Reads;
    }
    if name == "memory" {
        let op = crate::wire::parse_tool_args_object(raw_args).and_then(|v| {
            v.get("op")
                .and_then(serde_json::Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
        });
        if matches!(op.as_deref(), Some("add" | "remove")) {
            return Kind::Changes;
        }
        return Kind::Reads;
    }
    kind(name)
}

/// Whether an interrupted tool call can be automatically re-executed on crash recovery
/// (Pi-Durable-style replay policy).
///
/// Defaults to [`ReplayPolicy::Unsafe`] so side-effecting tools are never silently replayed
/// after an unexpected process termination; instead they settle as an explicit interrupted
/// receipt so the model inspects state before retrying.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReplayPolicy {
    /// Purely read-only / idempotent tool that is safe to re-run automatically if interrupted.
    Safe,
    /// Potentially side-effecting tool; must NOT be silently re-run on crash recovery.
    #[default]
    Unsafe,
}

/// Default replay policy for built-in Entropy tools.
///
/// Name-only checks treat `subagent` as `Unsafe` because `verify` and `worktree` sub-agents can
/// execute commands or edit files; callers that have the tool arguments should inspect
/// `SubagentMode::from_args(args).is_readonly()` to allow replaying `read_only` sub-agents.
pub fn replay_policy(name: &str) -> ReplayPolicy {
    match name {
        "read"
            | "glob"
            | "grep"
            | "git_read"
            | "batch"
            | "session_search"
            | "lsp"
            | "tasks"
            | "web_fetch"
            | "web_search"
        | "mcp_discover" | "mcp_resource" | "mcp_prompt" => {
            ReplayPolicy::Safe
        }
        _ => ReplayPolicy::Unsafe,
    }
}

/// Argument-aware variant of [`replay_policy`] that classifies mutating `lsp` calls (`rename`,
/// `code_action` with `apply`) as [`ReplayPolicy::Unsafe`], and `subagent` calls according to
/// whether they are read-only (excluding `apply_patch`).
pub fn replay_policy_for_args(name: &str, raw_args: &str) -> ReplayPolicy {
    if name == "subagent" {
        if raw_args.trim().is_empty() {
            return ReplayPolicy::Unsafe;
        }
        let parsed = crate::wire::parse_tool_args_object(raw_args);
        let Some(obj) = parsed.as_ref().and_then(serde_json::Value::as_object) else {
            // Fail closed on unparseable or non-object arguments so potentially mutating
            // calls are never silently replayed on crash recovery.
            return ReplayPolicy::Unsafe;
        };
        let is_apply_patch = match obj.get("apply_patch") {
            None | Some(serde_json::Value::Null) => false,
            Some(serde_json::Value::String(s)) => !s.trim().is_empty(),
            Some(_) => true,
        };
        let is_dry_run = obj
            .get("dry_run")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        if is_apply_patch {
            return if is_dry_run {
                ReplayPolicy::Safe
            } else {
                ReplayPolicy::Unsafe
            };
        }
        if obj
            .get("background")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            return ReplayPolicy::Unsafe;
        }
        if let Some(action) = obj.get("action").and_then(serde_json::Value::as_str) {
            return if matches!(action.trim().to_ascii_lowercase().as_str(), "status" | "wait") {
                ReplayPolicy::Safe
            } else {
                ReplayPolicy::Unsafe
            };
        }
        let mode = match obj.get("mode") {
            None | Some(serde_json::Value::Null) => crate::subagent::SubagentMode::ReadOnly,
            Some(serde_json::Value::String(s)) => crate::subagent::SubagentMode::parse(s),
            Some(_) => return ReplayPolicy::Unsafe,
        };
        return if mode.is_readonly() {
            ReplayPolicy::Safe
        } else {
            ReplayPolicy::Unsafe
        };
    }
    if name == "lsp" {
        if raw_args.trim().is_empty()
            || crate::wire::parse_tool_args_object(raw_args)
                .and_then(|v| v.as_object().cloned())
                .is_none()
        {
            return ReplayPolicy::Unsafe;
        }
        if crate::lsp::is_lsp_mutating_args(raw_args) {
            return ReplayPolicy::Unsafe;
        }
    }
    if name == "tasks" {
        let trimmed = raw_args.trim();
        if trimmed.is_empty() || trimmed == "{}" {
            return ReplayPolicy::Safe;
        }
        let parsed = crate::wire::parse_tool_args_object(trimmed);
        let Some(obj) = parsed.as_ref().and_then(serde_json::Value::as_object) else {
            return ReplayPolicy::Unsafe;
        };
        let is_mutating = ["items", "update", "remove", "clear"].iter().any(|k| {
            obj.get(*k).is_some_and(|v| match v {
                serde_json::Value::Null => false,
                serde_json::Value::Bool(b) => *b,
                serde_json::Value::Array(a) => *k == "items" || !a.is_empty(),
                _ => true,
            })
        });
        return if is_mutating {
            ReplayPolicy::Unsafe
        } else {
            ReplayPolicy::Safe
        };
    }
    if name == "apply_patch" {
        let is_dry_run = crate::wire::parse_tool_args_object(raw_args)
            .and_then(|v| v.get("dry_run").and_then(serde_json::Value::as_bool))
            .unwrap_or(false);
        return if is_dry_run {
            ReplayPolicy::Safe
        } else {
            ReplayPolicy::Unsafe
        };
    }
    if name == "memory" {
        let op = crate::wire::parse_tool_args_object(raw_args).and_then(|v| {
            v.get("op")
                .and_then(serde_json::Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
        });
        return if matches!(op.as_deref(), Some("read" | "list")) {
            ReplayPolicy::Safe
        } else {
            ReplayPolicy::Unsafe
        };
    }
    if name == "board" {
        let op = crate::wire::parse_tool_args_object(raw_args).and_then(|v| {
            v.get("op")
                .and_then(serde_json::Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
        });
        return if matches!(op.as_deref(), Some("list" | "read")) {
            ReplayPolicy::Safe
        } else {
            ReplayPolicy::Unsafe
        };
    }
    replay_policy(name)
}


/// Optional mapper translating virtual paths (such as `/workspace/...` in a Linux VM) to host paths.
pub trait PathMapper: Send + Sync {
    fn to_host(&self, path: &Path) -> Option<PathBuf>;
}

/// Optional host-delegated text file I/O (e.g. ACP `fs/read_text_file` & `fs/write_text_file`
/// so an editor serves unsaved dirty buffers and reflects agent edits in its own undo stack).
pub trait HostFileSystem: Send + Sync {
    /// Attempts to read UTF-8 text for `path` from the host.
    /// Returns `Ok(Some(text))` if served by the host, `Ok(None)` to fall back to local disk,
    /// or `Err(message)` on a hard error.
    fn read_text_file(
        &self,
        path: &Path,
    ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>>;

    /// Attempts to write UTF-8 `content` to `path` via the host.
    /// Returns `Ok(true)` if written by the host, `Ok(false)` to fall back to local disk,
    /// or `Err(message)` on a hard error.
    fn write_text_file(
        &self,
        path: &Path,
        content: &str,
    ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>>;

    /// Returns `true` when this host filesystem is an authoritative remote target (e.g. SSH)
    /// rather than a local editor overlay, so callers never fall back to local disk when a remote
    /// file is absent or fails to read.
    fn is_remote(&self) -> bool {
        false
    }
}

/// Dynamic inline tool-output character cap scaled to the model's context window:
/// ~5 KB at 16k, ~10 KB at 32k, ~16 KB at 64k, ~28 KB at 128k, ~48 KB at 256k, up to 84 KB at 1M+.
pub fn inline_output_cap(context_window: u64) -> usize {
    if context_window <= 16_384 {
        5_000
    } else if context_window <= 32_768 {
        let t = (context_window - 16_384) as f64 / 16_384.0;
        (5_000.0 + t * 5_000.0).round() as usize
    } else if context_window <= 65_536 {
        let t = (context_window - 32_768) as f64 / 32_768.0;
        (10_000.0 + t * 6_000.0).round() as usize
    } else if context_window <= 131_072 {
        let t = (context_window - 65_536) as f64 / 65_536.0;
        (16_000.0 + t * 12_000.0).round() as usize
    } else if context_window <= 262_144 {
        let t = (context_window - 131_072) as f64 / 131_072.0;
        (28_000.0 + t * 20_000.0).round() as usize
    } else {
        let t = ((context_window - 262_144) as f64 / 786_432.0).min(1.0);
        (48_000.0 + t * 36_000.0).round() as usize
    }
}

/// Tighter inline output cap for isolated sub-agents (`read_only` / `verify`) so parallel file
/// reads stay crisp (~10.6 KB on 64k local windows, scaling up to 32 KB on 256k–1M windows,
/// paired with automatic remaining-file outlines) without inflating sub-agent peak context.
pub fn subagent_inline_output_cap(context_window: u64) -> usize {
    let scaled = inline_output_cap(context_window).saturating_mul(2) / 3;
    if context_window <= 65_536 {
        scaled.clamp(4_000, 12_000)
    } else {
        scaled.clamp(12_000, 32_000)
    }
}

/// Upper bound for inline `bash` / `grep` / `glob` output even on 256k–1M context windows.
/// Deliberate `read` calls keep the full window-scaled [`inline_output_cap`] (48–84 KB) to avoid
/// pagination round-trips on large specs/source files, whereas verbose shell/search dumps offload
/// cleanly to disk beyond 28 KB instead of inflating every subsequent turn's prompt.
pub const MAX_NON_READ_INLINE_CAP: usize = 28_000;

/// Returns the effective inline character cap for `tool_name` given the session's window-scaled
/// `max_inline_chars`.
pub fn effective_tool_inline_cap(tool_name: &str, max_inline_chars: usize) -> usize {
    if matches!(tool_name, "bash" | "grep" | "glob") {
        max_inline_chars.min(MAX_NON_READ_INLINE_CAP)
    } else {
        max_inline_chars
    }
}

/// Sentinel `max_inline_chars` for [`Workspace::run_streaming_for_call_masked`] (and the
/// unsandboxed `bash` retry): return the full secret-masked output without offloading it to a temp
/// file, so `post-tool` rewrite (redaction) hooks see everything before any of it is written to
/// disk or advertised to the model. The caller offloads the rewritten text itself via
/// [`offload_tool_output_after_rewrite`].
pub(crate) const DEFER_OFFLOAD_INLINE_CAP: usize = usize::MAX;

/// Inline cap to request when executing `tool_name`: [`DEFER_OFFLOAD_INLINE_CAP`] when a rewrite
/// hook applies (`rewrite`), else `inline_cap`. `read` / `lsp` enforce their own structured budget
/// and are never offloaded, so they always keep `inline_cap`.
pub(crate) fn exec_inline_cap(tool_name: &str, inline_cap: usize, rewrite: bool) -> usize {
    if rewrite && !matches!(tool_name, "read" | "lsp") {
        DEFER_OFFLOAD_INLINE_CAP
    } else {
        inline_cap
    }
}

/// Offloads a tool result that ran with [`exec_inline_cap`] deferral, after `post-tool` rewrite
/// hooks redacted it, applying the same per-tool cap and head/tail split the tool would have used.
pub(crate) async fn offload_tool_output_after_rewrite(
    text: String,
    call_id: &str,
    tool_name: &str,
    inline_cap: usize,
    workspace_root: Option<PathBuf>,
) -> String {
    if matches!(tool_name, "read" | "lsp") || call_id.is_empty() {
        return text;
    }
    let head_pct = if tool_name == "bash" { 20 } else { 60 };
    offload_if_large_for_workspace_with_head_pct_async(
        text,
        call_id.to_string(),
        effective_tool_inline_cap(tool_name, inline_cap),
        workspace_root,
        head_pct,
    )
    .await
}

const MAX_OFFLOADED_REGISTRY_ENTRIES: usize = 256;

struct OffloadedEntry {
    scope: Option<PathBuf>,
    owned_temp: bool,
}

#[derive(Default)]
struct OffloadedRegistry {
    order: std::collections::VecDeque<PathBuf>,
    entries: std::collections::HashMap<PathBuf, OffloadedEntry>,
}

impl OffloadedRegistry {
    /// Inserts an already-canonicalized file/scope entry into the registry and returns any evicted
    /// `owned_temp` paths for the caller to unlink **outside** the registry mutex.
    fn insert_collecting_evicted(
        &mut self,
        canonical_file: PathBuf,
        canonical_scope: Option<PathBuf>,
        owned_temp: bool,
        limit: usize,
    ) -> Vec<PathBuf> {
        let mut evicted_owned = Vec::new();
        let entry = OffloadedEntry {
            scope: canonical_scope,
            owned_temp,
        };
        if self.entries.insert(canonical_file.clone(), entry).is_none() {
            self.order.push_back(canonical_file);
            while self.order.len() > limit {
                if let Some(evicted) = self.order.pop_front()
                    && let Some(removed) = self.entries.remove(&evicted)
                    && removed.owned_temp
                {
                    evicted_owned.push(evicted);
                }
            }
        }
        evicted_owned
    }

    #[cfg(test)]
    fn insert_with_limit(
        &mut self,
        canonical_file: PathBuf,
        workspace_scope: Option<PathBuf>,
        owned_temp: bool,
        limit: usize,
    ) {
        let canon_scope = workspace_scope.map(|w| std::fs::canonicalize(&w).unwrap_or(w));
        let evicted =
            self.insert_collecting_evicted(canonical_file, canon_scope, owned_temp, limit);
        for path in evicted {
            let _ = std::fs::remove_file(&path);
        }
    }

    fn matches(&self, canonical_file: &Path, canonical_workspace_scope: Option<&Path>) -> bool {
        let Some(entry) = self.entries.get(canonical_file) else {
            return false;
        };
        match (&entry.scope, canonical_workspace_scope) {
            (None, _) | (_, None) => true,
            (Some(reg), Some(ws)) => reg.as_path() == ws,
        }
    }
}

static OFFLOADED_REGISTRY_LEN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn offloaded_output_registry() -> &'static std::sync::Mutex<OffloadedRegistry> {
    static REGISTRY: std::sync::OnceLock<std::sync::Mutex<OffloadedRegistry>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| std::sync::Mutex::new(OffloadedRegistry::default()))
}

/// Removes all owned temporary files created by [`offload_if_large`] during this process.
/// Call on clean shutdown so offloaded tool outputs do not accumulate in the system temp dir.
pub fn cleanup_offloaded_outputs() {
    let owned: Vec<PathBuf> = {
        let mut guard = offloaded_output_registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let paths: Vec<PathBuf> = guard
            .entries
            .iter()
            .filter(|(_, e)| e.owned_temp)
            .map(|(p, _)| p.clone())
            .collect();
        guard.entries.clear();
        guard.order.clear();
        OFFLOADED_REGISTRY_LEN.store(0, std::sync::atomic::Ordering::Relaxed);
        paths
    };
    for path in owned {
        let _ = std::fs::remove_file(&path);
    }
}

/// If `text` exceeds `max_inline_chars`, writes the full output to `<tmp>/entropy-out-<call_id>.txt`
/// and returns a bounded head/tail snippet pointing to the file for on-demand `read(offset, limit)` / `grep`.
pub fn offload_if_large(text: &str, call_id: &str, max_inline_chars: usize) -> String {
    offload_if_large_for_workspace(text, call_id, max_inline_chars, None)
}

/// Workspace-scoped variant of [`offload_if_large`] so multi-session hosts (ACP/RPC/TUI) do not
/// allow one workspace to read another workspace's offloaded outputs.
pub(crate) fn offload_if_large_for_workspace(
    text: &str,
    call_id: &str,
    max_inline_chars: usize,
    workspace_root: Option<&Path>,
) -> String {
    offload_if_large_for_workspace_with_head_pct(text, call_id, max_inline_chars, workspace_root, 60)
}

/// Configurable head/tail split variant of [`offload_if_large_for_workspace`]: `head_pct` controls
/// the fraction of `max_inline_chars` kept from the start (`60` default, `20` for tail-heavy
/// `bash` build/test logs so errors and summaries at the end remain inline).
pub(crate) fn offload_if_large_for_workspace_with_head_pct(
    text: &str,
    call_id: &str,
    max_inline_chars: usize,
    workspace_root: Option<&Path>,
    head_pct: usize,
) -> String {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static OFFLOAD_SEQ: AtomicU64 = AtomicU64::new(1);

    // Never truncate/splice encoded multimodal tool image payloads (would corrupt base64 data URLs).
    if crate::attachments::is_encoded_tool_image(text) {
        return text.to_string();
    }

    // If a UI-only display envelope is attached (e.g. exact-match `edit` diff), size and offload
    // strictly against the compact LLM payload while preserving the UI display payload intact.
    let (llm_text, display_opt) = crate::attachments::split_tool_display(text);
    if llm_text.len() <= max_inline_chars {
        return text.to_string();
    }
    let count = llm_text.chars().count();
    if count <= max_inline_chars {
        return text.to_string();
    }
    let text = llm_text;
    let safe_id: String = call_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(48)
        .collect();
    let safe_id = if safe_id.is_empty() { "call".to_string() } else { safe_id };
    let seq = OFFLOAD_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut nonce = [0u8; 4];
    let _ = getrandom::fill(&mut nonce);
    let nonce_hex = hex::encode(nonce);
    let path = std::env::temp_dir().join(format!(
        "entropy-out-{pid}-{seq}-{nonce_hex}-{safe_id}.txt"
    ));

    let pct = head_pct.clamp(10, 90);
    let head_len = (max_inline_chars.saturating_mul(pct)) / 100;
    let tail_len = max_inline_chars.saturating_sub(head_len);
    let raw_head_end = text
        .char_indices()
        .nth(head_len)
        .map_or(text.len(), |(idx, _)| idx);
    let raw_tail_start = if tail_len == 0 {
        text.len()
    } else {
        text.char_indices()
            .rev()
            .nth(tail_len - 1)
            .map_or(0, |(idx, _)| idx)
    };
    let (head_end_byte, tail_start_byte) =
        snap_middle_cut_boundaries(text, raw_head_end, raw_tail_start);
    let head = &text[..head_end_byte];
    let tail = &text[tail_start_byte..];
    let omitted = text[head_end_byte..tail_start_byte.max(head_end_byte)]
        .chars()
        .count();
    let total_lines = text.lines().count();
    let omit_span = compute_omitted_line_span(text, head_end_byte, tail_start_byte, total_lines);

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let written = match opts.open(&path) {
        Ok(mut f) => match f.write_all(text.as_bytes()) {
            Ok(()) => true,
            Err(_) => {
                drop(f);
                let _ = std::fs::remove_file(&path);
                false
            }
        },
        Err(_) => false,
    };
    let offloaded = if written {
        let canonical = std::fs::canonicalize(&path).unwrap_or(path);
        let canon_scope =
            workspace_root.map(|w| std::fs::canonicalize(w).unwrap_or_else(|_| w.to_path_buf()));
        let (evicted, len) = {
            let mut reg = offloaded_output_registry()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let evicted = reg.insert_collecting_evicted(
                canonical.clone(),
                canon_scope,
                true,
                MAX_OFFLOADED_REGISTRY_ENTRIES,
            );
            (evicted, reg.entries.len())
        };
        OFFLOADED_REGISTRY_LEN.store(len, std::sync::atomic::Ordering::Release);
        for old in evicted {
            let _ = std::fs::remove_file(&old);
        }
        let saved_label = if text.contains("bytes omitted] …") || text.contains("bytes cut] …") {
            "captured output (middle truncated during command capture)"
        } else {
            "full output"
        };
        if let Some((start_line, end_line)) = omit_span {
            let suggested_limit = (end_line - start_line + 1).min(200);
            format!(
                "{head}\n… [{omitted} chars omitted (lines {start_line}–{end_line}); {saved_label} ({} bytes, {total_lines} lines) saved to {} — use `read(path, offset={start_line}, limit={suggested_limit})` or `grep`] …\n{tail}",
                text.len(),
                canonical.display()
            )
        } else {
            format!(
                "{head}\n… [{omitted} chars omitted; {saved_label} ({} bytes, {total_lines} lines) saved to {} — use `read(path, offset, limit)` or `grep`] …\n{tail}",
                text.len(),
                canonical.display()
            )
        }
    } else if let Some((start_line, end_line)) = omit_span {
        format!("{head}\n… [{omitted} chars omitted (lines {start_line}–{end_line})] …\n{tail}")
    } else {
        format!("{head}\n… [{omitted} chars omitted] …\n{tail}")
    };
    match display_opt {
        Some(display) => crate::attachments::encode_tool_with_display(&offloaded, display),
        None => offloaded,
    }
}

/// Async variant of [`offload_if_large`] that performs temp-file I/O on a blocking thread pool.
pub async fn offload_if_large_async(
    text: String,
    call_id: String,
    max_inline_chars: usize,
) -> String {
    offload_if_large_for_workspace_async(text, call_id, max_inline_chars, None).await
}

pub(crate) async fn offload_if_large_for_workspace_async(
    text: String,
    call_id: String,
    max_inline_chars: usize,
    workspace_root: Option<PathBuf>,
) -> String {
    offload_if_large_for_workspace_with_head_pct_async(
        text,
        call_id,
        max_inline_chars,
        workspace_root,
        60,
    )
    .await
}

pub(crate) async fn offload_if_large_for_workspace_with_head_pct_async(
    text: String,
    call_id: String,
    max_inline_chars: usize,
    workspace_root: Option<PathBuf>,
    head_pct: usize,
) -> String {
    let (llm_text, _) = crate::attachments::split_tool_display(&text);
    if crate::attachments::is_encoded_tool_image(&text) || llm_text.len() <= max_inline_chars {
        return text;
    }
    tokio::task::spawn_blocking(move || {
        offload_if_large_for_workspace_with_head_pct(
            &text,
            &call_id,
            max_inline_chars,
            workspace_root.as_deref(),
            head_pct,
        )
    })
    .await
    .unwrap_or_else(|e| format!("Error: failed to offload large tool output ({e})"))
}

/// Registers a harness-created temp file (such as an offloaded tool output or saved worktree patch)
/// scoped to `workspace_root` so that workspace's `read` / `apply_patch` may inspect it.
pub(crate) fn register_offloaded_output_file_for_workspace(
    path: PathBuf,
    workspace_root: Option<PathBuf>,
) {
    let canonical = std::fs::canonicalize(&path).unwrap_or(path);
    let canon_scope = workspace_root.map(|w| std::fs::canonicalize(&w).unwrap_or(w));
    let (evicted, len) = {
        let mut reg = offloaded_output_registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let evicted = reg.insert_collecting_evicted(
            canonical,
            canon_scope,
            false,
            MAX_OFFLOADED_REGISTRY_ENTRIES,
        );
        (evicted, reg.entries.len())
    };
    OFFLOADED_REGISTRY_LEN.store(len, std::sync::atomic::Ordering::Release);
    for old in evicted {
        let _ = std::fs::remove_file(&old);
    }
}

pub(crate) fn is_offloaded_output_file_for_workspace(real: &Path, workspace_root: &Path) -> bool {
    if OFFLOADED_REGISTRY_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let canonical = std::fs::canonicalize(real).unwrap_or_else(|_| real.to_path_buf());
    let canon_ws =
        std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let registered = offloaded_output_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .matches(&canonical, Some(&canon_ws));
    if !registered {
        return false;
    }
    std::fs::symlink_metadata(&canonical)
        .is_ok_and(|m| m.is_file() && !m.file_type().is_symlink())
}

pub(super) fn tail_diagnostic(output: &str, max_lines: usize, max_chars: usize) -> String {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    let joined = lines[start..].join("\n");
    if joined.len() <= max_chars {
        return joined;
    }
    let count = joined.chars().count();
    if count <= max_chars {
        joined
    } else {
        let tail: String = joined.chars().skip(count.saturating_sub(max_chars)).collect();
        format!("…{tail}")
    }
}

/// `line` cut to about `max` characters **inline on a single line** with no embedded newlines,
/// keeping its start and end (`{head} … [N chars omitted] … {tail}`).
pub fn clip_inline(line: &str, max: usize) -> String {
    if line.len() <= max {
        return line.to_string();
    }
    let count = line.chars().count();
    if count <= max {
        return line.to_string();
    }
    let head_len = max * 2 / 3;
    let tail_len = max / 3;
    let head_end = line
        .char_indices()
        .nth(head_len)
        .map_or(line.len(), |(idx, _)| idx);
    let tail_start = if tail_len == 0 {
        line.len()
    } else {
        line.char_indices()
            .rev()
            .nth(tail_len - 1)
            .map_or(0, |(idx, _)| idx)
    };
    let head = &line[..head_end];
    let tail = &line[tail_start..];
    let omitted = count.saturating_sub(head_len.saturating_add(tail_len).min(count));
    format!("{head} … [{omitted} chars omitted] … {tail}")
}

/// Snaps middle-truncation `(head_end_byte, tail_start_byte)` to clean newline boundaries within
/// the outer 25% of each half when `text` is multiline, preserving complete compiler headers and
/// trailing error summary lines instead of cutting mid-line.
fn snap_middle_cut_boundaries(
    text: &str,
    head_end_byte: usize,
    tail_start_byte: usize,
) -> (usize, usize) {
    let mut head_end = head_end_byte.min(text.len());
    let mut tail_start = tail_start_byte.min(text.len());
    if head_end >= tail_start || !text.contains('\n') {
        return (head_end, tail_start);
    }

    let bytes = text.as_bytes();

    // Snap `head_end` backward to a newline inside the last 50% of the head slice (avoiding a
    // trailing `\n` right before the omission banner). Search raw bytes because `head_end / 2`
    // may land mid-codepoint; `b'\n'` (0x0A) never appears inside multi-byte UTF-8 sequences.
    let min_head = head_end / 2;
    if let Some(rel_nl) = bytes[min_head..head_end].iter().rposition(|&b| b == b'\n') {
        let snapped = min_head + rel_nl;
        if snapped > 0 {
            head_end = snapped;
        }
    }

    // Snap `tail_start` forward past the next newline inside the first 50% of the tail slice so
    // the tail begins cleanly on a full line.
    let tail_len = text.len().saturating_sub(tail_start);
    let max_tail = tail_start.saturating_add(tail_len / 2).min(text.len());
    if tail_start > 0
        && bytes[tail_start - 1] != b'\n'
        && let Some(rel_nl) = bytes[tail_start..max_tail].iter().position(|&b| b == b'\n')
    {
        let snapped = tail_start + rel_nl + 1;
        if snapped < text.len() && snapped >= head_end {
            tail_start = snapped;
        }
    }

    (head_end, tail_start)
}

fn compute_omitted_line_span(
    text: &str,
    head_end_byte: usize,
    tail_start_byte: usize,
    total_lines: usize,
) -> Option<(usize, usize)> {
    if total_lines <= 1 {
        return None;
    }
    let head_ends_at_newline = text.as_bytes().get(head_end_byte) == Some(&b'\n');
    if head_ends_at_newline && tail_start_byte <= head_end_byte.saturating_add(1) {
        return None;
    }
    let head = &text[..head_end_byte];
    let head_newlines = head.bytes().filter(|&b| b == b'\n').count();
    let start_line = (head_newlines + if head_ends_at_newline { 2 } else { 1 }).min(total_lines);
    let mid_newlines = text[head_end_byte..tail_start_byte.max(head_end_byte)]
        .bytes()
        .filter(|&b| b == b'\n')
        .count();
    let tail_newlines = head_newlines + mid_newlines;
    let tail_starts_on_newline =
        tail_start_byte > 0 && text.as_bytes()[tail_start_byte - 1] == b'\n';
    let end_line = if tail_starts_on_newline {
        tail_newlines
    } else {
        tail_newlines + 1
    }
    .clamp(start_line, total_lines);
    Some((start_line, end_line))
}

/// `text` cut to about `max` characters, preserving complete head and tail lines with a unified
/// omission marker (`… [N chars omitted (lines A–B)] …` or `… [N chars omitted] …`).
pub fn clip(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let count = text.chars().count();
    if count <= max {
        return text.to_string();
    }
    let head_len = max.saturating_mul(2) / 3;
    let tail_len = max / 3;
    let raw_head_end = text
        .char_indices()
        .nth(head_len)
        .map_or(text.len(), |(idx, _)| idx);
    let raw_tail_start = if tail_len == 0 {
        text.len()
    } else {
        text.char_indices()
            .rev()
            .nth(tail_len - 1)
            .map_or(0, |(idx, _)| idx)
    };
    let (head_end, tail_start) = snap_middle_cut_boundaries(text, raw_head_end, raw_tail_start);
    let head = &text[..head_end];
    let tail = &text[tail_start..];
    let omitted = text[head_end..tail_start.max(head_end)].chars().count();
    let total_lines = text.lines().count();
    if let Some((start_line, end_line)) =
        compute_omitted_line_span(text, head_end, tail_start, total_lines)
    {
        format!("{head}\n… [{omitted} chars omitted (lines {start_line}–{end_line})] …\n{tail}")
    } else {
        format!("{head}\n… [{omitted} chars omitted] …\n{tail}")
    }
}

#[cfg(test)]
mod registry_unit_tests {
    use super::*;

    #[test]
    fn offloaded_registry_eviction_and_scope_matching_work_without_io_under_lock() {
        let mut reg = OffloadedRegistry::default();
        let ws_a = PathBuf::from("/tmp/entropy-ws-a");
        let ws_b = PathBuf::from("/tmp/entropy-ws-b");
        let f1 = PathBuf::from("/tmp/entropy-f1.txt");
        let f2 = PathBuf::from("/tmp/entropy-f2.txt");
        let f3 = PathBuf::from("/tmp/entropy-f3.txt");

        assert!(
            reg.insert_collecting_evicted(f1.clone(), Some(ws_a.clone()), true, 2)
                .is_empty()
        );
        assert!(
            reg.insert_collecting_evicted(f2.clone(), Some(ws_b.clone()), false, 2)
                .is_empty()
        );
        assert!(reg.matches(&f1, Some(&ws_a)));
        assert!(!reg.matches(&f1, Some(&ws_b)));
        assert!(reg.matches(&f1, None));
        assert!(reg.matches(&f2, Some(&ws_b)));

        // Third insert evicts `f1` (owned_temp = true) and returns it for post-lock unlink.
        let evicted = reg.insert_collecting_evicted(f3.clone(), None, true, 2);
        assert_eq!(evicted, vec![f1.clone()]);
        assert!(!reg.matches(&f1, Some(&ws_a)));
        assert!(reg.matches(&f3, Some(&ws_a)));
        assert!(reg.matches(&f3, Some(&ws_b)));

        // Fourth insert evicts `f2` (owned_temp = false), so nothing is returned for unlink.
        let f4 = PathBuf::from("/tmp/entropy-f4.txt");
        let evicted2 = reg.insert_collecting_evicted(f4, Some(ws_a), true, 2);
        assert!(evicted2.is_empty());
        assert!(!reg.matches(&f2, Some(&ws_b)));
    }

    #[test]
    fn clip_fast_path_handles_ascii_and_multibyte_correctly() {
        assert_eq!(clip("hello", 5), "hello");
        assert_eq!(clip_inline("hello", 5), "hello");
        // Multi-byte UTF-8: 4 chars, 12 bytes — exceeds byte limit 6, still <= char limit 6.
        let jp = "あいうえ";
        assert!(jp.len() > 6);
        assert_eq!(clip(jp, 6), jp);
        assert_eq!(clip_inline(jp, 6), jp);
        assert!(clip("abcdefghij", 6).contains("chars omitted"));
        assert!(clip_inline("abcdefghij", 6).contains("chars omitted"));

        // Multiline clip snaps to newline boundaries and includes omitted line span.
        let multiline: String = (1..=40)
            .map(|i| format!("compiler diagnostic line {i:02}: ok\n"))
            .collect();
        let clipped = clip(&multiline, 260);
        assert!(clipped.contains("chars omitted (lines "), "{clipped}");
        assert!(clipped.starts_with("compiler diagnostic line 01: ok\n"), "{clipped}");
        assert!(clipped.ends_with("compiler diagnostic line 40: ok\n"), "{clipped}");
        let (head_part, rest) = clipped.split_once("\n… [").unwrap();
        let (_, tail_part) = rest.split_once("] …\n").unwrap();
        assert!(head_part.ends_with(": ok"), "head should snap to full line: {head_part:?}");
        assert!(
            tail_part.starts_with("compiler diagnostic line "),
            "tail should start on full line: {tail_part:?}"
        );
    }

    #[test]
    fn clip_multiline_multibyte_midpoints_do_not_panic() {
        // `head_len = 31` chars of 2-byte `'é'` -> `raw_head_end = 62` -> `min_head = 31`
        // (mid-codepoint); same for tail midpoint. Must snap cleanly without panicking.
        let text = format!("{}\n{}", "é".repeat(31), "é".repeat(50));
        let clipped = clip(&text, 47);
        assert!(clipped.contains("chars omitted"), "{clipped}");

        let cjk = format!("{}\n{}\n{}", "日本語".repeat(15), "中".repeat(40), "文".repeat(30));
        let clipped_cjk = clip(&cjk, 40);
        assert!(clipped_cjk.contains("chars omitted"), "{clipped_cjk}");
    }

    #[test]
    fn omitted_line_span_excludes_complete_head_line_and_memory_op_trims_whitespace() {
        let multiline: String = (1..=40)
            .map(|i| format!("compiler diagnostic line {i:02}: ok\n"))
            .collect();
        let clipped = clip(&multiline, 260);
        let (head_part, rest) = clipped.split_once("\n… [").unwrap();
        let head_line_count = head_part.lines().count();
        let (banner, tail_part) = rest.split_once("] …\n").unwrap();
        let expected_start = head_line_count + 1;
        let expected_end = 40 - tail_part.lines().count();
        assert!(
            banner.contains(&format!("(lines {expected_start}–{expected_end})")),
            "omitted line span should start after the last printed head line ({expected_start}–{expected_end}): {banner:?}"
        );

        assert_eq!(
            kind_for_args("memory", r#"{"op": " add ", "note": "remember"}"#),
            Kind::Changes
        );
        assert_eq!(
            kind_for_args("memory", r#"{"op": "  remove\t", "note": "old"}"#),
            Kind::Changes
        );
        assert_eq!(
            kind_for_args("memory", r#"{"op": " list "}"#),
            Kind::Reads
        );
    }
}

