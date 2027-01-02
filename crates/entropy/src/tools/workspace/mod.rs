//! Sandboxed workspace file tools (`read`, `glob`, `grep`, `write`, `edit`, `bash`),
//! stale-file modification tracking, and batched post-edit checks.

mod edit_bash_tools;
mod fs_tools;
pub(crate) mod git_snapshot;
mod path_resolver;
mod read_tracker;
#[cfg(test)]
mod tests;

pub use read_tracker::FileReadTracker;
#[cfg(all(test, unix))]
pub(super) use path_resolver::read_bounded_file_bytes;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::watch;

use crate::checkpoint::CheckpointRecorder;
use crate::edit::{self, EditMode};
use super::process::{
    BackgroundProcessManager, CommandRunner, DEFAULT_FOREGROUND_BACKGROUND_SECS,
    DEFAULT_IDLE_BACKGROUND_SECS, MAX_CONFIGURABLE_TIMEOUT, MAX_TIMEOUT, OutputCallback,
    interpolate_shell_template,
};
use super::{
    HostFileSystem, MAX_RESULT, PathMapper, WorkspaceFolder, clip,
    offload_if_large_for_workspace_with_head_pct_async,
};
use edit_bash_tools::exec_post_edit_cmd;
use git_snapshot::BgGitSnapshotEntry;
use path_resolver::{Access, PathResolver};

const POST_EDIT_TAIL_LINES: usize = 30;
const POST_EDIT_TAIL_CHARS: usize = 2_000;
const MAX_READ_LINES: usize = 2000;
const MAX_LINE: usize = 2000;
const MAX_MATCHES: usize = 200;
const MAX_GLOB_SCAN: usize = 20_000;
const DEFAULT_GREP_MATCHES: usize = 60;
const MAX_LISTED: usize = 500;
const MAX_READ_FILE: u64 = 16 << 20;
const MAX_SEARCHED_FILE: u64 = 2 << 20;

/// Minimum delivered slice size before redundant unchanged re-reads collapse into a short stub.
const DEDUP_MIN_LINES: usize = 25;
const DEDUP_MIN_BYTES: usize = 1_000;
const DEFAULT_READ_DEDUP_WINDOW: u64 = 6;
const MAX_TRACKED_RANGES_PER_FILE: usize = 16;
const MIN_BUDGET_FOR_TRUNCATED_OUTLINE: usize = 2_400;
const MAX_TRUNCATED_OUTLINE_BYTES: usize = 1_600;
/// Minimum prior size of an agent-written file before a header-dropping overwrite triggers the
/// one-shot chunked-write clobber guard.
const CLOBBER_GUARD_MIN_BYTES: usize = 1_500;
const CLOBBER_GUARD_MIN_LINES: usize = 40;

/// Optional post-edit checker command (e.g. `cargo check --message-format=short` or `tsc --noEmit`).
#[derive(Debug, Clone)]
pub struct PostEditChecker {
    pub command: String,
    pub timeout: Duration,
}

/// The folders the agent works in, and how it may use them.
pub struct Workspace {
    resolver: Arc<PathResolver>,
    /// Pluggable shell runner; `None` when commands are off.
    runner: Option<Arc<dyn CommandRunner>>,
    /// Optional unsandboxed shell runner invoked ONLY after an explicit one-shot user approval
    /// when a sandboxed `bash` command fails due to OS sandbox restrictions.
    unsandboxed_runner: Option<Arc<dyn CommandRunner>>,
    /// Optional host-delegated text filesystem (e.g. ACP `fs/read_text_file` & `fs/write_text_file`).
    host_fs: Option<Arc<dyn HostFileSystem>>,
    /// Optional per-turn file checkpoint recorder for `/undo` and turn rewind.
    checkpoint: Option<Arc<CheckpointRecorder>>,
    /// Optional post-edit checker executed after successful `write`/`edit` calls.
    post_edit_check: Option<PostEditChecker>,
    /// Optional persistent LSP diagnostics manager queried after successful `write`/`edit` calls.
    lsp: Option<Arc<crate::lsp::LspManager>>,
    /// Session file-read tracker guarding against clobbering externally modified files.
    read_tracker: Arc<FileReadTracker>,
    /// Managed background shell processes started via `bash(background: true)` or idle auto-backgrounding.
    background_processes: Arc<BackgroundProcessManager>,
    /// Pre-bash Git working-tree snapshots held for auto-backgrounded commands so `/undo` records
    /// their filesystem changes once the background command finishes or is stopped.
    bg_git_snapshots: Arc<Mutex<HashMap<String, BgGitSnapshotEntry>>>,
    /// Serializes background git snapshot flushes across exit watchers and explicit turn-end
    /// flushes so `CheckpointRecorder::take_finish` never races an in-flight snapshot recording.
    bg_git_flush_lock: Arc<tokio::sync::Mutex<()>>,
    /// Monotonic insertion sequence counter so `register_bg_git_snapshot` evicts the true oldest entry.
    bg_git_snapshot_seq: AtomicU64,
    /// Silent-output threshold before a foreground `bash` command without an explicit `timeout`
    /// is promoted to `background_processes` (`None` disables idle auto-backgrounding).
    idle_background_timeout: Option<Duration>,
    /// Active foreground execution window before a `bash` command without an explicit `timeout`
    /// is auto-backgrounded so the user can keep chatting or run parallel jobs (`None` falls back
    /// to `DEFAULT_TIMEOUT`).
    foreground_background_timeout: Option<Duration>,
    /// Minimum interior similarity required for `edit`'s `BlockAnchor` fuzzy fallback.
    block_anchor_threshold: f32,
    /// Opt-in file editing protocol (`EditMode::Replace` by default = 0 extra tokens).
    edit_mode: EditMode,
    /// Additional custom secret environment variable names to mask in tool outputs.
    secret_env_vars: Vec<String>,
    /// Literal secret values configured directly in `config.toml` to mask in tool outputs.
    direct_secrets: Vec<String>,
    /// Lazily cached fallback [`SecretMasker`] used when callers omit an explicit masker.
    fallback_secret_masker: OnceLock<crate::secrets::SecretMasker>,
    edits: bool,
    /// Plan mode toggle: edit tools and `bash` stay listed with identical schemas (so switching
    /// Plan ↔ Build never changes the tool-list prefix or invalidates the KV cache) but every
    /// call is refused. Unlike `edits = false`, which hides edit tools for a fixed session.
    plan_mode: bool,
    /// When `true`, exposes only the `bash` tool (minimal context mode) and refuses other
    /// built-in workspace tools even if invoked directly.
    bash_only: bool,
    /// Optional explicit [`ToolSet`] controlling which workspace tools (`read`, `glob`, `grep`,
    /// `write`, `edit`, `bash`, `lsp`) are exposed and permitted at runtime.
    toolset: Option<super::ToolSet>,
    /// When `true` alongside `bash_only`, omits the optional `description` parameter from the
    /// `bash` tool schema (e.g. headless/non-interactive minimal runs where nothing renders it).
    omit_bash_description: bool,
    /// Maximum explicit `timeout` (seconds) accepted by `bash` (`MAX_TIMEOUT` = 600 by default).
    max_bash_timeout: u64,
    /// Effective long-edge pixel cap for automatic image downscaling (`None` disables resizing).
    image_max_dimension: Option<u32>,
    /// Lazily cached tool schemas so every tool call can reuse parameter schemas without
    /// rebuilding the full OpenAI tool definitions JSON array.
    cached_defs: OnceLock<Vec<Value>>,
    /// Call IDs of sandboxed `bash` runs that failed due to OS sandbox restrictions, tracked
    /// structurally so stdout cannot spoof one-shot `bash:unsandboxed` retry prompts.
    sandbox_denied_calls: Mutex<HashSet<String>>,
    /// Workspace-relative paths modified by mutating `lsp` calls (`rename` / applied
    /// `code_action`), keyed by `call_id` so post-edit hooks and `FileReadTracker` refreshes
    /// cover every file touched by a multi-file `WorkspaceEdit`.
    lsp_edit_paths: Mutex<HashMap<String, Vec<String>>>,
    /// Last observed `background_processes.finished_epoch()` refreshed into `read_tracker`, so
    /// read-only `bg="list"` / unknown-ID queries never mask unrelated external edits.
    last_bg_refresh_epoch: AtomicU64,
}

impl Workspace {
    /// `folders` must exist; the first is the main one.
    pub fn new(
        folders: &[WorkspaceFolder],
        runner: Option<Arc<dyn CommandRunner>>,
        edits: bool,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(!folders.is_empty(), "a project needs a folder");
        let folders = folders
            .iter()
            .map(|f| {
                Ok(WorkspaceFolder {
                    path: std::fs::canonicalize(&f.path)
                        .map_err(|e| anyhow::anyhow!("{}: {e}", f.path.display()))?,
                    writable: f.writable,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Self {
            resolver: Arc::new(PathResolver {
                folders,
                path_mapper: None,
                allowed_read_files: HashSet::new(),
                path_rules: crate::path_rules::PathBoundaryRules::default(),
                plan_files_only: false,
            }),
            runner,
            unsandboxed_runner: None,
            host_fs: None,
            checkpoint: None,
            post_edit_check: None,
            lsp: None,
            read_tracker: Arc::new(FileReadTracker::new()),
            background_processes: Arc::new(BackgroundProcessManager::new()),
            bg_git_snapshots: Arc::new(Mutex::new(HashMap::new())),
            bg_git_flush_lock: Arc::new(tokio::sync::Mutex::new(())),
            bg_git_snapshot_seq: AtomicU64::new(0),
            idle_background_timeout: Some(Duration::from_secs(DEFAULT_IDLE_BACKGROUND_SECS)),
            foreground_background_timeout: Some(Duration::from_secs(
                DEFAULT_FOREGROUND_BACKGROUND_SECS,
            )),
            block_anchor_threshold: edit::DEFAULT_BLOCK_ANCHOR_THRESHOLD,
            edit_mode: EditMode::Replace,
            secret_env_vars: Vec::new(),
            direct_secrets: Vec::new(),
            fallback_secret_masker: OnceLock::new(),
            edits,
            plan_mode: false,
            bash_only: false,
            toolset: None,
            omit_bash_description: false,
            max_bash_timeout: MAX_TIMEOUT,
            image_max_dimension: Some(crate::attachments::DEFAULT_IMAGE_MAX_DIMENSION),
            cached_defs: OnceLock::new(),
            sandbox_denied_calls: Mutex::new(HashSet::new()),
            lsp_edit_paths: Mutex::new(HashMap::new()),
            last_bg_refresh_epoch: AtomicU64::new(0),
        })
    }

    /// Enables minimal context (bash-only) mode: exposes only the `bash` tool schema and refuses
    /// structured file tools (`read`, `glob`, `grep`, `write`, `edit`, `lsp`).
    pub fn with_bash_only(mut self, bash_only: bool) -> Self {
        self.bash_only = bash_only;
        self.cached_defs = OnceLock::new();
        self
    }

    /// Toggles Plan mode without changing the offered tool list: `write`/`edit`/`apply_patch`,
    /// `bash`, and the mutating `lsp` ops keep their schemas but calls are refused with a short
    /// "disabled in Plan mode" error. Build the workspace with the Build-mode capabilities and
    /// toolset, then flip this flag, so Plan ↔ Build switches keep the KV cache warm.
    ///
    /// The one exception is plan files: `write` / `edit` may create or update
    /// `.entropy/plans/<name>/<file>.md` (see [`crate::plans`]). The resolver then confines every
    /// write to that tree after symlink resolution, and `.git` / `hidden_paths` /
    /// `write_protected_paths` guards still apply.
    pub fn with_plan_mode(mut self, plan_mode: bool) -> Self {
        self.plan_mode = plan_mode;
        Arc::make_mut(&mut self.resolver).plan_files_only = plan_mode;
        self
    }

    /// Returns `true` when Plan mode is active (see [`Self::with_plan_mode`]).
    pub fn is_plan_mode(&self) -> bool {
        self.plan_mode
    }

    /// Returns the Plan-mode refusal for a call that would mutate files or run commands, or
    /// `None` when the call is allowed (or Plan mode is off). Callers should check this before
    /// asking for approval so users are never prompted for a call that will be refused.
    pub fn plan_mode_refusal(&self, name: &str, raw_args: &str) -> Option<String> {
        if !self.plan_mode {
            return None;
        }
        match name {
            "write" | "edit"
                if crate::wire::parse_tool_args_object(raw_args)
                    .and_then(|args| args["path"].as_str().map(str::to_string))
                    .is_some_and(|path| self.resolver.is_plan_file_arg(&path)) =>
            {
                None
            }
            "write" | "edit" => Some(format!(
                "Error: `{name}` is disabled in Plan mode except for plan files under `{}/<name>/` (e.g. `overview.md`); describe other changes instead.",
                crate::plans::PLANS_DIR
            )),
            "apply_patch" => Some(
                "Error: `apply_patch` is disabled in Plan mode; describe the change instead."
                    .to_string(),
            ),
            "bash" => Some(
                "Error: `bash` is disabled in Plan mode; suggest the command instead.".to_string(),
            ),
            "lsp" if crate::lsp::is_lsp_mutating_args(raw_args) => Some(
                "Error: LSP `rename` and applying `code_action` edits are disabled in Plan mode; describe the change instead."
                    .to_string(),
            ),
            _ => None,
        }
    }

    /// Creates `.entropy/plans/.gitignore` (`*`) after the first plan-file write so plans are not
    /// committed by accident. Never overwrites an existing file (or symlink) and skips remote
    /// host filesystems. Best effort: failures are ignored.
    fn ensure_plans_gitignore(&self) {
        if self.host_fs.as_ref().is_some_and(|fs| fs.is_remote()) {
            return;
        }
        let main = self.main();
        let dir = main.join(crate::plans::PLANS_DIR);
        let is_real_dir =
            |p: &Path| std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_dir());
        if !is_real_dir(&main.join(".entropy")) || !is_real_dir(&dir) {
            return;
        }
        let target = dir.join(".gitignore");
        if std::fs::symlink_metadata(&target).is_ok() {
            return;
        }
        let _ = path_resolver::write_file_contained(main, &target, b"*\n", false);
    }

    /// Configures a granular [`super::ToolSet`] controlling which built-in workspace tools
    /// (`read`, `glob`, `grep`, `write`, `edit`, `bash`, `lsp`) are exposed and executable.
    pub fn with_toolset(mut self, toolset: super::ToolSet) -> Self {
        self.toolset = Some(toolset);
        self.cached_defs = OnceLock::new();
        self
    }

    /// Returns the active [`super::ToolSet`] for this workspace, falling back to `Minimal` when
    /// `bash_only` is set or `Default` otherwise.
    pub fn toolset(&self) -> super::ToolSet {
        if self.bash_only {
            super::ToolSet::from_preset(super::ToolPreset::Minimal)
        } else {
            self.toolset.unwrap_or_default()
        }
    }

    /// Returns `true` for the names of built-in workspace tools (whether or not this workspace
    /// currently exposes them), so callers can route them here for precise refusal messages.
    pub fn is_builtin_tool_name(name: &str) -> bool {
        matches!(
            name,
            "read" | "glob" | "grep" | "write" | "edit" | "apply_patch" | "bash" | "lsp"
        )
    }

    /// Returns `true` when workspace tool `name` is permitted by both hard capabilities and the
    /// active [`super::ToolSet`].
    pub fn is_tool_enabled(&self, name: &str) -> bool {
        if self.is_bash_only() {
            return name == "bash" && self.runner.is_some() && !self.plan_mode;
        }
        let ts = self.toolset.unwrap_or_default();
        match name {
            "read" => ts.read,
            "glob" => ts.glob,
            "grep" => ts.grep,
            "write" => self.edits && !self.plan_mode && ts.write,
            "edit" => self.edits && !self.plan_mode && ts.edit,
            "apply_patch" => self.edits && !self.plan_mode && ts.apply_patch,
            "bash" => self.runner.is_some() && !self.plan_mode && ts.bash,
            "lsp" => self.lsp.is_some() && ts.lsp,
            _ => false,
        }
    }

    /// Omits the optional `description` parameter from the `bash` schema in `bash_only` mode
    /// (useful in headless/non-interactive runs where no UI displays tool descriptions).
    pub fn with_omit_bash_description(mut self, omit: bool) -> Self {
        self.omit_bash_description = omit;
        self.cached_defs = OnceLock::new();
        self
    }

    /// Configures the upper bound for explicit `bash(timeout: ...)` requests (`1..=3600`s).
    pub fn with_max_bash_timeout(mut self, secs: u64) -> Self {
        self.max_bash_timeout = secs.clamp(1, MAX_CONFIGURABLE_TIMEOUT);
        self.cached_defs = OnceLock::new();
        self
    }

    /// Configures deterministic workspace path-boundary rules (`hidden_paths` and
    /// `write_protected_paths`) enforced across `read`, `glob`, `grep`, `write`, `edit`, and `lsp`.
    pub fn with_path_rules(mut self, rules: crate::path_rules::PathBoundaryRules) -> Self {
        Arc::make_mut(&mut self.resolver).path_rules = rules;
        self
    }

    /// Returns `true` when this workspace is restricted to the `bash` tool only.
    pub fn is_bash_only(&self) -> bool {
        self.bash_only || self.toolset.is_some_and(|t| t.is_bash_only())
    }

    /// Configures the `BlockAnchor` fuzzy similarity threshold used by `edit`
    /// (typically derived from [`crate::profile::RuntimeProfile::block_anchor_threshold`]).
    pub fn with_block_anchor_threshold(mut self, threshold: f32) -> Self {
        self.block_anchor_threshold = threshold.clamp(0.5, 0.99);
        self
    }

    /// Selects the file editing mode (`EditMode::Replace` default = 0 extra tokens;
    /// `EditMode::Hashline` opt-in tags `read` lines with `line:hash|` anchors).
    pub fn with_edit_mode(mut self, mode: EditMode) -> Self {
        self.edit_mode = mode;
        self.cached_defs = OnceLock::new();
        self
    }

    /// Configures automatic long-edge image downscaling for inline `read` image results
    /// (`Some(2048)` by default; `None` disables resizing).
    pub fn with_image_max_dimension(mut self, max_dimension: Option<u32>) -> Self {
        self.image_max_dimension = max_dimension;
        self
    }

    pub fn edit_mode(&self) -> EditMode {
        self.edit_mode
    }

    /// Registers additional secret environment variable names (beyond
    /// [`crate::secrets::PROVIDER_SECRET_ENV_VARS`]) whose host values should be masked in
    /// tool outputs.
    pub fn with_secret_env_vars(mut self, vars: impl IntoIterator<Item = String>) -> Self {
        for var in vars {
            let trimmed = var.trim();
            if !trimmed.is_empty() && !self.secret_env_vars.iter().any(|v| v == trimmed) {
                self.secret_env_vars.push(trimmed.to_string());
            }
        }
        self.fallback_secret_masker = OnceLock::new();
        self
    }

    pub fn secret_env_vars(&self) -> &[String] {
        &self.secret_env_vars
    }

    /// Registers literal secret values (e.g. from [`crate::secrets::collect_config_direct_secrets`])
    /// to mask in tool outputs and transcripts.
    pub fn with_direct_secrets(mut self, secrets: impl IntoIterator<Item = String>) -> Self {
        for s in secrets {
            let trimmed = s.trim();
            if trimmed.len() >= crate::secrets::MIN_MASKABLE_SECRET_LEN
                && !self.direct_secrets.iter().any(|v| v == trimmed)
            {
                self.direct_secrets.push(trimmed.to_string());
            }
        }
        self.fallback_secret_masker = OnceLock::new();
        self
    }

    pub fn direct_secrets(&self) -> &[String] {
        &self.direct_secrets
    }

    /// Configures the session read-deduplication window on this workspace's [`FileReadTracker`].
    pub fn with_read_dedup_window(self, window: u64) -> Self {
        self.read_tracker.set_dedup_window(window);
        self
    }

    /// Attaches a session-scoped [`BackgroundProcessManager`] so background `bash` jobs survive
    /// across turns and clean up cleanly on session exit.
    pub fn with_background_processes(mut self, mgr: Arc<BackgroundProcessManager>) -> Self {
        let epoch = mgr.finished_epoch();
        self.background_processes = mgr;
        self.last_bg_refresh_epoch = AtomicU64::new(epoch);
        self
    }

    /// Stops all background shell jobs managed by this workspace.
    pub fn stop_background_processes(&self) {
        self.background_processes.stop_all();
    }

    /// Stops all background shell jobs managed by this workspace and waits up to `timeout` for
    /// their monitor tasks to finish killing and reaping every child process.
    pub async fn stop_background_processes_and_wait(&self, timeout: Duration) {
        self.background_processes.stop_all_and_wait(timeout).await;
    }

    /// Refreshes tracked file stamps only when at least one managed background job has exited or
    /// been stopped since the previous refresh, preventing read-only `bg="list"` or invalid-ID
    /// queries from masking external user edits.
    async fn refresh_tracked_if_bg_finished(&self) {
        let cur = self.background_processes.finished_epoch();
        let prev = self.last_bg_refresh_epoch.load(Ordering::Acquire);
        if cur > prev {
            self.last_bg_refresh_epoch.store(cur, Ordering::Release);
            self.refresh_tracked_after_bash().await;
        }
    }

    /// Configures (or disables with `None`) automatic promotion of silent foreground `bash`
    /// commands into `background_processes` when no explicit `timeout` is supplied.
    pub fn with_idle_background_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.idle_background_timeout = timeout.filter(|d| !d.is_zero());
        self
    }

    /// Configures (or disables with `None`) the active foreground window before a `bash`
    /// command without an explicit `timeout` is auto-backgrounded into `background_processes`.
    pub fn with_foreground_background_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.foreground_background_timeout = timeout.filter(|d| !d.is_zero());
        self
    }

    /// Attaches an unsandboxed shell runner for explicit one-shot *"Retry outside sandbox"*
    /// approvals after a sandboxed `bash` command is blocked by OS sandbox restrictions.
    pub fn with_unsandboxed_retry_runner(mut self, runner: Arc<dyn CommandRunner>) -> Self {
        self.unsandboxed_runner = Some(runner);
        self
    }

    /// Returns `true` when the active `bash` runner enforces an OS sandbox.
    pub fn is_bash_sandboxed(&self) -> bool {
        self.runner.as_ref().is_some_and(|r| r.is_sandboxed())
    }

    /// Returns `true` when an unsandboxed fallback runner is configured for explicit one-shot retry.
    pub fn can_retry_bash_unsandboxed(&self) -> bool {
        self.unsandboxed_runner.is_some()
    }

    /// Consumes and returns whether the sandboxed `bash` execution for `call_id` failed due to OS
    /// sandbox restrictions. Tracked structurally rather than by scanning stdout text.
    pub(crate) fn take_sandbox_denied_for_call(&self, call_id: &str) -> bool {
        if call_id.is_empty() {
            return false;
        }
        self.sandbox_denied_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(call_id)
    }

    /// Consumes and returns the workspace-relative paths modified by a mutating `lsp` tool call.
    pub(crate) fn take_lsp_edit_paths_for_call(&self, call_id: &str) -> Vec<String> {
        if call_id.is_empty() {
            return Vec::new();
        }
        self.lsp_edit_paths
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(call_id)
            .unwrap_or_default()
    }

    /// Returns the workspace's configured [`crate::path_rules::PathBoundaryRules`].
    pub fn path_rules(&self) -> &crate::path_rules::PathBoundaryRules {
        &self.resolver.path_rules
    }

    pub(crate) fn background_processes_arc(&self) -> Arc<BackgroundProcessManager> {
        Arc::clone(&self.background_processes)
    }

    /// Grants strictly read-only `read` access to specific files outside the workspace folders
    /// (such as global `SKILL.md` files). Never grants write access or adds them to `glob`/`grep`.
    pub fn with_allowed_read_files(mut self, paths: impl IntoIterator<Item = PathBuf>) -> Self {
        let home_dir = directories::BaseDirs::new().map(|d| d.home_dir().to_path_buf());
        let allowed = &mut Arc::make_mut(&mut self.resolver).allowed_read_files;
        for p in paths {
            if let Ok(canon) = std::fs::canonicalize(&p)
                && canon.is_file()
                && !crate::sandbox::is_sensitive_path(&canon, home_dir.as_deref())
            {
                allowed.insert(canon);
            }
        }
        self
    }

    pub fn with_read_tracker(mut self, tracker: Arc<FileReadTracker>) -> Self {
        self.read_tracker = tracker;
        self
    }

    /// Clears cached read ranges across tracked files while keeping content fingerprints intact
    /// (call after pruning or compaction evicts earlier tool outputs from active context).
    pub fn clear_read_cache(&self) {
        self.read_tracker.clear_read_ranges();
    }

    /// Forgets delivered read ranges for one file (keeping its freshness stamp) so a later `read`
    /// is never answered with an "unchanged since earlier read" stub for lines the model did not
    /// actually see, e.g. after `batch` filtered or clipped a `read` result.
    pub(crate) fn forget_read_ranges(&self, raw_path: &str) {
        if let Ok(resolved) = self.resolver.resolve(raw_path, Access::Read) {
            self.read_tracker.invalidate_read_ranges(&resolved);
        }
    }

    /// Clears the set of lazily-loaded subdirectory instruction directories (call after pruning
    /// or Stage 2 compaction so nested `AGENTS.md`/`CLAUDE.md` files re-inject if evicted).
    pub fn clear_loaded_instructions(&self) {
        self.read_tracker.clear_loaded_instructions();
    }

    /// Refreshes tracked file stamps from disk for `raw_paths` (call after `post-edit` auto-formatters).
    pub fn refresh_tracked_paths(&self, raw_paths: &[String]) {
        for raw in raw_paths {
            if let Ok(resolved) = self.resolver.resolve(raw, Access::Read) {
                self.read_tracker.refresh_from_disk(&resolved);
            }
        }
    }

    /// Async variant of [`Self::refresh_tracked_paths`] that performs path resolution and bounded
    /// disk reads on a blocking thread pool.
    pub async fn refresh_tracked_paths_async(&self, raw_paths: &[String]) {
        let resolver = Arc::clone(&self.resolver);
        let tracker = Arc::clone(&self.read_tracker);
        let paths = raw_paths.to_vec();
        let _ = tokio::task::spawn_blocking(move || {
            for raw in &paths {
                if let Ok(resolved) = resolver.resolve(raw, Access::Read) {
                    tracker.refresh_from_disk(&resolved);
                }
            }
        })
        .await;
    }

    pub fn with_path_mapper(mut self, mapper: Arc<dyn PathMapper>) -> Self {
        Arc::make_mut(&mut self.resolver).path_mapper = Some(mapper);
        self
    }

    /// Attaches an optional host-delegated [`HostFileSystem`] (e.g. ACP `fs/read_text_file` and
    /// `fs/write_text_file`) so editors serve unsaved buffers and track edits natively.
    pub fn with_host_fs(mut self, fs: Arc<dyn HostFileSystem>) -> Self {
        self.host_fs = Some(fs);
        self
    }

    pub fn with_checkpoint(mut self, checkpoint: Arc<CheckpointRecorder>) -> Self {
        self.checkpoint = Some(checkpoint);
        self
    }

    pub fn with_post_edit_check(mut self, command: impl Into<String>, timeout: Duration) -> Self {
        let cmd = command.into();
        if !cmd.trim().is_empty() {
            self.post_edit_check = Some(PostEditChecker { command: cmd, timeout });
        }
        self
    }

    /// Attaches a persistent [`crate::lsp::LspManager`] for sub-second post-edit diagnostics.
    pub fn with_lsp(mut self, lsp: Arc<crate::lsp::LspManager>) -> Self {
        if lsp.is_active() {
            self.lsp = Some(lsp);
            self.cached_defs = OnceLock::new();
        }
        self
    }

    /// Returns `true` when an active [`crate::lsp::LspManager`] is attached to this workspace.
    pub fn has_lsp(&self) -> bool {
        self.lsp.is_some()
    }

    pub fn main(&self) -> &Path {
        self.resolver.main()
    }

    /// Returns the active shell runner's persisted working directory, if any (e.g. when running
    /// with a [`PersistentShellRunner`](crate::tools::PersistentShellRunner)).
    pub fn persistent_shell_cwd(&self) -> Option<PathBuf> {
        self.runner.as_ref().and_then(|r| r.current_cwd())
    }

    /// Returns `true` when file edits (`write`/`edit`/patch apply) are enabled on this workspace.
    pub fn allows_edits(&self) -> bool {
        self.edits && !self.plan_mode && self.toolset().allows_edits()
    }

    /// Records a pre-modification snapshot of `rel_or_abs_path` into the active turn checkpoint
    /// (if any) when the path resolves inside a writable workspace folder.
    pub fn record_checkpoint_before_write(&self, raw_path: &str) {
        if let Some(ckpt) = &self.checkpoint
            && let Ok((_, resolved, _)) = self.resolver.resolve_writable(raw_path)
        {
            ckpt.record_before_write(&resolved);
        }
    }

    /// Returns `true` when this workspace enables mutating or command-execution tools
    /// (`edit`/`write` or `bash`), and `false` in strictly read-only / Plan mode.
    pub fn allows_actions(&self) -> bool {
        if self.plan_mode {
            return false;
        }
        let ts = self.toolset();
        (self.edits && ts.allows_edits()) || (self.runner.is_some() && ts.bash)
    }

    /// The tools to offer the model, in OpenAI function-calling format (lazily cached per workspace).
    pub fn definitions(&self) -> Vec<Value> {
        self.cached_definitions().to_vec()
    }

    fn cached_definitions(&self) -> &[Value] {
        self.cached_defs.get_or_init(|| self.build_definitions())
    }

    fn build_definitions(&self) -> Vec<Value> {
        let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required
                    }
                }
            })
        };
        let timeout_desc = format!("Secs (1..{})", self.max_bash_timeout);
        if self.is_bash_only() {
            let mut tools = Vec::new();
            if let Some(runner) = &self.runner {
                let desc = if runner.is_sandboxed() {
                    format!("Run a sandboxed {} command.", runner.shell_description())
                } else {
                    format!("Run a {} command.", runner.shell_description())
                };
                let props = if self.omit_bash_description {
                    json!({
                        "command": { "type": "string" },
                        "timeout": { "type": "integer", "description": timeout_desc }
                    })
                } else {
                    json!({
                        "command": { "type": "string" },
                        "description": { "type": "string", "description": "Summary" },
                        "timeout": { "type": "integer", "description": timeout_desc }
                    })
                };
                tools.push(tool("bash", &desc, props, &["command"]));
            }
            return tools;
        }
        let ts = self.toolset();
        let mut tools = Vec::new();
        if ts.read {
            tools.push(tool(
                "read",
                "Read file/dir, batch (paths), or outline.",
                json!({
                    "path": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "offset": { "type": "integer", "description": "1-based" },
                    "limit": { "type": "integer" },
                    "outline": { "type": "boolean" },
                    "line_numbers": { "type": "boolean" },
                    "full_lines": { "type": "boolean" },
                    "force": { "type": "boolean" }
                }),
                &[],
            ));
        }
        if ts.glob {
            tools.push(tool(
                "glob",
                "Find files by glob (.gitignore-aware).",
                json!({
                    "pattern": { "type": "string" },
                    "path": { "type": "string" }
                }),
                &["pattern"],
            ));
        }
        if ts.grep {
            tools.push(tool(
                "grep",
                "Search files (file:line: text).",
                json!({
                    "pattern": { "type": "string" },
                    "path": { "type": "string" },
                    "include": { "type": "string" },
                    "exclude": { "type": "string" },
                    "fixed_strings": { "type": "boolean" },
                    "case_insensitive": { "type": "boolean" },
                    "context": { "type": "integer", "description": "0..10" },
                    "files_only": { "type": "boolean" },
                    "offset": { "type": "integer" }
                }),
                &["pattern"],
            ));
        }
        if self.lsp.is_some() && ts.lsp {
            // Keyed on the hard `edits` capability, not Plan mode, so the schema stays stable.
            if self.edits && ts.allows_edits() {
                tools.push(tool(
                    "lsp",
                    "LSP lookup/refactor (line optional with symbol).",
                    json!({
                        "op": { "type": "string", "enum": ["definition", "references", "hover", "symbols", "workspace_symbol", "diagnostics", "rename", "code_action"] },
                        "path": { "type": "string" },
                        "line": { "type": "integer", "description": "1-based" },
                        "end_line": { "type": "integer" },
                        "col": { "type": "integer", "description": "1-based" },
                        "symbol": { "type": "string", "description": "Symbol/query" },
                        "new_name": { "type": "string", "description": "Rename target" },
                        "kind": { "type": "string", "description": "Action kind" },
                        "apply": { "type": "string", "description": "Index/preferred/title" }
                    }),
                    &["op"],
                ));
            } else {
                tools.push(tool(
                    "lsp",
                    "LSP lookup (line optional with symbol).",
                    json!({
                        "op": { "type": "string", "enum": ["definition", "references", "hover", "symbols", "workspace_symbol", "diagnostics"] },
                        "path": { "type": "string" },
                        "line": { "type": "integer", "description": "1-based" },
                        "col": { "type": "integer", "description": "1-based" },
                        "symbol": { "type": "string", "description": "Symbol/query" }
                    }),
                    &["op"],
                ));
            }
        }
        if self.edits && ts.write {
            tools.push(tool(
                "write",
                "Create/overwrite file (`append: true` for chunks). Prefer `edit` for existing files.",
                json!({
                    "path": { "type": "string" },
                    "content": { "type": "string" },
                    "append": { "type": "boolean" }
                }),
                &["path", "content"],
            ));
        }
        if self.edits && ts.edit {
            if self.edit_mode == EditMode::Hashline {
                tools.push(tool(
                    "edit",
                    "Edit lines by `line:hash` anchors from `read` (set `end_ref` for >1 line; `after: true` inserts after `start_ref`; raw code in `new_string`; or `edits` list). Read first.",
                    json!({
                        "path": { "type": "string" },
                        "start_ref": { "type": "string", "description": "e.g. 12:km" },
                        "end_ref": { "type": "string", "description": "Inclusive end" },
                        "new_string": { "type": "string", "description": "Raw text (no prefix)" },
                        "after": { "type": "boolean", "description": "Insert after start_ref" },
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start_ref": { "type": "string" },
                                    "end_ref": { "type": "string" },
                                    "new_string": { "type": "string" },
                                    "after": { "type": "boolean" }
                                },
                                "required": ["start_ref", "new_string"]
                            }
                        }
                    }),
                    &["path"],
                ));
            } else {
                tools.push(tool(
                    "edit",
                    "Replace text in a file (`old_string`/`new_string`, or `edits` list). Read first.",
                    json!({
                        "path": { "type": "string" },
                        "old_string": { "type": "string" },
                        "new_string": { "type": "string" },
                        "replace_all": { "type": "boolean" },
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "old_string": { "type": "string" },
                                    "new_string": { "type": "string" },
                                    "replace_all": { "type": "boolean" }
                                },
                                "required": ["old_string", "new_string"]
                            }
                        }
                    }),
                    &["path"],
                ));
            }
        }
        if self.edits && ts.apply_patch {
            tools.push(tool(
                "apply_patch",
                "Apply a multi-file patch (`*** Begin Patch` with Add/Update/Delete File or unified diff) atomically.",
                json!({
                    "patch": { "type": "string", "description": "Patch text" },
                    "dry_run": { "type": "boolean", "description": "Validate and preview without writing" }
                }),
                &["patch"],
            ));
        }
        if let Some(runner) = &self.runner
            && ts.bash
        {
            let desc = if runner.is_sandboxed() {
                format!("Run a sandboxed {} command.", runner.shell_description())
            } else {
                format!("Run a {} command.", runner.shell_description())
            };
            tools.push(tool(
                "bash",
                &desc,
                json!({
                    "command": { "type": "string" },
                    "description": { "type": "string", "description": "Summary" },
                    "cwd": { "type": "string" },
                    "timeout": { "type": "integer", "description": timeout_desc },
                    "background": { "type": "boolean", "description": "Run in background; returns bg_id" },
                    "bg": { "type": "string", "description": "list|output:<id>|wait:<id>|stop:<id>" }
                }),
                &[],
            ));
        }
        tools
    }

    /// Runs a tool call; the returned text is what the model reads, errors included.
    pub async fn run(&self, name: &str, arguments: &str, cancel: watch::Receiver<bool>) -> String {
        self.run_streaming(name, arguments, cancel, None).await
    }

    /// Runs a tool call while optionally streaming live output chunks (e.g. for `bash`).
    pub async fn run_streaming(
        &self,
        name: &str,
        arguments: &str,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> String {
        self.run_streaming_for_call("", name, arguments, None, cancel, on_output)
            .await
    }

    /// Runs a tool call with optional temp-file output offloading capped at `max_inline_chars`.
    /// When `max_inline_chars` is `Some(cap)` and `call_id` is non-empty, oversized outputs are
    /// written in full to `<tmp>/entropy-out-<call_id>.txt` and a bounded head/tail + path is returned.
    pub async fn run_streaming_for_call(
        &self,
        call_id: &str,
        name: &str,
        arguments: &str,
        max_inline_chars: Option<usize>,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> String {
        self.run_streaming_for_call_opts(
            call_id,
            name,
            arguments,
            max_inline_chars,
            false,
            cancel,
            on_output,
        )
        .await
    }

    /// Variant of [`Workspace::run_streaming_for_call`] allowing callers (such as `engine::run_turn`)
    /// to defer `post_edit_check` across contiguous `edit`/`write` calls so project-wide checkers
    /// run once per edit batch instead of failing noisily mid-refactor.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_streaming_for_call_opts(
        &self,
        call_id: &str,
        name: &str,
        arguments: &str,
        max_inline_chars: Option<usize>,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> String {
        self.run_streaming_for_call_masked(
            call_id,
            name,
            arguments,
            max_inline_chars,
            defer_post_edit,
            cancel,
            on_output,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn run_streaming_for_call_masked(
        &self,
        call_id: &str,
        name: &str,
        arguments: &str,
        max_inline_chars: Option<usize>,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
        secret_masker: Option<&crate::secrets::SecretMasker>,
    ) -> String {
        let mut out = self
            .run_call_masked_inner(
                call_id,
                name,
                arguments,
                max_inline_chars,
                defer_post_edit,
                cancel,
                on_output,
                secret_masker,
            )
            .await;
        self.append_bg_finished_notices(&mut out, secret_masker);
        out
    }

    /// Appends one line per background job that exited since the model last saw its status, so
    /// it learns about completions without polling `bg=list`. Zero cost when nothing finished.
    fn append_bg_finished_notices(
        &self,
        out: &mut String,
        secret_masker: Option<&crate::secrets::SecretMasker>,
    ) {
        let notices = self.background_processes.take_finished_notices();
        if notices.is_empty() {
            return;
        }
        let mut note = format!("\n{}", notices.join("\n"));
        self.mask_text_for_offload(&mut note, secret_masker);
        crate::attachments::append_tool_result_note(out, &note);
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_call_masked_inner(
        &self,
        call_id: &str,
        name: &str,
        arguments: &str,
        max_inline_chars: Option<usize>,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
        secret_masker: Option<&crate::secrets::SecretMasker>,
    ) -> String {
        let raw_args = if arguments.trim().is_empty() { "{}" } else { arguments };
        let defs = self.cached_definitions();
        let schema = crate::wire::find_tool_parameters_schema(defs, name);
        let repaired = crate::wire::repair_tool_arguments_with_schema(raw_args, schema);
        let parsed = serde_json::from_str::<Value>(&repaired);
        let args: Value = match parsed {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => return format!("Error: the arguments aren't a JSON object: {}", clip(arguments, 200)),
        };
        if self.is_bash_only() && name != "bash" {
            return format!(
                "Error: minimal context mode only exposes the `bash` tool (`{name}` is disabled)."
            );
        }
        let ts = self.toolset();
        if matches!(
            name,
            "read" | "glob" | "grep" | "write" | "edit" | "apply_patch" | "bash" | "lsp"
        )
            && !match name {
                "read" => ts.read,
                "glob" => ts.glob,
                "grep" => ts.grep,
                "write" => ts.write,
                "edit" => ts.edit,
                "apply_patch" => ts.apply_patch,
                "bash" => ts.bash,
                "lsp" => ts.lsp,
                _ => true,
            }
        {
            return format!("Error: tool `{name}` is disabled in the active toolset.");
        }
        if let Some(refusal) = self.plan_mode_refusal(name, raw_args) {
            return refusal;
        }
        // Schema-derived, value-free argument diagnostics. A missing required field fails every
        // handler, so report it up front; other mismatches only annotate a handler error because
        // handlers accept some documented aliases (e.g. `lsp` `op: "refs"`).
        let arg_hint = schema
            .map(|schema| crate::wire::diagnose_tool_arguments(&args, schema))
            .filter(|diag| !diag.is_empty());
        if let Some(diag) = &arg_hint
            && diag.has_missing_required()
            && let Some(msg) = diag.message(name)
        {
            return format!("Error: {msg}");
        }
        let defer_offload = max_inline_chars == Some(super::DEFER_OFFLOAD_INLINE_CAP);
        let read_budget = max_inline_chars
            .filter(|_| !defer_offload)
            .unwrap_or(MAX_RESULT);
        let mut read_processed_paths: Option<Vec<String>> = None;
        let result = match name {
            "read" if ts.read => match self.read(&args, read_budget, cancel.clone()).await {
                Ok((text, processed)) => {
                    read_processed_paths = Some(processed);
                    Ok(text)
                }
                Err(err) => Err(err),
            },
            "glob" if ts.glob => self.glob(&args, cancel.clone()).await,
            "grep" if ts.grep => self.grep(&args, cancel.clone()).await,
            "lsp" if self.lsp.is_some() && ts.lsp => {
                self.lsp_query(call_id, &args, read_budget, defer_post_edit, cancel.clone())
                    .await
            }
            "write" if self.edits && ts.write => self.write(&args).await,
            "edit" if self.edits && ts.edit => self.edit(&args).await,
            "apply_patch" if self.edits && ts.apply_patch => {
                self.apply_patch_for_call(call_id, &args, defer_post_edit, cancel.clone())
                    .await
            }
            "bash" if self.runner.is_some() && ts.bash => {
                self.bash_for_call(call_id, &args, cancel.clone(), on_output)
                    .await
            }
            _ => Err(crate::wire::unknown_tool_message(
                name,
                &crate::engine::offered_tool_names(defs),
            )),
        };
        match result {
            Ok(mut text) => {
                if matches!(name, "write" | "edit")
                    && args["path"]
                        .as_str()
                        .is_some_and(|p| self.resolver.is_plan_file_arg(p))
                {
                    self.ensure_plans_gitignore();
                }
                if matches!(name, "read" | "write" | "edit") {
                    let instr_note = if let Some(paths) = read_processed_paths {
                        self.collect_lazy_subdir_instructions_for_paths(paths).await
                    } else {
                        self.collect_lazy_subdir_instructions(&args).await
                    };
                    if let Some(instr_note) = instr_note {
                        crate::attachments::append_tool_result_note(&mut text, &instr_note);
                    }
                }
                // `read` and `lsp` enforce their own structured byte budget — never middle-chop
                // them with `clip()` or offload them to temp files.
                if matches!(name, "read" | "lsp") {
                    return text;
                }
                if !defer_post_edit
                    && matches!(name, "write" | "edit")
                    && let Some(tail) = self.run_post_edit_check(&args, cancel).await
                {
                    crate::attachments::append_tool_result_note(&mut text, &tail);
                }
                let head_pct = if name == "bash" { 20 } else { 60 };
                if defer_offload {
                    // A rewrite hook redacts this output first; the caller offloads afterwards.
                    if !crate::attachments::is_encoded_tool_image(&text) {
                        self.mask_text_for_offload(&mut text, secret_masker);
                    }
                    text
                } else if let Some(cap) = max_inline_chars {
                    let cap = super::effective_tool_inline_cap(name, cap);
                    if !call_id.is_empty() {
                        if !crate::attachments::is_encoded_tool_image(&text) {
                            self.mask_text_for_offload(&mut text, secret_masker);
                        }
                        offload_if_large_for_workspace_with_head_pct_async(
                            text,
                            call_id.to_string(),
                            cap,
                            Some(self.main().to_path_buf()),
                            head_pct,
                        )
                        .await
                    } else {
                        let (llm, disp) = crate::attachments::split_tool_display(&text);
                        let clipped = clip(llm, cap);
                        match disp {
                            Some(d) => crate::attachments::encode_tool_with_display(&clipped, d),
                            None => clipped,
                        }
                    }
                } else {
                    let (llm, disp) = crate::attachments::split_tool_display(&text);
                    let clipped = clip(llm, MAX_RESULT);
                    match disp {
                        Some(d) => crate::attachments::encode_tool_with_display(&clipped, d),
                        None => clipped,
                    }
                }
            }
            Err(e) => match arg_hint.and_then(|diag| diag.message(name)) {
                Some(hint) => format!("Error: {e}\nSchema: {hint}"),
                None => format!("Error: {e}"),
            },
        }
    }

    fn mask_text_for_offload(
        &self,
        text: &mut String,
        secret_masker: Option<&crate::secrets::SecretMasker>,
    ) {
        if let Some(masker) = secret_masker {
            if let std::borrow::Cow::Owned(masked) = masker.mask(text) {
                *text = masked;
            }
        } else {
            let fallback = self.fallback_secret_masker.get_or_init(|| {
                let extra: Vec<(&str, &str)> = self
                    .direct_secrets
                    .iter()
                    .map(|s| ("CONFIG_SECRET", s.as_str()))
                    .collect();
                crate::secrets::SecretMasker::from_provider_env(&self.secret_env_vars, &extra)
            });
            if let std::borrow::Cow::Owned(masked) = fallback.mask(text) {
                *text = masked;
            }
        }
    }

    /// Executes a single `bash` call using the configured `unsandboxed_runner`.
    /// Must ONLY be called after an explicit one-shot human approval for [`crate::SANDBOX_RETRY_TOOL_NAME`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn run_bash_unsandboxed_for_call_masked(
        &self,
        call_id: &str,
        arguments: &str,
        max_inline_chars: Option<usize>,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
        secret_masker: Option<&crate::secrets::SecretMasker>,
    ) -> String {
        let Some(runner) = self.unsandboxed_runner.as_ref() else {
            return "Error: unsandboxed retry is not enabled for this workspace.".into();
        };
        let raw_args = if arguments.trim().is_empty() { "{}" } else { arguments };
        let defs = self.cached_definitions();
        let schema = crate::wire::find_tool_parameters_schema(defs, "bash");
        let repaired = crate::wire::repair_tool_arguments_with_schema(raw_args, schema);
        let args: Value = match serde_json::from_str::<Value>(&repaired) {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => return format!("Error: the arguments aren't a JSON object: {}", clip(arguments, 200)),
        };
        match self
            .bash_with_runner(None, runner, &args, cancel, on_output)
            .await
        {
            Ok(mut text) => {
                if max_inline_chars == Some(super::DEFER_OFFLOAD_INLINE_CAP) {
                    // A rewrite hook redacts this output first; the caller offloads afterwards.
                    self.mask_text_for_offload(&mut text, secret_masker);
                    text
                } else if let Some(cap) = max_inline_chars {
                    let cap = super::effective_tool_inline_cap("bash", cap);
                    if !call_id.is_empty() {
                        if !crate::attachments::is_encoded_tool_image(&text) {
                            self.mask_text_for_offload(&mut text, secret_masker);
                        }
                        offload_if_large_for_workspace_with_head_pct_async(
                            text,
                            call_id.to_string(),
                            cap,
                            Some(self.main().to_path_buf()),
                            20,
                        )
                        .await
                    } else {
                        clip(&text, cap)
                    }
                } else {
                    clip(&text, MAX_RESULT)
                }
            }
            Err(e) => format!("Error: {e}"),
        }
    }

    /// Runs the configured LSP diagnostics manager and/or shell `post_edit_check` once for a batch
    /// of edited paths.
    pub async fn run_post_edit_check_batch(
        &self,
        paths: &[String],
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let mut combined = String::new();

        if let Some(lsp) = &self.lsp {
            let resolver = Arc::clone(&self.resolver);
            let raw_paths = paths.to_vec();
            let resolved: Vec<PathBuf> = tokio::task::spawn_blocking(move || {
                raw_paths
                    .iter()
                    .filter(|raw| !raw.trim().is_empty())
                    .filter_map(|raw| resolver.resolve(raw, Access::Read).ok())
                    .collect()
            })
            .await
            .unwrap_or_default();
            // When running inside an IDE/ACP host with unsaved editor buffers, install temporary
            // LSP buffer overrides from `HostFileSystem` so post-edit diagnostics inspect the
            // newly written in-memory buffer rather than stale on-disk contents.
            let mut host_lsp_guards = Vec::new();
            if let Some(host_fs) = &self.host_fs {
                for p in &resolved {
                    if let Ok(Some(text)) = host_fs.read_text_file(p).await {
                        host_lsp_guards.push(lsp.scoped_buffer_override(p, text));
                    }
                }
            }
            if let Some(lsp_diag) = lsp.diagnostics_for_paths(&resolved, cancel.clone()).await {
                combined.push_str(&lsp_diag);
            }
            drop(host_lsp_guards);
        }

        if let (Some(checker), Some(runner)) = (self.post_edit_check.as_ref(), self.runner.as_ref()) {
            let exec_runner = runner
                .stateless_inner()
                .unwrap_or_else(|| Arc::clone(runner));
            let shell_diag = if checker.command.contains("{{path}}") {
                let mut diags = Vec::new();
                let mut seen = HashSet::new();
                let batch_deadline = std::time::Instant::now()
                    + checker
                        .timeout
                        .saturating_mul(4)
                        .min(Duration::from_secs(60));
                for raw_path in paths {
                    if *cancel.borrow() {
                        break;
                    }
                    let clean_path = raw_path.trim().replace('\0', "");
                    if clean_path.is_empty() || !seen.insert(clean_path.clone()) {
                        continue;
                    }
                    let remaining =
                        batch_deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    let cmd = interpolate_shell_template(&checker.command, |key| {
                        (key == "path").then(|| clean_path.clone())
                    });
                    if let Some(d) = exec_post_edit_cmd(
                        exec_runner.as_ref(),
                        &cmd,
                        checker.timeout.min(remaining),
                        cancel.clone(),
                    )
                    .await
                    {
                        diags.push(d);
                    }
                }
                (!diags.is_empty()).then(|| diags.join("\n"))
            } else {
                exec_post_edit_cmd(
                    exec_runner.as_ref(),
                    &checker.command,
                    checker.timeout,
                    cancel,
                )
                .await
            };
            if let Some(d) = shell_diag {
                combined.push_str(&d);
            }
        }

        (!combined.is_empty()).then_some(combined)
    }

    async fn run_post_edit_check(&self, args: &Value, cancel: watch::Receiver<bool>) -> Option<String> {
        let raw_path = args.get("path").and_then(Value::as_str).unwrap_or("");
        self.run_post_edit_check_batch(&[raw_path.to_string()], cancel).await
    }

    async fn collect_lazy_subdir_instructions(&self, args: &Value) -> Option<String> {
        let mut raw_paths: Vec<String> = Vec::new();
        if let Some(p) = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            raw_paths.push(p.to_string());
        }
        self.collect_lazy_subdir_instructions_for_paths(raw_paths)
            .await
    }

    async fn collect_lazy_subdir_instructions_for_paths(
        &self,
        raw_paths: Vec<String>,
    ) -> Option<String> {
        if raw_paths.is_empty() {
            return None;
        }
        let resolver = Arc::clone(&self.resolver);
        let main_root = self.main().to_path_buf();
        let tracker = Arc::clone(&self.read_tracker);
        tokio::task::spawn_blocking(move || {
            let mut notes = Vec::new();
            for raw_path in raw_paths {
                let Ok(resolved) = resolver.resolve(&raw_path, Access::Read) else {
                    continue;
                };
                if !resolved.starts_with(&main_root) || resolved == main_root {
                    continue;
                }
                let leaf_dir = if resolved.is_dir() {
                    resolved.as_path()
                } else {
                    let Some(parent) = resolved.parent() else {
                        continue;
                    };
                    parent
                };
                if leaf_dir == main_root {
                    continue;
                }
                let Some((canon_root, canon_target, chain)) =
                    crate::prompt::collect_subdirectory_instruction_chain(&main_root, &resolved)
                else {
                    continue;
                };
                let unseen: Vec<PathBuf> = {
                    let mut guard = tracker
                        .loaded_instruction_dirs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    chain
                        .into_iter()
                        .filter(|dir| guard.insert(dir.clone()))
                        .collect()
                };
                // Mutex is dropped before any disk reads occur.
                let rule_roots: Vec<PathBuf> =
                    resolver.folders.iter().map(|f| f.path.clone()).collect();
                let path_rules = (!resolver.path_rules.is_empty())
                    .then_some((&resolver.path_rules, rule_roots.as_slice()));
                if let Some(note) = crate::prompt::read_subdirectory_instructions_in_dirs(
                    &canon_root,
                    &canon_target,
                    &unseen,
                    path_rules,
                ) {
                    notes.push(note);
                }
            }
            (!notes.is_empty()).then(|| notes.join(""))
        })
        .await
        .ok()
        .flatten()
    }

    async fn resolve_async(&self, raw_path: &str, access: Access) -> Result<(PathBuf, String), String> {
        let resolver = Arc::clone(&self.resolver);
        let raw = raw_path.to_string();
        tokio::task::spawn_blocking(move || {
            let path = resolver.resolve(&raw, access)?;
            let shown = resolver.show(&path);
            Ok((path, shown))
        })
        .await
        .map_err(|e| format!("path resolution task failed: {e}"))?
    }
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("`{key}` is missing"))
}
