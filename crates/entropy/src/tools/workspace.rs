//! Sandboxed workspace file tools (`read`, `glob`, `grep`, `write`, `edit`, `bash`),
//! stale-file modification tracking, and batched post-edit checks.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::watch;

use crate::checkpoint::CheckpointRecorder;
use crate::edit::{self, EditSpec};
use super::process::{
    BackgroundProcessManager, CommandRunner, DEFAULT_TIMEOUT, MAX_TIMEOUT, OutputCallback,
    shell_single_quote,
};
use super::{
    HostFileSystem, MAX_RESULT, PathMapper, WorkspaceFolder, clip, clip_inline,
    is_offloaded_output_file, offload_if_large, tail_diagnostic,
};

const POST_EDIT_TAIL_LINES: usize = 30;
const POST_EDIT_TAIL_CHARS: usize = 2_000;
const MAX_READ_LINES: usize = 2000;
const MAX_LINE: usize = 2000;
const MAX_MATCHES: usize = 200;
const MAX_LISTED: usize = 500;
const MAX_READ_FILE: u64 = 16 << 20;
const MAX_SEARCHED_FILE: u64 = 2 << 20;

/// Minimum delivered slice size before redundant unchanged re-reads collapse into a short stub.
const DEDUP_MIN_LINES: usize = 25;
const DEDUP_MIN_BYTES: usize = 1_000;
const MAX_TRACKED_RANGES_PER_FILE: usize = 16;
const MIN_BUDGET_FOR_TRUNCATED_OUTLINE: usize = 2_400;
const MAX_TRUNCATED_OUTLINE_BYTES: usize = 1_600;

/// Lightweight content fingerprint for detecting external modifications between `read` and `edit`/`write`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: usize,
    hash: u64,
}

impl FileStamp {
    fn of(bytes: &[u8]) -> Self {
        // Fast FNV-1a 64-bit hash — catches same-millisecond external edits without extra deps.
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        Self { len: bytes.len(), hash: h }
    }
}

/// A line range previously delivered to the model while the file matched a specific [`FileStamp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadRange {
    start_line: usize,
    end_line: usize,
    delivered_bytes: usize,
    budget_truncated: bool,
    byte_budget: usize,
}

#[derive(Debug, Clone)]
struct TrackedFile {
    stamp: FileStamp,
    ranges: Vec<ReadRange>,
}

/// Thread-safe session tracker recording content fingerprints and active read ranges of files
/// observed or written by the agent.
///
/// Serves two purposes:
/// 1. Prevents `edit`/`write` from silently clobbering files modified externally after the last read.
/// 2. Detects redundant unchanged `read` calls covering a range already visible in context, returning
///    a compact stub instead of re-injecting thousands of duplicate tokens (with a one-shot escape
///    hatch so an immediate retry always reads in full).
#[derive(Debug, Default)]
pub struct FileReadTracker {
    files: Mutex<HashMap<PathBuf, TrackedFile>>,
}

impl FileReadTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the latest observed content fingerprint and invalidates cached read ranges for
    /// `canonical_path` (used after `edit`/`write` or empty-file reads).
    pub fn record(&self, canonical_path: &Path, bytes: &[u8]) {
        self.files.lock().unwrap().insert(
            canonical_path.to_path_buf(),
            TrackedFile {
                stamp: FileStamp::of(bytes),
                ranges: Vec::new(),
            },
        );
    }

    /// Records a delivered `read` slice `(start_line..=end_line)` for `canonical_path` at its
    /// current content stamp so duplicate unchanged reads can be deduplicated.
    #[allow(clippy::too_many_arguments)]
    fn record_read_range(
        &self,
        canonical_path: &Path,
        bytes: &[u8],
        start_line: usize,
        end_line: usize,
        delivered_bytes: usize,
        budget_truncated: bool,
        byte_budget: usize,
    ) {
        let stamp = FileStamp::of(bytes);
        let range = ReadRange {
            start_line,
            end_line,
            delivered_bytes,
            budget_truncated,
            byte_budget,
        };
        let mut guard = self.files.lock().unwrap();
        let entry = guard
            .entry(canonical_path.to_path_buf())
            .or_insert_with(|| TrackedFile {
                stamp,
                ranges: Vec::new(),
            });
        if entry.stamp != stamp {
            entry.stamp = stamp;
            entry.ranges.clear();
        }
        // Drop any previously cached range strictly covered by the new wider range.
        entry.ranges.retain(|r| {
            !(range.start_line <= r.start_line
                && r.end_line <= range.end_line
                && (!range.budget_truncated || r.budget_truncated))
        });
        entry.ranges.push(range);
        if entry.ranges.len() > MAX_TRACKED_RANGES_PER_FILE {
            let drain = entry.ranges.len() - MAX_TRACKED_RANGES_PER_FILE;
            entry.ranges.drain(..drain);
        }
    }

    /// Checks whether reading `req_start..=req_end` (with `req_budget`) on `canonical_path` is a
    /// redundant re-read of an unchanged slice already delivered in the active context.
    ///
    /// Returns `Some((covered_start, covered_end))` on a duplicate hit and removes the matched
    /// cache entry so an immediate retry by the model will always re-read the file in full.
    fn check_duplicate_read(
        &self,
        canonical_path: &Path,
        bytes: &[u8],
        req_start: usize,
        req_end: usize,
        req_budget: usize,
    ) -> Option<(usize, usize)> {
        let stamp = FileStamp::of(bytes);
        let mut guard = self.files.lock().unwrap();
        let entry = guard.get_mut(canonical_path)?;
        if entry.stamp != stamp {
            entry.ranges.clear();
            return None;
        }
        let idx = entry.ranges.iter().position(|r| {
            let nontrivial = r.end_line.saturating_sub(r.start_line) + 1 >= DEDUP_MIN_LINES
                || r.delivered_bytes >= DEDUP_MIN_BYTES;
            if !nontrivial {
                return false;
            }
            let fully_covered = r.start_line <= req_start && req_end <= r.end_line;
            let same_truncated_page = r.budget_truncated
                && r.start_line == req_start
                && req_end >= r.end_line
                && req_budget <= r.byte_budget;
            fully_covered || same_truncated_page
        })?;
        let matched = entry.ranges.remove(idx);
        let covered_end = req_end.min(matched.end_line);
        Some((req_start, covered_end))
    }

    /// Returns `false` when `canonical_path` was previously observed in this session and its
    /// on-disk contents have changed since then.
    pub fn is_fresh(&self, canonical_path: &Path, current_bytes: &[u8]) -> bool {
        let guard = self.files.lock().unwrap();
        if let Some(tracked) = guard.get(canonical_path) {
            tracked.stamp == FileStamp::of(current_bytes)
        } else {
            true
        }
    }

    /// Updates the recorded stamp from disk if `canonical_path` is already tracked (used after a
    /// `post-edit` auto-formatter like `rustfmt` reformats an edited file), clearing cached ranges.
    pub fn refresh_from_disk(&self, canonical_path: &Path) {
        let mut guard = self.files.lock().unwrap();
        if let Some(tracked) = guard.get_mut(canonical_path)
            && let Ok(bytes) = std::fs::read(canonical_path)
        {
            tracked.stamp = FileStamp::of(&bytes);
            tracked.ranges.clear();
        }
    }

    /// Clears cached read ranges across all tracked files while keeping content fingerprints
    /// intact (call after Stage 1 pruning or Stage 2 compaction evicts earlier tool outputs).
    pub fn clear_read_ranges(&self) {
        for tracked in self.files.lock().unwrap().values_mut() {
            tracked.ranges.clear();
        }
    }

    pub fn clear(&self) {
        self.files.lock().unwrap().clear();
    }
}

/// Optional post-edit checker command (e.g. `cargo check --message-format=short` or `tsc --noEmit`).
#[derive(Debug, Clone)]
pub struct PostEditChecker {
    pub command: String,
    pub timeout: Duration,
}

/// Cloneable path-containment and display helper shared with `spawn_blocking` filesystem tasks.
#[derive(Clone)]
struct PathResolver {
    /// With symlinks resolved; the first is the main folder.
    folders: Vec<WorkspaceFolder>,
    /// Optional virtual-path mapper (e.g. Linux VM `/workspace` → host path).
    path_mapper: Option<Arc<dyn PathMapper>>,
    /// Extra canonical file paths explicitly allowed for read-only access outside workspace
    /// folders (e.g. global `SKILL.md` files advertised via progressive disclosure).
    allowed_read_files: HashSet<PathBuf>,
}

impl PathResolver {
    fn main(&self) -> &Path {
        &self.folders[0].path
    }

    /// `path` (relative to the main folder unless absolute) with symlinks resolved, if the
    /// project lets the agent use it so.
    fn resolve(&self, path: &str, access: Access) -> Result<PathBuf, String> {
        let path = path.trim();
        if path.is_empty() {
            return Err("no path given".into());
        }
        let mapped = self
            .path_mapper
            .as_ref()
            .and_then(|m| m.to_host(Path::new(path)));
        let path = match mapped {
            Some(host) => host,
            None => path.strip_prefix("~/").map_or_else(
                || PathBuf::from(path),
                |rest| {
                    directories::BaseDirs::new()
                        .map_or(PathBuf::from(path), |d| d.home_dir().join(rest))
                },
            ),
        };
        let joined = if path.is_absolute() {
            path
        } else {
            self.main().join(path)
        };
        let real =
            real_path(&joined).ok_or_else(|| format!("{}: can't resolve it", joined.display()))?;
        if access == Access::Read
            && (is_offloaded_output_file(&real) || self.allowed_read_files.contains(&real))
        {
            return Ok(real);
        }
        let folder = self
            .folders
            .iter()
            .filter(|f| real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len())
            .ok_or_else(|| format!("{} is outside the project's folders", real.display()))?;
        if access == Access::Write && !folder.writable {
            return Err(format!(
                "{} is in a read-only folder of this project",
                real.display()
            ));
        }
        Ok(real)
    }

    fn show(&self, path: &Path) -> String {
        match path.strip_prefix(self.main()) {
            Ok(rest) if rest.as_os_str().is_empty() => ".".into(),
            Ok(rest) => rest.display().to_string().replace('\\', "/"),
            Err(_) => path.display().to_string(),
        }
    }
}

/// The folders the agent works in, and how it may use them.
pub struct Workspace {
    resolver: Arc<PathResolver>,
    /// Pluggable shell runner; `None` when commands are off.
    runner: Option<Arc<dyn CommandRunner>>,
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
    /// Managed background shell processes started via `bash(background: true)`.
    background_processes: Arc<BackgroundProcessManager>,
    edits: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Access {
    Read,
    Write,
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
            }),
            runner,
            host_fs: None,
            checkpoint: None,
            post_edit_check: None,
            lsp: None,
            read_tracker: Arc::new(FileReadTracker::new()),
            background_processes: Arc::new(BackgroundProcessManager::new()),
            edits,
        })
    }

    /// Attaches a session-scoped [`BackgroundProcessManager`] so background `bash` jobs survive
    /// across turns and clean up cleanly on session exit.
    pub fn with_background_processes(mut self, mgr: Arc<BackgroundProcessManager>) -> Self {
        self.background_processes = mgr;
        self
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

    /// Refreshes tracked file stamps from disk for `raw_paths` (call after `post-edit` auto-formatters).
    pub fn refresh_tracked_paths(&self, raw_paths: &[String]) {
        for raw in raw_paths {
            if let Ok(resolved) = self.resolver.resolve(raw, Access::Read) {
                self.read_tracker.refresh_from_disk(&resolved);
            }
        }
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
        }
        self
    }

    pub fn main(&self) -> &Path {
        self.resolver.main()
    }

    /// The tools to offer the model, in OpenAI function-calling format.
    pub fn definitions(&self) -> Vec<Value> {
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
        let mut tools = vec![
            tool(
                "read",
                "Read a file (text/image), symbol outline, or directory.",
                json!({
                    "path": { "type": "string" },
                    "offset": { "type": "integer", "description": "1-based start line" },
                    "limit": { "type": "integer", "description": "Max lines (default 2000)" },
                    "outline": { "type": "boolean", "description": "Compact symbol outline instead of full text" }
                }),
                &["path"],
            ),
            tool(
                "glob",
                "Find files by glob pattern (e.g. `**/*.rs`). Respects .gitignore.",
                json!({
                    "pattern": { "type": "string" },
                    "path": { "type": "string", "description": "Base dir (default: main folder)" }
                }),
                &["pattern"],
            ),
            tool(
                "grep",
                "Regex search across files (`file:line: text`). Respects .gitignore.",
                json!({
                    "pattern": { "type": "string", "description": "Regex; `(?i)` for case-insensitive" },
                    "path": { "type": "string" },
                    "include": { "type": "string", "description": "File glob filter, e.g. `*.rs`" },
                    "context": { "type": "integer", "description": "Context lines around matches (0-10)" },
                    "files_only": { "type": "boolean", "description": "List matching files with counts only" }
                }),
                &["pattern"],
            ),
        ];
        if self.lsp.is_some() {
            tools.push(tool(
                "lsp",
                "Semantic LSP lookup: definition, references, hover, or symbols.",
                json!({
                    "op": { "type": "string", "enum": ["definition", "references", "hover", "symbols"] },
                    "path": { "type": "string" },
                    "line": { "type": "integer", "description": "1-based line (for definition/references/hover)" },
                    "col": { "type": "integer", "description": "1-based column (optional if `symbol` given)" },
                    "symbol": { "type": "string", "description": "Symbol name to auto-locate `line`/`col`" }
                }),
                &["op", "path"],
            ));
        }
        if self.edits {
            tools.push(tool(
                "write",
                "Create or overwrite a file. Prefer `edit` for existing files.",
                json!({
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                }),
                &["path", "content"],
            ));
            tools.push(tool(
                "edit",
                "Replace text in a file (`old_string`/`new_string`, or atomic `edits` list). Read first.",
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
        if let Some(runner) = &self.runner {
            let desc = if runner.is_sandboxed() {
                format!("Run a sandboxed {} command from the main folder.", runner.shell_description())
            } else {
                format!("Run a {} command in the main folder.", runner.shell_description())
            };
            tools.push(tool(
                "bash",
                &desc,
                json!({
                    "command": { "type": "string" },
                    "timeout": { "type": "integer", "description": "Timeout secs (default 120, max 600)" },
                    "background": { "type": "boolean", "description": "Run in background and return handle" },
                    "bg": { "type": "string", "description": "Manage background jobs: `list`, `output:<id>`, or `stop:<id>`" }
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
        let raw_args = if arguments.trim().is_empty() { "{}" } else { arguments };
        let parsed = serde_json::from_str::<Value>(raw_args).or_else(|_| {
            let repaired = crate::wire::repair_tool_arguments(raw_args);
            serde_json::from_str::<Value>(&repaired)
        });
        let args: Value = match parsed {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => return format!("Error: the arguments aren't a JSON object: {}", clip(arguments, 200)),
        };
        let read_budget = max_inline_chars.unwrap_or(MAX_RESULT);
        let result = match name {
            "read" => self.read(&args, read_budget, cancel.clone()).await,
            "glob" => self.glob(&args).await,
            "grep" => self.grep(&args, cancel.clone()).await,
            "lsp" if self.lsp.is_some() => self.lsp_query(&args, read_budget, cancel.clone()).await,
            "write" if self.edits => self.write(&args).await,
            "edit" if self.edits => self.edit(&args).await,
            "bash" if self.runner.is_some() => self.bash(&args, cancel.clone(), on_output).await,
            _ => Err(format!("there is no tool called `{name}` here")),
        };
        match result {
            Ok(mut text) => {
                // `read` and `lsp` enforce their own structured byte budget — never middle-chop
                // them with `clip()` or offload them to temp files.
                if matches!(name, "read" | "lsp") {
                    return text;
                }
                if !defer_post_edit
                    && matches!(name, "write" | "edit")
                    && let Some(tail) = self.run_post_edit_check(&args, cancel).await
                {
                    text.push_str(&tail);
                }
                if let Some(cap) = max_inline_chars {
                    if !call_id.is_empty() {
                        offload_if_large(&text, call_id, cap)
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
                    .filter_map(|raw| resolver.resolve(raw, Access::Read).ok())
                    .collect()
            })
            .await
            .unwrap_or_default();
            if let Some(lsp_diag) = lsp.diagnostics_for_paths(&resolved, cancel.clone()).await {
                combined.push_str(&lsp_diag);
            }
        }

        if let (Some(checker), Some(runner)) = (self.post_edit_check.as_ref(), self.runner.as_ref()) {
            let shell_diag = if checker.command.contains("{{path}}") {
                let mut diags = Vec::new();
                for raw_path in paths {
                    let cmd = checker
                        .command
                        .replace("{{path}}", &shell_single_quote(raw_path));
                    if let Some(d) =
                        exec_post_edit_cmd(runner.as_ref(), &cmd, checker.timeout, cancel.clone())
                            .await
                    {
                        diags.push(d);
                    }
                }
                (!diags.is_empty()).then(|| diags.join("\n"))
            } else {
                exec_post_edit_cmd(runner.as_ref(), &checker.command, checker.timeout, cancel).await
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

    async fn read(
        &self,
        args: &Value,
        byte_budget: usize,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        let raw_path = str_arg(args, "path")?.to_string();
        let resolver = Arc::clone(&self.resolver);
        let (path, shown, dir_listing) = tokio::task::spawn_blocking(move || {
            let path = resolver.resolve(&raw_path, Access::Read)?;
            let shown = resolver.show(&path);
            if path.is_dir() {
                let listing = list_dir(&resolver, &path)?;
                Ok::<_, String>((path, shown, Some(listing)))
            } else {
                Ok((path, shown, None))
            }
        })
        .await
        .map_err(|e| format!("read task failed: {e}"))??;
        if let Some(listing) = dir_listing {
            return Ok(listing);
        }
        let bytes = if let Some(host_fs) = &self.host_fs
            && !is_likely_image_path(&path)
            && !is_offloaded_output_file(&path)
            && let Some(text) = host_fs
                .read_text_file(&path)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
        {
            if (text.len() as u64) > MAX_READ_FILE {
                return Err(format!(
                    "{shown} is too large to read ({} bytes)",
                    text.len()
                ));
            }
            text.into_bytes()
        } else {
            let read_path = path.clone();
            let read_shown = shown.clone();
            tokio::task::spawn_blocking(move || read_bounded_file_bytes(&read_path, &read_shown))
                .await
                .map_err(|e| format!("read task failed: {e}"))??
        };
        if let Some(mime) = crate::attachments::detect_mime(&bytes) {
            if bytes.len() > crate::attachments::MAX_IMAGE_BYTES {
                return Err(format!(
                    "{shown} is an image ({mime}) too large to inline ({} bytes; max {} MiB)",
                    bytes.len(),
                    crate::attachments::MAX_IMAGE_BYTES / (1024 * 1024)
                ));
            }
            use base64::Engine as _;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            return Ok(crate::attachments::encode_tool_image_result(
                &shown,
                mime,
                bytes.len(),
                &b64,
            ));
        }
        if bytes[..bytes.len().min(8000)].contains(&0) {
            return Ok(format!("{shown} is a binary file ({} bytes).", bytes.len()));
        }
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        if lines.is_empty() {
            if !args.get("outline").and_then(Value::as_bool).unwrap_or(false) {
                self.read_tracker.record(&path, &bytes);
            }
            return Ok(format!("[{shown} — 0 lines (empty file)]\n"));
        }
        let total = lines.len();

        if args.get("outline").and_then(Value::as_bool).unwrap_or(false) {
            if let Some(lsp) = &self.lsp
                && let Some(symbols) = lsp.document_symbols(&path, cancel).await
            {
                let body = crate::lsp::format_lsp_symbols(&symbols, byte_budget);
                if !body.is_empty() {
                    return Ok(format!("[{shown} — {total} lines (outline via lsp)]\n{body}"));
                }
            }
            if let Some(body) = super::outline::heuristic_outline(&path, &text, byte_budget) {
                return Ok(format!("[{shown} — {total} lines (outline)]\n{body}"));
            }
            return Ok(format!(
                "[{shown} — {total} lines (no structural outline available; call read(path={shown:?}, offset=1, limit=120) to inspect)]\n"
            ));
        }

        let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .map_or(MAX_READ_LINES, |l| (l as usize).clamp(1, MAX_READ_LINES));
        if offset > total {
            return Err(format!("{shown} has only {total} lines"));
        }
        let max_end = (offset - 1 + limit).min(total);

        if let Some((covered_start, covered_end)) =
            self.read_tracker
                .check_duplicate_read(&path, &bytes, offset, max_end, byte_budget)
        {
            if covered_end < total {
                let next = covered_end + 1;
                return Ok(format!(
                    "[{shown} — lines {covered_start}–{covered_end} of {total} unchanged since earlier read in this session; refer to the earlier output above, or call read(path={shown:?}, offset={next}) to continue (calling the same range again will re-read it in full).]\n"
                ));
            }
            return Ok(format!(
                "[{shown} — lines {covered_start}–{covered_end} of {total} unchanged since earlier read in this session; refer to the earlier output above (calling the same range again will re-read it in full).]\n"
            ));
        }

        let num_width = total.to_string().len().max(3);
        // Reserve headroom for the header line (and an optional remaining-file symbol outline when
        // a large code/markdown file will hit the byte budget) so the response stays within budget.
        let header_reserve = shown.len() + 128;
        let est_formatted_bytes = bytes
            .len()
            .saturating_add(total.saturating_mul(num_width + 4));
        let outline_reserve = if byte_budget >= MIN_BUDGET_FOR_TRUNCATED_OUTLINE
            && est_formatted_bytes > byte_budget
            && super::outline::supports_outline(&path)
        {
            (byte_budget / 6).min(MAX_TRUNCATED_OUTLINE_BYTES)
        } else {
            0
        };
        let body_budget = byte_budget
            .saturating_sub(header_reserve.saturating_add(outline_reserve))
            .max(512);

        let mut body = String::new();
        let mut end = offset - 1;
        let mut truncated_by_budget = false;

        for (i, line) in lines[offset - 1..max_end].iter().enumerate() {
            let line_no = offset + i;
            let formatted = format!(
                "{line_no:>num_width$} | {}\n",
                clip_inline(line, MAX_LINE)
            );
            if !body.is_empty() && body.len() + formatted.len() > body_budget {
                truncated_by_budget = true;
                break;
            }
            body.push_str(&formatted);
            end = line_no;
        }

        self.read_tracker.record_read_range(
            &path,
            &bytes,
            offset,
            end,
            body.len(),
            truncated_by_budget,
            byte_budget,
        );

        let header = if truncated_by_budget {
            let next = end + 1;
            format!(
                "[{shown} — lines {offset}–{end} of {total} (truncated at byte budget; call read(path={shown:?}, offset={next}) to continue)]\n"
            )
        } else if offset == 1 && end == total {
            format!("[{shown} — lines 1–{total} of {total} (complete file)]\n")
        } else if end < total {
            let next = end + 1;
            format!(
                "[{shown} — lines {offset}–{end} of {total} (call read(path={shown:?}, offset={next}) to continue)]\n"
            )
        } else {
            format!("[{shown} — lines {offset}–{end} of {total} (end of file)]\n")
        };

        let outline_footer = if truncated_by_budget && end < total && outline_reserve > 0 {
            let map_budget = outline_reserve.saturating_sub(shown.len() + 96).max(256);
            super::outline::heuristic_outline_after(&path, &text, end, map_budget).map(|map| {
                let next = end + 1;
                format!(
                    "\n[Remaining outline (lines {next}–{total}) — jump via read(path={shown:?}, offset=<line>)]:\n{map}"
                )
            })
        } else {
            None
        };

        let footer_len = outline_footer.as_ref().map_or(0, String::len);
        let mut out = String::with_capacity(header.len() + body.len() + footer_len);
        out.push_str(&header);
        out.push_str(&body);
        if let Some(footer) = outline_footer {
            out.push_str(&footer);
        }
        Ok(out)
    }

    async fn glob(&self, args: &Value) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?.to_string();
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string();
        let resolver = Arc::clone(&self.resolver);
        tokio::task::spawn_blocking(move || {
            let root = resolver.resolve(&raw_path, Access::Read)?;
            let mut found: Vec<String> = walk_files(&root, Some(&pattern))?
                .map(|p| resolver.show(&p))
                .collect();
            found.sort();
            if found.is_empty() {
                return Ok(format!("No files match {pattern}."));
            }
            let total = found.len();
            found.truncate(MAX_MATCHES);
            let mut out = found.join("\n") + "\n";
            if total > MAX_MATCHES {
                out.push_str(&format!("({} more; narrow the pattern)\n", total - MAX_MATCHES));
            }
            Ok(out)
        })
        .await
        .map_err(|e| format!("glob task failed: {e}"))?
    }

    async fn grep(
        &self,
        args: &Value,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?.to_string();
        let regex = regex::Regex::new(&pattern).map_err(|e| format!("bad regular expression: {e}"))?;
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string();
        let include = args
            .get("include")
            .and_then(Value::as_str)
            .map(str::to_string);
        let context = args
            .get("context")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(10) as usize;
        let files_only = args
            .get("files_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let resolver = Arc::clone(&self.resolver);

        tokio::task::spawn_blocking(move || {
            let root = resolver.resolve(&raw_path, Access::Read)?;
            let mut files: Vec<PathBuf> = if root.is_file() {
                vec![root.clone()]
            } else {
                walk_files(&root, include.as_deref())?.collect()
            };
            files.sort();

            if files_only {
                let mut matched_files: Vec<(String, usize)> = Vec::new();
                let mut has_more_files = false;
                for file in files {
                    if *cancel.borrow() {
                        break;
                    }
                    if std::fs::metadata(&file).map_or(true, |m| m.len() > MAX_SEARCHED_FILE) {
                        continue;
                    }
                    let Ok(bytes) = std::fs::read(&file) else { continue };
                    if bytes[..bytes.len().min(8000)].contains(&0) {
                        continue;
                    }
                    let text = String::from_utf8_lossy(&bytes);
                    if matched_files.len() >= MAX_MATCHES {
                        if text.lines().any(|line| regex.is_match(line)) {
                            has_more_files = true;
                            break;
                        }
                        continue;
                    }
                    let count = text
                        .lines()
                        .filter(|line| regex.is_match(line))
                        .count();
                    if count > 0 {
                        matched_files.push((resolver.show(&file), count));
                    }
                }
                if matched_files.is_empty() {
                    return Ok(format!("No matches for {pattern}."));
                }
                let mut out = String::new();
                for (shown, count) in matched_files {
                    out.push_str(&format!(
                        "{shown} ({count} match{})\n",
                        if count == 1 { "" } else { "es" }
                    ));
                }
                if has_more_files {
                    out.push_str("(more matching files; narrow the search)\n");
                }
                return Ok(out);
            }

            let mut out = String::new();
            let mut matches = 0usize;
            let mut has_more = false;
            'files: for file in files {
                if *cancel.borrow() {
                    break;
                }
                if std::fs::metadata(&file).map_or(true, |m| m.len() > MAX_SEARCHED_FILE) {
                    continue;
                }
                let Ok(bytes) = std::fs::read(&file) else { continue };
                if bytes[..bytes.len().min(8000)].contains(&0) {
                    continue;
                }
                let text = String::from_utf8_lossy(&bytes);
                if context == 0 {
                    let mut shown: Option<String> = None;
                    for (i, line) in text.lines().enumerate() {
                        if regex.is_match(line) {
                            if matches >= MAX_MATCHES {
                                has_more = true;
                                break 'files;
                            }
                            matches += 1;
                            let s = shown.get_or_insert_with(|| resolver.show(&file));
                            out.push_str(&format!(
                                "{s}:{}: {}\n",
                                i + 1,
                                clip_inline(line.trim(), 300)
                            ));
                        }
                    }
                } else {
                    // Fast check: skip collecting `Vec<&str>` for files with zero matches.
                    let mut hit_indices: Vec<usize> = Vec::new();
                    for (i, line) in text.lines().enumerate() {
                        if regex.is_match(line) {
                            if matches >= MAX_MATCHES {
                                has_more = true;
                                break;
                            }
                            matches += 1;
                            hit_indices.push(i);
                        }
                    }
                    if !hit_indices.is_empty() {
                        let lines: Vec<&str> = text.lines().collect();
                        // Merge overlapping/adjacent `[idx - context, idx + context]` hunks cleanly.
                        let mut hunks: Vec<(usize, usize)> = Vec::new();
                        for &idx in &hit_indices {
                            let start = idx.saturating_sub(context);
                            let end = (idx + context).min(lines.len() - 1);
                            if let Some(last) = hunks.last_mut()
                                && start <= last.1 + 1
                            {
                                last.1 = last.1.max(end);
                            } else {
                                hunks.push((start, end));
                            }
                        }
                        let shown = resolver.show(&file);
                        for (hunk_idx, (start, end)) in hunks.into_iter().enumerate() {
                            if hunk_idx > 0 {
                                out.push_str("--\n");
                            }
                            for (offset, line) in lines[start..=end].iter().enumerate() {
                                let line_idx = start + offset;
                                let is_match = hit_indices.binary_search(&line_idx).is_ok();
                                let sep = if is_match { ':' } else { '-' };
                                out.push_str(&format!(
                                    "{shown}:{}{sep} {}\n",
                                    line_idx + 1,
                                    clip_inline(line.trim(), 300)
                                ));
                            }
                        }
                    }
                    if has_more {
                        break 'files;
                    }
                }
            }
            if matches == 0 {
                return Ok(format!("No matches for {pattern}."));
            }
            if has_more {
                out.push_str("(more matches; narrow the search)\n");
            }
            Ok(out)
        })
        .await
        .map_err(|e| format!("grep task failed: {e}"))?
    }

    async fn lsp_query(
        &self,
        args: &Value,
        byte_budget: usize,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        let lsp = self
            .lsp
            .as_ref()
            .ok_or_else(|| "no LSP server is configured for this workspace".to_string())?;
        let op = str_arg(args, "op")?.trim().to_ascii_lowercase();
        let (path, shown) = self.resolve_async(str_arg(args, "path")?, Access::Read).await?;
        let is_dir = tokio::fs::metadata(&path)
            .await
            .is_ok_and(|m| m.is_dir());
        if is_dir {
            return Err(format!("{shown} is a directory; pass a source file path"));
        }

        if matches!(op.as_str(), "symbols" | "outline") {
            return match lsp.document_symbols(&path, cancel).await {
                Some(symbols) => {
                    let body = crate::lsp::format_lsp_symbols(&symbols, byte_budget);
                    if body.is_empty() {
                        Ok(format!("No LSP symbols returned for {shown}."))
                    } else {
                        Ok(format!("[{shown} — LSP symbols]\n{body}"))
                    }
                }
                None => Ok(format!("No LSP symbols available for {shown}.")),
            };
        }

        if !matches!(op.as_str(), "definition" | "def" | "references" | "refs" | "hover") {
            return Err(format!(
                "invalid `op` `{op}` (expected `definition`, `references`, `hover`, or `symbols`)"
            ));
        }

        let read_path = path.clone();
        let read_shown = shown.clone();
        let text = tokio::task::spawn_blocking(move || {
            let meta = std::fs::metadata(&read_path).map_err(|e| format!("{read_shown}: {e}"))?;
            if !meta.is_file() {
                return Err(format!("{read_shown} is not a regular file"));
            }
            if meta.len() > MAX_READ_FILE {
                return Err(format!(
                    "{read_shown} is too large to inspect ({} bytes)",
                    meta.len()
                ));
            }
            std::fs::read_to_string(&read_path).map_err(|e| format!("{read_shown}: {e}"))
        })
        .await
        .map_err(|e| format!("lsp read task failed: {e}"))??;
        let line = args.get("line").and_then(Value::as_u64).map(|n| n as u32);
        let col = args.get("col").and_then(Value::as_u64).map(|n| n as u32);
        let symbol = args.get("symbol").and_then(Value::as_str);
        let (resolved_line, resolved_col) =
            crate::lsp::resolve_symbol_position(&text, line, col, symbol)?;

        match op.as_str() {
            "definition" | "def" => match lsp.definition(&path, resolved_line, resolved_col, cancel).await {
                Some(locs) => {
                    let loc_count = locs.len();
                    let root = self.main().to_path_buf();
                    let body = tokio::task::spawn_blocking(move || {
                        crate::lsp::format_lsp_locations(&root, &locs, byte_budget)
                    })
                    .await
                    .unwrap_or_default();
                    Ok(format!(
                        "[{shown}:{resolved_line}:{resolved_col} — definition ({loc_count} location{})]\n{body}",
                        if loc_count == 1 { "" } else { "s" }
                    ))
                }
                None => Ok(format!("No definition found at {shown}:{resolved_line}:{resolved_col}.")),
            },
            "references" | "refs" => match lsp.references(&path, resolved_line, resolved_col, true, cancel).await {
                Some(locs) => {
                    let loc_count = locs.len();
                    let root = self.main().to_path_buf();
                    let body = tokio::task::spawn_blocking(move || {
                        crate::lsp::format_lsp_locations(&root, &locs, byte_budget)
                    })
                    .await
                    .unwrap_or_default();
                    Ok(format!(
                        "[{shown}:{resolved_line}:{resolved_col} — references ({loc_count} location{})]\n{body}",
                        if loc_count == 1 { "" } else { "s" }
                    ))
                }
                None => Ok(format!("No references found at {shown}:{resolved_line}:{resolved_col}.")),
            },
            "hover" => match lsp.hover(&path, resolved_line, resolved_col, cancel).await {
                Some(info) => {
                    let clipped = clip(&info, byte_budget.saturating_sub(shown.len() + 64).max(256));
                    Ok(format!("[{shown}:{resolved_line}:{resolved_col} — hover]\n{clipped}\n"))
                }
                None => Ok(format!("No hover info at {shown}:{resolved_line}:{resolved_col}.")),
            },
            _ => unreachable!(),
        }
    }

    async fn write(&self, args: &Value) -> Result<String, String> {
        let raw_path = str_arg(args, "path")?.to_string();
        let content = str_arg(args, "content")?.to_string();
        let resolver = Arc::clone(&self.resolver);
        let (path, shown, existed_on_disk) = tokio::task::spawn_blocking(move || {
            let path = resolver.resolve(&raw_path, Access::Write)?;
            let shown = resolver.show(&path);
            if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                return Err(format!("{shown} is a symlink"));
            }
            let existed_on_disk = path.exists();
            Ok((path, shown, existed_on_disk))
        })
        .await
        .map_err(|e| format!("write resolve task failed: {e}"))??;

        let before_bytes = if let Some(host_fs) = &self.host_fs {
            match host_fs.read_text_file(&path).await {
                Ok(Some(text)) => Some(text.into_bytes()),
                Ok(None) | Err(_) if existed_on_disk => {
                    let p = path.clone();
                    tokio::task::spawn_blocking(move || std::fs::read(&p).ok())
                        .await
                        .ok()
                        .flatten()
                }
                Ok(None) | Err(_) => None,
            }
        } else if existed_on_disk {
            let p = path.clone();
            tokio::task::spawn_blocking(move || std::fs::read(&p).ok())
                .await
                .ok()
                .flatten()
        } else {
            None
        };
        let existed = existed_on_disk || before_bytes.is_some();
        if let Some(bytes) = &before_bytes
            && !self.read_tracker.is_fresh(&path, bytes)
        {
            return Err(format!(
                "{shown} changed on disk since you last read it (modified externally or by a shell command). Call `read` on {shown} first before overwriting.",
            ));
        }
        let before = before_bytes.and_then(|b| String::from_utf8(b).ok());

        let prep_resolver = Arc::clone(&self.resolver);
        let prep_path = path.clone();
        let ckpt = self.checkpoint.clone();
        tokio::task::spawn_blocking(move || {
            if let Some(parent) = prep_path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", prep_resolver.show(parent)))?;
            }
            if let Some(c) = &ckpt {
                c.record_before_write(&prep_path);
            }
            Ok::<(), String>(())
        })
        .await
        .map_err(|e| format!("write prep task failed: {e}"))??;

        let written_via_host = if let Some(host_fs) = &self.host_fs {
            host_fs
                .write_text_file(&path, &content)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
        } else {
            false
        };
        if !written_via_host {
            let write_path = path.clone();
            let write_shown = shown.clone();
            let write_body = content.clone();
            tokio::task::spawn_blocking(move || {
                std::fs::write(&write_path, &write_body)
                    .map_err(|e| format!("{write_shown}: {e}"))
            })
            .await
            .map_err(|e| format!("write task failed: {e}"))??;
        }
        self.read_tracker.record(&path, content.as_bytes());
        let mut msg = format!(
            "{} {} ({} lines).",
            if existed { "Replaced" } else { "Created" },
            shown,
            content.lines().count()
        );
        if let Some(prev) = before {
            let diff = edit::unified_diff(&shown, &prev, &content, 2, 80);
            if !diff.is_empty() {
                msg.push_str("\n\n");
                msg.push_str(&diff);
            }
        }
        Ok(msg)
    }

    async fn edit(&self, args: &Value) -> Result<String, String> {
        let (path, shown) = self.resolve_async(str_arg(args, "path")?, Access::Write).await?;
        let text = if let Some(host_fs) = &self.host_fs
            && let Some(host_text) = host_fs
                .read_text_file(&path)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
        {
            host_text
        } else {
            let read_path = path.clone();
            let read_shown = shown.clone();
            tokio::task::spawn_blocking(move || {
                std::fs::read_to_string(&read_path).map_err(|e| format!("{read_shown}: {e}"))
            })
            .await
            .map_err(|e| format!("edit read task failed: {e}"))??
        };
        if !self.read_tracker.is_fresh(&path, text.as_bytes()) {
            return Err(format!(
                "{shown} changed on disk since you last read it (modified externally or by a shell command). Call `read` on {shown} first before editing."
            ));
        }

        let outcome = if let Some(raw_edits) = args.get("edits") {
            let specs: Vec<EditSpec> = serde_json::from_value(raw_edits.clone())
                .map_err(|e| format!("invalid `edits` array: {e}"))?;
            edit::apply_multi_edit(&shown, &text, &specs)?
        } else {
            let old = str_arg(args, "old_string")?;
            let new = str_arg(args, "new_string")?;
            let all = args.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
            edit::apply_edit(&shown, &text, old, new, all)?
        };

        if let Some(ckpt) = &self.checkpoint {
            let ckpt = Arc::clone(ckpt);
            let ckpt_path = path.clone();
            let _ = tokio::task::spawn_blocking(move || ckpt.record_before_write(&ckpt_path)).await;
        }
        let written_via_host = if let Some(host_fs) = &self.host_fs {
            host_fs
                .write_text_file(&path, &outcome.updated)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
        } else {
            false
        };
        if !written_via_host {
            let write_path = path.clone();
            let write_shown = shown.clone();
            let updated = outcome.updated.clone();
            tokio::task::spawn_blocking(move || {
                std::fs::write(&write_path, &updated).map_err(|e| format!("{write_shown}: {e}"))
            })
            .await
            .map_err(|e| format!("edit write task failed: {e}"))??;
        }
        self.read_tracker.record(&path, outcome.updated.as_bytes());
        let note = if outcome.strategy == edit::MatchStrategy::Exact {
            String::new()
        } else {
            format!(" [{}]", outcome.strategy.label())
        };
        let mut summary = format!(
            "Edited {shown} ({} replacement{}){note}.",
            outcome.replacements,
            if outcome.replacements == 1 { "" } else { "s" }
        );
        if !outcome.diff.is_empty() {
            summary.push_str("\n\n");
            summary.push_str(&outcome.diff);
        }
        Ok(summary)
    }

    async fn bash(
        &self,
        args: &Value,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Result<String, String> {
        let runner = self
            .runner
            .as_ref()
            .ok_or("commands are turned off for this project")?;

        if let Some(bg) = args
            .get("bg")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return if bg.eq_ignore_ascii_case("list") {
                Ok(self.background_processes.list())
            } else if let Some(id) = bg.strip_prefix("output:").map(str::trim).filter(|s| !s.is_empty()) {
                self.background_processes.output(id)
            } else if let Some(id) = bg.strip_prefix("stop:").map(str::trim).filter(|s| !s.is_empty()) {
                self.background_processes.stop(id).await
            } else {
                Err(format!(
                    "invalid `bg` action `{bg}` (expected `list`, `output:<id>`, or `stop:<id>`)"
                ))
            };
        }

        let command = str_arg(args, "command")?;
        if args.get("background").and_then(Value::as_bool).unwrap_or(false) {
            return self.background_processes.start(runner.as_ref(), command).await;
        }
        let timeout = args
            .get("timeout")
            .and_then(Value::as_u64)
            .unwrap_or(DEFAULT_TIMEOUT)
            .clamp(1, MAX_TIMEOUT);
        let mut output = runner
            .run_streaming(command, Duration::from_secs(timeout), cancel, on_output)
            .await?;
        output.output = super::compact_command_output(&output.output);
        Ok(output.format())
    }
}

fn read_bounded_file_bytes(path: &Path, shown: &str) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{shown}: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("{shown}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{shown} is not a regular file"));
    }
    if meta.len() > MAX_READ_FILE {
        return Err(format!(
            "{shown} is too large to read ({} bytes)",
            meta.len()
        ));
    }
    let mut bytes = Vec::with_capacity(meta.len().min(MAX_READ_FILE) as usize);
    use std::io::Read as _;
    file.take(MAX_READ_FILE + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{shown}: {e}"))?;
    if (bytes.len() as u64) > MAX_READ_FILE {
        return Err(format!(
            "{shown} is too large to read (>{MAX_READ_FILE} bytes)"
        ));
    }
    Ok(bytes)
}

fn list_dir(resolver: &PathResolver, dir: &Path) -> Result<String, String> {
    let mut entries: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", resolver.show(dir)))?
        .flatten()
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                format!("{name}/")
            } else {
                name
            }
        })
        .collect();
    entries.sort();
    let total = entries.len();
    entries.truncate(MAX_LISTED);
    let mut out = format!(
        "{}/ ({total} entries)\n{}\n",
        resolver.show(dir),
        entries.join("\n")
    );
    if total > MAX_LISTED {
        out.push_str(&format!("({} more not shown)\n", total - MAX_LISTED));
    }
    Ok(out)
}

fn walk_files(root: &Path, include: Option<&str>) -> Result<impl Iterator<Item = PathBuf>, String> {
    let mut builder = ignore::WalkBuilder::new(root);
    builder
        .hidden(false)
        .require_git(false)
        .filter_entry(|e| e.file_name() != ".git");
    // Build the include glob matcher separately instead of passing it to `builder.overrides(...)`:
    // in the `ignore` crate, positive `OverrideBuilder` rules take precedence over `.gitignore`
    // and would otherwise un-ignore `target/`, `node_modules/`, etc. on patterns like `*`.
    let matcher = match include {
        Some(pattern) => {
            let mut overrides = ignore::overrides::OverrideBuilder::new(root);
            overrides
                .add(pattern)
                .map_err(|e| format!("bad pattern {pattern}: {e}"))?;
            Some(overrides.build().map_err(|e| e.to_string())?)
        }
        None => None,
    };
    let root_owned = root.to_path_buf();
    Ok(builder
        .build()
        .flatten()
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
        .map(|e| e.into_path())
        .filter(move |path| match &matcher {
            Some(m) => {
                let rel = path.strip_prefix(&root_owned).unwrap_or(path);
                m.matched(rel, false).is_whitelist()
            }
            None => true,
        }))
}

async fn exec_post_edit_cmd(
    runner: &dyn CommandRunner,
    cmd: &str,
    timeout: Duration,
    cancel: watch::Receiver<bool>,
) -> Option<String> {
    match runner.run(cmd, timeout, cancel).await {
        Ok(out) => {
            if out.exit_summary == "exit code 0" {
                None
            } else {
                let tail = tail_diagnostic(&out.output, POST_EDIT_TAIL_LINES, POST_EDIT_TAIL_CHARS);
                if tail.is_empty() {
                    Some(format!("\n\n[Post-edit check failed ({})]", out.exit_summary))
                } else {
                    Some(format!(
                        "\n\n[Post-edit check failed ({})]:\n{}",
                        out.exit_summary, tail
                    ))
                }
            }
        }
        Err(err) => Some(format!("\n\n[Post-edit check error: {err}]")),
    }
}

fn is_likely_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "gif"
            )
        })
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("`{key}` is missing"))
}

/// `path` with symlinks resolved: its nearest existing ancestor resolved, the rest added.
/// Dangling symlinks are followed iteratively so a link inside the project cannot point
/// outside it; symlink loops and unresolved `..` climbs return `None`.
fn real_path(path: &Path) -> Option<PathBuf> {
    const MAX_SYMLINKS: usize = 40;
    // Strip trailing path separators (e.g., `link/` -> `link`) while preserving `..` so POSIX
    // `canonicalize` / `symlink_metadata` cannot fail with `ENOTDIR` on a symlink to a regular file.
    let mut current: PathBuf = path.components().collect();
    if current.as_os_str().is_empty() {
        return None;
    }
    let mut hops = 0usize;
    'resolve: loop {
        let mut existing = current.clone();
        let mut rest = Vec::new();
        loop {
            if let Ok(resolved) = std::fs::canonicalize(&existing) {
                return Some(rest.into_iter().rev().fold(resolved, |p: PathBuf, part| p.join(part)));
            }
            match std::fs::symlink_metadata(&existing) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    hops += 1;
                    if hops > MAX_SYMLINKS {
                        return None;
                    }
                    let target = std::fs::read_link(&existing).ok()?;
                    let base = if target.is_absolute() {
                        target
                    } else {
                        let parent = existing.parent()?;
                        let resolved_parent = std::fs::canonicalize(parent).ok()?;
                        lexical_join(&resolved_parent, &target)?
                    };
                    let next = rest.into_iter().rev().fold(base, |p: PathBuf, part| p.join(part));
                    current = next.components().collect();
                    if current.as_os_str().is_empty() {
                        return None;
                    }
                    continue 'resolve;
                }
                // `existing` is present and not a symlink, yet `canonicalize` failed (e.g., EACCES,
                // ELOOP, ENOTDIR): fail closed instead of popping an existing path component.
                Ok(_) => return None,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => return None,
            }
            match existing.components().next_back()? {
                std::path::Component::Normal(name) => rest.push(name.to_owned()),
                std::path::Component::CurDir => {}
                _ => return None,
            }
            existing = existing.parent()?.to_path_buf();
        }
    }
}

fn lexical_join(base: &Path, rel: &Path) -> Option<PathBuf> {
    let mut out = base.to_path_buf();
    for component in rel.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            std::path::Component::Normal(part) => out.push(part),
            _ => return None,
        }
    }
    Some(out)
}

