//! Sandboxed workspace file tools (`read`, `glob`, `grep`, `write`, `edit`, `bash`),
//! stale-file modification tracking, and batched post-edit checks.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::watch;

use crate::checkpoint::CheckpointRecorder;
use crate::edit::{self, EditMode, EditSpec, HashlineEditSpec};
use crate::fs_util::open_regular_file_nonblocking;
use super::process::{
    BackgroundProcessManager, CommandRunner, DEFAULT_FOREGROUND_BACKGROUND_SECS,
    DEFAULT_IDLE_BACKGROUND_SECS, DEFAULT_TIMEOUT, ForegroundOutcome, MAX_CONFIGURABLE_TIMEOUT,
    MAX_TIMEOUT, OutputCallback, interpolate_shell_template,
};
use super::{
    HostFileSystem, MAX_RESULT, PathMapper, WorkspaceFolder, clip, clip_inline,
    is_offloaded_output_file_for_workspace, offload_if_large_for_workspace_with_head_pct_async,
    tail_diagnostic,
};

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
    recorded_at_seq: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackedStat {
    len: u64,
    mtime: Option<std::time::SystemTime>,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

impl TrackedStat {
    fn from_meta(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        let dev_ino = {
            use std::os::unix::fs::MetadataExt as _;
            (meta.dev(), meta.ino())
        };
        Self {
            len: meta.len(),
            mtime: meta.modified().ok(),
            #[cfg(unix)]
            dev_ino,
        }
    }

    fn from_path(path: &Path) -> Option<Self> {
        let meta = std::fs::symlink_metadata(path).ok()?;
        meta.file_type().is_file().then(|| Self::from_meta(&meta))
    }

    fn is_unchanged(&self, meta: &std::fs::Metadata, racy_cutoff: std::time::SystemTime) -> bool {
        if meta.len() != self.len {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            if (meta.dev(), meta.ino()) != self.dev_ino {
                return false;
            }
        }
        let Some(prev_mtime) = self.mtime else {
            return false;
        };
        let Ok(cur_mtime) = meta.modified() else {
            return false;
        };
        prev_mtime == cur_mtime && cur_mtime < racy_cutoff
    }
}

#[derive(Debug, Clone)]
struct TrackedFile {
    stamp: FileStamp,
    stat: Option<TrackedStat>,
    ranges: Vec<ReadRange>,
    /// True when the latest tracked state came directly from `write` without a subsequent `read`.
    written_by_agent: bool,
    /// One-shot escape hatch: once a chunked-write clobber warning has been issued for this file,
    /// an immediate retry of `write` is permitted as an intentional full overwrite.
    clobber_warned: bool,
}

/// Thread-safe session tracker recording content fingerprints and active read ranges of files
/// observed or written by the agent.
///
/// Serves two purposes:
/// 1. Prevents `edit`/`write` from silently clobbering files modified externally after the last read.
/// 2. Detects redundant unchanged `read` calls covering a range recently delivered in context,
///    returning a compact stub instead of re-injecting thousands of duplicate tokens (with both
///    `force: true` and a one-shot escape hatch, plus a staleness window so deliberate re-reads
///    later in a session succeed on the first try).
#[derive(Debug)]
pub struct FileReadTracker {
    files: Mutex<HashMap<PathBuf, TrackedFile>>,
    /// Subdirectories already inspected for lazy `AGENTS.md` / `CLAUDE.md` injection this session
    /// (persists across turns when shared via `Workspace::with_read_tracker`, reset on compaction).
    loaded_instruction_dirs: Mutex<HashSet<PathBuf>>,
    read_seq: AtomicU64,
    dedup_window: AtomicU64,
}

impl Default for FileReadTracker {
    fn default() -> Self {
        Self {
            files: Mutex::new(HashMap::new()),
            loaded_instruction_dirs: Mutex::new(HashSet::new()),
            read_seq: AtomicU64::new(0),
            dedup_window: AtomicU64::new(DEFAULT_READ_DEDUP_WINDOW),
        }
    }
}

impl FileReadTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures how many recent `read` operations remain eligible for unchanged-slice
    /// deduplication (`0` disables read deduplication while preserving stale-edit detection).
    pub fn set_dedup_window(&self, window: u64) {
        self.dedup_window.store(window, Ordering::Relaxed);
    }

    /// Removes any cached read state for `canonical_path` (e.g. after deleting or moving a file).
    pub(crate) fn remove(&self, canonical_path: &Path) {
        self.files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(canonical_path);
    }

    /// Records the latest observed content fingerprint and invalidates cached read ranges for
    /// `canonical_path` (used after `edit` or empty-file reads).
    pub fn record(&self, canonical_path: &Path, bytes: &[u8]) {
        let stat = TrackedStat::from_path(canonical_path);
        self.files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                canonical_path.to_path_buf(),
                TrackedFile {
                    stamp: FileStamp::of(bytes),
                    stat,
                    ranges: Vec::new(),
                    written_by_agent: false,
                    clobber_warned: false,
                },
            );
    }

    /// Records content written by the agent via `write` so a subsequent overwrite of the same file
    /// with a continuation fragment (dropping the file's opening header) can be guarded against
    /// silent chunked-write clobbering.
    pub(crate) fn record_write(&self, canonical_path: &Path, bytes: &[u8]) {
        let stat = TrackedStat::from_path(canonical_path);
        self.files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                canonical_path.to_path_buf(),
                TrackedFile {
                    stamp: FileStamp::of(bytes),
                    stat,
                    ranges: Vec::new(),
                    written_by_agent: true,
                    clobber_warned: false,
                },
            );
    }

    /// Detects an accidental chunked-write clobber: overwriting a substantial file that the agent
    /// previously created/wrote in this session with content that drops the file's opening header
    /// (typical when a model chunks a long file across multiple `write` calls without `append: true`).
    ///
    /// Returns a diagnostic message on the first hit and arms a one-shot escape hatch so an
    /// immediate retry succeeds if the model genuinely intends a full rewrite.
    pub(crate) fn check_chunked_write_clobber(
        &self,
        canonical_path: &Path,
        shown: &str,
        prev_bytes: &[u8],
        new_content: &str,
    ) -> Option<String> {
        if new_content.trim().is_empty() {
            return None;
        }
        let prev_text = std::str::from_utf8(prev_bytes).ok()?;
        let prev_lines = prev_text.lines().count();
        if prev_bytes.len() < CLOBBER_GUARD_MIN_BYTES && prev_lines < CLOBBER_GUARD_MIN_LINES {
            return None;
        }
        let prev_head = prev_text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())?;
        let preserves_opening = new_content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(5)
            .any(|l| l == prev_head);
        if preserves_opening {
            return None;
        }

        let stamp = FileStamp::of(prev_bytes);
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let tracked = guard.get_mut(canonical_path)?;
        if !tracked.written_by_agent || tracked.clobber_warned || tracked.stamp != stamp {
            return None;
        }
        tracked.clobber_warned = true;
        Some(format!(
            "{shown} already has {prev_lines} lines ({} bytes) from an earlier `write` in this session, and this overwrite drops its opening line (`{}`), which looks like a continuation chunk that would clobber earlier content. Pass `append: true` to append, use `edit` to modify, or re-run `write` once more to force a full overwrite.",
            prev_bytes.len(),
            clip_inline(prev_head, 80),
        ))
    }

    /// Clears cached read-range deduplication entries for `canonical_path` while preserving the
    /// file's freshness stamp (called when an `edit` fails so an immediate follow-up `read` is not
    /// intercepted by read deduplication).
    pub(crate) fn invalidate_read_ranges(&self, canonical_path: &Path) {
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.get_mut(canonical_path) {
            entry.ranges.clear();
        }
    }

    /// Records a delivered `read` slice `(start_line..=end_line)` for `canonical_path` at its
    /// current content stamp so duplicate unchanged reads can be deduplicated.
    #[allow(clippy::too_many_arguments)]
    fn record_read_range(
        &self,
        canonical_path: &Path,
        stamp: FileStamp,
        start_line: usize,
        end_line: usize,
        delivered_bytes: usize,
        budget_truncated: bool,
        byte_budget: usize,
    ) {
        let seq = self.read_seq.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        let range = ReadRange {
            start_line,
            end_line,
            delivered_bytes,
            budget_truncated,
            byte_budget,
            recorded_at_seq: seq,
        };
        let stat = TrackedStat::from_path(canonical_path);
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard
            .entry(canonical_path.to_path_buf())
            .or_insert_with(|| TrackedFile {
                stamp,
                stat,
                ranges: Vec::new(),
                written_by_agent: false,
                clobber_warned: false,
            });
        entry.stat = stat;
        entry.written_by_agent = false;
        entry.clobber_warned = false;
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
        stamp: FileStamp,
        req_start: usize,
        req_end: usize,
        req_budget: usize,
    ) -> Option<(usize, usize)> {
        let window = self.dedup_window.load(Ordering::Relaxed);
        if window == 0 {
            return None;
        }
        let current_seq = self.read_seq.load(Ordering::Relaxed);
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get_mut(canonical_path)?;
        if entry.stamp != stamp {
            entry.ranges.clear();
            return None;
        }
        let req_lines = req_end.saturating_sub(req_start) + 1;
        let idx = entry.ranges.iter().position(|r| {
            if current_seq.saturating_sub(r.recorded_at_seq) > window {
                return false;
            }
            let same_truncated_page = r.budget_truncated
                && r.start_line == req_start
                && req_end >= r.end_line
                && req_budget <= r.byte_budget;
            let nontrivial_req = req_lines >= 15 || same_truncated_page;
            if !nontrivial_req {
                return false;
            }
            let nontrivial_recorded = r.end_line.saturating_sub(r.start_line) + 1 >= DEDUP_MIN_LINES
                || r.delivered_bytes >= DEDUP_MIN_BYTES;
            if !nontrivial_recorded {
                return false;
            }
            let fully_covered = r.start_line <= req_start && req_end <= r.end_line;
            fully_covered || same_truncated_page
        })?;
        let matched = entry.ranges.remove(idx);
        let covered_end = req_end.min(matched.end_line);
        Some((req_start, covered_end))
    }

    /// Returns `false` when `canonical_path` was previously observed in this session and its
    /// on-disk contents have changed since then.
    pub fn is_fresh(&self, canonical_path: &Path, current_bytes: &[u8]) -> bool {
        let guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tracked) = guard.get(canonical_path) {
            tracked.stamp == FileStamp::of(current_bytes)
        } else {
            true
        }
    }

    /// Returns `true` when no files are currently tracked.
    pub fn is_empty(&self) -> bool {
        self.files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// Updates the recorded stamp from disk if `canonical_path` is already tracked (used after a
    /// `post-edit` auto-formatter like `rustfmt` reformats an edited file), clearing cached ranges.
    pub fn refresh_from_disk(&self, canonical_path: &Path) {
        let is_tracked = self
            .files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(canonical_path);
        if !is_tracked {
            return;
        }
        let Ok((bytes, meta)) = read_bounded_file_bytes_with_meta_opt(canonical_path) else {
            return;
        };
        let stamp = FileStamp::of(&bytes);
        let stat = Some(TrackedStat::from_meta(&meta));
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tracked) = guard.get_mut(canonical_path) {
            tracked.stamp = stamp;
            tracked.stat = stat;
            tracked.ranges.clear();
        }
    }

    /// Refreshes recorded disk stamps for all currently tracked files (clearing cached read ranges)
    /// after the agent's own `bash` command completes, so self-inflicted shell edits or formatters
    /// do not trigger spurious stale-file bounces on subsequent `edit` calls while external edits
    /// between calls remain guarded.
    ///
    /// Uses lightweight `(len, mtime, dev, ino)` stat metadata with a 2-second racy-mtime cutoff
    /// to skip full-file reads and hashing on unchanged files, and batches updates under a single
    /// mutex acquisition.
    pub fn refresh_all_tracked_from_disk(&self) {
        let snapshot: Vec<(PathBuf, FileStamp, Option<TrackedStat>)> = {
            let guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_empty() {
                return;
            }
            guard
                .iter()
                .map(|(p, t)| (p.clone(), t.stamp, t.stat))
                .collect()
        };
        let racy_cutoff = std::time::SystemTime::now()
            .checked_sub(Duration::from_secs(2))
            .unwrap_or(std::time::UNIX_EPOCH);
        let mut updates: Vec<(PathBuf, FileStamp, FileStamp, Option<TrackedStat>)> = Vec::new();
        for (path, prev_stamp, prev_stat) in snapshot {
            if let Some(stat) = prev_stat
                && let Ok(meta) = std::fs::symlink_metadata(&path)
                && meta.file_type().is_file()
                && stat.is_unchanged(&meta, racy_cutoff)
            {
                continue;
            }
            let Ok((bytes, meta)) = read_bounded_file_bytes_with_meta_opt(&path) else {
                continue;
            };
            let new_stamp = FileStamp::of(&bytes);
            let new_stat = Some(TrackedStat::from_meta(&meta));
            if new_stamp != prev_stamp || new_stat != prev_stat {
                updates.push((path, prev_stamp, new_stamp, new_stat));
            }
        }
        if updates.is_empty() {
            return;
        }
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        for (path, prev_stamp, new_stamp, new_stat) in updates {
            if let Some(tracked) = guard.get_mut(&path)
                && tracked.stamp == prev_stamp
            {
                tracked.stat = new_stat;
                if tracked.stamp != new_stamp {
                    tracked.stamp = new_stamp;
                    tracked.ranges.clear();
                }
            }
        }
    }

    /// Clears cached read ranges across all tracked files while keeping content fingerprints
    /// intact (call after Stage 1 pruning or Stage 2 compaction evicts earlier tool outputs).
    pub fn clear_read_ranges(&self) {
        for tracked in self
            .files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values_mut()
        {
            tracked.ranges.clear();
        }
    }

    /// Clears the set of lazily-loaded subdirectory instruction directories (call after pruning
    /// or compaction so nested `AGENTS.md`/`CLAUDE.md` files re-inject if evicted from context).
    pub fn clear_loaded_instructions(&self) {
        self.loaded_instruction_dirs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn clear(&self) {
        self.files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.clear_loaded_instructions();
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
    /// Deterministic workspace path boundaries (`hidden_paths`, `write_protected_paths`).
    path_rules: crate::path_rules::PathBoundaryRules,
}

impl PathResolver {
    fn main(&self) -> &Path {
        &self.folders[0].path
    }

    fn roots(&self) -> Vec<PathBuf> {
        self.folders.iter().map(|f| f.path.clone()).collect()
    }

    fn is_hidden(&self, path: &Path) -> bool {
        if self.path_rules.hidden_paths.is_empty() {
            return false;
        }
        if self.folders.len() == 1 {
            return self
                .path_rules
                .is_hidden_for_paths(path, std::slice::from_ref(&self.folders[0].path));
        }
        let roots: Vec<&Path> = self.folders.iter().map(|f| f.path.as_path()).collect();
        self.path_rules.is_hidden_for_paths(path, &roots)
    }

    fn is_hidden_dir(&self, path: &Path) -> bool {
        if self.path_rules.hidden_paths.is_empty() {
            return false;
        }
        let roots = self.roots();
        self.path_rules.is_hidden_dir(path, &roots)
    }

    fn is_hidden_lsp_path(&self, path: &Path) -> bool {
        if self.path_rules.hidden_paths.is_empty() {
            return false;
        }
        let full = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.main().join(path)
        };
        let lexical = crate::path_rules::lexical_normalize(&full);
        if self.is_hidden(&lexical) {
            return true;
        }
        if !self.folders.is_empty()
            && self
                .folders
                .iter()
                .all(|f| crate::lsp::is_foreign_unc_path(&full, &f.path))
        {
            return false;
        }
        real_path(&full).is_some_and(|real| self.is_hidden(&real))
    }

    /// `path` (relative to the main folder unless absolute) with symlinks resolved, if the
    /// project lets the agent use it so.
    fn relative_path_hint(&self, raw_path: &str, access: Access) -> Option<String> {
        let trimmed = raw_path.trim();
        let has_leading_sep = if cfg!(windows) {
            trimmed.starts_with('/') || (trimmed.starts_with('\\') && !trimmed.starts_with(r"\\"))
        } else {
            trimmed.starts_with('/')
        };
        if !has_leading_sep {
            return None;
        }
        let rel = if cfg!(windows) {
            trimmed.trim_start_matches(['/', '\\'])
        } else {
            trimmed.trim_start_matches('/')
        };
        if rel.is_empty() {
            return None;
        }
        let candidate = self.main().join(rel);
        let candidate_real = real_path(&candidate)?;
        if !candidate_real.exists() {
            return None;
        }
        let folder = self
            .folders
            .iter()
            .filter(|f| candidate_real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len())?;
        if access == Access::Write && !folder.writable {
            return None;
        }
        if !candidate_real.starts_with(self.main()) {
            return None;
        }
        if !self.path_rules.is_empty() {
            let roots = self.roots();
            let lexical = crate::path_rules::lexical_normalize(&candidate);
            if self
                .path_rules
                .matching_hidden_rule(&candidate_real, &roots)
                .is_some()
                || self.path_rules.matching_hidden_rule(&lexical, &roots).is_some()
            {
                return None;
            }
            if access == Access::Write
                && (self
                    .path_rules
                    .matching_write_protected_rule(&candidate_real, &roots)
                    .is_some()
                    || self
                        .path_rules
                        .matching_write_protected_rule(&lexical, &roots)
                        .is_some())
            {
                return None;
            }
        }
        Some(self.show(&candidate_real))
    }

    fn resolve(&self, path: &str, access: Access) -> Result<PathBuf, String> {
        let raw_path = path.trim();
        if raw_path.is_empty() {
            return Err("no path given".into());
        }
        let mapped = self
            .path_mapper
            .as_ref()
            .and_then(|m| m.to_host(Path::new(raw_path)));
        let path = match mapped {
            Some(host) => host,
            None => raw_path.strip_prefix("~/").map_or_else(
                || PathBuf::from(raw_path),
                |rest| {
                    directories::BaseDirs::new()
                        .map_or(PathBuf::from(raw_path), |d| d.home_dir().join(rest))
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
        let folder = self
            .folders
            .iter()
            .filter(|f| real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len());
        let Some(folder) = folder else {
            if access == Access::Read
                && (self.allowed_read_files.contains(&real)
                    || is_offloaded_output_file_for_workspace(&real, self.main()))
            {
                if !self.path_rules.is_empty() {
                    let roots = self.roots();
                    let lexical = crate::path_rules::lexical_normalize(&joined);
                    if let Some(rule) = self.path_rules.matching_hidden_rule(&lexical, &roots) {
                        return Err(format!(
                            "{} matches hidden path rule `{rule}` (no read/write)",
                            self.show(&lexical)
                        ));
                    }
                }
                return Ok(real);
            }
            let mut msg = format!("{} is outside the project's folders", real.display());
            if let Some(hint) = self.relative_path_hint(raw_path, access) {
                msg.push_str(&format!(" (did you mean relative path '{hint}'?)"));
            }
            return Err(msg);
        };
        if access == Access::Write && !folder.writable {
            return Err(format!(
                "{} is in a read-only folder of this project",
                real.display()
            ));
        }
        if !self.path_rules.is_empty() {
            let roots = self.roots();
            let lexical = crate::path_rules::lexical_normalize(&joined);
            let hidden_rule = if access == Access::Read && real.is_dir() {
                let joined_is_symlink = std::fs::symlink_metadata(&joined)
                    .is_ok_and(|m| m.file_type().is_symlink());
                self.path_rules
                    .matching_hidden_dir_rule(&real, &roots)
                    .or_else(|| {
                        if joined_is_symlink {
                            self.path_rules.matching_hidden_rule(&lexical, &roots)
                        } else {
                            self.path_rules.matching_hidden_dir_rule(&lexical, &roots)
                        }
                    })
            } else {
                self.path_rules
                    .matching_hidden_rule(&real, &roots)
                    .or_else(|| self.path_rules.matching_hidden_rule(&lexical, &roots))
            };
            if let Some(rule) = hidden_rule {
                return Err(format!(
                    "{} matches hidden path rule `{rule}` (no read/write)",
                    self.show(&real)
                ));
            }
            if access == Access::Write
                && let Some(rule) = self
                    .path_rules
                    .matching_write_protected_rule(&real, &roots)
                    .or_else(|| self.path_rules.matching_write_protected_rule(&lexical, &roots))
            {
                return Err(format!(
                    "{} matches write-protected path rule `{rule}` (read-only)",
                    self.show(&real)
                ));
            }
        }
        Ok(real)
    }

    fn resolve_writable(&self, path: &str) -> Result<(PathBuf, PathBuf, String), String> {
        let real = self.resolve(path, Access::Write)?;
        let folder = self
            .folders
            .iter()
            .filter(|f| f.writable && real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len())
            .ok_or_else(|| format!("{} is outside writable project folders", real.display()))?;
        let shown = self.show(&real);
        Ok((folder.path.clone(), real, shown))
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
                path_rules: crate::path_rules::PathBoundaryRules::default(),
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

    /// Returns `true` when workspace tool `name` is permitted by both hard capabilities and the
    /// active [`super::ToolSet`].
    pub fn is_tool_enabled(&self, name: &str) -> bool {
        if self.is_bash_only() {
            return name == "bash" && self.runner.is_some();
        }
        let ts = self.toolset.unwrap_or_default();
        match name {
            "read" => ts.read,
            "glob" => ts.glob,
            "grep" => ts.grep,
            "write" => self.edits && ts.write,
            "edit" => self.edits && ts.edit,
            "apply_patch" => self.edits && ts.apply_patch,
            "bash" => self.runner.is_some() && ts.bash,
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
        self.edits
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
        let ts = self.toolset.unwrap_or_default();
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
            if self.edits {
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
        let ts = self.toolset.unwrap_or_default();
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
        let read_budget = max_inline_chars.unwrap_or(MAX_RESULT);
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
            "apply_patch" if self.edits && ts.apply_patch => self.apply_patch(&args).await,
            "bash" if self.runner.is_some() && ts.bash => {
                self.bash_for_call(call_id, &args, cancel.clone(), on_output)
                    .await
            }
            _ => Err(format!("there is no tool called `{name}` here")),
        };
        match result {
            Ok(mut text) => {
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
                if let Some(cap) = max_inline_chars {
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
            Err(e) => format!("Error: {e}"),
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
                if let Some(cap) = max_inline_chars {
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
            if let Some(lsp_diag) = lsp.diagnostics_for_paths(&resolved, cancel.clone()).await {
                combined.push_str(&lsp_diag);
            }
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

    async fn read(
        &self,
        args: &Value,
        byte_budget: usize,
        cancel: watch::Receiver<bool>,
    ) -> Result<(String, Vec<String>), String> {
        const MAX_BATCH_READ_PATHS: usize = 24;
        let mut batch_paths: Vec<String> = Vec::new();
        if let Some(p) = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            batch_paths.push(p.to_string());
        }
        if let Some(arr) = args.get("paths").and_then(Value::as_array) {
            for item in arr {
                let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    continue;
                };
                if !batch_paths.iter().any(|existing| existing == s) {
                    batch_paths.push(s.to_string());
                }
            }
        }
        if batch_paths.is_empty() {
            return Err("read requires `path` or a non-empty `paths` array".into());
        }
        if batch_paths.len() == 1 {
            let text = self
                .read_single(&batch_paths[0], args, byte_budget, cancel, true)
                .await?;
            return Ok((text, batch_paths));
        }
        let truncated_count = batch_paths.len().saturating_sub(MAX_BATCH_READ_PATHS);
        batch_paths.truncate(MAX_BATCH_READ_PATHS);

        let total_files = batch_paths.len();
        let mut out = String::new();
        let mut processed_paths = Vec::with_capacity(total_files);
        let mut unread_paths: Vec<&str> = Vec::new();
        for (idx, raw_path) in batch_paths.iter().enumerate() {
            if *cancel.borrow() {
                out.push_str("\n[batch read cancelled]\n");
                break;
            }
            let remaining_files = total_files - idx;
            let remaining_budget = byte_budget.saturating_sub(out.len());
            if idx > 0 && remaining_budget < 512 {
                unread_paths.extend(batch_paths[idx..].iter().map(String::as_str));
                break;
            }
            let per_file_budget = (remaining_budget / remaining_files).max(512);
            if idx > 0 && !out.ends_with('\n') {
                out.push('\n');
            }
            processed_paths.push(raw_path.clone());
            match self
                .read_single(raw_path, args, per_file_budget, cancel.clone(), false)
                .await
            {
                Ok(section) => out.push_str(&section),
                Err(err) => out.push_str(&format!("[{raw_path} — error: {err}]\n")),
            }
        }
        if !unread_paths.is_empty() {
            out.push_str(&format!(
                "\n[batch read byte budget reached; {} remaining path(s) unread: {} — call read(paths=...) for the rest]\n",
                unread_paths.len(),
                unread_paths.join(", ")
            ));
        }
        if truncated_count > 0 {
            out.push_str(&format!(
                "\n[batch read capped at {MAX_BATCH_READ_PATHS} files; {truncated_count} additional path(s) omitted — call read(paths=...) again for the rest]\n"
            ));
        }
        Ok((out, processed_paths))
    }

    async fn read_single(
        &self,
        raw_path: &str,
        args: &Value,
        byte_budget: usize,
        cancel: watch::Receiver<bool>,
        allow_inline_image: bool,
    ) -> Result<String, String> {
        let raw_path = raw_path.to_string();
        let outline_flag = args.get("outline").and_then(Value::as_bool).unwrap_or(false);
        let dir_offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .map_or(1, |v| usize::try_from(v).unwrap_or(usize::MAX).max(1));
        let resolver = Arc::clone(&self.resolver);
        let eager_local_read = self.host_fs.is_none();
        let cancel_for_dir = cancel.clone();
        let (path, shown, dir_listing, eager_bytes, is_offloaded) =
            tokio::task::spawn_blocking(move || {
                let path = resolver.resolve(&raw_path, Access::Read)?;
                let shown = resolver.show(&path);
                if path.is_dir() {
                    let listing = if outline_flag {
                        outline_dir(&resolver, &path, dir_offset, byte_budget, &cancel_for_dir)?
                    } else {
                        list_dir(&resolver, &path, byte_budget)?
                    };
                    Ok::<_, String>((path, shown, Some(listing), None, false))
                } else if eager_local_read {
                    let bytes = read_bounded_file_bytes(&path, &shown)?;
                    Ok((path, shown, None, Some(bytes), false))
                } else {
                    let is_offloaded =
                        is_offloaded_output_file_for_workspace(&path, resolver.main());
                    Ok((path, shown, None, None, is_offloaded))
                }
            })
            .await
            .map_err(|e| format!("read task failed: {e}"))??;
        if let Some(listing) = dir_listing {
            return Ok(listing);
        }
        let mut host_outline_text: Option<String> = None;
        let bytes = if let Some(bytes) = eager_bytes {
            bytes
        } else if let Some(host_fs) = &self.host_fs
            && !is_likely_image_path(&path)
            && !is_offloaded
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
            if outline_flag && self.lsp.is_some() {
                host_outline_text = Some(text.clone());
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
            if !allow_inline_image {
                return Ok(format!(
                    "[{shown} — image ({mime}, {} bytes); call read(path={shown:?}) individually to inspect image]\n",
                    bytes.len()
                ));
            }
            let image_max_dim = self.image_max_dimension;
            let shown_for_resize = shown.clone();
            let (out_mime, byte_len, b64) = tokio::task::spawn_blocking(move || {
                let processed = crate::attachments::maybe_resize_image_bytes(
                    &shown_for_resize,
                    &bytes,
                    image_max_dim,
                )
                .map_err(|e| format!("{e:#}"))?;
                let byte_len = processed.bytes.len();
                use base64::Engine as _;
                let b64 = base64::engine::general_purpose::STANDARD.encode(&processed.bytes);
                Ok::<_, String>((processed.mime, byte_len, b64))
            })
            .await
            .map_err(|e| format!("image encode task failed: {e}"))??;
            return Ok(crate::attachments::encode_tool_image_result(
                &shown,
                out_mime,
                byte_len,
                &b64,
            ));
        }
        if bytes[..bytes.len().min(8000)].contains(&0) {
            return Ok(format!("{shown} is a binary file ({} bytes).", bytes.len()));
        }

        if outline_flag {
            if let Some(lsp) = &self.lsp {
                let _dirty_guard = host_outline_text
                    .take()
                    .map(|text| lsp.scoped_buffer_override(&path, text));
                if let Some(symbols) = lsp.document_symbols(&path, cancel).await {
                    let body = crate::lsp::format_lsp_symbols(&symbols, byte_budget);
                    if !body.is_empty() {
                        let total = tokio::task::spawn_blocking(move || {
                            String::from_utf8_lossy(&bytes).lines().count()
                        })
                        .await
                        .unwrap_or(0);
                        return Ok(format!("[{shown} — {total} lines (outline via lsp)]\n{body}"));
                    }
                }
            }
            let path_for_outline = path.clone();
            let shown_for_outline = shown.clone();
            return tokio::task::spawn_blocking(move || {
                let text = String::from_utf8_lossy(&bytes);
                let total = text.lines().count();
                if total == 0 {
                    return Ok(format!("[{shown_for_outline} — 0 lines (empty file)]\n"));
                }
                if let Some(body) =
                    super::outline::heuristic_outline(&path_for_outline, &text, byte_budget)
                {
                    return Ok(format!("[{shown_for_outline} — {total} lines (outline)]\n{body}"));
                }
                Ok(format!(
                    "[{shown_for_outline} — {total} lines (no structural outline available; call read(path={shown_for_outline:?}, offset=1, limit=120) to inspect)]\n"
                ))
            })
            .await
            .map_err(|e| format!("outline task failed: {e}"))?;
        }

        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .map_or(1, |v| usize::try_from(v).unwrap_or(usize::MAX).max(1));
        let limit = args.get("limit").and_then(Value::as_u64).map_or(
            MAX_READ_LINES,
            |l| usize::try_from(l).unwrap_or(MAX_READ_LINES).clamp(1, MAX_READ_LINES),
        );
        let line_numbers = args
            .get("line_numbers")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let full_lines = args
            .get("full_lines")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let force = args.get("force").and_then(Value::as_bool).unwrap_or(false)
            || line_numbers
            || full_lines;
        let use_hashlines = self.edit_mode == EditMode::Hashline;
        let read_tracker = Arc::clone(&self.read_tracker);

        // Run UTF-8 decoding, FNV-1a stamping, line slicing, heuristic outlining, and
        // `read_tracker` stat recording on the blocking pool so multi-MiB batch reads never stall
        // Tokio async worker threads.
        tokio::task::spawn_blocking(move || {
            let text = String::from_utf8_lossy(&bytes);
            let total = text.lines().count();
            if total == 0 {
                read_tracker.record(&path, &bytes);
                return Ok(format!("[{shown} — 0 lines (empty file)]\n"));
            }
            if offset > total {
                return Err(format!("{shown} has only {total} lines"));
            }
            let max_end = (offset - 1 + limit).min(total);
            let stamp = FileStamp::of(&bytes);
            if !force
                && let Some((covered_start, covered_end)) =
                    read_tracker.check_duplicate_read(&path, stamp, offset, max_end, byte_budget)
            {
                if covered_end < total {
                    let next = covered_end + 1;
                    return Ok(format!(
                        "[{shown} — lines {covered_start}–{covered_end} of {total} unchanged since earlier read in this session; refer to the earlier output above, call read(path={shown:?}, offset={next}) to continue, or pass force=true to re-read in full.]\n"
                    ));
                }
                return Ok(format!(
                    "[{shown} — lines {covered_start}–{covered_end} of {total} unchanged since earlier read in this session; refer to the earlier output above, or pass force=true to re-read in full.]\n"
                ));
            }

            // Collect only the requested line slice (at most `MAX_READ_LINES`) instead of every line in
            // the file so reading a window of a large file stays O(limit) in memory.
            let slice_len = max_end.saturating_sub(offset - 1);
            let slice_lines: Vec<&str> = text.lines().skip(offset - 1).take(slice_len).collect();

            // Reserve headroom for the compact header line (and an optional remaining-file symbol
            // outline when the requested slice will actually hit the byte budget).
            let header_reserve = shown.len() + 96;
            let est_formatted_bytes: usize = slice_lines
                .iter()
                .map(|l| {
                    let len = if full_lines {
                        l.len()
                    } else {
                        l.len().min(MAX_LINE + 48)
                    };
                    len + if use_hashlines {
                        10
                    } else if line_numbers {
                        8
                    } else {
                        1
                    }
                })
                .sum();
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

            use std::fmt::Write as _;
            let mut body =
                String::with_capacity(est_formatted_bytes.min(body_budget).saturating_add(64));
            let mut end = offset - 1;
            let mut truncated_by_budget = false;
            let mut any_line_clipped = false;

            for (i, line) in slice_lines.iter().enumerate() {
                let line_no = offset + i;
                let content = if full_lines || line.len() <= MAX_LINE {
                    std::borrow::Cow::Borrowed(*line)
                } else {
                    let clipped = clip_inline(line, MAX_LINE);
                    if clipped.len() != line.len() {
                        any_line_clipped = true;
                    }
                    std::borrow::Cow::Owned(clipped)
                };
                let line_hash = use_hashlines.then(|| edit::line_content_hash_raw(line));
                let prefix_len = if use_hashlines {
                    line_no.checked_ilog10().map_or(1, |d| d as usize + 1) + 4
                } else if line_numbers {
                    line_no.checked_ilog10().map_or(1, |d| d as usize + 1) + 2
                } else {
                    0
                };
                let formatted_len = prefix_len + content.len() + 1;
                if body.is_empty() && formatted_len > body_budget {
                    let orig_bytes = line.len();
                    let suffix = format!(
                        " … [line {line_no} truncated at byte budget ({orig_bytes} bytes total)]\n"
                    );
                    let mut formatted = String::with_capacity(formatted_len);
                    if let Some(ref hash) = line_hash {
                        let _ = writeln!(formatted, "{line_no}:{hash}|{content}");
                    } else if line_numbers {
                        let _ = writeln!(formatted, "{line_no}: {content}");
                    } else {
                        formatted.push_str(&content);
                        formatted.push('\n');
                    }
                    let mut cut = body_budget
                        .saturating_sub(suffix.len())
                        .min(formatted.len());
                    while cut > 0 && !formatted.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    body.push_str(&formatted[..cut]);
                    body.push_str(&suffix);
                    end = line_no;
                    truncated_by_budget = true;
                    break;
                }
                if !body.is_empty() && body.len() + formatted_len > body_budget {
                    truncated_by_budget = true;
                    break;
                }
                if let Some(ref hash) = line_hash {
                    let _ = writeln!(body, "{line_no}:{hash}|{content}");
                } else if line_numbers {
                    let _ = writeln!(body, "{line_no}: {content}");
                } else {
                    body.push_str(&content);
                    body.push('\n');
                }
                end = line_no;
            }

            read_tracker.record_read_range(
                &path,
                stamp,
                offset,
                end,
                body.len(),
                truncated_by_budget,
                byte_budget,
            );

            let clip_note = if any_line_clipped {
                "; long lines clipped, pass full_lines=true"
            } else {
                ""
            };
            let header = if truncated_by_budget {
                if end < total {
                    let next = end + 1;
                    format!(
                        "[{shown}: lines {offset}–{end} of {total} (truncated at byte budget; use offset={next}){clip_note}]\n"
                    )
                } else {
                    format!(
                        "[{shown}: lines {offset}–{end} of {total} (truncated at byte budget){clip_note}]\n"
                    )
                }
            } else if offset == 1 && end == total {
                format!("[{shown}: lines 1–{total} of {total} (complete file){clip_note}]\n")
            } else if end < total {
                let next = end + 1;
                format!("[{shown}: lines {offset}–{end} of {total} (next offset={next}){clip_note}]\n")
            } else {
                format!("[{shown}: lines {offset}–{end} of {total} (end of file){clip_note}]\n")
            };

            let outline_footer = if truncated_by_budget && end < total && outline_reserve > 0 {
                let map_budget = outline_reserve.saturating_sub(shown.len() + 96).max(256);
                super::outline::heuristic_outline_after(&path, &text, end, map_budget).map(|map| {
                    let next = end + 1;
                    format!(
                        "\n[Remaining outline (lines {next}–{total}) — jump via offset=<line>]:\n{map}"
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
        })
        .await
        .map_err(|e| format!("read task failed: {e}"))?
    }

    async fn glob(&self, args: &Value, cancel: watch::Receiver<bool>) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?.to_string();
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string();
        let resolver = Arc::clone(&self.resolver);
        tokio::task::spawn_blocking(move || {
            if *cancel.borrow() {
                return Err("glob cancelled".into());
            }
            let root = resolver.resolve(&raw_path, Access::Read)?;
            std::fs::metadata(&root).map_err(|e| format!("{}: {e}", resolver.show(&root)))?;
            let allowed_roots: Vec<PathBuf> =
                resolver.folders.iter().map(|f| f.path.clone()).collect();
            let mut found: Vec<String> = Vec::new();
            let mut scan_capped = false;
            for wf in walk_files_in_workspace(
                &root,
                Some(&pattern),
                None,
                &allowed_roots,
                Some(&resolver.path_rules),
                Some(cancel.clone()),
            )? {
                if wf.open_path() != wf.display_path.as_path()
                    && resolver.is_hidden(wf.open_path())
                {
                    continue;
                }
                if found.len() >= MAX_GLOB_SCAN {
                    scan_capped = true;
                    break;
                }
                found.push(resolver.show(&wf.display_path));
            }
            if *cancel.borrow() {
                return Err("glob cancelled".into());
            }
            found.sort();
            if found.is_empty() {
                return Ok(format!("No files match {pattern}."));
            }
            let total = found.len();
            found.truncate(MAX_MATCHES);
            let mut out = found.join("\n") + "\n";
            if scan_capped {
                out.push_str(&format!(
                    "(at least {} more; narrow the pattern)\n",
                    total - MAX_MATCHES
                ));
            } else if total > MAX_MATCHES {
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
        let fixed_strings = args
            .get("fixed_strings")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let case_insensitive = args
            .get("case_insensitive")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let effective_pattern = if fixed_strings {
            regex::escape(&pattern)
        } else {
            pattern.clone()
        };
        let regex = regex::RegexBuilder::new(&effective_pattern)
            .case_insensitive(case_insensitive)
            .build()
            .map_err(|e| {
                format!("bad regular expression: {e} (hint: pass `fixed_strings: true` for literal text search)")
            })?;
        // Whole-buffer SIMD-prefiltered regex (multiline anchors `^`/`$`, `.` excludes `\n`) so
        // non-matching files skip line-by-line regex invocation entirely.
        // Disable when a non-literal pattern uses whole-string anchors (`\A`, `\z`) or inline
        // flag groups (`(?...`, e.g. `(?-m)`) whose semantics differ between whole-file and per-line.
        let prefilter_safe = fixed_strings
            || (!pattern.contains("\\A")
                && !pattern.contains("\\z")
                && !pattern.contains("(?"));
        let file_prefilter = if prefilter_safe {
            regex::RegexBuilder::new(&effective_pattern)
                .case_insensitive(case_insensitive)
                .multi_line(true)
                .crlf(true)
                .build()
                .ok()
        } else {
            None
        };
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string();
        let include = args
            .get("include")
            .and_then(Value::as_str)
            .map(str::to_string);
        let exclude = args
            .get("exclude")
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
        let match_offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let resolver = Arc::clone(&self.resolver);

        tokio::task::spawn_blocking(move || {
            let root = resolver.resolve(&raw_path, Access::Read)?;
            let root_meta =
                std::fs::metadata(&root).map_err(|e| format!("{}: {e}", resolver.show(&root)))?;
            let mut allowed_roots: Vec<PathBuf> =
                resolver.folders.iter().map(|f| f.path.clone()).collect();
            let mut file_iter: Box<dyn Iterator<Item = WalkedFile>> = if root_meta.is_file() {
                let open_path = std::fs::canonicalize(&root).ok();
                if let Some(ref canon) = open_path {
                    allowed_roots.push(canon.clone());
                }
                Box::new(std::iter::once(WalkedFile {
                    display_path: root.clone(),
                    open_path,
                }))
            } else {
                Box::new(walk_files_in_workspace(
                    &root,
                    include.as_deref(),
                    exclude.as_deref(),
                    &allowed_roots,
                    Some(&resolver.path_rules),
                    Some(cancel.clone()),
                )?)
            };
            let mut scratch: Vec<u8> = Vec::with_capacity(64 * 1024);

            if files_only {
                let mut matched_files: Vec<(String, usize)> = Vec::new();
                let mut seen_files = 0usize;
                let mut has_more_files = false;
                for wf in &mut file_iter {
                    if *cancel.borrow() {
                        break;
                    }
                    if wf.open_path() != wf.display_path.as_path()
                        && resolver.is_hidden(wf.open_path())
                    {
                        continue;
                    }
                    if !read_bounded_contained_file_into(
                        wf.open_path(),
                        &allowed_roots,
                        MAX_SEARCHED_FILE,
                        &mut scratch,
                    ) {
                        continue;
                    }
                    if scratch[..scratch.len().min(8000)].contains(&0) {
                        continue;
                    }
                    let text = String::from_utf8_lossy(&scratch);
                    if let Some(ref pre) = file_prefilter
                        && !pre.is_match(&text)
                    {
                        continue;
                    }
                    if matched_files.len() >= MAX_MATCHES {
                        if text.lines().any(|line| regex.is_match(line)) {
                            has_more_files = true;
                            break;
                        }
                        continue;
                    }
                    if seen_files < match_offset {
                        if text.lines().any(|line| regex.is_match(line)) {
                            seen_files += 1;
                        }
                        continue;
                    }
                    let count = text
                        .lines()
                        .filter(|line| regex.is_match(line))
                        .count();
                    if count > 0 {
                        seen_files += 1;
                        matched_files.push((resolver.show(&wf.display_path), count));
                    }
                }
                if *cancel.borrow() {
                    return Err("grep cancelled".into());
                }
                if matched_files.is_empty() {
                    return Ok(if match_offset > 0 && seen_files > 0 {
                        format!("No more matches for {pattern} after offset {match_offset} ({seen_files} total matching files).")
                    } else {
                        format!("No matches for {pattern}.")
                    });
                }
                let mut out = String::new();
                for (shown, count) in matched_files {
                    out.push_str(&format!(
                        "{shown} ({count} match{})\n",
                        if count == 1 { "" } else { "es" }
                    ));
                }
                if has_more_files {
                    out.push_str(&format!(
                        "(more matching files; narrow the search or pass offset={})\n",
                        match_offset + MAX_MATCHES
                    ));
                }
                return Ok(out);
            }

            let mut out = String::new();
            let mut seen_matches = 0usize;
            let mut matches = 0usize;
            let mut has_more = false;
            'files: for wf in &mut file_iter {
                if *cancel.borrow() {
                    break;
                }
                if wf.open_path() != wf.display_path.as_path()
                    && resolver.is_hidden(wf.open_path())
                {
                    continue;
                }
                if !read_bounded_contained_file_into(
                    wf.open_path(),
                    &allowed_roots,
                    MAX_SEARCHED_FILE,
                    &mut scratch,
                ) {
                    continue;
                }
                if scratch[..scratch.len().min(8000)].contains(&0) {
                    continue;
                }
                let text = String::from_utf8_lossy(&scratch);
                if let Some(ref pre) = file_prefilter
                    && !pre.is_match(&text)
                {
                    continue;
                }
                if context == 0 {
                    let mut shown: Option<String> = None;
                    for (i, line) in text.lines().enumerate() {
                        if regex.is_match(line) {
                            if seen_matches < match_offset {
                                seen_matches += 1;
                                continue;
                            }
                            if matches >= DEFAULT_GREP_MATCHES {
                                has_more = true;
                                break 'files;
                            }
                            seen_matches += 1;
                            matches += 1;
                            let s = shown.get_or_insert_with(|| resolver.show(&wf.display_path));
                            out.push_str(&format!(
                                "{s}:{}: {}\n",
                                i + 1,
                                clip_inline(line.trim(), 300)
                            ));
                        }
                    }
                } else {
                    // Single-pass streaming context window using a bounded ring buffer (zero
                    // full-file Vec<&str> allocation and single pass over `text.lines()`).
                    let mut before_buf: std::collections::VecDeque<(usize, &str)> =
                        std::collections::VecDeque::with_capacity(context);
                    let mut last_emitted_line: Option<usize> = None;
                    let mut after_remaining = 0usize;
                    let mut shown: Option<String> = None;
                    let mut hit_limit = false;

                    for (i, line) in text.lines().enumerate() {
                        if !hit_limit && regex.is_match(line) {
                            if seen_matches < match_offset {
                                seen_matches += 1;
                                if before_buf.len() == context {
                                    before_buf.pop_front();
                                }
                                before_buf.push_back((i, line));
                                continue;
                            }
                            if matches >= DEFAULT_GREP_MATCHES {
                                has_more = true;
                                hit_limit = true;
                                if after_remaining > 0 {
                                    let s = shown
                                        .get_or_insert_with(|| resolver.show(&wf.display_path));
                                    out.push_str(&format!(
                                        "{s}:{}- {}\n",
                                        i + 1,
                                        clip_inline(line.trim(), 300)
                                    ));
                                    last_emitted_line = Some(i);
                                    after_remaining -= 1;
                                } else {
                                    break;
                                }
                                continue;
                            }
                            seen_matches += 1;
                            matches += 1;
                            while before_buf
                                .front()
                                .is_some_and(|&(bi, _)| last_emitted_line.is_some_and(|le| bi <= le))
                            {
                                before_buf.pop_front();
                            }
                            let first_new = before_buf.front().map_or(i, |&(bi, _)| bi);
                            if let Some(le) = last_emitted_line
                                && first_new > le + 1
                            {
                                out.push_str("--\n");
                            }
                            let s = shown.get_or_insert_with(|| resolver.show(&wf.display_path));
                            while let Some((bi, bline)) = before_buf.pop_front() {
                                out.push_str(&format!(
                                    "{s}:{}- {}\n",
                                    bi + 1,
                                    clip_inline(bline.trim(), 300)
                                ));
                            }
                            out.push_str(&format!(
                                "{s}:{}: {}\n",
                                i + 1,
                                clip_inline(line.trim(), 300)
                            ));
                            last_emitted_line = Some(i);
                            after_remaining = context;
                        } else if after_remaining > 0 {
                            let s = shown.get_or_insert_with(|| resolver.show(&wf.display_path));
                            out.push_str(&format!(
                                "{s}:{}- {}\n",
                                i + 1,
                                clip_inline(line.trim(), 300)
                            ));
                            last_emitted_line = Some(i);
                            after_remaining -= 1;
                        } else if hit_limit {
                            break;
                        } else {
                            if before_buf.len() == context {
                                before_buf.pop_front();
                            }
                            before_buf.push_back((i, line));
                        }
                    }
                    if has_more {
                        break 'files;
                    }
                }
            }
            if *cancel.borrow() {
                return Err("grep cancelled".into());
            }
            if matches == 0 {
                return Ok(if match_offset > 0 && seen_matches > 0 {
                    format!("No more matches for {pattern} after offset {match_offset} ({seen_matches} total matches).")
                } else {
                    format!("No matches for {pattern}.")
                });
            }
            if has_more {
                out.push_str(&format!(
                    "(more matches; narrow the search, pass files_only=true, or offset={})\n",
                    match_offset + DEFAULT_GREP_MATCHES
                ));
            }
            Ok(out)
        })
        .await
        .map_err(|e| format!("grep task failed: {e}"))?
    }

    async fn lsp_query(
        &self,
        call_id: &str,
        args: &Value,
        byte_budget: usize,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        let lsp = self
            .lsp
            .as_ref()
            .ok_or_else(|| "no LSP server is configured for this workspace".to_string())?;
        let op = args
            .get("op")
            .or_else(|| args.get("action"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "`op` is missing".to_string())?;
        if matches!(op.as_str(), "workspace_symbol" | "workspace_symbols" | "ws_symbol") {
            let query = args
                .get("symbol")
                .or_else(|| args.get("query"))
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if query.is_empty() {
                return Err("`workspace_symbol` requires `symbol` (or `query`)".into());
            }
            let hint_path = if let Some(raw_p) = args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let (p, _) = self.resolve_async(raw_p, Access::Read).await?;
                Some(p)
            } else {
                None
            };
            return match lsp
                .workspace_symbols_checked(query, hint_path.as_deref(), cancel)
                .await
            {
                Ok(Some(mut symbols)) => {
                    let root = self.main().to_path_buf();
                    let resolver = Arc::clone(&self.resolver);
                    let (count, body) = tokio::task::spawn_blocking(move || {
                        if !resolver.path_rules.hidden_paths.is_empty() {
                            let mut hidden_cache: HashMap<PathBuf, bool> = HashMap::new();
                            symbols.retain(|s| {
                                !*hidden_cache
                                    .entry(s.path.clone())
                                    .or_insert_with(|| resolver.is_hidden_lsp_path(&s.path))
                            });
                        }
                        if symbols.is_empty() {
                            return (0, String::new());
                        }
                        let count = symbols.len();
                        let body =
                            crate::lsp::format_lsp_workspace_symbols(&root, &symbols, byte_budget);
                        (count, body)
                    })
                    .await
                    .unwrap_or_default();
                    if count == 0 {
                        return Ok(format!("No workspace symbols matching `{query}`."));
                    }
                    Ok(format!(
                        "[workspace_symbol `{query}` — {count} match{}]\n{body}",
                        if count == 1 { "" } else { "es" }
                    ))
                }
                Ok(None) => Ok(format!("No workspace symbols matching `{query}`.")),
                Err(err) => Err(format!("{err}; fall back to `grep` or `read(outline: true)`")),
            };
        }

        if !matches!(
            op.as_str(),
            "diagnostics"
                | "diag"
                | "symbols"
                | "outline"
                | "definition"
                | "def"
                | "references"
                | "refs"
                | "hover"
                | "rename"
                | "code_action"
                | "code_actions"
                | "fix"
        ) {
            let expected = if self.edits {
                "`definition`, `references`, `hover`, `symbols`, `workspace_symbol`, `diagnostics`, `rename`, or `code_action`"
            } else {
                "`definition`, `references`, `hover`, `symbols`, `workspace_symbol`, or `diagnostics`"
            };
            return Err(format!("invalid `op` `{op}` (expected {expected})"));
        }

        let apply_selector: Option<String> = if matches!(op.as_str(), "code_action" | "code_actions" | "fix") {
            match args.get("apply") {
                Some(Value::Bool(true)) => Some("preferred".to_string()),
                Some(Value::Bool(false)) | Some(Value::Null) | None => None,
                Some(Value::Number(n)) => Some(n.to_string()),
                Some(Value::String(s)) => {
                    let t = s.trim();
                    (!t.is_empty()).then(|| t.to_string())
                }
                Some(_) => {
                    return Err("`apply` must be a 1-based index, action title string, or boolean".into());
                }
            }
        } else {
            None
        };

        if (op == "rename" || apply_selector.is_some()) && !self.edits {
            return Err(
                "LSP `rename` and applying `code_action` edits are disabled in read-only / Plan mode."
                    .into(),
            );
        }

        let needs_text = matches!(
            op.as_str(),
            "definition" | "def" | "references" | "refs" | "hover" | "rename" | "code_action" | "code_actions" | "fix"
        );
        let raw_path = str_arg(args, "path")?.to_string();
        let resolver = Arc::clone(&self.resolver);
        let eager_local_read = needs_text && self.host_fs.is_none();
        let (path, shown, text_opt) = tokio::task::spawn_blocking(move || {
            let path = resolver.resolve(&raw_path, Access::Read)?;
            let shown = resolver.show(&path);
            if path.is_dir() {
                return Err(format!("{shown} is a directory; pass a source file path"));
            }
            let text_opt = if eager_local_read {
                let bytes = read_bounded_file_bytes(&path, &shown)?;
                Some(String::from_utf8(bytes).map_err(|e| format!("{shown}: {e}"))?)
            } else {
                None
            };
            Ok((path, shown, text_opt))
        })
        .await
        .map_err(|e| format!("lsp read task failed: {e}"))??;

        // If a host editor serves unsaved buffers via `HostFileSystem`, prefer its text for both
        // position resolution AND LSP document syncing so diagnostics/symbols/definition/rename
        // never query a stale on-disk copy.
        let mut _dirty_lsp_guard = None;
        let host_text_opt = if let Some(host_fs) = &self.host_fs {
            host_fs
                .read_text_file(&path)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
        } else {
            None
        };
        if let Some(ref host_text) = host_text_opt {
            _dirty_lsp_guard = Some(lsp.scoped_buffer_override(&path, host_text.clone()));
        }
        let text_opt = if needs_text {
            if let Some(text) = text_opt {
                Some(text)
            } else if let Some(host_text) = host_text_opt {
                Some(host_text)
            } else {
                let read_path = path.clone();
                let read_shown = shown.clone();
                let disk_text = tokio::task::spawn_blocking(move || {
                    let bytes = read_bounded_file_bytes(&read_path, &read_shown)?;
                    String::from_utf8(bytes).map_err(|e| format!("{read_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("lsp read task failed: {e}"))??;
                Some(disk_text)
            }
        } else {
            None
        };

        if matches!(op.as_str(), "diagnostics" | "diag") {
            return match lsp.diagnostics_for_path_checked(&path, cancel).await {
                Ok(Some(diag)) => Ok(format!("[{shown} — LSP diagnostics]\n{diag}")),
                Ok(None) => Ok(format!("[{shown} — 0 LSP diagnostics]")),
                Err(err) => Err(format!("LSP diagnostics unavailable for {shown}: {err}")),
            };
        }

        if matches!(op.as_str(), "symbols" | "outline") {
            return match lsp.document_symbols_checked(&path, cancel).await {
                Ok(Some(symbols)) => {
                    let body = crate::lsp::format_lsp_symbols(&symbols, byte_budget);
                    if body.is_empty() {
                        Ok(format!("No LSP symbols returned for {shown}."))
                    } else {
                        Ok(format!("[{shown} — LSP symbols]\n{body}"))
                    }
                }
                Ok(None) => Ok(format!("No LSP symbols returned for {shown}.")),
                Err(err) => Err(format!(
                    "LSP symbols unavailable for {shown}: {err} (use `read(path: \"{shown}\", outline: true)`)"
                )),
            };
        }

        let text = text_opt.unwrap_or_default();
        let line = args
            .get("line")
            .and_then(Value::as_u64)
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let col = args
            .get("col")
            .and_then(Value::as_u64)
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let symbol = args.get("symbol").and_then(Value::as_str);
        let (resolved_line, resolved_col) =
            crate::lsp::resolve_symbol_position(&text, line, col, symbol)?;

        match op.as_str() {
            "definition" | "def" => match lsp.definition_checked(&path, resolved_line, resolved_col, cancel).await {
                Ok(Some(mut locs)) => {
                    let root = self.main().to_path_buf();
                    let resolver = Arc::clone(&self.resolver);
                    let (loc_count, body) = tokio::task::spawn_blocking(move || {
                        if !resolver.path_rules.hidden_paths.is_empty() {
                            let mut hidden_cache: HashMap<String, bool> = HashMap::new();
                            locs.retain(|l| {
                                !*hidden_cache
                                    .entry(l.path.clone())
                                    .or_insert_with(|| resolver.is_hidden_lsp_path(Path::new(&l.path)))
                            });
                        }
                        if locs.is_empty() {
                            return (0, String::new());
                        }
                        let loc_count = locs.len();
                        let body = crate::lsp::format_lsp_locations(&root, &locs, byte_budget);
                        (loc_count, body)
                    })
                    .await
                    .unwrap_or_default();
                    if loc_count == 0 {
                        return Ok(format!(
                            "No definition found at {shown}:{resolved_line}:{resolved_col}."
                        ));
                    }
                    Ok(format!(
                        "[{shown}:{resolved_line}:{resolved_col} — definition ({loc_count} location{})]\n{body}",
                        if loc_count == 1 { "" } else { "s" }
                    ))
                }
                Ok(None) => Ok(format!("No definition found at {shown}:{resolved_line}:{resolved_col}.")),
                Err(err) => Err(format!("{err}; fall back to `grep` or `read`")),
            },
            "references" | "refs" => match lsp.references_checked(&path, resolved_line, resolved_col, true, cancel).await {
                Ok(Some(mut locs)) => {
                    let root = self.main().to_path_buf();
                    let resolver = Arc::clone(&self.resolver);
                    let (loc_count, body) = tokio::task::spawn_blocking(move || {
                        if !resolver.path_rules.hidden_paths.is_empty() {
                            let mut hidden_cache: HashMap<String, bool> = HashMap::new();
                            locs.retain(|l| {
                                !*hidden_cache
                                    .entry(l.path.clone())
                                    .or_insert_with(|| resolver.is_hidden_lsp_path(Path::new(&l.path)))
                            });
                        }
                        if locs.is_empty() {
                            return (0, String::new());
                        }
                        let loc_count = locs.len();
                        let body = crate::lsp::format_lsp_locations(&root, &locs, byte_budget);
                        (loc_count, body)
                    })
                    .await
                    .unwrap_or_default();
                    if loc_count == 0 {
                        return Ok(format!(
                            "No references found at {shown}:{resolved_line}:{resolved_col}."
                        ));
                    }
                    Ok(format!(
                        "[{shown}:{resolved_line}:{resolved_col} — references ({loc_count} location{})]\n{body}",
                        if loc_count == 1 { "" } else { "s" }
                    ))
                }
                Ok(None) => Ok(format!("No references found at {shown}:{resolved_line}:{resolved_col}.")),
                Err(err) => Err(format!("{err}; fall back to `grep` before assuming unused")),
            },
            "hover" => match lsp.hover_checked(&path, resolved_line, resolved_col, cancel).await {
                Ok(Some(info)) => {
                    let clipped = clip(&info, byte_budget.saturating_sub(shown.len() + 64).max(256));
                    Ok(format!("[{shown}:{resolved_line}:{resolved_col} — hover]\n{clipped}\n"))
                }
                Ok(None) => Ok(format!("No hover info at {shown}:{resolved_line}:{resolved_col}.")),
                Err(err) => Err(format!("{err}; inspect the definition with `read`/`grep`")),
            },
            "rename" => {
                let new_name = args
                    .get("new_name")
                    .or_else(|| args.get("newName"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "`rename` requires `new_name`".to_string())?;
                match lsp
                    .rename(&path, resolved_line, resolved_col, new_name, cancel.clone())
                    .await?
                {
                    Some(ws_edit) => {
                        // Drop the pre-edit host buffer override before applying edits so
                        // post-edit diagnostics inspect the updated file rather than stale text.
                        drop(_dirty_lsp_guard);
                        let label = format!(
                            "Renamed symbol at {shown}:{resolved_line}:{resolved_col} to `{new_name}`"
                        );
                        self.apply_lsp_workspace_edit_for_call(
                            call_id,
                            &label,
                            &ws_edit,
                            byte_budget,
                            defer_post_edit,
                            cancel,
                        )
                        .await
                    }
                    None => Ok(format!(
                        "LSP rename at {shown}:{resolved_line}:{resolved_col} to `{new_name}` produced no edits."
                    )),
                }
            }
            "code_action" | "code_actions" | "fix" => {
                // When only `line` (and optional `end_line`) is supplied without `col` or `symbol`,
                // cover the full line starting at column 1 so column-1 diagnostics aren't missed.
                let start_col = if col.is_none() && symbol.is_none() {
                    1
                } else {
                    resolved_col
                };
                let total_lines = text.lines().count().max(1) as u32;
                let end_line = args
                    .get("end_line")
                    .or_else(|| args.get("endLine"))
                    .and_then(Value::as_u64)
                    .map(|n| u32::try_from(n).unwrap_or(total_lines).clamp(resolved_line, total_lines))
                    .unwrap_or(resolved_line);
                let end_col = if end_line == resolved_line {
                    text.lines()
                        .nth(resolved_line.saturating_sub(1) as usize)
                        .map(|l| l.encode_utf16().count() as u32 + 1)
                        .unwrap_or(start_col)
                        .max(start_col)
                } else {
                    text.lines()
                        .nth(end_line.saturating_sub(1) as usize)
                        .map(|l| l.encode_utf16().count() as u32 + 1)
                        .unwrap_or(1)
                };
                let only_kind = args
                    .get("kind")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let actions = lsp
                    .code_actions(
                        &path,
                        resolved_line,
                        start_col,
                        end_line,
                        end_col,
                        only_kind,
                        cancel.clone(),
                    )
                    .await?;
                let range_label = if end_line > resolved_line {
                    format!("{shown}:{resolved_line}-{end_line}")
                } else {
                    format!("{shown}:{resolved_line}:{start_col}")
                };
                if let Some(selector) = apply_selector {
                    let chosen = crate::lsp::select_code_action(&actions, &selector)?;
                    let Some(ws_edit) = lsp
                        .resolve_code_action(&path, chosen, cancel.clone())
                        .await?
                    else {
                        return Err(format!(
                            "code action `{}` has no WorkspaceEdit (command-only action cannot be applied automatically)",
                            chosen.title
                        ));
                    };
                    let label = format!("Applied LSP code action `{}` at {range_label}", chosen.title);
                    // Drop the pre-edit host buffer override before applying edits so
                    // post-edit diagnostics inspect the updated file rather than stale text.
                    drop(_dirty_lsp_guard);
                    self.apply_lsp_workspace_edit_for_call(
                        call_id,
                        &label,
                        &ws_edit,
                        byte_budget,
                        defer_post_edit,
                        cancel,
                    )
                    .await
                } else if actions.is_empty() {
                    Ok(format!("No code actions available at {range_label}."))
                } else {
                    let count = actions.len();
                    let body = crate::lsp::format_lsp_code_actions(&actions, byte_budget);
                    Ok(format!(
                        "[{range_label} — {count} code action{} (pass `apply` with index or title to apply)]\n{body}",
                        if count == 1 { "" } else { "s" }
                    ))
                }
            }
            _ => unreachable!(),
        }
    }

    /// Validates, checkpoints, and applies an [`crate::lsp::LspWorkspaceEdit`] across one or more
    /// writable workspace files atomically in memory before writing to disk.
    #[cfg(test)]
    pub(crate) async fn apply_lsp_workspace_edit(
        &self,
        label: &str,
        ws_edit: &crate::lsp::LspWorkspaceEdit,
        byte_budget: usize,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        self.apply_lsp_workspace_edit_for_call("", label, ws_edit, byte_budget, defer_post_edit, cancel)
            .await
    }

    pub(super) async fn apply_lsp_workspace_edit_for_call(
        &self,
        call_id: &str,
        label: &str,
        ws_edit: &crate::lsp::LspWorkspaceEdit,
        byte_budget: usize,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        if !self.edits {
            return Err("LSP workspace edits are disabled in read-only / Plan mode.".into());
        }
        if ws_edit.is_empty() {
            return Ok(format!("{label} (no changes)."));
        }

        // Phase 1: resolve every target file against writable workspace folders, verify none are
        // symlinks, read current contents, and apply all edit batches purely in memory first so a
        // failure on file N never leaves files 1..N-1 partially mutated on disk.
        struct PlannedFile {
            root: PathBuf,
            path: PathBuf,
            shown: String,
            before: String,
            after: String,
            edit_count: usize,
        }

        let mut planned: Vec<PlannedFile> = Vec::new();
        let mut index_by_path: HashMap<PathBuf, usize> = HashMap::new();

        let (edit_encoding, edit_batches) = ws_edit.batches_for_apply();
        for (raw_target, edits) in edit_batches {
            if edits.is_empty() {
                continue;
            }
            let raw_str = raw_target.to_string_lossy().into_owned();
            let resolver = Arc::clone(&self.resolver);
            let (root, path, shown) = tokio::task::spawn_blocking(move || {
                let (root, path, shown) = resolver.resolve_writable(&raw_str)?;
                if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                    return Err(format!("{shown} is a symlink"));
                }
                Ok::<_, String>((root, path, shown))
            })
            .await
            .map_err(|e| format!("LSP edit resolve task failed: {e}"))??;

            let idx = if let Some(&existing_idx) = index_by_path.get(&path) {
                existing_idx
            } else {
                let before = if let Some(host_fs) = &self.host_fs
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
                        let file = open_regular_file_nonblocking(&read_path, true)
                            .map_err(|e| format!("{read_shown}: {e}"))?;
                        let bytes = read_bounded_from_file(file, &read_shown)?;
                        String::from_utf8(bytes).map_err(|e| format!("{read_shown}: {e}"))
                    })
                    .await
                    .map_err(|e| format!("LSP edit read task failed: {e}"))??
                };
                if !self.read_tracker.is_fresh(&path, before.as_bytes()) {
                    return Err(format!(
                        "{shown} changed on disk since it was last read — call `read` before applying LSP edits."
                    ));
                }
                let new_idx = planned.len();
                index_by_path.insert(path.clone(), new_idx);
                planned.push(PlannedFile {
                    root,
                    path,
                    shown,
                    after: before.clone(),
                    before,
                    edit_count: 0,
                });
                new_idx
            };

            let entry = &mut planned[idx];
            entry.after =
                crate::lsp::apply_lsp_text_edits_with_encoding(&entry.after, edits, edit_encoding)
                    .map_err(|e| format!("{}: {e}", entry.shown))?;
            entry.edit_count = entry.edit_count.saturating_add(edits.len());
        }

        let changed: Vec<PlannedFile> = planned
            .into_iter()
            .filter(|p| p.after != p.before)
            .collect();
        if changed.is_empty() {
            return Ok(format!("{label} (no changes)."));
        }
        if *cancel.borrow() {
            return Err("LSP workspace edit cancelled.".into());
        }

        // Phase 2: checkpoint every touched file before writing, write via HostFileSystem or
        // contained atomic write, and update FileReadTracker so subsequent `edit` calls stay fresh.
        // If writing file N fails after files 0..N-1 succeeded, best-effort roll back previously
        // written files in reverse order so multi-file edits don't leave torn state behind.
        let mut touched_shown: Vec<String> = Vec::with_capacity(changed.len());
        let mut written_indices: Vec<usize> = Vec::with_capacity(changed.len());
        let mut host_written_overrides: Vec<(PathBuf, String)> = Vec::new();
        let mut total_edits = 0usize;
        for (idx, file) in changed.iter().enumerate() {
            if let Some(ckpt) = &self.checkpoint {
                let ckpt = Arc::clone(ckpt);
                let ckpt_path = file.path.clone();
                let _ = tokio::task::spawn_blocking(move || ckpt.record_before_write(&ckpt_path))
                    .await;
            }
            let write_res: Result<bool, String> = async {
                let wrote_via_host = if let Some(host_fs) = &self.host_fs {
                    host_fs
                        .write_text_file(&file.path, &file.after)
                        .await
                        .map_err(|e| format!("{}: {e}", file.shown))?
                } else {
                    false
                };
                if !wrote_via_host {
                    let root = file.root.clone();
                    let path = file.path.clone();
                    let shown = file.shown.clone();
                    let bytes = file.after.as_bytes().to_vec();
                    tokio::task::spawn_blocking(move || {
                        write_file_contained(&root, &path, &bytes, true)
                            .map_err(|e| format!("{shown}: {e}"))
                    })
                    .await
                    .map_err(|e| format!("LSP edit write task failed: {e}"))??;
                }
                Ok(wrote_via_host)
            }
            .await;

            let wrote_via_host = match write_res {
                Ok(v) => v,
                Err(err) => {
                let mut rollback_errors: Vec<String> = Vec::new();
                for &prev_idx in written_indices.iter().rev() {
                    let prev = &changed[prev_idx];
                    let rb_res: Result<(), String> = async {
                        let restored_via_host = if let Some(host_fs) = &self.host_fs {
                            host_fs
                                .write_text_file(&prev.path, &prev.before)
                                .await
                                .map_err(|e| format!("{}: {e}", prev.shown))?
                        } else {
                            false
                        };
                        if !restored_via_host {
                            let root = prev.root.clone();
                            let path = prev.path.clone();
                            let shown = prev.shown.clone();
                            let bytes = prev.before.as_bytes().to_vec();
                            tokio::task::spawn_blocking(move || {
                                write_file_contained(&root, &path, &bytes, true)
                                    .map_err(|e| format!("{shown}: {e}"))
                            })
                            .await
                            .map_err(|e| format!("rollback task failed: {e}"))??;
                        }
                        Ok(())
                    }
                    .await;
                    match rb_res {
                        Ok(()) => {
                            self.read_tracker.record(&prev.path, prev.before.as_bytes());
                        }
                        Err(rb_err) => {
                            self.read_tracker.invalidate_read_ranges(&prev.path);
                            rollback_errors.push(rb_err);
                        }
                    }
                }
                if !rollback_errors.is_empty() {
                    return Err(format!(
                        "{err} (rollback errors: {})",
                        rollback_errors.join("; ")
                    ));
                }
                if !written_indices.is_empty() {
                    return Err(format!(
                        "{err} (rolled back {} previously written file{})",
                        written_indices.len(),
                        if written_indices.len() == 1 { "" } else { "s" }
                    ));
                }
                return Err(err);
                }
            };

            if wrote_via_host {
                host_written_overrides.push((file.path.clone(), file.after.clone()));
            }
            self.read_tracker
                .record(&file.path, file.after.as_bytes());
            written_indices.push(idx);
            touched_shown.push(file.shown.clone());
            total_edits = total_edits.saturating_add(file.edit_count);
        }

        let file_count = changed.len();
        if !call_id.is_empty() && !touched_shown.is_empty() {
            self.lsp_edit_paths
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(call_id.to_string(), touched_shown.clone());
        }
        let file_list = touched_shown.join(", ");
        let llm_summary = format!(
            "{label} ({total_edits} edit{} across {file_count} file{}: {file_list}).",
            if total_edits == 1 { "" } else { "s" },
            if file_count == 1 { "" } else { "s" },
        );
        let display_header = format!(
            "{label} ({total_edits} edit{} across {file_count} file{}).",
            if total_edits == 1 { "" } else { "s" },
            if file_count == 1 { "" } else { "s" },
        );
        let (display, diffs_written) = tokio::task::spawn_blocking(move || {
            let mut display = display_header;
            let diff_budget = byte_budget.saturating_sub(256).max(display.len() + 512);
            let per_file_lines = if file_count <= 2 { 60 } else { 24 };
            let mut diffs_written = 0usize;
            for (idx, file) in changed.iter().enumerate() {
                let diff =
                    edit::unified_diff(&file.shown, &file.before, &file.after, 2, per_file_lines);
                if diff.is_empty() {
                    continue;
                }
                let addition = format!("\n\n{diff}");
                if diffs_written > 0 && display.len() + addition.len() > diff_budget {
                    let remaining = file_count.saturating_sub(idx);
                    display.push_str(&format!(
                        "\n\n… ({remaining} more modified file diff{} omitted)",
                        if remaining == 1 { "" } else { "s" }
                    ));
                    break;
                }
                display.push_str(&addition);
                diffs_written += 1;
            }
            (display, diffs_written)
        })
        .await
        .map_err(|e| format!("LSP edit diff task failed: {e}"))?;

        let mut out = if diffs_written > 0 {
            crate::attachments::encode_tool_with_display(&llm_summary, &display)
        } else {
            llm_summary
        };
        if !defer_post_edit {
            let _post_edit_lsp_guards: Vec<_> = if let Some(lsp) = &self.lsp {
                host_written_overrides
                    .into_iter()
                    .map(|(path, text)| lsp.scoped_buffer_override(&path, text))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(tail) = self.run_post_edit_check_batch(&touched_shown, cancel).await {
                crate::attachments::append_tool_result_note(&mut out, &tail);
            }
        }
        Ok(out)
    }

    async fn write(&self, args: &Value) -> Result<String, String> {
        let raw_path = str_arg(args, "path")?.to_string();
        let content = str_arg(args, "content")?.to_string();
        let append = args
            .get("append")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let (shown, existed, before, final_content) = if let Some(host_fs) = &self.host_fs {
            let resolver = Arc::clone(&self.resolver);
            let (root, path, shown, existed_on_disk, disk_before) =
                tokio::task::spawn_blocking(move || {
                    let (root, path, shown) = resolver.resolve_writable(&raw_path)?;
                    if std::fs::symlink_metadata(&path)
                        .is_ok_and(|m| m.file_type().is_symlink())
                    {
                        return Err(format!("{shown} is a symlink"));
                    }
                    let disk_before = match open_regular_file_nonblocking(&path, true) {
                        Ok(file) => Some(read_bounded_from_file(file, &shown)?),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                        Err(e) => return Err(format!("{shown}: {e}")),
                    };
                    let existed_on_disk = disk_before.is_some();
                    Ok((root, path, shown, existed_on_disk, disk_before))
                })
                .await
                .map_err(|e| format!("write resolve task failed: {e}"))??;

            let before_bytes = match host_fs.read_text_file(&path).await {
                Ok(Some(text)) => Some(text.into_bytes()),
                Ok(None) => disk_before,
                Err(e) if is_host_fs_cancelled_err(&e) => {
                    return Err(format!("{shown}: {e}"));
                }
                Err(_) => disk_before,
            };
            let existed = existed_on_disk || before_bytes.is_some();
            if let Some(bytes) = &before_bytes {
                if !self.read_tracker.is_fresh(&path, bytes) {
                    return Err(format!(
                        "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before overwriting.",
                    ));
                }
                if !append
                    && let Some(warn) =
                        self.read_tracker
                            .check_chunked_write_clobber(&path, &shown, bytes, &content)
                {
                    return Err(warn);
                }
            }
            let before = match before_bytes {
                Some(bytes) if append => Some(
                    String::from_utf8(bytes)
                        .map_err(|_| format!("{shown} is not valid UTF-8; cannot append"))?,
                ),
                Some(bytes) => String::from_utf8(bytes).ok(),
                None => None,
            };
            let next_content = if append {
                match &before {
                    Some(prev) => format!("{prev}{content}"),
                    None => content.clone(),
                }
            } else {
                content.clone()
            };

            let ckpt = self.checkpoint.clone();
            let ckpt_path = path.clone();
            if let Some(c) = ckpt {
                let _ = tokio::task::spawn_blocking(move || c.record_before_write(&ckpt_path)).await;
            }
            let written_via_host = host_fs
                .write_text_file(&path, &next_content)
                .await
                .map_err(|e| format!("{shown}: {e}"))?;
            if !written_via_host {
                let write_root = root;
                let write_path = path.clone();
                let write_shown = shown.clone();
                let write_body = next_content.clone();
                tokio::task::spawn_blocking(move || {
                    write_file_contained(&write_root, &write_path, write_body.as_bytes(), true)
                        .map_err(|e| format!("{write_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("write task failed: {e}"))??;
            }
            self.read_tracker.record_write(&path, next_content.as_bytes());
            (shown, existed, before, next_content)
        } else {
            // Perform resolve, bounded non-blocking pre-read, freshness check, checkpoint, and
            // contained atomic write in a single blocking task to eliminate multi-step TOCTOU races.
            let resolver = Arc::clone(&self.resolver);
            let tracker = Arc::clone(&self.read_tracker);
            let ckpt = self.checkpoint.clone();
            let write_chunk = content.clone();
            tokio::task::spawn_blocking(move || {
                let (root, path, shown) = resolver.resolve_writable(&raw_path)?;
                if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                    return Err(format!("{shown} is a symlink"));
                }
                let before_bytes = match open_regular_file_nonblocking(&path, true) {
                    Ok(file) => Some(read_bounded_from_file(file, &shown)?),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => return Err(format!("{shown}: {e}")),
                };
                let existed = before_bytes.is_some();
                if let Some(bytes) = &before_bytes {
                    if !tracker.is_fresh(&path, bytes) {
                        return Err(format!(
                            "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before overwriting.",
                        ));
                    }
                    if !append
                        && let Some(warn) =
                            tracker.check_chunked_write_clobber(&path, &shown, bytes, &write_chunk)
                    {
                        return Err(warn);
                    }
                }
                let before = match before_bytes {
                    Some(bytes) if append => Some(
                        String::from_utf8(bytes)
                            .map_err(|_| format!("{shown} is not valid UTF-8; cannot append"))?,
                    ),
                    Some(bytes) => String::from_utf8(bytes).ok(),
                    None => None,
                };
                let next_content = if append {
                    match &before {
                        Some(prev) => format!("{prev}{write_chunk}"),
                        None => write_chunk,
                    }
                } else {
                    write_chunk
                };
                if let Some(c) = &ckpt {
                    c.record_before_write(&path);
                }
                write_file_contained(&root, &path, next_content.as_bytes(), true)
                    .map_err(|e| format!("{shown}: {e}"))?;
                tracker.record_write(&path, next_content.as_bytes());
                Ok::<_, String>((shown, existed, before, next_content))
            })
            .await
            .map_err(|e| format!("write task failed: {e}"))??
        };

        let final_lines = final_content.lines().count();
        let msg = if append && existed {
            format!(
                "Appended to {} (+{} lines, {} total).",
                shown,
                content.lines().count(),
                final_lines,
            )
        } else if existed {
            match before.as_deref() {
                Some(prev) if prev == final_content => {
                    format!("Replaced {shown} ({final_lines} lines, unchanged).")
                }
                Some(prev) => {
                    format!(
                        "Replaced {shown} ({final_lines} lines, was {} lines).",
                        prev.lines().count(),
                    )
                }
                None => format!("Replaced {shown} ({final_lines} lines)."),
            }
        } else {
            format!("Created {shown} ({final_lines} lines).")
        };
        Ok(msg)
    }

    async fn apply_patch(&self, args: &Value) -> Result<String, String> {
        use super::apply_patch::{PatchOp, apply_hunks_to_text, parse_patch};

        let raw_patch = args
            .get("patch")
            .and_then(Value::as_str)
            .ok_or("Error: `apply_patch` requires a `patch` string.")?;
        let dry_run = args
            .get("dry_run")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ops = parse_patch(raw_patch)?;

        let resolver = Arc::clone(&self.resolver);
        let ckpt = self.checkpoint.clone();
        let tracker = Arc::clone(&self.read_tracker);
        let outcome = tokio::task::spawn_blocking(move || {
            enum PlannedOp {
                Write {
                    root: PathBuf,
                    path: PathBuf,
                    shown: String,
                    before: Option<String>,
                    after: String,
                    is_new: bool,
                },
                Move {
                    src_path: PathBuf,
                    src_shown: String,
                    dst_root: PathBuf,
                    dst_path: PathBuf,
                    dst_shown: String,
                    before: String,
                    after: String,
                },
                Delete {
                    path: PathBuf,
                    shown: String,
                    before: String,
                },
            }

            // Stage 1: Validate every path and compute all new file contents strictly in memory.
            let mut planned: Vec<PlannedOp> = Vec::with_capacity(ops.len());
            let mut virtual_files: HashMap<PathBuf, Option<String>> = HashMap::new();

            for op in ops {
                match op {
                    PatchOp::Add { path, content } => {
                        let (root, real, shown) = resolver.resolve_writable(&path)?;
                        let exists = match virtual_files.get(&real) {
                            Some(opt) => opt.is_some(),
                            None => std::fs::symlink_metadata(&real).is_ok(),
                        };
                        if exists {
                            return Err(format!(
                                "Error: `*** Add File: {shown}` target already exists; use `*** Update File:` instead."
                            ));
                        }
                        virtual_files.insert(real.clone(), Some(content.clone()));
                        planned.push(PlannedOp::Write {
                            root,
                            path: real,
                            shown,
                            before: None,
                            after: content,
                            is_new: true,
                        });
                    }
                    PatchOp::Delete { path } => {
                        let (_root, real, shown) = resolver.resolve_writable(&path)?;
                        let before = match virtual_files.get(&real) {
                            Some(Some(s)) => s.clone(),
                            Some(None) => {
                                return Err(format!(
                                    "Error: `*** Delete File: {shown}` file already deleted in patch."
                                ));
                            }
                            None => crate::fs_util::read_bounded_utf8(
                                &real,
                                MAX_READ_FILE as usize,
                                true,
                            )
                            .map_err(|e| format!("Error: cannot read `{shown}` for delete: {e}"))?,
                        };
                        virtual_files.insert(real.clone(), None);
                        planned.push(PlannedOp::Delete {
                            path: real,
                            shown,
                            before,
                        });
                    }
                    PatchOp::Update {
                        path,
                        move_to,
                        hunks,
                    } => {
                        let (src_root, src_real, src_shown) = resolver.resolve_writable(&path)?;
                        let before = match virtual_files.get(&src_real) {
                            Some(Some(s)) => s.clone(),
                            Some(None) => {
                                return Err(format!(
                                    "Error: `*** Update File: {src_shown}` was deleted earlier in patch."
                                ));
                            }
                            None => crate::fs_util::read_bounded_utf8(
                                &src_real,
                                MAX_READ_FILE as usize,
                                true,
                            )
                            .map_err(|e| format!("Error: cannot read `{src_shown}`: {e}"))?,
                        };
                        let after = if hunks.is_empty() {
                            before.clone()
                        } else {
                            apply_hunks_to_text(&src_shown, &before, &hunks)?
                        };
                        if let Some(dest) = move_to {
                            let (dst_root, dst_real, dst_shown) = resolver.resolve_writable(&dest)?;
                            virtual_files.insert(src_real.clone(), None);
                            virtual_files.insert(dst_real.clone(), Some(after.clone()));
                            planned.push(PlannedOp::Move {
                                src_path: src_real,
                                src_shown,
                                dst_root,
                                dst_path: dst_real,
                                dst_shown,
                                before,
                                after,
                            });
                        } else {
                            virtual_files.insert(src_real.clone(), Some(after.clone()));
                            planned.push(PlannedOp::Write {
                                root: src_root,
                                path: src_real,
                                shown: src_shown,
                                before: Some(before),
                                after,
                                is_new: false,
                            });
                        }
                    }
                }
            }

            let mut summary_lines: Vec<String> = Vec::with_capacity(planned.len());
            let mut diffs: Vec<String> = Vec::with_capacity(planned.len());
            for p in &planned {
                match p {
                    PlannedOp::Write {
                        shown,
                        before,
                        after,
                        is_new,
                        ..
                    } => {
                        let tag = if *is_new { "A" } else { "M" };
                        summary_lines.push(format!("{tag} {shown}"));
                        diffs.push(edit::unified_diff(
                            shown,
                            before.as_deref().unwrap_or(""),
                            after,
                            3,
                            120,
                        ));
                    }
                    PlannedOp::Move {
                        src_shown,
                        dst_shown,
                        before,
                        after,
                        ..
                    } => {
                        summary_lines.push(format!("R {src_shown} -> {dst_shown}"));
                        diffs.push(edit::unified_diff(dst_shown, before, after, 3, 120));
                    }
                    PlannedOp::Delete { shown, before, .. } => {
                        summary_lines.push(format!("D {shown}"));
                        diffs.push(edit::unified_diff(shown, before, "", 3, 120));
                    }
                }
            }

            if dry_run {
                let mut preview = format!(
                    "Dry run OK ({} file(s)):\n{}",
                    summary_lines.len(),
                    summary_lines.join("\n")
                );
                let combined_diff = diffs.join("\n");
                if !combined_diff.trim().is_empty() {
                    preview.push_str("\n\n");
                    preview.push_str(&clip(&combined_diff, 4_000));
                }
                return Ok::<_, String>((preview, None));
            }

            // Stage 2: Commit all validated operations with checkpoints & read_tracker updates.
            for p in planned {
                match p {
                    PlannedOp::Write {
                        root,
                        path,
                        shown,
                        after,
                        is_new,
                        ..
                    } => {
                        if let Some(c) = &ckpt {
                            c.record_before_write(&path);
                        }
                        write_file_contained(&root, &path, after.as_bytes(), true)
                            .map_err(|e| format!("Error writing `{shown}`: {e}"))?;
                        if is_new {
                            tracker.record_write(&path, after.as_bytes());
                        } else {
                            tracker.record(&path, after.as_bytes());
                        }
                    }
                    PlannedOp::Move {
                        src_path,
                        src_shown,
                        dst_root,
                        dst_path,
                        dst_shown,
                        after,
                        ..
                    } => {
                        if let Some(c) = &ckpt {
                            c.record_before_write(&src_path);
                            c.record_before_write(&dst_path);
                        }
                        write_file_contained(&dst_root, &dst_path, after.as_bytes(), true)
                            .map_err(|e| format!("Error writing `{dst_shown}`: {e}"))?;
                        if src_path != dst_path {
                            std::fs::remove_file(&src_path).map_err(|e| {
                                format!("Error removing moved source `{src_shown}`: {e}")
                            })?;
                            tracker.remove(&src_path);
                        }
                        tracker.record(&dst_path, after.as_bytes());
                    }
                    PlannedOp::Delete { path, shown, .. } => {
                        if let Some(c) = &ckpt {
                            c.record_before_write(&path);
                        }
                        std::fs::remove_file(&path)
                            .map_err(|e| format!("Error deleting `{shown}`: {e}"))?;
                        tracker.remove(&path);
                    }
                }
            }

            let msg = format!(
                "Applied patch to {} file(s):\n{}",
                summary_lines.len(),
                summary_lines.join("\n")
            );
            let combined_diff = diffs.join("\n");
            Ok((
                msg,
                (!combined_diff.trim().is_empty()).then_some(combined_diff),
            ))
        })
        .await
        .map_err(|e| format!("apply_patch task failed: {e}"))??;

        let (msg, diff_opt) = outcome;
        if let Some(diff) = diff_opt {
            Ok(crate::attachments::encode_tool_with_display(&msg, &diff))
        } else {
            Ok(msg)
        }
    }

    async fn edit(&self, args: &Value) -> Result<String, String> {
        enum EditOp {
            Hashline(Vec<HashlineEditSpec>),
            Multi(Vec<EditSpec>),
            Single {
                old: String,
                new: String,
                replace_all: bool,
            },
        }

        let raw_path = str_arg(args, "path")?.to_string();
        let has_single_old = args
            .get("old_string")
            .and_then(Value::as_str)
            .is_some();
        let has_single_start_ref = args
            .get("start_ref")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let edit_op = if let Some(raw_edits) = args.get("edits").filter(|v| {
            !v.is_null()
                && !((has_single_old || has_single_start_ref)
                    && v.as_array().is_some_and(Vec::is_empty))
        }) {
            let is_hashline_batch = raw_edits
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_object)
                .is_some_and(|obj| obj.contains_key("start_ref"));
            if is_hashline_batch {
                let specs: Vec<HashlineEditSpec> = serde_json::from_value(raw_edits.clone())
                    .map_err(|e| format!("invalid hashline `edits` array: {e}"))?;
                EditOp::Hashline(specs)
            } else {
                let specs: Vec<EditSpec> = serde_json::from_value(raw_edits.clone())
                    .map_err(|e| format!("invalid `edits` array: {e}"))?;
                EditOp::Multi(specs)
            }
        } else if has_single_start_ref {
            let start_ref = str_arg(args, "start_ref")?.to_string();
            let end_ref = args
                .get("end_ref")
                .and_then(Value::as_str)
                .map(str::to_string);
            let new_string = args
                .get("new_string")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let after = args
                .get("after")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            EditOp::Hashline(vec![HashlineEditSpec {
                start_ref,
                end_ref,
                new_string,
                after,
            }])
        } else {
            EditOp::Single {
                old: str_arg(args, "old_string")?.to_string(),
                new: str_arg(args, "new_string")?.to_string(),
                replace_all: args
                    .get("replace_all")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            }
        };

        let threshold = self.block_anchor_threshold;
        let apply_op = move |shown: &str, text: &str, op: &EditOp| -> Result<edit::EditOutcome, String> {
            match op {
                EditOp::Hashline(specs) => edit::apply_hashline_edits(shown, text, specs),
                EditOp::Multi(specs) => {
                    edit::apply_multi_edit_with_threshold(shown, text, specs, threshold)
                }
                EditOp::Single {
                    old,
                    new,
                    replace_all,
                } => edit::apply_edit_with_threshold(shown, text, old, new, *replace_all, threshold),
            }
        };

        let (shown, outcome) = if let Some(host_fs) = &self.host_fs {
            let resolver = Arc::clone(&self.resolver);
            let (root, path, shown) = tokio::task::spawn_blocking(move || {
                resolver.resolve_writable(&raw_path)
            })
            .await
            .map_err(|e| format!("edit resolve task failed: {e}"))??;

            let text = if let Some(host_text) = host_fs
                .read_text_file(&path)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
            {
                host_text
            } else {
                let read_path = path.clone();
                let read_shown = shown.clone();
                tokio::task::spawn_blocking(move || {
                    let file = open_regular_file_nonblocking(&read_path, true)
                        .map_err(|e| format!("{read_shown}: {e}"))?;
                    let bytes = read_bounded_from_file(file, &read_shown)?;
                    String::from_utf8(bytes).map_err(|e| format!("{read_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("edit read task failed: {e}"))??
            };
            if !self.read_tracker.is_fresh(&path, text.as_bytes()) {
                return Err(format!(
                    "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before editing."
                ));
            }
            let edit_shown = shown.clone();
            let outcome = match tokio::task::spawn_blocking(move || {
                apply_op(&edit_shown, &text, &edit_op)
            })
            .await
            .map_err(|e| format!("edit apply task failed: {e}"))?
            {
                Ok(out) => out,
                Err(err) => {
                    self.read_tracker.invalidate_read_ranges(&path);
                    return Err(err);
                }
            };

            if let Some(ckpt) = &self.checkpoint {
                let ckpt = Arc::clone(ckpt);
                let ckpt_path = path.clone();
                let _ = tokio::task::spawn_blocking(move || ckpt.record_before_write(&ckpt_path)).await;
            }
            let written_via_host = host_fs
                .write_text_file(&path, &outcome.updated)
                .await
                .map_err(|e| format!("{shown}: {e}"))?;
            if !written_via_host {
                let write_path = path.clone();
                let write_shown = shown.clone();
                let updated = outcome.updated.clone();
                tokio::task::spawn_blocking(move || {
                    write_file_contained(&root, &write_path, updated.as_bytes(), false)
                        .map_err(|e| format!("{write_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("edit write task failed: {e}"))??;
            }
            self.read_tracker.record(&path, outcome.updated.as_bytes());
            (shown, outcome)
        } else {
            // Perform resolve, bounded non-blocking read, freshness check, edit, checkpoint, and
            // contained atomic write in a single blocking task to eliminate multi-step TOCTOU races.
            let resolver = Arc::clone(&self.resolver);
            let tracker = Arc::clone(&self.read_tracker);
            let ckpt = self.checkpoint.clone();
            tokio::task::spawn_blocking(move || {
                let (root, path, shown) = resolver.resolve_writable(&raw_path)?;
                let file = open_regular_file_nonblocking(&path, true)
                    .map_err(|e| format!("{shown}: {e}"))?;
                let bytes = read_bounded_from_file(file, &shown)?;
                let text = String::from_utf8(bytes).map_err(|e| format!("{shown}: {e}"))?;
                if !tracker.is_fresh(&path, text.as_bytes()) {
                    return Err(format!(
                        "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before editing."
                    ));
                }
                let outcome = match apply_op(&shown, &text, &edit_op) {
                    Ok(out) => out,
                    Err(err) => {
                        tracker.invalidate_read_ranges(&path);
                        return Err(err);
                    }
                };
                if let Some(c) = &ckpt {
                    c.record_before_write(&path);
                }
                write_file_contained(&root, &path, outcome.updated.as_bytes(), false)
                    .map_err(|e| format!("{shown}: {e}"))?;
                tracker.record(&path, outcome.updated.as_bytes());
                Ok::<_, String>((shown, outcome))
            })
            .await
            .map_err(|e| format!("edit task failed: {e}"))??
        };

        let note = if outcome.strategy == edit::MatchStrategy::Exact {
            String::new()
        } else {
            format!(" [{}]", outcome.strategy.label())
        };
        let skip_note = match outcome.skipped_unchanged.as_slice() {
            [] => String::new(),
            [one] => format!("; skipped unchanged hunk #{one}"),
            many => {
                let list = many
                    .iter()
                    .map(|n| format!("#{n}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("; skipped unchanged hunks {list}")
            }
        };
        let mut summary = format!(
            "Edited {shown} ({} replacement{}{skip_note}){note}.",
            outcome.replacements,
            if outcome.replacements == 1 { "" } else { "s" }
        );
        if !outcome.diff.is_empty() {
            // Keep exact single-site edits compact for the LLM (UI still receives the full diff).
            // For fuzzy matches OR multi-site `replace_all` edits, keep the diff inline so the
            // model can verify every modified site.
            let is_replace_all = args
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || args
                    .get("edits")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .any(|e| e.get("replace_all").and_then(Value::as_bool).unwrap_or(false))
                    });
            if outcome.strategy == edit::MatchStrategy::Hashline {
                let wire_msg = if let Some(anchors) = outcome.updated_anchors.as_deref() {
                    format!("{summary}\n{anchors}")
                } else {
                    summary.clone()
                };
                let display = format!("{summary}\n\n{}", outcome.diff);
                return Ok(crate::attachments::encode_tool_with_display(&wire_msg, &display));
            }
            if outcome.strategy == edit::MatchStrategy::Exact && !is_replace_all {
                let display = format!("{summary}\n\n{}", outcome.diff);
                return Ok(crate::attachments::encode_tool_with_display(&summary, &display));
            }
            summary.push_str("\n\n");
            summary.push_str(&outcome.diff);
        }
        Ok(summary)
    }

    async fn bash_for_call(
        &self,
        call_id: &str,
        args: &Value,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Result<String, String> {
        let runner = self
            .runner
            .as_ref()
            .ok_or("commands are turned off for this project")?;
        let tracked_id = (!call_id.is_empty()).then_some(call_id);
        if let Some(id) = tracked_id {
            self.sandbox_denied_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(id);
        }
        self.bash_with_runner(tracked_id, runner, args, cancel, on_output)
            .await
    }

    async fn bash_with_runner(
        &self,
        call_id: Option<&str>,
        runner: &Arc<dyn CommandRunner>,
        args: &Value,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Result<String, String> {

        if let Some(bg) = args
            .get("bg")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if bg.eq_ignore_ascii_case("list") {
                self.flush_finished_bg_git_snapshots().await;
                self.refresh_tracked_if_bg_finished().await;
                return Ok(self.background_processes.list());
            } else if let Some(id) = bg.strip_prefix("output:").map(str::trim).filter(|s| !s.is_empty()) {
                let res = self.background_processes.output(id);
                if res.is_ok() && self.background_processes.is_finished(id) {
                    self.flush_bg_git_snapshot(id).await;
                    self.refresh_tracked_if_bg_finished().await;
                }
                return res;
            } else if let Some(id) = bg.strip_prefix("wait:").map(str::trim).filter(|s| !s.is_empty()) {
                let wait_secs = args
                    .get("timeout")
                    .and_then(Value::as_u64)
                    .map_or(30, |s| s.clamp(1, 300));
                let res = self
                    .background_processes
                    .wait(id, Duration::from_secs(wait_secs), cancel)
                    .await;
                if res.is_ok() && self.background_processes.is_finished(id) {
                    self.flush_bg_git_snapshot(id).await;
                    self.refresh_tracked_if_bg_finished().await;
                }
                return res;
            } else if let Some(id) = bg.strip_prefix("stop:").map(str::trim).filter(|s| !s.is_empty()) {
                let res = self.background_processes.stop(id).await;
                if res.is_ok() {
                    self.flush_bg_git_snapshot(id).await;
                    self.refresh_tracked_if_bg_finished().await;
                }
                return res;
            } else {
                return Err(format!(
                    "invalid `bg` action `{bg}` (expected `list`, `output:<id>`, `wait:<id>`, or `stop:<id>`)"
                ));
            }
        }
        self.flush_finished_bg_git_snapshots().await;

        let raw_command = str_arg(args, "command")?;
        let effective_command: String = if let Some(raw_cwd) = args
            .get("cwd")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (dir, shown) = self.resolve_async(raw_cwd, Access::Read).await?;
            let is_dir = tokio::fs::metadata(&dir).await.is_ok_and(|m| m.is_dir());
            if !is_dir {
                return Err(format!("`cwd` `{shown}` is not a directory"));
            }
            let dir_str = dir.to_string_lossy();
            #[cfg(windows)]
            {
                let clean_dir = if let Some(rest) = dir_str.strip_prefix(r"\\?\UNC\") {
                    format!(r"\\{rest}")
                } else if let Some(rest) = dir_str.strip_prefix(r"\\?\") {
                    rest.to_string()
                } else {
                    dir_str.into_owned()
                };
                if clean_dir.contains(['"', '%', '!', '\r', '\n', '\0']) {
                    return Err(format!(
                        "`cwd` `{shown}` contains characters that cannot be safely quoted for cmd.exe"
                    ));
                }
                format!("(pushd \"{clean_dir}\" || exit /b 1) && {raw_command}")
            }
            #[cfg(not(windows))]
            {
                let quoted = format!("'{}'", dir_str.replace('\'', "'\\''"));
                // Subshell-scoped `cd` so persistent shells don't leak `cwd` to later calls,
                // with newlines around `{ ... }` so trailing `# comments` never swallow `}`.
                format!("( cd {quoted} && {{\n{raw_command}\n}} )")
            }
        } else {
            raw_command.to_string()
        };
        if *cancel.borrow() {
            return Err("command cancelled.".into());
        }
        let bash_git_snap = if self.checkpoint.is_some() {
            let mut cancel_snap = cancel.clone();
            tokio::select! {
                biased;
                _ = crate::wait_cancelled(&mut cancel_snap) => {
                    return Err("command cancelled.".into());
                }
                snap = capture_git_bash_snapshot(self.main(), self.checkpoint.clone()) => snap,
            }
        } else {
            None
        };
        if *cancel.borrow() {
            return Err("command cancelled.".into());
        }
        if args.get("background").and_then(Value::as_bool).unwrap_or(false) {
            let (bg_id, msg) = match self
                .background_processes
                .start_with_id_cancellable(runner.as_ref(), &effective_command, cancel.clone())
                .await
            {
                Ok(started) => started,
                Err(err) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, &self.checkpoint) {
                        record_git_bash_changes(self.main(), snap, ckpt).await;
                    }
                    return Err(err);
                }
            };
            if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                if self.background_processes.is_finished(&bg_id) {
                    self.flush_bg_git_snapshot(&bg_id).await;
                }
            }
            self.refresh_tracked_if_bg_finished().await;
            return Ok(msg);
        }
        let explicit_timeout = args.get("timeout").and_then(Value::as_u64);
        let timeout = explicit_timeout
            .unwrap_or(DEFAULT_TIMEOUT)
            .clamp(1, self.max_bash_timeout);
        let timeout_dur = Duration::from_secs(timeout);
        // Always route foreground `bash` calls through `run_streaming_or_background_with_policy`
        // so interactive user promotion (`b` in Commands inspector) works even with explicit
        // `timeout` or disabled auto-backgrounding timeouts.
        {
            let promote_on_timeout =
                explicit_timeout.is_none() && self.foreground_background_timeout.is_some();
            let fg_window = if explicit_timeout.is_none() {
                self.foreground_background_timeout
                    .map(|d| d.min(timeout_dur))
                    .unwrap_or(timeout_dur)
            } else {
                timeout_dur
            };
            let idle_timeout = if explicit_timeout.is_none() {
                self.idle_background_timeout
                    .filter(|d| *d < fg_window)
                    .unwrap_or(Duration::ZERO)
            } else {
                Duration::ZERO
            };
            let outcome = runner
                .run_streaming_or_background_with_policy(
                    &effective_command,
                    fg_window,
                    idle_timeout,
                    promote_on_timeout,
                    cancel,
                    on_output,
                    self.background_processes.as_ref(),
                )
                .await;
            match outcome {
                Ok(ForegroundOutcome::Completed(mut output)) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, &self.checkpoint) {
                        record_git_bash_changes(self.main(), snap, ckpt).await;
                    }
                    self.refresh_tracked_after_bash().await;
                    output.output = super::compact_command_output(&output.output);
                    let mut formatted = output.format();
                    if runner.is_sandboxed()
                        && super::bash_output_has_failure_footer(&formatted)
                        && crate::sandbox::is_sandbox_denial_output(&formatted)
                    {
                        if let Some(id) = call_id {
                            self.sandbox_denied_calls
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(id.to_string());
                        }
                        formatted.push_str(
                            "\n[sandbox] Command failed due to OS sandbox restrictions (writes are limited to workspace/temp and sensitive/hidden paths are blocked). Do not retry the same command in a loop; explain what outside access is needed so the user can explicitly grant or run it outside the sandbox.",
                        );
                    }
                    Ok(formatted)
                }
                Ok(ForegroundOutcome::AutoBackgrounded {
                    bg_id,
                    pid,
                    idle_secs,
                    partial_output,
                }) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                        self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                        if self.background_processes.is_finished(&bg_id) {
                            self.flush_bg_git_snapshot(&bg_id).await;
                        }
                    }
                    self.refresh_tracked_if_bg_finished().await;
                    let pid_note = pid.map_or(String::new(), |p| format!("pid {p}, "));
                    let compacted = super::compact_command_output(&partial_output);
                    let trimmed = compacted.trim();
                    let wait_label = if idle_secs > 0 {
                        format!("{idle_secs}s")
                    } else {
                        format!("{}ms", idle_timeout.as_millis())
                    };
                    let mut msg = if self.bash_only {
                        if !runner.is_sandboxed()
                            && let Some(p) = pid
                        {
                            #[cfg(windows)]
                            let kill_hint = format!("`taskkill /T /F /PID {p}`");
                            #[cfg(not(windows))]
                            let kill_hint = format!(
                                "`kill -- -{p}` (avoid `pkill -f`, which can match this agent)"
                            );
                            format!(
                                "Command emitted no output for {wait_label} and was moved to background as `{bg_id}` (pid {p}, still running).\n\
                                 If it may be hung or in an infinite loop, stop it with {kill_hint} and inspect the code; \
                                 for legitimately slow commands, pass an explicit `timeout`."
                            )
                        } else {
                            format!(
                                "Command emitted no output for {wait_label} and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                                 If it may be hung or in an infinite loop, inspect the code; for legitimately slow commands, re-run with an explicit `timeout`."
                            )
                        }
                    } else {
                        format!(
                            "Command emitted no output for {wait_label} and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                             If it may be hung or in an infinite loop, stop it with `bash(bg=\"stop:{bg_id}\")` and inspect the code; \
                             if it is a legitimately slow build/test, check progress with `bash(bg=\"output:{bg_id}\")` or wait with `bash(bg=\"wait:{bg_id}\")`."
                        )
                    };
                    if !trimmed.is_empty() {
                        msg.push_str("\n\nPartial output captured so far:\n");
                        msg.push_str(&clip(trimmed, 4_000));
                    }
                    Ok(msg)
                }
                Ok(ForegroundOutcome::AutoBackgroundedOnTimeout {
                    bg_id,
                    pid,
                    timeout_secs,
                    partial_output,
                }) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                        self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                        if self.background_processes.is_finished(&bg_id) {
                            self.flush_bg_git_snapshot(&bg_id).await;
                        }
                    }
                    self.refresh_tracked_if_bg_finished().await;
                    let pid_note = pid.map_or(String::new(), |p| format!("pid {p}, "));
                    let compacted = super::compact_command_output(&partial_output);
                    let trimmed = compacted.trim();
                    let mut msg = if self.bash_only {
                        if !runner.is_sandboxed()
                            && let Some(p) = pid
                        {
                            #[cfg(windows)]
                            let kill_hint = format!("`taskkill /T /F /PID {p}`");
                            #[cfg(not(windows))]
                            let kill_hint = format!(
                                "`kill -- -{p}` (avoid `pkill -f`, which can match this agent)"
                            );
                            format!(
                                "Command exceeded the {timeout_secs}s foreground timeout while still running and was moved to background as `{bg_id}` (pid {p}, still running).\n\
                                 Stop it with {kill_hint} if no longer needed, or pass an explicit `timeout` when running slow commands."
                            )
                        } else {
                            format!(
                                "Command exceeded the {timeout_secs}s foreground timeout while still running and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                                 Pass an explicit `timeout` when running slow commands so they run to completion."
                            )
                        }
                    } else {
                        format!(
                            "Command exceeded the {timeout_secs}s foreground window while still running and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                             You can respond to the user or start other commands while it finishes; check progress with `bash(bg=\"output:{bg_id}\")`, wait with `bash(bg=\"wait:{bg_id}\")`, or stop it with `bash(bg=\"stop:{bg_id}\")`."
                        )
                    };
                    if !trimmed.is_empty() {
                        msg.push_str("\n\nPartial output captured so far:\n");
                        msg.push_str(&clip(trimmed, 4_000));
                    }
                    Ok(msg)
                }
                Ok(ForegroundOutcome::UserBackgrounded {
                    bg_id,
                    pid,
                    partial_output,
                }) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                        self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                        if self.background_processes.is_finished(&bg_id) {
                            self.flush_bg_git_snapshot(&bg_id).await;
                        }
                    }
                    self.refresh_tracked_if_bg_finished().await;
                    let pid_note = pid.map_or(String::new(), |p| format!("pid {p}, "));
                    let compacted = super::compact_command_output(&partial_output);
                    let trimmed = compacted.trim();
                    let mut msg = if self.bash_only {
                        format!(
                            "The user moved this command to the background as `{bg_id}` ({pid_note}still running). Continue responding to the user while it runs."
                        )
                    } else {
                        format!(
                            "The user moved this command to the background as `{bg_id}` ({pid_note}still running).\n\
                             Continue responding to the user or launch other commands while it runs; check progress with `bash(bg=\"output:{bg_id}\")`, wait with `bash(bg=\"wait:{bg_id}\")`, or stop it with `bash(bg=\"stop:{bg_id}\")`."
                        )
                    };
                    if !trimmed.is_empty() {
                        msg.push_str("\n\nPartial output captured so far:\n");
                        msg.push_str(&clip(trimmed, 4_000));
                    }
                    Ok(msg)
                }
                Err(err) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, &self.checkpoint) {
                        record_git_bash_changes(self.main(), snap, ckpt).await;
                    }
                    self.refresh_tracked_after_bash().await;
                    Err(err)
                }
            }
        }
    }

    async fn refresh_tracked_after_bash(&self) {
        if self.read_tracker.is_empty() {
            return;
        }
        let tracker = Arc::clone(&self.read_tracker);
        let _ = tokio::task::spawn_blocking(move || tracker.refresh_all_tracked_from_disk()).await;
    }

    fn register_bg_git_snapshot(
        &self,
        bg_id: String,
        snap: GitBashSnapshot,
        ckpt: Arc<CheckpointRecorder>,
    ) {
        const MAX_BG_SNAPSHOT_ENTRIES: usize = 16;
        const MAX_BG_SNAPSHOT_TOTAL_BYTES: usize = 64 * 1024 * 1024;
        let seq = self.bg_git_snapshot_seq.fetch_add(1, Ordering::Relaxed);
        let mut map = self
            .bg_git_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(&bg_id);
        let incoming_bytes = snap.total_bytes();
        let mut current_bytes: usize = map.values().map(|e| e.snap.total_bytes()).sum();
        while !map.is_empty()
            && (map.len() >= MAX_BG_SNAPSHOT_ENTRIES
                || current_bytes.saturating_add(incoming_bytes) > MAX_BG_SNAPSHOT_TOTAL_BYTES)
        {
            let Some(oldest) = map
                .iter()
                .min_by_key(|(_, entry)| entry.seq)
                .map(|(id, _)| id.clone())
            else {
                break;
            };
            if let Some(removed) = map.remove(&oldest) {
                current_bytes = current_bytes.saturating_sub(removed.snap.total_bytes());
            }
        }
        map.insert(bg_id.clone(), BgGitSnapshotEntry { seq, snap, ckpt });
        drop(map);

        if let Some(mut exit_rx) = self.background_processes.subscribe_exit(&bg_id)
            && tokio::runtime::Handle::try_current().is_ok()
        {
            let bg_snapshots = Arc::clone(&self.bg_git_snapshots);
            let flush_lock = Arc::clone(&self.bg_git_flush_lock);
            let ws_root = self.main().to_path_buf();
            tokio::spawn(async move {
                if !*exit_rx.borrow() {
                    let _ = exit_rx.wait_for(|&exited| exited).await;
                }
                let _guard = flush_lock.lock().await;
                let entry = bg_snapshots
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&bg_id);
                if let Some(BgGitSnapshotEntry { snap, ckpt, .. }) = entry {
                    record_git_bash_changes(&ws_root, snap, &ckpt).await;
                }
            });
        }
    }

    async fn flush_bg_git_snapshot(&self, id: &str) {
        let _guard = self.bg_git_flush_lock.lock().await;
        let entry = self
            .bg_git_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id);
        if let Some(BgGitSnapshotEntry { snap, ckpt, .. }) = entry {
            record_git_bash_changes(self.main(), snap, &ckpt).await;
        }
    }

    /// Flushes git `/undo` snapshots for any backgrounded `bash` commands that have exited,
    /// awaiting any in-flight exit-watcher recording before returning.
    pub async fn flush_finished_bg_git_snapshots(&self) {
        self.bg_git_flusher().flush_finished().await;
    }

    pub(crate) fn bg_git_flusher(&self) -> BgGitSnapshotFlusher {
        BgGitSnapshotFlusher {
            ws_root: self.main().to_path_buf(),
            background_processes: Arc::clone(&self.background_processes),
            bg_git_snapshots: Arc::clone(&self.bg_git_snapshots),
            bg_git_flush_lock: Arc::clone(&self.bg_git_flush_lock),
        }
    }
}

pub(crate) struct BgGitSnapshotFlusher {
    ws_root: PathBuf,
    background_processes: Arc<BackgroundProcessManager>,
    bg_git_snapshots: Arc<Mutex<HashMap<String, BgGitSnapshotEntry>>>,
    bg_git_flush_lock: Arc<tokio::sync::Mutex<()>>,
}

impl BgGitSnapshotFlusher {
    pub(crate) async fn flush_finished(&self) {
        let _guard = self.bg_git_flush_lock.lock().await;
        let ready: Vec<BgGitSnapshotEntry> = {
            let mut map = self
                .bg_git_snapshots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let finished_ids: Vec<String> = map
                .keys()
                .filter(|id| self.background_processes.is_finished(id))
                .cloned()
                .collect();
            finished_ids
                .into_iter()
                .filter_map(|id| map.remove(&id))
                .collect()
        };
        for BgGitSnapshotEntry { snap, ckpt, .. } in ready {
            record_git_bash_changes(&self.ws_root, snap, &ckpt).await;
        }
    }
}

struct BgGitSnapshotEntry {
    seq: u64,
    snap: GitBashSnapshot,
    ckpt: Arc<CheckpointRecorder>,
}

/// Maximum number of pre-dirty, pre-untracked, or post-changed paths captured per `bash` call.
const MAX_BASH_CHECKPOINT_FILES: usize = 256;

struct PreFileSnapshot {
    bytes: Vec<u8>,
    mtime: Option<std::time::SystemTime>,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

impl PreFileSnapshot {
    fn is_stat_unchanged(
        &self,
        meta: &std::fs::Metadata,
        racy_cutoff: std::time::SystemTime,
    ) -> bool {
        let mtime_ok = self
            .mtime
            .is_some_and(|pre_mt| meta.modified().ok() == Some(pre_mt) && pre_mt < racy_cutoff);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            mtime_ok && (meta.dev(), meta.ino()) == self.dev_ino
        }
        #[cfg(not(unix))]
        {
            mtime_ok
        }
    }
}

/// Pre-bash Git working-tree snapshot used to capture file edits, deletions, and creations made
/// by shell commands into [`CheckpointRecorder`] so `/undo` and `/rewind` revert `bash` changes too.
struct GitBashSnapshot {
    git_root: PathBuf,
    canon_workspace: PathBuf,
    snapshot_started_at: std::time::SystemTime,
    pre_dirty: HashSet<String>,
    pre_untracked: HashSet<String>,
    /// Pre-bash file bytes and stat metadata for already-dirty and pre-existing untracked files.
    /// Kept in memory until `bash` finishes and only committed to [`CheckpointRecorder`]
    /// if the file's on-disk contents actually changed or disappeared.
    pre_file_bytes: HashMap<String, PreFileSnapshot>,
    total_pre_bytes: usize,
}

impl GitBashSnapshot {
    fn total_bytes(&self) -> usize {
        self.total_pre_bytes
    }
}

fn find_enclosing_git_root(start: &Path) -> Option<PathBuf> {
    if crate::checkpoint::is_unsafe_git_snapshot_dir(start) {
        return None;
    }
    let mut cur = crate::fs_util::strip_windows_verbatim_prefix(std::fs::canonicalize(start).ok()?);
    loop {
        if cur.join(".git").exists() {
            if crate::checkpoint::is_unsafe_git_snapshot_dir(&cur) {
                return None;
            }
            return Some(cur);
        }
        if !cur.pop() {
            return None;
        }
    }
}

/// Builds a hardened `tokio::process::Command` for host-side `git` checkpointing calls so an
/// untrusted or sandbox-modified `.git/config` (e.g. `core.fsmonitor`, hooks, LFS filters,
/// external diff) can never execute arbitrary commands outside the OS sandbox or inherit
/// provider API keys / terminal tokens.
fn hardened_git_tokio_command(git_root: &Path) -> tokio::process::Command {
    #[cfg(windows)]
    let dev_null = "NUL";
    #[cfg(not(windows))]
    let dev_null = "/dev/null";
    let mut cmd = tokio::process::Command::new("git");
    cmd.args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        &format!("core.hooksPath={dev_null}"),
        "-c",
        &format!("core.attributesFile={dev_null}"),
        "-c",
        "filter.lfs.clean=",
        "-c",
        "filter.lfs.smudge=",
        "-c",
        "filter.lfs.process=",
        "-c",
        "filter.lfs.required=false",
        "-c",
        "diff.external=",
        "-c",
        "protocol.ext.allow=never",
    ])
    .current_dir(git_root)
    .env("GIT_TERMINAL_PROMPT", "0")
    .env("GIT_CONFIG_NOSYSTEM", "1")
    .env("GIT_ATTR_NOSYSTEM", "1")
    .env_remove("OSC7577_TOKEN")
    .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    crate::secrets::strip_provider_env(cmd.as_std_mut(), &[]);
    cmd
}

/// Cap on `git status --porcelain` / `git ls-tree` stdout buffered in memory for bash checkpoints.
const MAX_BASH_GIT_METADATA_BYTES: u64 = 16 * 1024 * 1024;

async fn read_bounded_child_stdout(
    mut child: tokio::process::Child,
    max_bytes: u64,
    timeout: Duration,
) -> Option<Vec<u8>> {
    use tokio::io::AsyncReadExt as _;

    enum ChildReadOutcome {
        Ok(Vec<u8>),
        NonZeroReaped,
        Aborted,
    }

    let pid = child.id();
    let stdout = child.stdout.take()?;
    // Keep `child` owned outside the timeout future so on timeout or oversized abort we kill the
    // entire process group BEFORE dropping/reaping `child` (preventing PID-reuse races), and
    // never signal `pid` after `child.wait().await` has already reaped the process.
    let read_fut = async {
        let mut buf = Vec::new();
        let mut limited = stdout.take(max_bytes.saturating_add(1));
        if limited.read_to_end(&mut buf).await.is_err() {
            return None;
        }
        if (buf.len() as u64) > max_bytes {
            return None;
        }
        Some(buf)
    };
    let timed = tokio::time::timeout(timeout, async {
        let Some(buf) = read_fut.await else {
            return ChildReadOutcome::Aborted;
        };
        match child.wait().await {
            Ok(status) if status.success() => ChildReadOutcome::Ok(buf),
            Ok(_) => ChildReadOutcome::NonZeroReaped,
            Err(_) => ChildReadOutcome::Aborted,
        }
    })
    .await;
    match timed {
        Ok(ChildReadOutcome::Ok(buf)) => Some(buf),
        Ok(ChildReadOutcome::NonZeroReaped) => None,
        Ok(ChildReadOutcome::Aborted) | Err(_) => {
            crate::tools::kill_process_group_async(pid).await;
            let _ = child.kill().await;
            let _ = child.wait().await;
            None
        }
    }
}

async fn git_porcelain_paths(
    git_root: &Path,
    canon_workspace: &Path,
) -> Option<(HashSet<String>, HashSet<String>)> {
    let scope_rel = canon_workspace.strip_prefix(git_root).ok()?;
    // Neutralize any custom `filter.<name>.*` drivers configured in `.git/config` before
    // running `git status` on the host (prevents a sandboxed command from escaping via a custom
    // `.git/config` + `.gitattributes` clean/process filter). Fail closed on inspection error.
    let filter_root = git_root.to_path_buf();
    let filter_args = tokio::task::spawn_blocking(move || {
        crate::checkpoint::collect_git_filter_override_args(&filter_root)
    })
    .await
    .ok()?
    .ok()?;
    let mut cmd = hardened_git_tokio_command(git_root);
    if !filter_args.is_empty() {
        cmd.args(&filter_args);
    }
    cmd.args([
        "status",
        "--porcelain=v1",
        "-z",
        "-uall",
        "--ignore-submodules=all",
    ]);
    if !scope_rel.as_os_str().is_empty() {
        cmd.arg("--").arg(scope_rel);
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let child = crate::tools::spawn_tokio_command(&mut cmd).ok()?;
    let stdout =
        read_bounded_child_stdout(child, MAX_BASH_GIT_METADATA_BYTES, Duration::from_secs(3))
            .await?;
    let mut dirty = HashSet::new();
    let mut untracked = HashSet::new();
    let mut entries = stdout.split(|&b| b == 0).peekable();
    while let Some(rec) = entries.next() {
        if rec.len() < 4 {
            continue;
        }
        let x = rec[0];
        let y = rec[1];
        let path = String::from_utf8_lossy(&rec[3..]).to_string();
        if path.is_empty() {
            continue;
        }
        let is_rename_or_copy = matches!(x, b'R' | b'C') || matches!(y, b'R' | b'C');
        let orig_path = if is_rename_or_copy {
            entries
                .next()
                .map(|b| String::from_utf8_lossy(b).to_string())
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        if crate::fs_util::join_git_rel_path(git_root, &path).starts_with(canon_workspace) {
            if x == b'?' && y == b'?' {
                untracked.insert(path);
            } else {
                dirty.insert(path);
            }
        }
        if let Some(orig) = orig_path
            && crate::fs_util::join_git_rel_path(git_root, &orig).starts_with(canon_workspace)
        {
            dirty.insert(orig);
        }
    }
    Some((dirty, untracked))
}

fn is_host_fs_cancelled_err(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("cancelled") || lower.contains("canceled")
}

/// Batched lookup of `HEAD` blob contents for `rel_paths`:
/// 1. Runs a single `git --literal-pathspecs ls-tree -z -l HEAD -- <paths...>` to get
///    `(mode, oid, size, path)` for all queried paths.
///    - On unborn `HEAD` or git error, returns an empty `Vec` (fail safe — never marks files for
///      deletion on `/undo`).
///    - Paths absent from valid `HEAD` map to `None` (newly staged / rename destination -> delete on
///      `/undo`).
///    - Non-regular entries (symlinks `120000`, gitlinks `160000`, trees `040000`) and blobs
///      exceeding `MAX_CHECKPOINT_FILE_BYTES` are skipped.
/// 2. Runs a single `git cat-file --batch` piping `<oid>\n` for all eligible regular-file blobs.
async fn read_git_head_blobs_bounded_batch(
    git_root: &Path,
    rel_paths: &[String],
) -> Vec<(String, Option<Vec<u8>>)> {
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _};

    if rel_paths.is_empty() {
        return Vec::new();
    }

    // Chunk `ls-tree` arguments (128 paths per call) to stay safely under Windows' 32 KiB argv
    // limit and bound stdout per invocation.
    let mut ls_entries: HashMap<String, (String, String, String)> =
        HashMap::with_capacity(rel_paths.len());
    for chunk in rel_paths.chunks(128) {
        let mut ls_cmd = hardened_git_tokio_command(git_root);
        ls_cmd
            .args(["--literal-pathspecs", "ls-tree", "-z", "-l", "HEAD", "--"])
            .args(chunk)
            .env("LC_ALL", "C")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let Ok(ls_child) = crate::tools::spawn_tokio_command(&mut ls_cmd) else {
            return Vec::new();
        };
        let Some(ls_stdout_bytes) = read_bounded_child_stdout(
            ls_child,
            MAX_BASH_GIT_METADATA_BYTES,
            Duration::from_secs(5),
        )
        .await
        else {
            // Unborn `HEAD` or git error/timeout: fail safe instead of marking files for deletion.
            return Vec::new();
        };

        // Parse `<mode> <type> <oid> <size>\t<path>\0` entries from `git ls-tree -z -l`.
        let ls_stdout = String::from_utf8_lossy(&ls_stdout_bytes);
        for rec in ls_stdout.split('\0') {
            if rec.is_empty() {
                continue;
            }
            let Some((meta, path)) = rec.split_once('\t') else {
                continue;
            };
            let mut parts = meta.split_whitespace();
            let (Some(mode), Some(_obj_type), Some(oid), Some(size_str)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            ls_entries.insert(
                path.to_string(),
                (mode.to_string(), oid.to_string(), size_str.to_string()),
            );
        }
    }

    let mut results: Vec<(String, Option<Vec<u8>>)> = Vec::with_capacity(rel_paths.len());
    let mut regular_blobs: Vec<(String, String)> = Vec::new();
    let mut planned_bytes: usize = 0;
    for rel in rel_paths {
        match ls_entries.get(rel.as_str()) {
            None => {
                // Valid `HEAD` exists and confirmed `rel` was absent from `HEAD`
                // (newly staged or rename destination).
                results.push((rel.clone(), None));
            }
            Some((mode, oid, size_str)) => {
                if !matches!(mode.as_str(), "100644" | "100755") {
                    // Skip symlinks (`120000`), gitlinks (`160000`), and trees (`040000`).
                    continue;
                }
                let Ok(size) = size_str.parse::<u64>() else {
                    continue;
                };
                if size > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
                    continue;
                }
                let size_usize = size as usize;
                if planned_bytes.saturating_add(size_usize) > MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                    continue;
                }
                planned_bytes = planned_bytes.saturating_add(size_usize);
                regular_blobs.push((rel.clone(), oid.clone()));
            }
        }
    }

    if regular_blobs.is_empty() {
        return results;
    }

    let mut cat_cmd = hardened_git_tokio_command(git_root);
    cat_cmd
        .args(["cat-file", "--batch"])
        .env("LC_ALL", "C")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let Ok(mut child) = crate::tools::spawn_tokio_command(&mut cat_cmd) else {
        return results;
    };
    let cat_pid = child.id();
    let (Some(mut stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        return results;
    };

    let mut stdin_payload = String::with_capacity(regular_blobs.len() * 41);
    for (_, oid) in &regular_blobs {
        stdin_payload.push_str(oid);
        stdin_payload.push('\n');
    }

    let batch_fut = async {
        let write_fut = async move {
            let _ = stdin.write_all(stdin_payload.as_bytes()).await;
            let _ = stdin.shutdown().await;
            drop(stdin);
        };
        let read_fut = async {
            let mut reader = tokio::io::BufReader::new(stdout);
            let mut fetched = Vec::with_capacity(regular_blobs.len());
            let mut total_bytes: usize = 0;
            let mut header = String::new();
            for (rel, expected_oid) in &regular_blobs {
                header.clear();
                let Ok(n) = reader.read_line(&mut header).await else {
                    break;
                };
                if n == 0 {
                    break;
                }
                let trimmed = header.trim_end_matches(['\r', '\n']);
                let mut parts = trimmed.split(' ');
                let (Some(oid), Some(obj_type)) = (parts.next(), parts.next()) else {
                    break;
                };
                if obj_type == "missing" {
                    continue;
                }
                if oid != expected_oid.as_str() {
                    break;
                }
                let Some(size_str) = parts.next() else {
                    break;
                };
                let Ok(size) = size_str.parse::<u64>() else {
                    break;
                };
                if size > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
                    break;
                }
                let size_usize = size as usize;
                if total_bytes.saturating_add(size_usize) > MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                    break;
                }
                let mut buf = vec![0u8; size_usize];
                if reader.read_exact(&mut buf).await.is_err() {
                    break;
                }
                let mut lf = [0u8; 1];
                if reader.read_exact(&mut lf).await.is_err() {
                    break;
                }
                total_bytes = total_bytes.saturating_add(size_usize);
                fetched.push((rel.clone(), Some(buf)));
            }
            fetched
        };
        let ((), fetched) = tokio::join!(write_fut, read_fut);
        let _ = child.wait().await;
        fetched
    };

    match tokio::time::timeout(Duration::from_secs(5), batch_fut).await {
        Ok(fetched) => results.extend(fetched),
        Err(_) => {
            crate::tools::kill_process_group_async(cat_pid).await;
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
    results
}

fn read_regular_checkpoint_with_meta(path: &Path) -> Option<(Vec<u8>, std::fs::Metadata)> {
    let (file, meta) = crate::fs_util::open_regular_file_nonblocking_with_meta(path, true).ok()?;
    if meta.len() > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
        return None;
    }
    let max = crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES as usize;
    let mut buf = Vec::with_capacity((meta.len() as usize).min(max));
    let mut limited = std::io::Read::take(file, crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES + 1);
    std::io::Read::read_to_end(&mut limited, &mut buf).ok()?;
    if buf.len() as u64 > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
        return None;
    }
    Some((buf, meta))
}

fn read_regular_checkpoint_bytes(path: &Path) -> Option<Vec<u8>> {
    read_regular_checkpoint_with_meta(path).map(|(b, _)| b)
}

/// Aggregate byte cap on pre-existing dirty/untracked files snapshotted in memory per `bash`
/// call so dirty repositories never read gigabytes into RAM before a simple shell command.
const MAX_BASH_CHECKPOINT_TOTAL_BYTES: usize = 32 * 1024 * 1024;

async fn capture_git_bash_snapshot(
    root: &Path,
    ckpt: Option<Arc<CheckpointRecorder>>,
) -> Option<GitBashSnapshot> {
    let root_owned = root.to_path_buf();
    let (canon_workspace, git_root) = tokio::task::spawn_blocking(move || {
        let canon =
            crate::fs_util::strip_windows_verbatim_prefix(std::fs::canonicalize(&root_owned).ok()?);
        let git_root = find_enclosing_git_root(&canon)?;
        Some((canon, git_root))
    })
    .await
    .ok()??;
    if ckpt
        .as_ref()
        .is_some_and(|c| c.has_git_baseline_for(&canon_workspace))
    {
        return None;
    }
    let (pre_dirty, pre_untracked) = git_porcelain_paths(&git_root, &canon_workspace).await?;
    // Capture already-dirty and pre-existing untracked files into memory (without mutating
    // `CheckpointRecorder` yet) so read-only `bash` commands never snapshot untouched user files.
    // Skip paths already recorded in `CheckpointRecorder` for the current turn (initial pre-turn
    // state is already captured) and enforce a total memory cap across the snapshot.
    let mut candidates: Vec<String> = Vec::with_capacity(
        pre_dirty.len().min(MAX_BASH_CHECKPOINT_FILES)
            + pre_untracked.len().min(MAX_BASH_CHECKPOINT_FILES),
    );
    candidates.extend(pre_dirty.iter().take(MAX_BASH_CHECKPOINT_FILES).cloned());
    candidates.extend(pre_untracked.iter().take(MAX_BASH_CHECKPOINT_FILES).cloned());
    let snapshot_started_at = std::time::SystemTime::now();
    let git_root_for_read = git_root.clone();
    let (pre_file_bytes, total_pre_bytes) = tokio::task::spawn_blocking(move || {
        let mut map = HashMap::with_capacity(candidates.len());
        let mut total_bytes = 0usize;
        for rel in candidates {
            let full_path = crate::fs_util::join_git_rel_path(&git_root_for_read, &rel);
            if ckpt.as_ref().is_some_and(|c| c.has_recorded(&full_path)) {
                continue;
            }
            if total_bytes >= MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                break;
            }
            if let Some((bytes, meta)) = read_regular_checkpoint_with_meta(&full_path) {
                if total_bytes.saturating_add(bytes.len()) > MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                    continue;
                }
                total_bytes += bytes.len();
                #[cfg(unix)]
                let dev_ino = {
                    use std::os::unix::fs::MetadataExt as _;
                    (meta.dev(), meta.ino())
                };
                map.insert(
                    rel,
                    PreFileSnapshot {
                        bytes,
                        mtime: meta.modified().ok(),
                        #[cfg(unix)]
                        dev_ino,
                    },
                );
            }
        }
        (map, total_bytes)
    })
    .await
    .ok()?;
    Some(GitBashSnapshot {
        git_root,
        canon_workspace,
        snapshot_started_at,
        pre_dirty,
        pre_untracked,
        pre_file_bytes,
        total_pre_bytes,
    })
}

async fn record_git_bash_changes(
    _root: &Path,
    snap: GitBashSnapshot,
    ckpt: &CheckpointRecorder,
) {
    let Some((post_dirty, post_untracked)) =
        git_porcelain_paths(&snap.git_root, &snap.canon_workspace).await
    else {
        return;
    };
    let GitBashSnapshot {
        git_root,
        canon_workspace: _,
        snapshot_started_at,
        pre_dirty,
        pre_untracked,
        pre_file_bytes,
        total_pre_bytes: _,
    } = snap;

    let untracked_candidates: Vec<String> = post_untracked
        .difference(&pre_untracked)
        .filter(|&rel| {
            !rel.ends_with('/') && !pre_dirty.contains(rel) && !post_dirty.contains(rel)
        })
        .take(MAX_BASH_CHECKPOINT_FILES)
        .cloned()
        .collect();
    let dirty_candidates: Vec<String> = post_dirty
        .difference(&pre_dirty)
        .filter(|&rel| !rel.ends_with('/') && !pre_untracked.contains(rel))
        .take(MAX_BASH_CHECKPOINT_FILES)
        .cloned()
        .collect();

    // Perform all synchronous filesystem metadata/content checks in one blocking task so
    // Tokio worker threads never block on up to 512+ `symlink_metadata` / read calls, and
    // move `pre_file_bytes` directly without deep-cloning every dirty file's contents.
    let git_root_for_fs = git_root.clone();
    let racy_cutoff = snapshot_started_at
        .checked_sub(std::time::Duration::from_secs(2))
        .unwrap_or(std::time::UNIX_EPOCH);
    let (changed_pre, new_untracked_files, dirty_regular_or_missing) =
        tokio::task::spawn_blocking(move || {
            let mut changed_pre = Vec::new();
            for (rel, before) in pre_file_bytes {
                let path = crate::fs_util::join_git_rel_path(&git_root_for_fs, &rel);
                let modified = match std::fs::symlink_metadata(&path) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                    Err(_) => false,
                    Ok(meta) if !meta.is_file() => true,
                    Ok(meta) if meta.len() != before.bytes.len() as u64 => true,
                    Ok(meta) => {
                        if before.is_stat_unchanged(&meta, racy_cutoff) {
                            false
                        } else {
                            read_regular_checkpoint_bytes(&path)
                                .is_none_or(|after| after != before.bytes)
                        }
                    }
                };
                if modified {
                    changed_pre.push((path, before.bytes));
                }
            }

            let mut new_untracked_files = Vec::new();
            for rel in untracked_candidates {
                let full = crate::fs_util::join_git_rel_path(&git_root_for_fs, &rel);
                if std::fs::symlink_metadata(&full).is_ok_and(|m| m.file_type().is_file()) {
                    new_untracked_files.push(full);
                }
            }

            let mut dirty_regular_or_missing = Vec::new();
            for rel in dirty_candidates {
                let full = crate::fs_util::join_git_rel_path(&git_root_for_fs, &rel);
                // Skip paths that currently exist on disk as a symlink or directory so `/undo`
                // never fails or overwrites a non-regular entry.
                if let Ok(meta) = std::fs::symlink_metadata(&full)
                    && !meta.file_type().is_file()
                {
                    continue;
                }
                dirty_regular_or_missing.push(rel);
            }

            (changed_pre, new_untracked_files, dirty_regular_or_missing)
        })
        .await
        .unwrap_or_default();

    // 1. Commit pre-existing dirty/untracked snapshots FIRST (and ONLY when `bash` actually
    // modified or deleted them) so later difference loops can never record `None` ahead of them.
    for (path, before) in changed_pre {
        ckpt.record_initial_bytes(&path, Some(before));
    }
    // 2. Any newly untracked file created by `bash` gets recorded as `None` (delete on `/undo`).
    for full in new_untracked_files {
        ckpt.record_initial_bytes(&full, None);
    }
    // 3. Any tracked file that was clean at `HEAD` before `bash` and is now modified/deleted gets
    // its exact `HEAD` bytes recorded via batched `git ls-tree` + `git cat-file --batch` so
    // `/undo` restores it cleanly (and newly staged or rename-destination files absent from `HEAD`
    // are recorded as `None` to delete on `/undo`).
    if !dirty_regular_or_missing.is_empty() {
        let head_blobs =
            read_git_head_blobs_bounded_batch(&git_root, &dirty_regular_or_missing).await;
        for (rel, head_bytes) in head_blobs {
            ckpt.record_initial_bytes(
                &crate::fs_util::join_git_rel_path(&git_root, &rel),
                head_bytes,
            );
        }
    }
}

fn read_bounded_from_file(file: std::fs::File, shown: &str) -> Result<Vec<u8>, String> {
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

pub(super) fn read_bounded_file_bytes(path: &Path, shown: &str) -> Result<Vec<u8>, String> {
    let file = open_regular_file_nonblocking(path, true).map_err(|e| {
        if e.kind() == std::io::ErrorKind::InvalidInput {
            format!("{shown} is not a regular file")
        } else {
            format!("{shown}: {e}")
        }
    })?;
    read_bounded_from_file(file, shown)
}

fn read_bounded_file_bytes_with_meta_opt(
    path: &Path,
) -> std::io::Result<(Vec<u8>, std::fs::Metadata)> {
    let file = open_regular_file_nonblocking(path, true)?;
    let meta = file.metadata()?;
    if meta.len() > MAX_READ_FILE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file too large",
        ));
    }
    let mut bytes = Vec::with_capacity(meta.len().min(MAX_READ_FILE) as usize);
    use std::io::Read as _;
    file.take(MAX_READ_FILE + 1).read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > MAX_READ_FILE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file too large",
        ));
    }
    Ok((bytes, meta))
}

/// Atomically writes `bytes` to `target` strictly contained within canonical writable `root`.
///
/// On Unix, walks from `root` using `openat(..., O_DIRECTORY | O_NOFOLLOW)` (optionally creating
/// missing subdirectories via `mkdirat`), creates a unique temporary file in the parent dirfd with
/// `O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY`, preserves existing file mode bits, and atomically
/// replaces the target via `renameat` — closing TOCTOU symlink-swap races.
#[cfg(unix)]
fn write_file_contained(
    root: &Path,
    target: &Path,
    bytes: &[u8],
    create_parents: bool,
) -> std::io::Result<()> {
    use std::ffi::{CString, OsStr};
    use std::io::Write as _;
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::ffi::OsStrExt as _;
    use std::path::Component;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let rel = target.strip_prefix(root).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "target escapes writable root",
        )
    })?;
    let mut parts: Vec<&OsStr> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(name) => parts.push(name),
            Component::CurDir => {}
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "invalid path component",
                ));
            }
        }
    }
    let (&file_name, parent_parts) = parts.split_last().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "empty target filename")
    })?;

    let root_c = CString::new(root.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in root path"))?;
    // SAFETY: `root_c` is a valid NUL-terminated path string.
    let root_raw = unsafe {
        libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if root_raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `root_raw >= 0` is a freshly opened owned file descriptor.
    let mut dir_fd = unsafe { OwnedFd::from_raw_fd(root_raw) };

    for part in parent_parts {
        let part_c = CString::new(part.as_bytes()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in path component")
        })?;
        // SAFETY: `dir_fd` is a valid directory fd and `part_c` is a single component name.
        let mut next_raw = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                part_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_raw < 0 {
            let err = std::io::Error::last_os_error();
            if create_parents && err.kind() == std::io::ErrorKind::NotFound {
                // SAFETY: `dir_fd` is a valid directory fd and `part_c` is a single component name.
                let mk_rc = unsafe { libc::mkdirat(dir_fd.as_raw_fd(), part_c.as_ptr(), 0o777) };
                if mk_rc < 0 {
                    let mk_err = std::io::Error::last_os_error();
                    if mk_err.kind() != std::io::ErrorKind::AlreadyExists {
                        return Err(mk_err);
                    }
                }
                // SAFETY: re-opening the newly created directory with `O_DIRECTORY | O_NOFOLLOW`.
                next_raw = unsafe {
                    libc::openat(
                        dir_fd.as_raw_fd(),
                        part_c.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if next_raw < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            } else {
                return Err(err);
            }
        }
        // SAFETY: `next_raw >= 0` is a freshly opened owned directory descriptor.
        dir_fd = unsafe { OwnedFd::from_raw_fd(next_raw) };
    }

    let file_c = CString::new(file_name.as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in filename"))?;
    // Inspect existing entry without following symlinks so we reject symlinks/dirs and preserve mode.
    // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize before `fstatat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `dir_fd` is a valid directory fd and `file_c` is a valid component name.
    let stat_rc = unsafe {
        libc::fstatat(
            dir_fd.as_raw_fd(),
            file_c.as_ptr(),
            &mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    let existing_mode = if stat_rc == 0 {
        let ftype = st.st_mode & libc::S_IFMT;
        if ftype == libc::S_IFLNK {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "is a symlink",
            ));
        }
        if ftype == libc::S_IFDIR {
            return Err(std::io::Error::from_raw_os_error(libc::EISDIR));
        }
        if ftype != libc::S_IFREG {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        Some(st.st_mode & 0o777)
    } else {
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::NotFound {
            return Err(err);
        }
        None
    };

    let pid = std::process::id();
    let (tmp_c, mut tmp_file) = {
        let mut opened = None;
        for _ in 0..16 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(".entropy-tmp-{pid}-{seq}");
            let tmp_c = CString::new(tmp_name.as_bytes()).expect("ASCII temp filename");
            #[allow(clippy::unnecessary_cast)]
            let create_mode: libc::c_uint = existing_mode.map_or(0o666, |m| m as libc::c_uint);
            // SAFETY: variadic `openat` receives promoted `c_uint` mode matching C ABI on all Unix targets.
            let raw_fd = unsafe {
                libc::openat(
                    dir_fd.as_raw_fd(),
                    tmp_c.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_NOFOLLOW
                        | libc::O_CLOEXEC,
                    create_mode,
                )
            };
            if raw_fd >= 0 {
                // SAFETY: `raw_fd >= 0` is a freshly created owned file descriptor.
                let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
                opened = Some((tmp_c, file));
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(err);
            }
        }
        opened.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to allocate unique temp file",
            )
        })?
    };

    let write_res = tmp_file.write_all(bytes).and_then(|()| {
        if let Some(mode) = existing_mode {
            // SAFETY: `tmp_file` holds a valid open file descriptor.
            let _ = unsafe { libc::fchmod(tmp_file.as_raw_fd(), mode) };
        }
        tmp_file.sync_all()
    });
    if let Err(err) = write_res {
        drop(tmp_file);
        // SAFETY: best-effort cleanup of temp file in `dir_fd`.
        unsafe {
            libc::unlinkat(dir_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
        }
        return Err(err);
    }
    drop(tmp_file);

    // SAFETY: `dir_fd` is a valid directory fd; `tmp_c` and `file_c` are single-component names.
    if unsafe { libc::renameat(dir_fd.as_raw_fd(), tmp_c.as_ptr(), dir_fd.as_raw_fd(), file_c.as_ptr()) }
        < 0
    {
        let err = std::io::Error::last_os_error();
        // SAFETY: best-effort cleanup of temp file after failed rename.
        unsafe {
            libc::unlinkat(dir_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
        }
        return Err(err);
    }
    Ok(())
}

#[cfg(not(unix))]
fn write_file_contained(
    root: &Path,
    target: &Path,
    bytes: &[u8],
    create_parents: bool,
) -> std::io::Result<()> {
    use std::io::Write as _;

    let rel = target.strip_prefix(root).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "target escapes writable root",
        )
    })?;
    let Some(file_name) = target.file_name() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing file name",
        ));
    };
    let canon_root = std::fs::canonicalize(root)?;
    let mut canon_parent = canon_root.clone();
    if let Some(rel_parent) = rel.parent() {
        for comp in rel_parent.components() {
            match comp {
                std::path::Component::Normal(name) => {
                    let next = canon_parent.join(name);
                    match std::fs::symlink_metadata(&next) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() || !meta.is_dir() {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "refusing to traverse symlink or non-directory parent",
                                ));
                            }
                            let canon_next = std::fs::canonicalize(&next)?;
                            if !canon_next.starts_with(&canon_root) {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "target parent escapes writable root",
                                ));
                            }
                            canon_parent = canon_next;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound && create_parents => {
                            match std::fs::create_dir(&next) {
                                Ok(()) => {}
                                Err(ce) if ce.kind() == std::io::ErrorKind::AlreadyExists => {}
                                Err(ce) => return Err(ce),
                            }
                            let meta = std::fs::symlink_metadata(&next)?;
                            if meta.file_type().is_symlink() || !meta.is_dir() {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "refusing to traverse symlink or non-directory parent",
                                ));
                            }
                            let canon_next = std::fs::canonicalize(&next)?;
                            if !canon_next.starts_with(&canon_root) {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "target parent escapes writable root",
                                ));
                            }
                            canon_parent = canon_next;
                        }
                        Err(e) => return Err(e),
                    }
                }
                std::path::Component::CurDir => {}
                _ => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "invalid parent path component",
                    ));
                }
            }
        }
    }
    let final_path = canon_parent.join(file_name);
    // Reject symlink or non-regular targets before writing, and capture existing permissions
    // so read-only Windows files can be atomically replaced without losing attributes.
    let existing_perms = match std::fs::symlink_metadata(&final_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "refusing to overwrite symlink target",
                ));
            }
            if !meta.file_type().is_file() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "refusing to overwrite non-regular file target",
                ));
            }
            Some(meta.permissions())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let mut rand_bytes = [0u8; 8];
    let _ = getrandom::fill(&mut rand_bytes);
    let tmp_name = format!(
        ".entropy-tmp-{}-{}.tmp",
        std::process::id(),
        hex::encode(rand_bytes)
    );
    let tmp_path = canon_parent.join(tmp_name);
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    if let Err(e) = f.write_all(bytes).and_then(|()| f.sync_all()) {
        drop(f);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    drop(f);
    #[cfg(windows)]
    #[allow(clippy::permissions_set_readonly_false)]
    if let Some(perms) = existing_perms.as_ref()
        && perms.readonly()
    {
        let mut writable = perms.clone();
        writable.set_readonly(false);
        let _ = std::fs::set_permissions(&final_path, writable);
    }
    if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
        #[cfg(windows)]
        if let Some(perms) = existing_perms.as_ref()
            && perms.readonly()
        {
            let _ = std::fs::set_permissions(&final_path, perms.clone());
        }
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Some(perms) = existing_perms {
        let _ = std::fs::set_permissions(&final_path, perms);
    }
    Ok(())
}

/// Safely reads an already-contained regular workspace file (from [`walk_files_in_workspace`] or
/// `resolver.resolve`) into a reusable `scratch` buffer using `O_NOFOLLOW | O_NONBLOCK` +
/// regular-file check (preventing leaf symlink TOCTOU escapes and FIFO hangs), capped at
/// `max_bytes`, without repeating `std::fs::canonicalize` per file.
fn read_bounded_contained_file_into(
    path: &Path,
    allowed_roots: &[PathBuf],
    max_bytes: u64,
    scratch: &mut Vec<u8>,
) -> bool {
    use std::io::Read as _;

    scratch.clear();
    if scratch.capacity() > 256 * 1024 {
        scratch.shrink_to(64 * 1024);
    }
    if !allowed_roots.iter().any(|r| path.starts_with(r)) {
        return false;
    }
    let Ok((file, meta)) = crate::fs_util::open_regular_file_nonblocking_with_meta(path, true)
    else {
        return false;
    };
    if meta.len() > max_bytes {
        return false;
    }
    let hint = (meta.len() as usize).min(max_bytes as usize);
    if scratch.capacity() < hint {
        scratch.reserve(hint - scratch.len());
    }
    if file.take(max_bytes + 1).read_to_end(scratch).is_err() {
        scratch.clear();
        return false;
    }
    if (scratch.len() as u64) > max_bytes {
        scratch.clear();
        return false;
    }
    true
}

fn list_dir(resolver: &PathResolver, dir: &Path, byte_budget: usize) -> Result<String, String> {
    let mut entries: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", resolver.show(dir)))?
        .flatten()
        .filter(|e| {
            if resolver.path_rules.hidden_paths.is_empty() {
                return true;
            }
            let entry_path = e.path();
            let ft = e.file_type().ok();
            if ft.as_ref().is_some_and(|t| t.is_dir()) {
                return !resolver.is_hidden_dir(&entry_path);
            }
            if resolver.is_hidden(&entry_path) {
                return false;
            }
            if ft.as_ref().is_some_and(|t| t.is_symlink())
                && let Ok(real) = std::fs::canonicalize(&entry_path)
            {
                if real.is_dir() {
                    if resolver.is_hidden_dir(&real) {
                        return false;
                    }
                } else if resolver.is_hidden(&real) {
                    return false;
                }
            }
            true
        })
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
    let has_outlineable = entries.iter().any(|entry| {
        entry.ends_with('/') || super::outline::supports_outline(Path::new(entry))
    });
    let dir_shown = resolver.show(dir);
    let cap = byte_budget.max(512);
    let mut out = format!("{dir_shown}/ ({total} entries)\n");
    let mut shown_count = 0usize;
    for entry in entries.into_iter().take(MAX_LISTED) {
        let line_len = entry.len() + 1;
        if shown_count > 0 && out.len() + line_len + 48 > cap {
            break;
        }
        out.push_str(&entry);
        out.push('\n');
        shown_count += 1;
    }
    if total > shown_count {
        out.push_str(&format!("({} more not shown)\n", total - shown_count));
    }
    if has_outlineable && out.len() + 120 <= cap {
        out.push_str(&format!(
            "[Tip: use read(path={dir_shown:?}, outline=true) for a recursive module/symbol overview.]\n"
        ));
    }
    Ok(out)
}

fn outline_dir(
    resolver: &PathResolver,
    dir: &Path,
    offset: usize,
    byte_budget: usize,
    cancel: &watch::Receiver<bool>,
) -> Result<String, String> {
    if *cancel.borrow() {
        return Err("outline cancelled".into());
    }
    let allowed_roots: Vec<PathBuf> = resolver.folders.iter().map(|f| f.path.clone()).collect();
    let mut files: Vec<WalkedFile> = walk_files_in_workspace(
        dir,
        None,
        None,
        &allowed_roots,
        Some(&resolver.path_rules),
        Some(cancel.clone()),
    )?
            .filter(|wf| {
                (wf.open_path() == wf.display_path.as_path()
                    || !resolver.is_hidden(wf.open_path()))
                    && super::outline::supports_outline(&wf.display_path)
            })
            .take(MAX_GLOB_SCAN)
            .collect();
    if *cancel.borrow() {
        return Err("outline cancelled".into());
    }
    files.sort_by(|a, b| a.display_path.cmp(&b.display_path));
    let total = files.len();
    let dir_shown = resolver.show(dir);
    if total == 0 {
        return Ok(format!(
            "[{dir_shown}/ — 0 outlineable source files]\n{}",
            list_dir(resolver, dir, byte_budget)?
        ));
    }
    let start_idx = offset.saturating_sub(1);
    let rank_eligible = files.len() <= super::outline::MAX_RANK_FILES;
    let mut preextracted: Vec<(String, super::outline::PreextractedOutlineFile)> = Vec::new();
    if rank_eligible {
        // Stream each readable non-binary source file through a single reusable scratch buffer,
        // extracting only its compact summary and ranking metadata so raw file bytes are never
        // retained across all files simultaneously.
        let mut scratch: Vec<u8> = Vec::with_capacity(64 * 1024);
        for wf in &files {
            if *cancel.borrow() {
                return Err("outline cancelled".into());
            }
            if !read_bounded_contained_file_into(
                wf.open_path(),
                &allowed_roots,
                MAX_READ_FILE,
                &mut scratch,
            ) {
                continue;
            }
            if scratch[..scratch.len().min(8000)].contains(&0) {
                continue;
            }
            let shown = resolver.show(&wf.display_path);
            let text = String::from_utf8_lossy(&scratch);
            let info = super::outline::preextract_for_directory_outline(&wf.display_path, &text, 10);
            preextracted.push((shown, info));
        }
        let rank_refs: Vec<&super::outline::PreextractedOutlineFile> =
            preextracted.iter().map(|(_, info)| info).collect();
        let (order, _refs) = super::outline::rank_preextracted_files(&rank_refs);
        let mut reordered = Vec::with_capacity(preextracted.len());
        let mut slots: Vec<Option<(String, super::outline::PreextractedOutlineFile)>> =
            preextracted.into_iter().map(Some).collect();
        for idx in order {
            if let Some(item) = slots[idx].take() {
                reordered.push(item);
            }
        }
        preextracted = reordered;
    }

    let effective_total = if rank_eligible {
        preextracted.len()
    } else {
        total
    };
    if effective_total == 0 {
        return Ok(format!(
            "[{dir_shown}/ — 0 outlineable source files]\n{}",
            list_dir(resolver, dir, byte_budget)?
        ));
    }
    if start_idx >= effective_total {
        return Err(format!(
            "{dir_shown}/ has only {effective_total} outlineable source files"
        ));
    }

    let cap = byte_budget.max(1024);
    let mut out = if start_idx > 0 {
        format!(
            "[{dir_shown}/ — {effective_total} source files (directory outline, starting at file {})]\n",
            start_idx + 1
        )
    } else {
        format!("[{dir_shown}/ — {effective_total} source files (directory outline)]\n")
    };
    let mut shown_files = 0usize;
    if rank_eligible {
        for (idx, (shown, info)) in preextracted.iter().enumerate().skip(start_idx) {
            if *cancel.borrow() {
                return Err("outline cancelled".into());
            }
            let mut entry = format!("{shown} ({}L)\n", info.line_count);
            if let Some(summary) = &info.summary {
                entry.push_str(summary);
            }
            if shown_files > 0 && out.len() + entry.len() + 96 > cap {
                let next = idx + 1;
                let remaining = preextracted.len().saturating_sub(idx);
                out.push_str(&format!(
                    "… ({remaining} more file(s) omitted — call read(path={dir_shown:?}, outline=true, offset={next}) or narrow to a subdirectory)\n"
                ));
                return Ok(out);
            }
            out.push_str(&entry);
            shown_files += 1;
        }
    } else {
        let mut scratch: Vec<u8> = Vec::new();
        for (idx, wf) in files.iter().enumerate().skip(start_idx) {
            if *cancel.borrow() {
                return Err("outline cancelled".into());
            }
            let shown = resolver.show(&wf.display_path);
            if !read_bounded_contained_file_into(
                wf.open_path(),
                &allowed_roots,
                MAX_READ_FILE,
                &mut scratch,
            ) {
                continue;
            }
            if scratch[..scratch.len().min(8000)].contains(&0) {
                continue;
            }
            let text = String::from_utf8_lossy(&scratch);
            let line_count = text.lines().count();
            let mut entry = format!("{shown} ({line_count}L)\n");
            if let Some(summary) =
                super::outline::compact_file_summary(&wf.display_path, &text, 10)
            {
                entry.push_str(&summary);
            }
            if shown_files > 0 && out.len() + entry.len() + 96 > cap {
                let next = idx + 1;
                let remaining = total.saturating_sub(idx);
                out.push_str(&format!(
                    "… ({remaining} more file(s) omitted — call read(path={dir_shown:?}, outline=true, offset={next}) or narrow to a subdirectory)\n"
                ));
                return Ok(out);
            }
            out.push_str(&entry);
            shown_files += 1;
        }
    }
    Ok(out)
}

fn split_glob_patterns(raw: &str) -> Vec<&str> {
    // Split top-level commas (outside `{a,b}` brace groups) so models passing `"*.rs,*.toml"`
    // work intuitively without breaking `"*.{ts,tsx}"`.
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in raw.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let p = raw[start..idx].trim();
                if !p.is_empty() {
                    parts.push(p);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = raw[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

struct WalkedFile {
    display_path: PathBuf,
    /// Verified canonical path when `display_path` is a leaf symlink; `None` for regular files
    /// already walked with `follow_links(false)` under a canonical workspace root.
    open_path: Option<PathBuf>,
}

impl WalkedFile {
    fn open_path(&self) -> &Path {
        self.open_path.as_deref().unwrap_or(&self.display_path)
    }
}

fn walk_files_in_workspace(
    root: &Path,
    include: Option<&str>,
    exclude: Option<&str>,
    allowed_roots: &[PathBuf],
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
    cancel: Option<watch::Receiver<bool>>,
) -> Result<impl Iterator<Item = WalkedFile>, String> {
    let ws_root = allowed_roots.first().cloned().unwrap_or_else(|| root.to_path_buf());
    // Build the include/exclude glob matchers separately instead of passing them to
    // `builder.overrides(...)`: in the `ignore` crate, positive `OverrideBuilder` rules take
    // precedence over `.gitignore` and would otherwise un-ignore `target/`, `node_modules/`, etc.
    let include_matcher = match include.map(str::trim).filter(|s| !s.is_empty()) {
        Some(pattern) => {
            let mut overrides = ignore::overrides::OverrideBuilder::new(root);
            for pat in split_glob_patterns(pattern) {
                overrides
                    .add(pat)
                    .map_err(|e| format!("bad pattern {pat}: {e}"))?;
            }
            Some(overrides.build().map_err(|e| e.to_string())?)
        }
        None => None,
    };
    let exclude_matcher = match exclude.map(str::trim).filter(|s| !s.is_empty()) {
        Some(pattern) => {
            let mut overrides = ignore::overrides::OverrideBuilder::new(root);
            for raw_pat in split_glob_patterns(pattern) {
                // Strip accidental leading `!` on exclude patterns so `exclude: "!*.test.ts"`
                // still registers as a positive match inside the exclude matcher.
                let pat = raw_pat.strip_prefix('!').unwrap_or(raw_pat).trim();
                if !pat.is_empty() {
                    overrides
                        .add(pat)
                        .map_err(|e| format!("bad exclude pattern {raw_pat}: {e}"))?;
                }
            }
            Some(overrides.build().map_err(|e| e.to_string())?)
        }
        None => None,
    };
    let root_for_filter = root.to_path_buf();
    let ws_root_for_filter = ws_root.clone();
    let hidden_rules_for_filter = path_rules
        .filter(|r| !r.hidden_paths.is_empty())
        .cloned();
    let allowed_roots_for_filter = allowed_roots.to_vec();
    let mut builder = ignore::WalkBuilder::new(root);
    builder
        .hidden(false)
        .require_git(false)
        .sort_by_file_name(|a, b| a.cmp(b))
        .filter_entry(move |e| {
            if e.depth() == 0 {
                return true;
            }
            if let Some(name) = e.file_name().to_str()
                && matches!(
                    name,
                    ".git" | "node_modules" | "target" | ".venv" | "venv" | "__pycache__" | "DerivedData" | ".build" | ".next"
                )
            {
                return false;
            }
            if let Some(rules) = &hidden_rules_for_filter {
                let is_dir = e.file_type().is_some_and(|ft| ft.is_dir());
                let pruned = if is_dir {
                    rules.is_hidden_dir(e.path(), &allowed_roots_for_filter)
                } else {
                    rules.is_hidden(e.path(), &allowed_roots_for_filter)
                };
                if pruned {
                    return false;
                }
            }
            if let Some(m) = &exclude_matcher {
                let is_dir = e.file_type().is_some_and(|ft| ft.is_dir());
                let path = e.path();
                let rel = path.strip_prefix(&root_for_filter).unwrap_or(path);
                let ws_rel = path.strip_prefix(&ws_root_for_filter).ok();
                if m.matched(rel, is_dir).is_whitelist()
                    || ws_rel
                        .is_some_and(|wr| wr != rel && m.matched(wr, is_dir).is_whitelist())
                {
                    return false;
                }
            }
            true
        });
    let root_owned = root.to_path_buf();
    let allowed = allowed_roots.to_vec();
    let mut visited = 0usize;
    Ok(builder
        .build()
        .flatten()
        .take_while(move |_| {
            visited += 1;
            if visited.is_multiple_of(256)
                && let Some(rx) = &cancel
                && *rx.borrow()
            {
                return false;
            }
            true
        })
        .filter_map(move |e| {
            let ft = e.file_type()?;
            if ft.is_file() {
                return Some(WalkedFile {
                    display_path: e.into_path(),
                    open_path: None,
                });
            }
            if ft.is_symlink() {
                let p = e.into_path();
                if let Ok(canon) = std::fs::canonicalize(&p)
                    && canon.is_file()
                    && allowed.iter().any(|r| canon.starts_with(r))
                {
                    return Some(WalkedFile {
                        display_path: p,
                        open_path: Some(canon),
                    });
                }
            }
            None
        })
        .filter(move |wf| {
            let path = &wf.display_path;
            if let Some(m) = &include_matcher {
                let rel = path.strip_prefix(&root_owned).unwrap_or(path);
                let ws_rel = path.strip_prefix(&ws_root).ok();
                let matches_rel = m.matched(rel, false).is_whitelist();
                let matches_ws =
                    ws_rel.is_some_and(|wr| wr != rel && m.matched(wr, false).is_whitelist());
                if !matches_rel && !matches_ws {
                    return false;
                }
            }
            true
        }))
}

async fn exec_post_edit_cmd(
    runner: &dyn CommandRunner,
    cmd: &str,
    timeout: Duration,
    cancel: watch::Receiver<bool>,
) -> Option<String> {
    let result = runner.run(cmd, timeout, cancel.clone()).await;
    if *cancel.borrow() {
        return None;
    }
    match result {
        Ok(out) => {
            if out.exit_summary == "exit code 0" {
                None
            } else {
                let cleaned = super::compact_output::compact_command_output(&out.output);
                let tail = tail_diagnostic(&cleaned, POST_EDIT_TAIL_LINES, POST_EDIT_TAIL_CHARS);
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
    crate::fs_util::resolve_real_path(path)
}

#[cfg(test)]
mod workspace_unit_tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;

    #[cfg(unix)]
    #[test]
    fn write_file_contained_rejects_fifo_and_masks_special_mode_bits() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::PermissionsExt as _;

        let dir = std::env::temp_dir().join(format!(
            "entropy-wfc-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let canon_dir = std::fs::canonicalize(&dir).unwrap();

        // 1. FIFO target must be rejected with InvalidInput ("not a regular file").
        let fifo = canon_dir.join("pipe.fifo");
        let fifo_c = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: valid NUL-terminated path and mode for mkfifo.
        let rc = unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
        let err = write_file_contained(&canon_dir, &fifo, b"nope", false).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(
            err.to_string().contains("not a regular file"),
            "unexpected error: {err}"
        );

        // 2. Preserved permissions keep 0o777 bits (e.g. 0o755) while stripping special bits
        //    (setuid/setgid/sticky) so 0o1755 or 0o4755 never copies special bits to the replacement.
        let target = canon_dir.join("script.sh");
        std::fs::write(&target, b"#!/bin/sh\necho old\n").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o1755)).unwrap();
        write_file_contained(&canon_dir, &target, b"#!/bin/sh\necho new\n", false).unwrap();
        let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o755, "expected 0o755 without sticky/setuid/setgid, got {mode:#o}");
        assert_eq!(std::fs::read(&target).unwrap(), b"#!/bin/sh\necho new\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn apply_lsp_workspace_edit_rolls_back_earlier_files_on_write_failure() {
        struct FailSecondWriteHostFs {
            fail_path: PathBuf,
            written: Mutex<HashMap<PathBuf, String>>,
        }

        impl HostFileSystem for FailSecondWriteHostFs {
            fn read_text_file(
                &self,
                _path: &Path,
            ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
                Box::pin(async { Ok(None) })
            }

            fn write_text_file(
                &self,
                path: &Path,
                content: &str,
            ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
                let path = path.to_path_buf();
                let content = content.to_string();
                Box::pin(async move {
                    if path == self.fail_path {
                        return Err("simulated disk full".into());
                    }
                    std::fs::write(&path, &content).map_err(|e| e.to_string())?;
                    self.written
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(path, content);
                    Ok(true)
                })
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "entropy-lsp-rb-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let canon_dir = std::fs::canonicalize(&dir).unwrap();

        let file_a = canon_dir.join("a.rs");
        let file_b = canon_dir.join("b.rs");
        std::fs::write(&file_a, "fn foo() {}\n").unwrap();
        std::fs::write(&file_b, "fn call() { foo(); }\n").unwrap();

        let host_fs = Arc::new(FailSecondWriteHostFs {
            fail_path: file_b.clone(),
            written: Mutex::new(HashMap::new()),
        });
        let tracker = Arc::new(FileReadTracker::new());
        tracker.record(&file_a, b"fn foo() {}\n");

        let ws = Workspace::new(
            &[WorkspaceFolder {
                path: canon_dir.clone(),
                writable: true,
            }],
            None,
            true,
        )
        .unwrap()
        .with_host_fs(host_fs)
        .with_read_tracker(Arc::clone(&tracker));

        let ws_edit = crate::lsp::LspWorkspaceEdit::new(vec![
                (
                    file_a.clone(),
                    vec![crate::lsp::LspTextEdit {
                        start_line: 0,
                        start_char: 3,
                        end_line: 0,
                        end_char: 6,
                        new_text: "bar".into(),
                    }],
                ),
                (
                    file_b.clone(),
                    vec![crate::lsp::LspTextEdit {
                        start_line: 0,
                        start_char: 12,
                        end_line: 0,
                        end_char: 15,
                        new_text: "bar".into(),
                    }],
                ),
            ]);

        let (_tx, rx) = watch::channel(false);
        let err = ws
            .apply_lsp_workspace_edit("rename", &ws_edit, 4096, true, rx)
            .await
            .unwrap_err();
        assert!(err.contains("simulated disk full"), "{err}");
        assert!(err.contains("rolled back 1 previously written file"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&file_a).unwrap(),
            "fn foo() {}\n",
            "first file must be rolled back to its original content"
        );
        assert!(
            tracker.is_fresh(&file_a, b"fn foo() {}\n"),
            "read_tracker stamp must be restored to pre-edit content after rollback"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn register_bg_git_snapshot_evicts_true_oldest_entry() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-bg-evict-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ws = Workspace::new(
            &[WorkspaceFolder {
                path: dir.clone(),
                writable: true,
            }],
            None,
            true,
        )
        .unwrap();

        let mk_snap = || GitBashSnapshot {
            git_root: dir.clone(),
            canon_workspace: dir.clone(),
            snapshot_started_at: std::time::SystemTime::now(),
            pre_dirty: HashSet::new(),
            pre_untracked: HashSet::new(),
            pre_file_bytes: HashMap::new(),
            total_pre_bytes: 0,
        };

        for i in 0..18 {
            let ckpt = Arc::new(CheckpointRecorder::new(i, "bg"));
            ws.register_bg_git_snapshot(format!("bg-{i}"), mk_snap(), ckpt);
        }

        let map = ws.bg_git_snapshots.lock().unwrap();
        assert_eq!(map.len(), 16);
        assert!(!map.contains_key("bg-0"), "oldest entry bg-0 must be evicted");
        assert!(!map.contains_key("bg-1"), "second-oldest entry bg-1 must be evicted");
        for i in 2..18 {
            assert!(map.contains_key(&format!("bg-{i}")), "bg-{i} should remain");
        }
        drop(map);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn bg_list_and_unknown_id_do_not_mask_external_edits_and_file_glob_does_not_prune_dir() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-bg-refresh-walk-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("app.local/src")).unwrap();
        let tracked = dir.join("tracked.txt");
        std::fs::write(&tracked, "original\n").unwrap();
        std::fs::write(dir.join("app.local/src/lib.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(dir.join("notes.local"), "secret\n").unwrap();

        let runner: Arc<dyn CommandRunner> = Arc::new(crate::LocalShellRunner::new(&dir));
        let ws = Workspace::new(
            &[WorkspaceFolder {
                path: dir.clone(),
                writable: true,
            }],
            Some(runner),
            true,
        )
        .unwrap()
        .with_path_rules(crate::path_rules::PathBoundaryRules::new(
            vec!["*.local".into()],
            vec![],
        ));

        let (_tx, rx) = watch::channel(false);
        // 1. Read tracked file, modify it externally, then run `bg="list"` and `bg="output:bg_999"`.
        let _ = ws.run("read", r#"{"path":"tracked.txt"}"#, rx.clone()).await;
        std::fs::write(&tracked, "externally edited\n").unwrap();
        let _ = ws.run("bash", r#"{"bg":"list"}"#, rx.clone()).await;
        let _ = ws.run("bash", r#"{"bg":"output:bg_999"}"#, rx.clone()).await;
        let edit_out = ws
            .run(
                "edit",
                r#"{"path":"tracked.txt","old_text":"original","new_text":"clobber"}"#,
                rx.clone(),
            )
            .await;
        assert!(
            edit_out.contains("modified on disk") || edit_out.contains("changed on disk") || edit_out.contains("Error:"),
            "bg=\"list\"/unknown-id must not clear stale-file detection: {edit_out}"
        );

        // 2. Non-directory file glob `*.local` must hide `notes.local` without pruning `app.local/src/lib.rs`.
        let glob_out = ws.run("glob", r#"{"pattern":"**/*.rs"}"#, rx).await;
        assert!(
            glob_out.contains("app.local/src/lib.rs"),
            "file glob *.local must not prune directory app.local/: {glob_out}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn allowed_read_files_respects_hidden_paths_for_workspace_and_symlinks() {
        let base = std::env::temp_dir().join(format!(
            "entropy-allowed-read-hidden-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ws_dir = base.join("ws");
        let ext_dir = base.join("ext");
        let skill_dir = ws_dir.join(".claude").join("skills").join("demo");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::create_dir_all(&ext_dir).unwrap();
        let local_skill = skill_dir.join("SKILL.md");
        let ext_skill = ext_dir.join("SKILL.md");
        std::fs::write(&local_skill, "LOCAL_SKILL_SECRET\n").unwrap();
        std::fs::write(&ext_skill, "GLOBAL_SKILL_OK\n").unwrap();

        #[cfg(unix)]
        let hidden_symlink = {
            let link = ws_dir.join(".claude").join("linked-skill.md");
            std::os::unix::fs::symlink(&ext_skill, &link).unwrap();
            link
        };

        let ws = Workspace::new(
            &[WorkspaceFolder {
                path: ws_dir.clone(),
                writable: true,
            }],
            None,
            true,
        )
        .unwrap()
        .with_path_rules(crate::path_rules::PathBoundaryRules::new(
            vec![".claude/**".into()],
            vec![],
        ))
        .with_allowed_read_files([local_skill.clone(), ext_skill.clone()]);

        let (tx, _rx) = watch::channel(false);
        // Workspace-local file in `allowed_read_files` must still respect `hidden_paths`.
        let local_res = ws
            .run(
                "read",
                &serde_json::json!({"path": ".claude/skills/demo/SKILL.md"}).to_string(),
                tx.subscribe(),
            )
            .await;
        assert!(
            local_res.contains("hidden path rule") && !local_res.contains("LOCAL_SKILL_SECRET"),
            "workspace-local allowlisted file must obey hidden_paths: {local_res}"
        );

        // External file remains readable via its external path.
        let ext_res = ws
            .run(
                "read",
                &serde_json::json!({"path": ext_skill.to_string_lossy()}).to_string(),
                tx.subscribe(),
            )
            .await;
        assert!(
            ext_res.contains("GLOBAL_SKILL_OK"),
            "external allowlisted file should be readable directly: {ext_res}"
        );

        // Accessing the external allowlisted file via a symlink inside a hidden dir must be refused.
        #[cfg(unix)]
        {
            let _ = hidden_symlink;
            let sym_res = ws
                .run(
                    "read",
                    &serde_json::json!({"path": ".claude/linked-skill.md"}).to_string(),
                    tx.subscribe(),
                )
                .await;
            assert!(
                sym_res.contains("hidden path rule") && !sym_res.contains("GLOBAL_SKILL_OK"),
                "symlink inside hidden_paths pointing to allowed_read_files must be refused: {sym_res}"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_bounded_child_stdout_handles_success_nonzero_and_oversized() {
        let spawn = |script: &str| {
            let mut cmd = tokio::process::Command::new("sh");
            cmd.args(["-c", script])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .process_group(0);
            cmd.spawn().unwrap()
        };

        let ok = read_bounded_child_stdout(spawn("printf ok"), 1024, Duration::from_secs(5)).await;
        assert_eq!(ok.as_deref(), Some(b"ok".as_slice()));

        let nonzero =
            read_bounded_child_stdout(spawn("printf err; exit 1"), 1024, Duration::from_secs(5))
                .await;
        assert!(nonzero.is_none());

        let oversized =
            read_bounded_child_stdout(spawn("printf 0123456789"), 4, Duration::from_secs(5)).await;
        assert!(oversized.is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_bash_records_undo_checkpoint_on_exit_without_followup_bash_call() {
        let base = std::env::temp_dir().join(format!(
            "entropy-bg-ckpt-exit-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(&base)
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .output()
                .expect("git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init", "-q"]);
        let target = base.join("tracked.txt");
        std::fs::write(&target, "original\n").unwrap();
        git(&["add", "tracked.txt"]);
        git(&["commit", "-q", "-m", "init"]);

        let ckpt = Arc::new(CheckpointRecorder::new(0, "bg edit"));
        let runner: Arc<dyn CommandRunner> = Arc::new(crate::LocalShellRunner::new(&base));
        let ws = Workspace::new(
            &[WorkspaceFolder {
                path: base.clone(),
                writable: true,
            }],
            Some(runner),
            true,
        )
        .unwrap()
        .with_checkpoint(Arc::clone(&ckpt));
        let (_tx, rx) = watch::channel(false);

        let res = ws
            .run(
                "bash",
                &serde_json::json!({
                    "command": "sleep 0.3 && printf 'mutated\\n' > tracked.txt",
                    "background": true
                })
                .to_string(),
                rx,
            )
            .await;
        assert!(res.contains("bg_"), "expected background job id: {res}");

        // Wait for the background job to finish WITHOUT issuing any follow-up `bash` tool call.
        let mut exit_rx = ws
            .background_processes
            .subscribe_exit("bg_1")
            .expect("bg_1 exit watch");
        tokio::time::timeout(Duration::from_secs(5), exit_rx.wait_for(|&done| done))
            .await
            .expect("background job timed out")
            .expect("exit watch closed");
        assert!(ws.background_processes.is_finished("bg_1"));

        // Flush finished background snapshots (as `run_turn` does before turn end).
        ws.flush_finished_bg_git_snapshots().await;
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "mutated\n");

        let finished = ckpt
            .take_finish()
            .expect("background bash edit must be recorded in checkpoint without follow-up bash call");
        finished.restore().unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");

        let _ = std::fs::remove_dir_all(&base);
    }
}

