use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::path_resolver::read_bounded_file_bytes_with_meta_opt;
use super::super::clip_inline;
use super::{
    CLOBBER_GUARD_MIN_BYTES, CLOBBER_GUARD_MIN_LINES, DEDUP_MIN_BYTES, DEDUP_MIN_LINES,
    DEFAULT_READ_DEDUP_WINDOW, MAX_TRACKED_RANGES_PER_FILE,
};

/// Lightweight content fingerprint for detecting external modifications between `read` and `edit`/`write`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FileStamp {
    len: usize,
    hash: u64,
}

impl FileStamp {
    pub(super) fn of(bytes: &[u8]) -> Self {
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
    pub(super) loaded_instruction_dirs: Mutex<HashSet<PathBuf>>,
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
    pub(super) fn record_read_range(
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
    pub(super) fn check_duplicate_read(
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
