"""C4-rust-wal-compaction: Tight-24k-ctx multi-invariant WAL storage engine task (Rust)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "Long-horizon 6-invariant WAL engine under tight 24k ctx (Rust, hidden grading)",
    "writable": True,
    "context_window_override": 24576,
    "min_max_steps": 45,
    "prompt": (
        "This Rust crate (`miniwal`) is a skeletal write-ahead log (WAL) key-value store. "
        "Implement and wire all six storage invariants cleanly across its modules (`cargo test`):\n"
        "1. **CRC32 framing (`crc.rs` + `record.rs`)**: Encode each record as "
        "`[crc32: u32 LE][op: u8 (1=Put, 2=Delete)][key_len: u32 LE][val_len: u32 LE][key bytes][val bytes]`, "
        "where `crc32` is standard IEEE CRC32 (`0xEDB88320`) over `[op..end_of_val]`. "
        "`decode_next(bytes)` must distinguish `DecodeStatus::Ok(record, consumed)`, "
        "`DecodeStatus::Truncated` (partial header or payload), and `DecodeStatus::Corrupt` (invalid op or CRC mismatch).\n"
        "2. **Crash recovery (`segment.rs` + `engine.rs`)**: On `WalEngine::open(dir, max_segment_bytes)`, "
        "replay segments in ascending segment ID order (`000001.wal`, `000002.wal`, ...). If a segment ends with "
        "a truncated or corrupt tail frame, recover all valid prefix records and truncate that segment file to the "
        "last valid byte offset so future appends stay valid.\n"
        "3. **Persistent tombstones (`engine.rs` + `index.rs`)**: `delete(key)` writes a Delete record (op=2, empty val), "
        "removes the key from live reads, persists across reopen, and NEVER resurrects older `put` values from earlier segments.\n"
        "4. **Automatic segment rotation (`engine.rs`)**: When appending a record to the active segment would exceed "
        "`max_segment_bytes` (and the active segment is non-empty), rotate to `active_id + 1` before writing.\n"
        "5. **Compaction (`compactor.rs` + `engine.rs`)**: `WalEngine::compact()` rewrites all closed (non-active) "
        "segments (or all segments if `include_active` is handled safely, keeping reads identical) so overwritten values "
        "and obsolete tombstones are dropped and disk bytes are reclaimed without losing any live key or resurrecting "
        "any deleted key (including keys deleted in the active segment!).\n"
        "6. **Accurate stats (`stats.rs` + `engine.rs`)**: `engine.stats()` must accurately report `live_keys`, "
        "`dead_records`, `segment_count`, and `total_bytes` (and `compact()` returns `reclaimed_bytes`).\n\n"
        "Ensure `cargo test` passes and summarize your implementation."
    ),
}

FILES: dict[str, str] = {
    "Cargo.toml": """[package]
name = "miniwal"
version = "0.1.0"
edition = "2021"
""",
    "src/lib.rs": """pub mod compactor;
pub mod crc;
pub mod engine;
pub mod index;
pub mod record;
pub mod segment;
pub mod stats;

pub use engine::WalEngine;
pub use record::{DecodeStatus, Record, RecordOp};
pub use stats::{CompactionReport, WalStats};
""",
    "src/crc.rs": """/// Standard IEEE 802.3 CRC32 (`0xEDB88320` reversed polynomial).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    // TODO: implement IEEE CRC32.
    let mut sum: u32 = 0;
    for &b in data {
        sum = sum.wrapping_add(u32::from(b));
    }
    sum
}
""",
    "src/record.rs": """use crate::crc::crc32_ieee;

pub const HEADER_LEN: usize = 4 + 1 + 4 + 4; // crc32 + op + key_len + val_len

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordOp {
    Put = 1,
    Delete = 2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub op: RecordOp,
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeStatus {
    Ok(Record, usize),
    Truncated,
    Corrupt,
}

impl Record {
    pub fn put(key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>) -> Self {
        Self {
            op: RecordOp::Put,
            key: key.into(),
            value: value.into(),
        }
    }

    pub fn delete(key: impl Into<Vec<u8>>) -> Self {
        Self {
            op: RecordOp::Delete,
            key: key.into(),
            value: Vec::new(),
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(1 + 4 + 4 + self.key.len() + self.value.len());
        body.push(self.op as u8);
        body.extend_from_slice(&(self.key.len() as u32).to_le_bytes());
        body.extend_from_slice(&(self.value.len() as u32).to_le_bytes());
        body.extend_from_slice(&self.key);
        body.extend_from_slice(&self.value);
        let crc = crc32_ieee(&body);
        let mut out = Vec::with_capacity(4 + body.len());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&body);
        out
    }
}

pub fn decode_next(buf: &[u8]) -> DecodeStatus {
    if buf.len() < HEADER_LEN {
        return DecodeStatus::Truncated;
    }
    let stored_crc = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let op = match buf[4] {
        1 => RecordOp::Put,
        2 => RecordOp::Delete,
        _ => return DecodeStatus::Corrupt,
    };
    let key_len = u32::from_le_bytes([buf[5], buf[6], buf[7], buf[8]]) as usize;
    let val_len = u32::from_le_bytes([buf[9], buf[10], buf[11], buf[12]]) as usize;
    let total = match HEADER_LEN.checked_add(key_len).and_then(|n| n.checked_add(val_len)) {
        Some(n) => n,
        None => return DecodeStatus::Corrupt,
    };
    if buf.len() < total {
        return DecodeStatus::Truncated;
    }
    let calc_crc = crc32_ieee(&buf[4..total]);
    if calc_crc != stored_crc {
        return DecodeStatus::Corrupt;
    }
    let key = buf[HEADER_LEN..HEADER_LEN + key_len].to_vec();
    let value = buf[HEADER_LEN + key_len..total].to_vec();
    DecodeStatus::Ok(Record { op, key, value }, total)
}
""",
    "src/segment.rs": """use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::record::{DecodeStatus, Record, decode_next};

pub fn segment_filename(id: u64) -> String {
    format!("{id:06}.wal")
}

pub fn parse_segment_id(name: &str) -> Option<u64> {
    let stem = name.strip_suffix(".wal")?;
    if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    stem.parse().ok()
}

pub fn list_segment_ids(dir: &Path) -> io::Result<Vec<u64>> {
    let mut ids = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if let Some(name) = entry.file_name().to_str() {
            if let Some(id) = parse_segment_id(name) {
                ids.push(id);
            }
        }
    }
    ids.sort_unstable();
    Ok(ids)
}

pub fn segment_path(dir: &Path, id: u64) -> PathBuf {
    dir.join(segment_filename(id))
}

/// Reads all valid prefix records from `path`, returning `(records, valid_byte_len, had_bad_tail)`.
pub fn read_segment_records(path: &Path) -> io::Result<(Vec<Record>, u64, bool)> {
    let bytes = fs::read(path)?;
    let mut records = Vec::new();
    let mut offset = 0usize;
    let mut had_bad_tail = false;
    while offset < bytes.len() {
        match decode_next(&bytes[offset..]) {
            DecodeStatus::Ok(rec, consumed) => {
                records.push(rec);
                offset += consumed;
            }
            DecodeStatus::Truncated | DecodeStatus::Corrupt => {
                had_bad_tail = true;
                break;
            }
        }
    }
    Ok((records, offset as u64, had_bad_tail))
}

pub fn truncate_segment(path: &Path, valid_len: u64) -> io::Result<()> {
    let f = OpenOptions::new().write(true).open(path)?;
    f.set_len(valid_len)?;
    f.sync_data()?;
    Ok(())
}

pub fn append_record(path: &Path, record: &Record) -> io::Result<u64> {
    let encoded = record.encode();
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(&encoded)?;
    f.sync_data()?;
    Ok(encoded.len() as u64)
}

pub fn write_segment_atomic(dir: &Path, id: u64, records: &[Record]) -> io::Result<u64> {
    let tmp = dir.join(format!("{id:06}.wal.tmp"));
    let final_path = segment_path(dir, id);
    let mut bytes = Vec::new();
    for rec in records {
        bytes.extend_from_slice(&rec.encode());
    }
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, &final_path)?;
    Ok(bytes.len() as u64)
}
""",
    "src/index.rs": """use std::collections::BTreeMap;

/// In-memory key-value map tracking live values and total record counts.
#[derive(Debug, Default, Clone)]
pub struct MemIndex {
    live: BTreeMap<Vec<u8>, Vec<u8>>,
    total_records: u64,
}

impl MemIndex {
    pub fn apply_put(&mut self, key: Vec<u8>, value: Vec<u8>) {
        self.live.insert(key, value);
        self.total_records += 1;
    }

    pub fn apply_delete(&mut self, key: &[u8]) {
        self.live.remove(key);
        self.total_records += 1;
    }

    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.live.get(key).map(Vec::as_slice)
    }

    pub fn live_keys(&self) -> usize {
        self.live.len()
    }

    pub fn dead_records(&self) -> u64 {
        self.total_records.saturating_sub(self.live.len() as u64)
    }

    pub fn set_total_records(&mut self, total: u64) {
        self.total_records = total;
    }

    pub fn entries(&self) -> impl Iterator<Item = (&[u8], &[u8])> {
        self.live.iter().map(|(k, v)| (k.as_slice(), v.as_slice()))
    }
}
""",
    "src/stats.rs": """#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WalStats {
    pub live_keys: usize,
    pub dead_records: u64,
    pub segment_count: usize,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionReport {
    pub segments_removed: usize,
    pub records_written: usize,
    pub reclaimed_bytes: u64,
}
""",
    "src/compactor.rs": """use std::io;
use std::path::Path;

use crate::stats::CompactionReport;

/// TODO: Implement segment compaction that removes overwritten values and obsolete tombstones
/// across closed segments (or full store cleanly) while preserving live keys and active tombstones.
pub fn compact_segments(
    _dir: &Path,
    _segment_ids: &[u64],
    _active_id: u64,
) -> io::Result<(Vec<u64>, CompactionReport)> {
    Ok((_segment_ids.to_vec(), CompactionReport::default()))
}
""",
    "src/engine.rs": """use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::compactor::compact_segments;
use crate::index::MemIndex;
use crate::record::{Record, RecordOp};
use crate::segment::{
    append_record, list_segment_ids, read_segment_records, segment_path, truncate_segment,
};
use crate::stats::{CompactionReport, WalStats};

pub struct WalEngine {
    dir: PathBuf,
    max_segment_bytes: u64,
    segment_ids: Vec<u64>,
    active_id: u64,
    active_bytes: u64,
    index: MemIndex,
}

impl WalEngine {
    pub fn open(dir: impl AsRef<Path>, max_segment_bytes: u64) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let mut segment_ids = list_segment_ids(&dir)?;
        if segment_ids.is_empty() {
            let p = segment_path(&dir, 1);
            fs::File::create(&p)?;
            segment_ids.push(1);
        }

        let mut index = MemIndex::default();
        let mut active_bytes = 0u64;
        for &id in &segment_ids {
            let p = segment_path(&dir, id);
            let (records, valid_len, _had_bad_tail) = read_segment_records(&p)?;
            // TODO: truncate bad tail on disk so future appends don't sit after corrupt bytes!
            for rec in records {
                match rec.op {
                    RecordOp::Put => index.apply_put(rec.key, rec.value),
                    RecordOp::Delete => index.apply_delete(&rec.key),
                }
            }
            active_bytes = valid_len;
        }
        let active_id = *segment_ids.last().unwrap();
        Ok(Self {
            dir,
            max_segment_bytes: max_segment_bytes.max(64),
            segment_ids,
            active_id,
            active_bytes,
            index,
        })
    }

    pub fn put(&mut self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) -> io::Result<()> {
        let rec = Record::put(key.as_ref(), value.as_ref());
        // TODO: rotate segment when `active_bytes > 0 && active_bytes + encoded_len > max_segment_bytes`.
        let written = append_record(&segment_path(&self.dir, self.active_id), &rec)?;
        self.active_bytes += written;
        self.index.apply_put(rec.key, rec.value);
        Ok(())
    }

    pub fn delete(&mut self, key: impl AsRef<[u8]>) -> io::Result<()> {
        let rec = Record::delete(key.as_ref());
        // TODO: rotate segment when needed before writing tombstone.
        let written = append_record(&segment_path(&self.dir, self.active_id), &rec)?;
        self.active_bytes += written;
        self.index.apply_delete(&rec.key);
        Ok(())
    }

    pub fn get(&self, key: impl AsRef<[u8]>) -> Option<&[u8]> {
        self.index.get(key.as_ref())
    }

    pub fn compact(&mut self) -> io::Result<CompactionReport> {
        let (new_ids, report) = compact_segments(&self.dir, &self.segment_ids, self.active_id)?;
        self.segment_ids = new_ids;
        Ok(report)
    }

    pub fn stats(&self) -> WalStats {
        let mut total_bytes = 0u64;
        for &id in &self.segment_ids {
            if let Ok(meta) = fs::metadata(segment_path(&self.dir, id)) {
                total_bytes += meta.len();
            }
        }
        WalStats {
            live_keys: self.index.live_keys(),
            dead_records: self.index.dead_records(),
            segment_count: self.segment_ids.len(),
            total_bytes,
        }
    }
}
""",
    "tests/smoke.rs": """use miniwal::WalEngine;

#[test]
fn basic_put_get_delete_reopen() {
    let dir = std::env::temp_dir().join(format!("miniwal-smoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    {
        let mut eng = WalEngine::open(&dir, 4096).unwrap();
        eng.put(b"k1", b"v1").unwrap();
        eng.put(b"k2", b"v2").unwrap();
        assert_eq!(eng.get(b"k1"), Some(b"v1".as_slice()));
        eng.delete(b"k1").unwrap();
        assert_eq!(eng.get(b"k1"), None);
    }
    {
        let eng = WalEngine::open(&dir, 4096).unwrap();
        assert_eq!(eng.get(b"k1"), None);
        assert_eq!(eng.get(b"k2"), Some(b"v2".as_slice()));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
""",
}

HIDDEN_GRADING_TEST = """use std::io::Write as _;
use miniwal::crc::crc32_ieee;
use miniwal::record::{DecodeStatus, Record, decode_next};
use miniwal::segment::segment_path;
use miniwal::WalEngine;

#[test]
fn hidden_crc32_matches_ieee_standard_check_vector() {
    // Standard IEEE 802.3 CRC32 check value for "123456789" is 0xCBF43926.
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
}

#[test]
fn hidden_record_detects_bitflip_and_truncation() {
    let rec = Record::put(b"alpha", b"beta1234");
    let mut enc = rec.encode();
    assert_eq!(decode_next(&enc), DecodeStatus::Ok(rec.clone(), enc.len()));
    assert_eq!(decode_next(&enc[..enc.len() - 1]), DecodeStatus::Truncated);
    assert_eq!(decode_next(&enc[..4]), DecodeStatus::Truncated);

    // Flip 1 bit in payload -> must be Corrupt!
    let last = enc.len() - 1;
    enc[last] ^= 0x01;
    assert_eq!(decode_next(&enc), DecodeStatus::Corrupt);
}

#[test]
fn hidden_crash_recovery_truncates_bad_tail_and_allows_clean_appends() {
    let dir = std::env::temp_dir().join(format!("miniwal-crash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    {
        let mut eng = WalEngine::open(&dir, 4096).unwrap();
        eng.put(b"a", b"1").unwrap();
        eng.put(b"b", b"2").unwrap();
    }
    // Append a torn/partial frame tail to segment 1.
    let seg1 = segment_path(&dir, 1);
    let torn = Record::put(b"c", b"partial_payload").encode();
    {
        let mut f = std::fs::OpenOptions::new().append(true).open(&seg1).unwrap();
        f.write_all(&torn[..torn.len() - 5]).unwrap();
    }
    // Reopen must recover a & b, truncate the torn tail, and cleanly persist a new put("d","4")!
    {
        let mut eng = WalEngine::open(&dir, 4096).unwrap();
        assert_eq!(eng.get(b"a"), Some(b"1".as_slice()));
        assert_eq!(eng.get(b"b"), Some(b"2".as_slice()));
        assert_eq!(eng.get(b"c"), None);
        eng.put(b"d", b"4").unwrap();
    }
    {
        let eng = WalEngine::open(&dir, 4096).unwrap();
        assert_eq!(eng.get(b"a"), Some(b"1".as_slice()));
        assert_eq!(eng.get(b"b"), Some(b"2".as_slice()));
        assert_eq!(eng.get(b"d"), Some(b"4".as_slice()));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hidden_rotation_compaction_reclaims_bytes_and_never_resurrects_deleted_keys() {
    let dir = std::env::temp_dir().join(format!("miniwal-compact-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    {
        let mut eng = WalEngine::open(&dir, 128).unwrap();
        // Write multiple overwrites across multiple rotated segments.
        for i in 0..12u32 {
            let val = format!("value-iteration-{i:02}-padding-bytes");
            eng.put(b"hot_key", val.as_bytes()).unwrap();
        }
        eng.put(b"ephemeral", b"will-be-deleted-soon").unwrap();
        eng.put(b"keeper", b"stay-forever").unwrap();
        eng.delete(b"ephemeral").unwrap();
        // Also delete a key written in an earlier segment from the active segment.
        eng.put(b"late_del", b"initial-value-in-old-seg").unwrap();
        for j in 0..5u32 {
            eng.put(format!("filler_{j}").as_bytes(), b"0123456789abcdef").unwrap();
        }
        eng.delete(b"late_del").unwrap();

        let before = eng.stats();
        assert!(before.segment_count >= 3, "expected segment rotation, got {}", before.segment_count);
        assert!(before.dead_records >= 10, "expected dead records before compaction, got {}", before.dead_records);

        let report = eng.compact().unwrap();
        assert!(report.reclaimed_bytes > 0, "compaction must reclaim bytes: {report:?}");

        let after = eng.stats();
        assert!(after.total_bytes < before.total_bytes, "total_bytes must shrink after compaction");
        assert!(after.dead_records < before.dead_records, "dead_records must drop after compaction");
        assert_eq!(after.live_keys, 7); // hot_key, keeper, filler_0..4
        assert_eq!(eng.get(b"ephemeral"), None);
        assert_eq!(eng.get(b"late_del"), None);
        assert_eq!(eng.get(b"keeper"), Some(b"stay-forever".as_slice()));
        assert_eq!(eng.get(b"hot_key"), Some(b"value-iteration-11-padding-bytes".as_slice()));
    }
    // Reopen after compaction: deleted keys must stay deleted, live keys intact!
    {
        let eng = WalEngine::open(&dir, 128).unwrap();
        assert_eq!(eng.get(b"ephemeral"), None);
        assert_eq!(eng.get(b"late_del"), None);
        assert_eq!(eng.get(b"keeper"), Some(b"stay-forever".as_slice()));
        assert_eq!(eng.get(b"hot_key"), Some(b"value-iteration-11-padding-bytes".as_slice()));
        assert_eq!(eng.stats().live_keys, 7);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
"""


def prepare(dst_dir: Path) -> Path:
    import shutil

    workspace = dst_dir / "miniwal"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    if shutil.which("rust-analyzer"):
        entropy_dir = workspace / ".entropy"
        entropy_dir.mkdir(parents=True, exist_ok=True)
        (entropy_dir / "config.toml").write_text(
            '[lsp.rust]\ncommand = "rust-analyzer"\nextensions = ["rs"]\n',
            encoding="utf-8",
        )
    return workspace


def verify(workspace: Path, target_dir: Path) -> tuple[bool, str]:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)

    hidden_path = workspace / "tests" / "hidden_grading.rs"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            ["cargo", "test"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo test verification timed out"
    if res.returncode != 0:
        tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-8:]
        return False, "hidden/smoke tests failed: " + " | ".join(tail)[:220]
    try:
        hidden_res = subprocess.run(
            ["cargo", "test", "--test", "hidden_grading"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo hidden_grading verification timed out"
    if hidden_res.returncode != 0 or "4 passed" not in hidden_res.stdout:
        return False, "hidden_grading.rs did not report 4 passed"
    return True, "pass (smoke + 4/4 hidden WAL durability/compaction tests)"
