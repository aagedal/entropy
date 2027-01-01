//! Forgiving multi-strategy file editor and concise unified diff generator.
//!
//! Local models frequently get indentation, trailing whitespace, or a middle line slightly off
//! when calling `edit`. Rather than failing immediately and wasting 1–2 round-trips, we try a
//! safe cascade of match strategies before reporting an error:
//!
//! 1. **Exact match** (verbatim substring).
//! 2. **Line-trimmed match** (ignores leading/trailing horizontal whitespace per line).
//! 3. **Indentation-normalized match** (dedents both `old_string` and candidate window, then
//!    re-indents `new_string` to match the file's actual indentation).
//! 4. **Block-anchor match** (for ≥3-line blocks: anchors on trimmed first and last lines when
//!    the interior has high line similarity and the match is unique).
//!
//! When all strategies miss, we locate the closest line window in the file and include a short
//! snippet in the error so the model can correct its call without re-reading the whole file.
//! Multi-hunk edits (`apply_multi_edit`) are applied atomically in memory first.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Opt-in file editing protocol for `read` + `edit`.
///
/// - [`EditMode::Replace`] (default): standard `old_string`/`new_string` with Entropy's 4-strategy
///   forgiving match cascade — **zero extra tokens**.
/// - [`EditMode::Hashline`] (opt-in): `read` tags each line with a compact 2-hex-char content hash
///   (`42:a3|code`), and `edit` targets `start_ref` / `end_ref` hashes with strict per-line stale
///   protection and automatic fallback to `old_string` if provided.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EditMode {
    #[default]
    Replace,
    Hashline,
}

impl EditMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "replace" | "default" | "standard" => Some(Self::Replace),
            "hashline" | "hash" => Some(Self::Hashline),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Replace => "replace",
            Self::Hashline => "hashline",
        }
    }
}

/// One replacement hunk for [`apply_multi_edit`].
#[derive(Debug, Clone, Deserialize)]
pub struct EditSpec {
    pub old_string: String,
    pub new_string: String,
    #[serde(default)]
    pub replace_all: bool,
}

/// One content-hash anchored edit hunk for [`apply_hashline_edits`].
#[derive(Debug, Clone, Deserialize)]
pub struct HashlineEditSpec {
    /// Line anchor from `read` output, e.g. `"42:a3"`.
    pub start_ref: String,
    /// Optional inclusive end line anchor for multi-line replacement/deletion, e.g. `"48:f1"`.
    #[serde(default)]
    pub end_ref: Option<String>,
    /// Replacement lines (or inserted lines when `after` is `true`; empty string deletes when `after` is `false`).
    #[serde(default)]
    pub new_string: String,
    /// When `true`, inserts `new_string` immediately after `start_ref` without replacing `start_ref`.
    #[serde(default)]
    pub after: bool,
}

/// Which strategy matched an edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchStrategy {
    Exact,
    LineTrimmed,
    IndentationNormalized,
    BlockAnchor,
    Hashline,
}

impl MatchStrategy {
    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::LineTrimmed => "whitespace-trimmed",
            Self::IndentationNormalized => "indentation-adjusted",
            Self::BlockAnchor => "block-anchor",
            Self::Hashline => "hashline",
        }
    }
}

/// Unambiguous 16-letter consonant alphabet (256 2-char buckets, zero digits) so line hashes
/// like `36:km|` are cleanly separated from line numbers at both visual and BPE-token levels.
const HASH_ALPHABET: &[u8; 16] = b"zpmqvrwsnktxjbyh";

/// Zero-allocation 2-letter ASCII content hash for a single line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LineHash([u8; 2]);

impl LineHash {
    pub(crate) fn as_str(&self) -> &str {
        // SAFETY/INVARIANT: both bytes come from ASCII `HASH_ALPHABET`.
        std::str::from_utf8(&self.0).unwrap_or("zz")
    }
}

impl std::fmt::Display for LineHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(crate) fn line_content_hash_raw(line: &str) -> LineHash {
    let trimmed_cr = line.strip_suffix('\r').unwrap_or(line);
    // 32-bit FNV-1a folded into 8 bits (256 buckets, 2 lowercase letters from HASH_ALPHABET).
    let mut h: u32 = 0x811c_9dc5;
    for &b in trimmed_cr.as_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    let byte = ((h >> 16) ^ (h >> 8) ^ h) as u8;
    LineHash([
        HASH_ALPHABET[(byte >> 4) as usize],
        HASH_ALPHABET[(byte & 0x0f) as usize],
    ])
}

/// Computes a deterministic 2-letter content hash for a single line (ignoring trailing `\r`),
/// used by [`EditMode::Hashline`] to anchor edits without verbatim block regurgitation.
pub fn line_content_hash(line: &str) -> String {
    line_content_hash_raw(line).as_str().to_string()
}

/// Formats one line in hashline representation: `{line_no}:{hash}|{line}`.
pub fn format_hashline(line_no: usize, line: &str) -> String {
    let clean = line.strip_suffix('\r').unwrap_or(line);
    let hash = line_content_hash_raw(clean);
    let mut out = String::with_capacity(clean.len() + 12);
    use std::fmt::Write as _;
    let _ = write!(out, "{line_no}:{hash}|{clean}");
    out
}

/// Parses a hashline anchor such as `"42:km"`, `"L42:km"`, or `"42:km|fn foo()"`, returning
/// `(1-based line number, lowercase 2-char hash)`.
pub fn parse_hashline_ref(raw: &str) -> Result<(usize, String), String> {
    let trimmed = raw.trim();
    let head = trimmed.split('|').next().unwrap_or(trimmed).trim();
    let head = head
        .strip_prefix('L')
        .or_else(|| head.strip_prefix('l'))
        .unwrap_or(head);
    let Some((line_part, hash_part)) = head.split_once(':') else {
        return Err(format!(
            "invalid hashline reference {raw:?}; expected `<line>:<hash>` (e.g. `12:km`)"
        ));
    };
    let line_no: usize = line_part
        .trim()
        .parse()
        .ok()
        .filter(|&n| n >= 1)
        .ok_or_else(|| format!("invalid line number in hashline reference {raw:?}"))?;
    let hash = hash_part.trim().to_ascii_lowercase();
    if hash.len() != 2 || !hash.bytes().all(|b| HASH_ALPHABET.contains(&b)) {
        return Err(format!(
            "invalid 2-letter hash in hashline reference {raw:?}; expected `<line>:<hash>` copied from `read` (e.g. `12:km`)"
        ));
    }
    Ok((line_no, hash))
}

/// Strips accidental `{line}:{hash}|` gutters if a local model echoes hashline prefixes inside
/// `new_string` lines. Only strips when every non-empty line in `new_string` carries a hashline
/// prefix so literal data containing `:` and `|` is never corrupted.
fn strip_accidental_hashline_prefixes(new_string: &str) -> String {
    let raw_lines: Vec<&str> = new_string.split('\n').collect();
    let mut non_empty = 0usize;
    let mut prefixed = 0usize;
    let mut stripped: Vec<&str> = Vec::with_capacity(raw_lines.len());
    for line in &raw_lines {
        if line.trim().is_empty() {
            stripped.push(*line);
            continue;
        }
        non_empty += 1;
        if let Some((head, rest)) = line.split_once('|')
            && parse_hashline_ref(head).is_ok()
        {
            prefixed += 1;
            stripped.push(rest);
        } else {
            stripped.push(*line);
        }
    }
    if non_empty > 0 && prefixed == non_empty {
        stripped.join("\n")
    } else {
        new_string.to_string()
    }
}

/// Searches within `±radius` of `target_1based` for a unique line whose content hash equals
/// `expected_hash`. Returns `Some(1-based line)` only when exactly one line in the window matches.
fn find_unique_nearby_hash(
    lines: &[String],
    target_1based: usize,
    expected_hash: &str,
    radius: usize,
) -> Option<usize> {
    if lines.is_empty() {
        return None;
    }
    let lo = target_1based.saturating_sub(radius).max(1);
    let hi = (target_1based.saturating_add(radius)).min(lines.len());
    let mut found: Option<usize> = None;
    for ln in lo..=hi {
        if line_content_hash_raw(&lines[ln - 1]).as_str() == expected_hash {
            if found.is_some() {
                // Ambiguous hash within window — refuse to guess.
                return None;
            }
            found = Some(ln);
        }
    }
    found
}

/// Applies one or more content-hash anchored edits atomically to `text`.
///
/// Every referenced line's 2-letter hash is verified against `text` before any mutation occurs.
/// - When a line number shifted after a prior edit (within `±12` lines) and the exact hash is
///   unique in that window, the anchor safely relocates to the shifted line (unless `new_string`'s
///   opening line matches the original line number more closely).
/// - Guards against the common multi-line omitted-`end_ref` mistake where `new_string` duplicates
///   existing lines immediately following `start_ref`.
/// - On mismatch, returns a fresh `±4` hashline window so the model recovers immediately.
/// - On success, records compact updated `line:hash|` anchors around every modified region in
///   [`EditOutcome::updated_anchors`] so follow-up edits don't require re-reading the file.
pub fn apply_hashline_edits(
    display_path: &str,
    text: &str,
    specs: &[HashlineEditSpec],
) -> Result<EditOutcome, String> {
    const RELOCATE_RADIUS: usize = 12;
    const MAX_ECHO_ANCHOR_LINES: usize = 20;

    if specs.is_empty() {
        return Err(format!("{display_path}: `edits` must contain at least one hunk"));
    }
    let mut crlf_lines = 0usize;
    let mut lf_only_lines = 0usize;
    let mut lines: Vec<String> = Vec::new();
    let mut line_eols: Vec<&'static str> = Vec::new();
    {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let start = pos;
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            if pos < bytes.len() {
                if pos > start && bytes[pos - 1] == b'\r' {
                    crlf_lines += 1;
                    lines.push(text[start..pos - 1].to_string());
                    line_eols.push("\r\n");
                } else {
                    lf_only_lines += 1;
                    lines.push(text[start..pos].to_string());
                    line_eols.push("\n");
                }
                pos += 1;
            } else {
                let end = if pos > start && bytes[pos - 1] == b'\r' {
                    pos - 1
                } else {
                    pos
                };
                lines.push(text[start..end].to_string());
                line_eols.push("");
            }
        }
    }
    let line_ending = if crlf_lines > lf_only_lines {
        "\r\n"
    } else {
        "\n"
    };
    let had_trailing_newline = text.ends_with('\n');
    let orig_total_lines = lines.len();

    let format_nearby = |center_1based: usize| -> String {
        if orig_total_lines == 0 {
            return "(file is empty)".into();
        }
        let lo = center_1based.saturating_sub(4).max(1);
        let hi = (center_1based + 4).min(orig_total_lines);
        (lo..=hi)
            .map(|ln| format_hashline(ln, &lines[ln - 1]))
            .collect::<Vec<_>>()
            .join("\n")
    };

    struct ResolvedHunk {
        /// 0-based inclusive start index (for `after`, index after which to insert).
        start_idx: usize,
        /// 0-based exclusive end index (for `after`, equals `start_idx + 1`).
        end_excl: usize,
        after: bool,
        replacement_lines: Vec<String>,
        is_empty_delete: bool,
    }

    let mut resolved = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let (raw_start_ln, start_hash) = parse_hashline_ref(&spec.start_ref)
            .map_err(|e| format!("{display_path} hunk #{}: {e}", idx + 1))?;
        let cleaned = strip_accidental_hashline_prefixes(&spec.new_string);
        let cleaned = cleaned.replace("\r\n", "\n");
        let is_empty_delete = !spec.after && cleaned.is_empty();
        let replacement_lines: Vec<String> = if cleaned.is_empty() {
            Vec::new()
        } else {
            let trimmed_trailing = cleaned.strip_suffix('\n').unwrap_or(&cleaned);
            trimmed_trailing.split('\n').map(str::to_string).collect()
        };

        let first_new_trimmed = replacement_lines
            .first()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());

        let start_ln = if raw_start_ln >= 1
            && raw_start_ln <= orig_total_lines
            && line_content_hash_raw(&lines[raw_start_ln - 1]).as_str() == start_hash
        {
            raw_start_ln
        } else if let Some(reloc) =
            find_unique_nearby_hash(&lines, raw_start_ln, &start_hash, RELOCATE_RADIUS)
        {
            // Guard: don't relocate away from `raw_start_ln` if the model's `new_string` opening
            // line literally matches `lines[raw_start_ln - 1]` (meaning it mis-copied a neighbor's
            // hash rather than shifting the line number).
            let orig_matches_new = !spec.after
                && raw_start_ln >= 1
                && raw_start_ln <= orig_total_lines
                && first_new_trimmed.is_some_and(|nt| {
                    let orig_t = lines[raw_start_ln - 1].trim();
                    !orig_t.is_empty() && orig_t == nt
                });
            if orig_matches_new {
                let actual_start = line_content_hash_raw(&lines[raw_start_ln - 1]);
                return Err(format!(
                    "{display_path} hunk #{}: stale hash for line {raw_start_ln} (expected `{raw_start_ln}:{start_hash}`, actual `{raw_start_ln}:{actual_start}`). Fresh lines:\n{}",
                    idx + 1,
                    format_nearby(raw_start_ln)
                ));
            }
            reloc
        } else if raw_start_ln == 0 || raw_start_ln > orig_total_lines {
            return Err(format!(
                "{display_path} hunk #{}: line {raw_start_ln} is out of range (file has {orig_total_lines} lines)",
                idx + 1
            ));
        } else {
            let actual_start = line_content_hash_raw(&lines[raw_start_ln - 1]);
            return Err(format!(
                "{display_path} hunk #{}: stale hash for line {raw_start_ln} (expected `{raw_start_ln}:{start_hash}`, actual `{raw_start_ln}:{actual_start}`). Fresh lines:\n{}",
                idx + 1,
                format_nearby(raw_start_ln)
            ));
        };

        let shift = start_ln as i128 - raw_start_ln as i128;
        let end_ln = if let Some(raw_end) = spec.end_ref.as_deref().filter(|s| !s.trim().is_empty())
        {
            if spec.after {
                return Err(format!(
                    "{display_path} hunk #{}: `end_ref` cannot be combined with `after: true`",
                    idx + 1
                ));
            }
            let (raw_eln, ehash) = parse_hashline_ref(raw_end)
                .map_err(|e| format!("{display_path} hunk #{}: {e}", idx + 1))?;
            if raw_eln < raw_start_ln {
                return Err(format!(
                    "{display_path} hunk #{}: end line {raw_eln} is before start line {raw_start_ln}",
                    idx + 1
                ));
            }
            let shifted_i128 = raw_eln as i128 + shift;
            let shifted_eln = if shifted_i128 < 1 {
                0
            } else {
                usize::try_from(shifted_i128).unwrap_or(usize::MAX)
            };
            if shifted_eln >= start_ln
                && shifted_eln <= orig_total_lines
                && line_content_hash_raw(&lines[shifted_eln - 1]).as_str() == ehash
            {
                shifted_eln
            } else if raw_eln >= start_ln
                && raw_eln <= orig_total_lines
                && line_content_hash_raw(&lines[raw_eln - 1]).as_str() == ehash
            {
                raw_eln
            } else if shifted_eln >= 1
                && let Some(reloc_end) =
                    find_unique_nearby_hash(&lines, shifted_eln, &ehash, RELOCATE_RADIUS)
                        .filter(|&ln| ln >= start_ln)
            {
                reloc_end
            } else if raw_eln < start_ln || raw_eln > orig_total_lines {
                if shift != 0 && shifted_eln >= start_ln && shifted_eln <= orig_total_lines {
                    let actual_end = line_content_hash_raw(&lines[shifted_eln - 1]);
                    return Err(format!(
                        "{display_path} hunk #{}: stale hash for end line {shifted_eln} (expected `{shifted_eln}:{ehash}`, actual `{shifted_eln}:{actual_end}`). Fresh lines:\n{}",
                        idx + 1,
                        format_nearby(shifted_eln)
                    ));
                }
                return Err(format!(
                    "{display_path} hunk #{}: end line {raw_eln} is out of range ({start_ln}..={orig_total_lines})",
                    idx + 1
                ));
            } else {
                let report_ln =
                    if shift != 0 && shifted_eln >= start_ln && shifted_eln <= orig_total_lines {
                        shifted_eln
                    } else {
                        raw_eln
                    };
                let actual_end = line_content_hash_raw(&lines[report_ln - 1]);
                return Err(format!(
                    "{display_path} hunk #{}: stale hash for end line {report_ln} (expected `{report_ln}:{ehash}`, actual `{report_ln}:{actual_end}`). Fresh lines:\n{}",
                    idx + 1,
                    format_nearby(report_ln)
                ));
            }
        } else {
            // Guard against the common omitted-`end_ref` mistake: replacing a single `start_ref`
            // with a multi-line block that duplicates lines immediately following `start_ref`.
            if !spec.after && replacement_lines.len() >= 2 && start_ln < orig_total_lines {
                let next_non_empty: Vec<(usize, &str)> = ((start_ln + 1)..=orig_total_lines)
                    .map(|ln| (ln, lines[ln - 1].trim()))
                    .filter(|(_, t)| !t.is_empty())
                    .take(3)
                    .collect();
                if next_non_empty.len() >= 2 {
                    let has_substantive_line = next_non_empty[..2].iter().any(|(_, t)| {
                        t.len() >= 4 && t.chars().any(char::is_alphanumeric)
                    });
                    let rep_tail_trimmed: Vec<&str> = replacement_lines[1..]
                        .iter()
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .collect();
                    // Require an ordered, distinct subsequence match of the next two lines so
                    // repeated closing delimiters (e.g. two `}` lines) do not trigger false hits.
                    let first_two_dup = has_substantive_line
                        && rep_tail_trimmed
                            .iter()
                            .position(|&t| t == next_non_empty[0].1)
                            .is_some_and(|first_pos| {
                                rep_tail_trimmed[first_pos + 1..]
                                    .iter()
                                    .any(|&t| t == next_non_empty[1].1)
                            });
                    if first_two_dup {
                        let suggest_ln = next_non_empty.last().map_or(start_ln + 1, |(ln, _)| *ln);
                        let suggest_ref = format!(
                            "{suggest_ln}:{}",
                            line_content_hash_raw(&lines[suggest_ln - 1])
                        );
                        return Err(format!(
                            "{display_path} hunk #{}: `end_ref` was omitted, so only line {start_ln} would be replaced while your `new_string` duplicates lines immediately after it. Pass `end_ref` (e.g. `{suggest_ref}`) to replace the full block. Fresh lines:\n{}",
                            idx + 1,
                            format_nearby(start_ln + 2)
                        ));
                    }
                }
            }
            start_ln
        };

        resolved.push(ResolvedHunk {
            start_idx: start_ln - 1,
            end_excl: end_ln,
            after: spec.after,
            replacement_lines,
            is_empty_delete,
        });
    }

    // Check for overlapping ranges across multi-hunk batches.
    // Track the furthest active replacement span independently of `after: true` hunks so an
    // insertion sorted between two overlapping replacements cannot hide the overlap, and reject
    // any `after: true` insertion whose target falls strictly inside a multi-line replacement.
    let mut by_pos: Vec<(usize, usize, bool)> = resolved
        .iter()
        .map(|h| (h.start_idx, h.end_excl, h.after))
        .collect();
    by_pos.sort_by_key(|&(s, e, after)| (s, after, e));
    let mut max_replace: Option<(usize, usize)> = None;
    for &(s, e, after) in &by_pos {
        if !after {
            if let Some((s1, e1)) = max_replace
                && s < e1
            {
                return Err(format!(
                    "{display_path}: overlapping hashline edit ranges (lines {}..={} and starting at line {})",
                    s1 + 1,
                    e1,
                    s + 1
                ));
            }
            if max_replace.is_none_or(|(_, e1)| e > e1) {
                max_replace = Some((s, e));
            }
        } else if let Some((s1, e1)) = max_replace
            && s >= s1
            && s + 1 < e1
        {
            return Err(format!(
                "{display_path}: hashline `after` insertion at line {} falls inside replaced range (lines {}..={})",
                s + 1,
                s1 + 1,
                e1
            ));
        }
    }

    // Track final post-edit 1-based line ranges to echo fresh anchors back to the model.
    // Sort top-down first to compute final line offsets cleanly, then apply bottom-up.
    resolved.sort_by(|a, b| {
        a.start_idx
            .cmp(&b.start_idx)
            .then_with(|| a.after.cmp(&b.after))
    });
    let mut final_ranges: Vec<(usize, usize)> = Vec::with_capacity(resolved.len());
    let mut running_delta: isize = 0;
    for hunk in &resolved {
        if hunk.after {
            let new_start_1 = (hunk.start_idx as isize + 2 + running_delta).max(1) as usize;
            let added = hunk.replacement_lines.len();
            let new_end_1 = new_start_1.saturating_add(added.saturating_sub(1));
            final_ranges.push((new_start_1.saturating_sub(1).max(1), new_end_1));
            running_delta += added as isize;
        } else {
            let old_len = hunk.end_excl.saturating_sub(hunk.start_idx);
            let new_len = if hunk.is_empty_delete {
                0
            } else {
                hunk.replacement_lines.len()
            };
            let new_start_1 = (hunk.start_idx as isize + 1 + running_delta).max(1) as usize;
            let new_end_1 = new_start_1.saturating_add(new_len.saturating_sub(1));
            final_ranges.push((new_start_1, new_end_1));
            running_delta += new_len as isize - old_len as isize;
        }
    }

    // Apply in a single O(N + K) forward pass over sorted non-overlapping hunks while preserving
    // per-line EOLs on untouched lines (so mixed-EOL files aren't silently rewritten).
    let orig_len = lines.len();
    let mut new_lines: Vec<String> = Vec::with_capacity(orig_len);
    let mut new_eols: Vec<&str> = Vec::with_capacity(orig_len);
    let mut cursor = 0usize;
    let mut orig_iter = lines.into_iter().zip(line_eols);
    let mut orig_pos = 0usize;

    fn copy_unchanged<'a>(
        target_idx: usize,
        cursor: &mut usize,
        orig_pos: &mut usize,
        orig_iter: &mut std::iter::Zip<std::vec::IntoIter<String>, std::vec::IntoIter<&'a str>>,
        new_lines: &mut Vec<String>,
        new_eols: &mut Vec<&'a str>,
    ) {
        while *orig_pos < *cursor {
            let _ = orig_iter.next();
            *orig_pos += 1;
        }
        while *cursor < target_idx {
            if let Some((l, e)) = orig_iter.next() {
                new_lines.push(l);
                new_eols.push(e);
            }
            *orig_pos += 1;
            *cursor += 1;
        }
    }

    for hunk in resolved {
        if hunk.after {
            let insert_at = hunk.start_idx + 1;
            copy_unchanged(
                insert_at,
                &mut cursor,
                &mut orig_pos,
                &mut orig_iter,
                &mut new_lines,
                &mut new_eols,
            );
            let added = hunk.replacement_lines.len();
            if added > 0 {
                let mut added_eols = vec![line_ending; added];
                if let Some(last_eol) = new_eols.last_mut()
                    && last_eol.is_empty()
                {
                    *last_eol = line_ending;
                    if !had_trailing_newline {
                        added_eols[added - 1] = "";
                    }
                } else if new_eols.is_empty()
                    && !had_trailing_newline
                    && insert_at == orig_len
                {
                    added_eols[added - 1] = "";
                }
                new_lines.extend(hunk.replacement_lines);
                new_eols.extend(added_eols);
            }
        } else {
            copy_unchanged(
                hunk.start_idx,
                &mut cursor,
                &mut orig_pos,
                &mut orig_iter,
                &mut new_lines,
                &mut new_eols,
            );
            // Advance past replaced/deleted original lines, capturing the last replaced line's EOL.
            let mut orig_slice_lines: Vec<String> =
                Vec::with_capacity(hunk.end_excl.saturating_sub(hunk.start_idx));
            let mut orig_slice_eols: Vec<&str> =
                Vec::with_capacity(hunk.end_excl.saturating_sub(hunk.start_idx));
            while orig_pos < cursor {
                let _ = orig_iter.next();
                orig_pos += 1;
            }
            while cursor < hunk.end_excl {
                if let Some((l, e)) = orig_iter.next() {
                    orig_slice_lines.push(l);
                    orig_slice_eols.push(e);
                }
                orig_pos += 1;
                cursor += 1;
            }
            if hunk.is_empty_delete {
                // Drop original lines.
            } else if hunk.replacement_lines == orig_slice_lines {
                // Unchanged replacement: preserve original per-line EOLs exactly.
                new_lines.extend(orig_slice_lines);
                new_eols.extend(orig_slice_eols);
            } else {
                let new_len = hunk.replacement_lines.len();
                let trailing_eol = orig_slice_eols.last().copied().unwrap_or(line_ending);
                new_lines.extend(hunk.replacement_lines);
                if new_len > 0 {
                    new_eols.resize(new_eols.len() + new_len - 1, line_ending);
                    new_eols.push(trailing_eol);
                }
            }
        }
    }
    copy_unchanged(
        orig_len,
        &mut cursor,
        &mut orig_pos,
        &mut orig_iter,
        &mut new_lines,
        &mut new_eols,
    );
    let lines = new_lines;
    let line_eols = new_eols;

    let mut updated = String::with_capacity(text.len());
    for (line, eol) in lines.iter().zip(line_eols.iter()) {
        updated.push_str(line);
        updated.push_str(eol);
    }
    if updated == text {
        return Err(format!(
            "{display_path}: hashline edit made no changes (replacement matched existing lines)"
        ));
    }

    // Build compact updated anchor echo (`±1` context around each edited region, merged & capped).
    let updated_anchors = if !lines.is_empty() {
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in final_ranges {
            let lo = s.saturating_sub(1).max(1);
            let hi = (e + 1).min(lines.len());
            if let Some(last) = merged.last_mut()
                && lo <= last.1 + 2
            {
                last.0 = last.0.min(lo);
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        let mut echo = String::new();
        let mut emitted = 0usize;
        for (idx, (lo, hi)) in merged.iter().enumerate() {
            if emitted >= MAX_ECHO_ANCHOR_LINES {
                break;
            }
            if idx > 0 {
                echo.push_str("...\n");
            }
            for ln in *lo..=*hi {
                if emitted >= MAX_ECHO_ANCHOR_LINES {
                    echo.push_str("...\n");
                    break;
                }
                echo.push_str(&format_hashline(ln, &lines[ln - 1]));
                echo.push('\n');
                emitted += 1;
            }
        }
        let delta_lines = lines.len() as isize - orig_total_lines as isize;
        let delta_str = if delta_lines > 0 {
            format!("+{delta_lines} lines")
        } else if delta_lines < 0 {
            format!("{delta_lines} lines")
        } else {
            "0 line shift".to_string()
        };
        Some(format!(
            "[Updated anchors ({delta_str}, {} total lines):]\n{}",
            lines.len(),
            echo.trim_end()
        ))
    } else {
        None
    };

    let diff = unified_diff(display_path, text, &updated, 2, 160);
    Ok(EditOutcome {
        updated,
        replacements: specs.len(),
        strategy: MatchStrategy::Hashline,
        diff,
        skipped_unchanged: Vec::new(),
        updated_anchors,
    })
}

/// Result of applying one or more edits to a file's text.
#[derive(Debug, Clone)]
pub struct EditOutcome {
    pub updated: String,
    pub replacements: usize,
    pub strategy: MatchStrategy,
    pub diff: String,
    /// 1-based hunk indices skipped in a multi-hunk batch because `old_string == new_string`.
    pub skipped_unchanged: Vec<usize>,
    /// Compact fresh `line:hash|` anchors around modified regions (populated only in `Hashline` mode).
    pub updated_anchors: Option<String>,
}

/// Default minimum interior-line similarity required for [`MatchStrategy::BlockAnchor`].
pub const DEFAULT_BLOCK_ANCHOR_THRESHOLD: f32 = 0.65;

/// Returns `true` for languages/file formats where leading indentation is syntactically
/// significant, so [`MatchStrategy::LineTrimmed`] (which flattens per-line relative indentation)
/// should be skipped in favor of indentation-preserving strategies.
pub fn is_indentation_sensitive_path(display_path: &str) -> bool {
    let file_name = std::path::Path::new(display_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(display_path);
    if matches!(
        file_name,
        "Makefile" | "makefile" | "GNUmakefile" | "Justfile" | "justfile"
    ) {
        return true;
    }
    let ext = std::path::Path::new(file_name)
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    matches!(
        ext.as_deref(),
        Some(
            "py" | "pyi"
                | "yaml"
                | "yml"
                | "nim"
                | "hs"
                | "lhs"
                | "pug"
                | "jade"
                | "sass"
                | "coffee"
                | "haml"
                | "slim"
                | "styl"
                | "gd"
                | "fs"
                | "fsx"
                | "mk"
        )
    )
}

/// Applies a single edit to `text` and computes a concise unified diff for `display_path`.
pub fn apply_edit(
    display_path: &str,
    text: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<EditOutcome, String> {
    apply_edit_with_threshold(
        display_path,
        text,
        old_string,
        new_string,
        replace_all,
        DEFAULT_BLOCK_ANCHOR_THRESHOLD,
    )
}

/// Like [`apply_edit`], with an explicit [`MatchStrategy::BlockAnchor`] similarity threshold
/// (e.g. `0.65` for small local models, `0.75` for frontier cloud models).
pub fn apply_edit_with_threshold(
    display_path: &str,
    text: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
    block_anchor_threshold: f32,
) -> Result<EditOutcome, String> {
    let (updated, replacements, strategy) = replace_one(
        display_path,
        text,
        old_string,
        new_string,
        replace_all,
        block_anchor_threshold,
    )?;
    let diff = unified_diff(display_path, text, &updated, 3, 120);
    Ok(EditOutcome {
        updated,
        replacements,
        strategy,
        diff,
        skipped_unchanged: Vec::new(),
        updated_anchors: None,
    })
}

/// Applies multiple edits atomically (each against the result of the previous one).
/// If any edit fails, no partial result is returned.
pub fn apply_multi_edit(display_path: &str, text: &str, specs: &[EditSpec]) -> Result<EditOutcome, String> {
    apply_multi_edit_with_threshold(display_path, text, specs, DEFAULT_BLOCK_ANCHOR_THRESHOLD)
}

/// Like [`apply_multi_edit`], with an explicit [`MatchStrategy::BlockAnchor`] similarity threshold.
pub fn apply_multi_edit_with_threshold(
    display_path: &str,
    text: &str,
    specs: &[EditSpec],
    block_anchor_threshold: f32,
) -> Result<EditOutcome, String> {
    if specs.is_empty() {
        return Err("`edits` is empty".into());
    }
    let mut current = text.to_string();
    let mut total = 0usize;
    let mut worst_strategy = MatchStrategy::Exact;
    let mut skipped_unchanged = Vec::new();
    let mut first_noop_err: Option<String> = None;
    let rank = |s: MatchStrategy| match s {
        MatchStrategy::Exact => 0,
        MatchStrategy::IndentationNormalized => 1,
        MatchStrategy::LineTrimmed => 2,
        MatchStrategy::BlockAnchor => 3,
        MatchStrategy::Hashline => 0,
    };
    for (idx, spec) in specs.iter().enumerate() {
        if !spec.old_string.is_empty() && spec.old_string == spec.new_string {
            skipped_unchanged.push(idx + 1);
            first_noop_err.get_or_insert_with(|| {
                format!("edit #{}: old_string and new_string are the same", idx + 1)
            });
            continue;
        }
        match replace_one(
            display_path,
            &current,
            &spec.old_string,
            &spec.new_string,
            spec.replace_all,
            block_anchor_threshold,
        ) {
            Ok((next, count, strat)) => {
                current = next;
                total += count;
                if rank(strat) > rank(worst_strategy) {
                    worst_strategy = strat;
                }
            }
            Err(e) if e == NOOP_AFTER_EOL_ERR || e == NOOP_AFTER_NORMALIZATION_ERR => {
                skipped_unchanged.push(idx + 1);
                first_noop_err.get_or_insert_with(|| format!("edit #{}: {e}", idx + 1));
            }
            Err(e) => return Err(format!("edit #{}: {e}", idx + 1)),
        }
    }
    if total == 0 || current == text {
        return Err(first_noop_err.unwrap_or_else(|| {
            "edit #1: old_string and new_string are the same".into()
        }));
    }
    let diff = unified_diff(display_path, text, &current, 3, 160);
    Ok(EditOutcome {
        updated: current,
        replacements: total,
        strategy: worst_strategy,
        diff,
        skipped_unchanged,
        updated_anchors: None,
    })
}

const NOOP_AFTER_EOL_ERR: &str = "old_string and new_string are the same after line-ending normalization";
const NOOP_AFTER_NORMALIZATION_ERR: &str = "old_string and new_string produce no change after indentation normalization";

fn replace_one(
    display_path: &str,
    text: &str,
    old: &str,
    new: &str,
    replace_all: bool,
    block_anchor_threshold: f32,
) -> Result<(String, usize, MatchStrategy), String> {
    if old.is_empty() {
        return Err("old_string is empty; use write to create a file".into());
    }
    if old == new {
        return Err("old_string and new_string are the same".into());
    }

    // Helper for exact substring replacement (single-pass for unique replacement).
    let try_exact = |needle: &str, replacement: &str| -> Option<Result<(String, usize, MatchStrategy), String>> {
        let mut exact_iter = text.match_indices(needle);
        let (first_pos, _) = exact_iter.next()?;
        if !replace_all {
            if let Some((second_pos, _)) = exact_iter.next() {
                // Only the first few positions are shown, so count the rest instead of storing
                // them: a one-character `old_string` can match millions of times in a big file.
                let mut positions = vec![first_pos, second_pos];
                let mut exact_count = positions.len();
                for (pos, _) in exact_iter {
                    if positions.len() <= 6 {
                        positions.push(pos);
                    }
                    exact_count += 1;
                }
                let locs = format_ambiguous_match_locations(text, &positions);
                return Some(Err(format!(
                    "old_string appears {exact_count} times in {display_path} ({locs}); add surrounding lines to pick one, or set replace_all"
                )));
            }
            let mut updated =
                String::with_capacity(text.len() - needle.len() + replacement.len());
            updated.push_str(&text[..first_pos]);
            updated.push_str(replacement);
            updated.push_str(&text[first_pos + needle.len()..]);
            return Some(Ok((updated, 1, MatchStrategy::Exact)));
        }
        let mut updated = String::with_capacity(text.len());
        let mut last_end = 0usize;
        let mut count = 0usize;
        for (pos, _) in std::iter::once((first_pos, "")).chain(exact_iter) {
            updated.push_str(&text[last_end..pos]);
            updated.push_str(replacement);
            last_end = pos + needle.len();
            count += 1;
        }
        updated.push_str(&text[last_end..]);
        Some(Ok((updated, count, MatchStrategy::Exact)))
    };

    let mut file_uses_crlf_cache: Option<bool> = None;
    let mut detect_file_uses_crlf = || -> bool {
        *file_uses_crlf_cache.get_or_insert_with(|| detect_majority_crlf(text))
    };

    // 1a. Try verbatim exact match before EOL normalization so mixed-EOL files and intentional
    // CRLF<->LF conversions succeed without corrupting line endings. When inserting multi-line
    // LF text in place of a single-line target inside a pure-CRLF file, normalize the inserted
    // newlines to CRLF so the edit doesn't silently turn a CRLF file into mixed-EOL.
    let pure_crlf_single_to_multiline = !old.contains('\n')
        && !old.contains('\r')
        && new.contains('\n')
        && !new.contains("\r\n")
        && detect_file_uses_crlf();
    let exact_new: std::borrow::Cow<'_, str> = if pure_crlf_single_to_multiline {
        std::borrow::Cow::Owned(normalize_eol(new, true))
    } else {
        std::borrow::Cow::Borrowed(new)
    };
    if let Some(res) = try_exact(old, &exact_new) {
        return res;
    }

    // 1b. Normalize CRLF/LF using the file's majority line ending, then retry exact match.
    let file_uses_crlf = detect_file_uses_crlf();
    let old_norm = normalize_eol(old, file_uses_crlf);
    let new_norm = normalize_eol(new, file_uses_crlf);
    if old_norm == new_norm {
        return Err(NOOP_AFTER_EOL_ERR.into());
    }
    if old_norm != old
        && let Some(res) = try_exact(&old_norm, &new_norm)
    {
        return res;
    }

    // Line-based fallback strategies require line spans.
    let line_spans = split_line_spans(text);
    let old_lines: Vec<&str> = old_norm.lines().collect();
    if old_lines.is_empty() || line_spans.is_empty() {
        return Err(format!(
            "old_string isn't in {display_path}; read it again and copy the text exactly"
        ));
    }

    // 2. Indentation-normalized match (preserves target file indentation on replacement!).
    let indent_matches = find_indentation_matches(text, &line_spans, &old_lines, !replace_all);
    if !indent_matches.is_empty() {
        if indent_matches.len() > 1 && !replace_all {
            let positions: Vec<usize> = indent_matches.iter().map(|m| m.byte_start).collect();
            let locs = format_ambiguous_match_locations(text, &positions);
            return Err(format!(
                "old_string matched {} blocks (ignoring indentation) in {display_path} ({locs}); add surrounding lines to pick one, or set replace_all",
                indent_matches.len()
            ));
        }
        let target_matches = if replace_all { &indent_matches[..] } else { &indent_matches[..1] };
        let updated = apply_indented_spans(text, target_matches, &old_norm, &new_norm, file_uses_crlf);
        if updated == text {
            return Err(NOOP_AFTER_NORMALIZATION_ERR.into());
        }
        return Ok((updated, target_matches.len(), MatchStrategy::IndentationNormalized));
    }

    // 3. Line-trimmed match (handles trailing spaces or inconsistent leading spaces).
    // Skipped for indentation-sensitive languages (Python, YAML, Makefiles, etc.) where
    // ignoring relative per-line indentation can corrupt block structure.
    if !is_indentation_sensitive_path(display_path) {
        let trimmed_matches = find_trimmed_matches(text, &line_spans, &old_lines, !replace_all);
        if !trimmed_matches.is_empty() {
            if trimmed_matches.len() > 1 && !replace_all {
                let positions: Vec<usize> = trimmed_matches.iter().map(|m| m.byte_start).collect();
                let locs = format_ambiguous_match_locations(text, &positions);
                return Err(format!(
                    "old_string matched {} places (ignoring whitespace) in {display_path} ({locs}); add surrounding lines to pick one, or set replace_all",
                    trimmed_matches.len()
                ));
            }
            let target_matches = if replace_all { &trimmed_matches[..] } else { &trimmed_matches[..1] };
            let updated = apply_indented_spans(text, target_matches, &old_norm, &new_norm, file_uses_crlf);
            if updated == text {
                return Err(NOOP_AFTER_NORMALIZATION_ERR.into());
            }
            return Ok((updated, target_matches.len(), MatchStrategy::LineTrimmed));
        }
    }

    // 4. Block-anchor match (only for unique multi-line blocks with ≥3 lines and strong interior overlap).
    if !replace_all
        && old_lines.len() >= 3
        && let Some(span) = find_unique_block_anchor(
            text,
            &line_spans,
            &old_lines,
            block_anchor_threshold,
            is_indentation_sensitive_path(display_path),
        )
    {
        let updated = apply_indented_spans(text, &[span], &old_norm, &new_norm, file_uses_crlf);
        if updated == text {
            return Err(NOOP_AFTER_NORMALIZATION_ERR.into());
        }
        return Ok((updated, 1, MatchStrategy::BlockAnchor));
    }

    // Miss: provide a targeted closest-snippet hint (and warn if line-number prefixes were pasted).
    let line_num_note = if looks_like_line_numbered_snippet(&old_lines) {
        "\nNote: old_string appears to contain line-number prefixes (e.g. `42: ` or `42\\t`) — omit line numbers when calling edit."
    } else {
        ""
    };
    if let Some(hint) = closest_snippet_hint(text, &line_spans, &old_lines) {
        Err(format!(
            "old_string isn't in {display_path}; check exact text and retry.{line_num_note}\n{hint}"
        ))
    } else {
        Err(format!(
            "old_string isn't in {display_path}; read it again and copy the text exactly{line_num_note}"
        ))
    }
}

fn detect_majority_crlf(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut crlf = 0usize;
    let mut lf_only = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            if i > 0 && bytes[i - 1] == b'\r' {
                crlf += 1;
            } else {
                lf_only += 1;
            }
        }
    }
    crlf > lf_only
}

fn normalize_eol(s: &str, crlf: bool) -> String {
    let lf = s.replace("\r\n", "\n");
    if crlf { lf.replace('\n', "\r\n") } else { lf }
}

/// Byte span of one line in `text`: `(start, content_end)`.
#[derive(Debug, Clone, Copy)]
struct LineSpan {
    start: usize,
    content_end: usize,
}

fn split_line_spans(text: &str) -> Vec<LineSpan> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' {
            pos += 1;
        }
        let mut content_end = pos;
        if content_end > start && bytes[content_end - 1] == b'\r' {
            content_end -= 1;
        }
        let full_end = if pos < bytes.len() && bytes[pos] == b'\n' { pos + 1 } else { pos };
        spans.push(LineSpan { start, content_end });
        pos = full_end;
    }
    spans
}

#[derive(Debug, Clone)]
struct MatchedSpan {
    byte_start: usize,
    byte_end: usize,
    /// Common leading indent prefix from the matched non-blank lines in the file.
    file_indent: String,
}

fn common_indent<'a>(lines: impl Iterator<Item = &'a str>) -> &'a str {
    let mut best: Option<&'a str> = None;
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let ws_len = line.len() - line.trim_start_matches([' ', '\t']).len();
        let ws = &line[..ws_len];
        best = Some(match best {
            None => ws,
            Some(prev) => common_prefix(prev, ws),
        });
    }
    best.unwrap_or("")
}

fn common_prefix<'a>(a: &'a str, b: &str) -> &'a str {
    let len = a
        .chars()
        .zip(b.chars())
        .take_while(|(x, y)| x == y)
        .map(|(x, _)| x.len_utf8())
        .sum();
    &a[..len]
}

fn strip_indent<'a>(line: &'a str, indent: &str) -> &'a str {
    line.strip_prefix(indent).unwrap_or(line)
}

fn find_indentation_matches(
    text: &str,
    spans: &[LineSpan],
    old_lines: &[&str],
    detect_overlaps: bool,
) -> Vec<MatchedSpan> {
    let n = old_lines.len();
    if n == 0 || spans.len() < n || spans.len() > MAX_FUZZY_SCAN_LINES {
        return Vec::new();
    }
    let old_indent = common_indent(old_lines.iter().copied());
    let old_dedented: Vec<&str> = old_lines
        .iter()
        .map(|l| strip_indent(l, old_indent).trim_end())
        .collect();
    // Pick the first non-blank line as a fast O(1) trimmed pre-filter so non-matching offsets
    // never compute `common_indent` or scan the rest of the window.
    let anchor = old_dedented
        .iter()
        .enumerate()
        .find(|(_, l)| !l.is_empty())
        .map(|(idx, l)| (idx, l.trim()));

    let mut out = Vec::new();
    let mut i = 0;
    while i + n <= spans.len() {
        if let Some((anchor_off, anchor_trimmed)) = anchor {
            let candidate = &text[spans[i + anchor_off].start..spans[i + anchor_off].content_end];
            if candidate.trim() != anchor_trimmed {
                i += 1;
                continue;
            }
        }
        let window_iter = (i..i + n).map(|k| &text[spans[k].start..spans[k].content_end]);
        let file_indent = common_indent(window_iter.clone());
        let matches = window_iter
            .zip(&old_dedented)
            .all(|(wl, ol)| strip_indent(wl, file_indent).trim_end() == *ol);
        if matches {
            out.push(MatchedSpan {
                byte_start: spans[i].start,
                byte_end: spans[i + n - 1].content_end,
                file_indent: file_indent.to_string(),
            });
            i += if detect_overlaps { 1 } else { n };
        } else {
            i += 1;
        }
    }
    out
}

fn find_trimmed_matches(
    text: &str,
    spans: &[LineSpan],
    old_lines: &[&str],
    detect_overlaps: bool,
) -> Vec<MatchedSpan> {
    let n = old_lines.len();
    if n == 0 || spans.len() < n || spans.len() > MAX_FUZZY_SCAN_LINES {
        return Vec::new();
    }
    let old_trimmed: Vec<&str> = old_lines.iter().map(|l| l.trim()).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + n <= spans.len() {
        let ok = (0..n).all(|off| text[spans[i + off].start..spans[i + off].content_end].trim() == old_trimmed[off]);
        if ok {
            let window_lines = (i..i + n).map(|k| &text[spans[k].start..spans[k].content_end]);
            let file_indent = common_indent(window_lines);
            out.push(MatchedSpan {
                byte_start: spans[i].start,
                byte_end: spans[i + n - 1].content_end,
                file_indent: file_indent.to_string(),
            });
            i += if detect_overlaps { 1 } else { n };
        } else {
            i += 1;
        }
    }
    out
}

const MAX_FUZZY_SCAN_LINES: usize = 25_000;
const MAX_DIFF_RECURSION_DEPTH: usize = 64;

fn find_unique_block_anchor(
    text: &str,
    spans: &[LineSpan],
    old_lines: &[&str],
    threshold: f32,
    preserve_relative_indent: bool,
) -> Option<MatchedSpan> {
    let n = old_lines.len();
    if n < 3 || spans.len() < n || spans.len() > MAX_FUZZY_SCAN_LINES {
        return None;
    }
    let first_target = old_lines.first()?.trim();
    let last_target = old_lines.last()?.trim();
    if first_target.is_empty() || last_target.is_empty() {
        return None;
    }
    let old_common = if preserve_relative_indent {
        common_indent(old_lines.iter().copied())
    } else {
        ""
    };

    let mut a_toks: Vec<&str> = Vec::with_capacity(64);
    let mut b_toks: Vec<&str> = Vec::with_capacity(64);
    let mut lcs_prev: Vec<usize> = Vec::with_capacity(65);
    let mut lcs_curr: Vec<usize> = Vec::with_capacity(65);

    let mut candidate: Option<MatchedSpan> = None;
    for i in 0..=spans.len() - n {
        let first_raw = &text[spans[i].start..spans[i].content_end];
        let last_raw = &text[spans[i + n - 1].start..spans[i + n - 1].content_end];
        if first_raw.trim() != first_target || last_raw.trim() != last_target {
            continue;
        }
        let window_lines = (i..i + n).map(|k| &text[spans[k].start..spans[k].content_end]);
        let file_indent = common_indent(window_lines);
        if preserve_relative_indent {
            let rel_indent = |line: &str, base: &str| {
                let stripped = line.strip_prefix(base).unwrap_or(line);
                stripped.len() - stripped.trim_start_matches([' ', '\t']).len()
            };
            if rel_indent(first_raw, file_indent) != rel_indent(old_lines[0], old_common)
                || rel_indent(last_raw, file_indent) != rel_indent(old_lines[n - 1], old_common)
            {
                continue;
            }
        }
        // Only score non-blank interior lines so blank lines (`"" == ""`) can't inflate similarity.
        let mut non_blank_interior = 0usize;
        let mut matching_interior = 0usize;
        for off in 1..n - 1 {
            let a_raw = &text[spans[i + off].start..spans[i + off].content_end];
            let b_raw = old_lines[off];
            let a = a_raw.trim();
            let b = b_raw.trim();
            if a.is_empty() && b.is_empty() {
                continue;
            }
            non_blank_interior += 1;
            if preserve_relative_indent {
                let a_rel = a_raw.strip_prefix(file_indent).unwrap_or(a_raw);
                let b_rel = b_raw.strip_prefix(old_common).unwrap_or(b_raw);
                let a_lead = a_rel.len() - a_rel.trim_start_matches([' ', '\t']).len();
                let b_lead = b_rel.len() - b_rel.trim_start_matches([' ', '\t']).len();
                if a_lead != b_lead {
                    continue;
                }
            }
            if a == b
                || token_similarity_with_scratch(
                    a,
                    b,
                    &mut a_toks,
                    &mut b_toks,
                    &mut lcs_prev,
                    &mut lcs_curr,
                ) >= 0.75
            {
                matching_interior += 1;
            }
        }
        let ratio = if non_blank_interior == 0 {
            0.0
        } else {
            matching_interior as f32 / non_blank_interior as f32
        };
        if non_blank_interior > 0 && ratio >= threshold {
            if candidate.is_some() {
                // More than one qualifying block anchor — ambiguous, abort immediately.
                return None;
            }
            candidate = Some(MatchedSpan {
                byte_start: spans[i].start,
                byte_end: spans[i + n - 1].content_end,
                file_indent: file_indent.to_string(),
            });
        }
    }

    candidate
}

fn apply_indented_spans(
    text: &str,
    matches: &[MatchedSpan],
    old_norm: &str,
    new_norm: &str,
    file_uses_crlf: bool,
) -> String {
    let eol = if file_uses_crlf { "\r\n" } else { "\n" };
    let new_has_trailing_nl = new_norm.ends_with('\n');
    let old_has_trailing_nl = old_norm.ends_with('\n');

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for m in matches {
        out.push_str(&text[cursor..m.byte_start]);
        // `old_string` copied from mid-line (unindented first line, tail lines at the file's
        // absolute indentation): re-anchor both strings at the file's first-line indent so the
        // tail isn't indented a second time below.
        let anchored: Option<(String, String)> =
            absolute_tail_first_indent(text, m, old_norm, new_norm).map(|first_ws| {
                let new_anchored = if new_norm.is_empty() {
                    String::new()
                } else {
                    format!("{first_ws}{new_norm}")
                };
                (format!("{first_ws}{old_norm}"), new_anchored)
            });
        let (old_src, new_src) = anchored
            .as_ref()
            .map_or((old_norm, new_norm), |(o, n)| (o.as_str(), n.as_str()));
        let old_indent = common_indent(old_src.lines());
        let new_lines: Vec<&str> = new_src.lines().collect();
        let new_indent = common_indent(new_lines.iter().copied());
        // Re-indent `new_norm` to the file's matched common indent:
        // - When `old_indent` is non-empty and every non-blank replacement line shares it, strip
        //   `old_indent` to preserve deliberate relative indentation increases.
        // - When `old_indent` is empty (model omitted outer indent in `old_string`) but wrote
        //   `new_string` already indented to `file_indent` (e.g. Python/YAML), strip `file_indent`
        //   so we never double-indent!
        // - Otherwise strip `new_indent` (when `old_indent` is non-empty) or `""` (top-level).
        let file_indent = m.file_indent.as_str();
        let all_match_old_indent = !old_indent.is_empty()
            && new_lines
                .iter()
                .filter(|l| !l.trim().is_empty())
                .all(|l| l.starts_with(old_indent));
        let relative_dedent_against_old = !old_indent.is_empty()
            && !all_match_old_indent
            && new_lines
                .iter()
                .filter(|l| !l.trim().is_empty())
                .any(|l| l.starts_with(old_indent));
        let base_indent = if old_indent.is_empty() {
            if !file_indent.is_empty() && !new_indent.is_empty() {
                if new_indent.starts_with(file_indent) {
                    file_indent
                } else if file_indent.starts_with(new_indent) {
                    new_indent
                } else {
                    ""
                }
            } else {
                ""
            }
        } else if all_match_old_indent {
            old_indent
        } else {
            new_indent
        };
        for (line_idx, line) in new_lines.iter().enumerate() {
            if line_idx > 0 {
                out.push_str(eol);
            }
            if !line.trim().is_empty() {
                if relative_dedent_against_old {
                    if let Some(rest) = line.strip_prefix(old_indent) {
                        out.push_str(file_indent);
                        out.push_str(rest);
                    } else {
                        let ws_len = line.len() - line.trim_start_matches([' ', '\t']).len();
                        let line_ws = &line[..ws_len];
                        if old_indent.starts_with(line_ws) {
                            let dedent_bytes = old_indent.len() - line_ws.len();
                            let keep = file_indent.len().saturating_sub(dedent_bytes);
                            if file_indent.is_char_boundary(keep) {
                                out.push_str(&file_indent[..keep]);
                            }
                            out.push_str(&line[ws_len..]);
                        } else {
                            let dedented = strip_indent(line, base_indent);
                            out.push_str(file_indent);
                            out.push_str(dedented);
                        }
                    }
                } else {
                    let dedented = strip_indent(line, base_indent);
                    out.push_str(file_indent);
                    out.push_str(dedented);
                }
            }
        }
        if new_has_trailing_nl && !old_has_trailing_nl {
            out.push_str(eol);
        }
        let mut end = m.byte_end;
        if new_norm.is_empty() && old_has_trailing_nl {
            if text[end..].starts_with("\r\n") {
                end += 2;
            } else if text[end..].starts_with('\n') {
                end += 1;
            }
        }
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Models often start `old_string`/`new_string` mid-line: the first line carries no indentation
/// while every later line keeps the file's full (absolute) indentation. Returns the file's
/// first-line indentation when `old_norm` has exactly that shape for match `m` (every non-blank
/// tail line's indentation equals the file line it matched), so callers can re-anchor both strings.
fn absolute_tail_first_indent<'t>(
    text: &'t str,
    m: &MatchedSpan,
    old_norm: &str,
    new_norm: &str,
) -> Option<&'t str> {
    fn leading_ws(line: &str) -> &str {
        &line[..line.len() - line.trim_start_matches([' ', '\t']).len()]
    }
    let window: Vec<&str> = text[m.byte_start..m.byte_end].lines().collect();
    let old_lines: Vec<&str> = old_norm.lines().collect();
    if window.len() != old_lines.len() || window.len() < 2 {
        return None;
    }
    let first_ws = leading_ws(window[0]);
    if first_ws.is_empty()
        || !leading_ws(old_lines[0]).is_empty()
        || new_norm.lines().next().is_some_and(|l| !leading_ws(l).is_empty())
    {
        return None;
    }
    let mut tail = old_lines
        .iter()
        .zip(&window)
        .skip(1)
        .filter(|(o, _)| !o.trim().is_empty())
        .peekable();
    tail.peek()?;
    tail.all(|(o, w)| leading_ws(o) == leading_ws(w)).then_some(first_ws)
}

/// Formats 1-based line numbers (and brief previews when few) for ambiguous edit matches.
fn format_ambiguous_match_locations(text: &str, byte_positions: &[usize]) -> String {
    let mut lines = Vec::with_capacity(byte_positions.len().min(6));
    for &pos in byte_positions.iter().take(6) {
        let clamped = pos.min(text.len());
        let line_no = text[..clamped].bytes().filter(|&b| b == b'\n').count() + 1;
        lines.push(line_no);
    }
    let list = lines
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if byte_positions.len() > 6 {
        format!("lines {list}, …")
    } else {
        format!("lines {list}")
    }
}

/// Detects when a model accidentally copied `42: ` or `    42\t` line-number prefixes into `old_string`.
fn looks_like_line_numbered_snippet(old_lines: &[&str]) -> bool {
    let non_empty: Vec<&str> = old_lines.iter().copied().filter(|l| !l.trim().is_empty()).collect();
    if non_empty.is_empty() {
        return false;
    }
    let numbered = non_empty
        .iter()
        .filter(|line| {
            let trimmed = line.trim_start();
            let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
            if digits == 0 || digits > 6 {
                return false;
            }
            let rest = &trimmed[digits..];
            rest.starts_with(": ") || rest.starts_with('\t') || rest.starts_with(" | ")
        })
        .count();
    numbered == non_empty.len() || (non_empty.len() >= 2 && numbered * 2 >= non_empty.len())
}

/// Splits a code line into identifier/number tokens and individual punctuation tokens into `toks`
/// so punctuation-dense lines (`self.client.request("foo",params)`) score accurately instead of
/// collapsing to a single whitespace-delimited token.
fn tokenize_code_line_append<'a>(s: &'a str, cap: usize, toks: &mut Vec<&'a str>) {
    let start_len = toks.len();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (toks.len() - start_len) < cap {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b.is_ascii_alphanumeric() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(&s[start..i]);
        } else {
            let ch_len = s[i..].chars().next().map_or(1, char::len_utf8);
            toks.push(&s[i..i + ch_len]);
            i += ch_len;
        }
    }
}

fn tokenize_code_line_into<'a>(s: &'a str, cap: usize, toks: &mut Vec<&'a str>) {
    toks.clear();
    tokenize_code_line_append(s, cap, toks);
}

fn tokenize_code_line_sorted(s: &str, cap: usize) -> Vec<&str> {
    if s.is_empty() {
        return Vec::new();
    }
    let mut toks = Vec::new();
    tokenize_code_line_into(s, cap, &mut toks);
    toks.sort_unstable();
    toks
}

/// Order-sensitive LCS token similarity (`2 * lcs / (|a| + |b|)`) reusing caller-provided scratch
/// buffers so transposed expressions such as `return a - b;` vs `return b - a;` cannot score 1.0
/// and trigger a silent mis-edit.
fn token_similarity_with_scratch<'a, 'b>(
    a: &'a str,
    b: &'b str,
    a_toks: &mut Vec<&'a str>,
    b_toks: &mut Vec<&'b str>,
    prev: &mut Vec<usize>,
    curr: &mut Vec<usize>,
) -> f32 {
    if a == b {
        return 1.0;
    }
    tokenize_code_line_into(a, 64, a_toks);
    tokenize_code_line_into(b, 64, b_toks);
    if a_toks.is_empty() || b_toks.is_empty() {
        return 0.0;
    }
    let m = a_toks.len();
    let n = b_toks.len();
    prev.clear();
    prev.resize(n + 1, 0);
    curr.clear();
    curr.resize(n + 1, 0);
    for i in 1..=m {
        for j in 1..=n {
            curr[j] = if a_toks[i - 1] == b_toks[j - 1] {
                prev[j - 1] + 1
            } else {
                prev[j].max(curr[j - 1])
            };
        }
        std::mem::swap(prev, curr);
        curr.fill(0);
    }
    let lcs = prev[n];
    (2.0 * lcs as f32) / (m + n) as f32
}

/// O(|a| + |b|) multiset token overlap over pre-sorted token slices (zero heap allocations).
fn token_similarity_sorted_slices(a_toks: &[&str], b_toks: &[&str]) -> f32 {
    if a_toks.is_empty() || b_toks.is_empty() {
        return 0.0;
    }
    let total = a_toks.len() + b_toks.len();
    let mut common = 0usize;
    let (mut i, mut j) = (0usize, 0usize);
    while i < a_toks.len() && j < b_toks.len() {
        match a_toks[i].cmp(b_toks[j]) {
            std::cmp::Ordering::Equal => {
                common += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    (2.0 * common as f32) / total as f32
}

/// Finds the closest line window in `text` to `old_lines` to give the model a concise hint.
fn closest_snippet_hint(text: &str, spans: &[LineSpan], old_lines: &[&str]) -> Option<String> {
    // Skip expensive fuzzy scan on huge files.
    if spans.is_empty() || spans.len() > MAX_FUZZY_SCAN_LINES {
        return None;
    }
    let non_empty_old: Vec<&str> = old_lines
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if non_empty_old.is_empty() {
        return None;
    }
    let window = old_lines.len().clamp(1, 12).min(spans.len());
    let target_count = non_empty_old.len().min(window);
    let target_lines = &non_empty_old[..target_count];
    let target_tokens: Vec<Vec<&str>> = target_lines
        .iter()
        .map(|l| tokenize_code_line_sorted(l, 64))
        .collect();

    // Pre-tokenize and sort each file line once into a single flat buffer (2 allocations instead of
    // up to 25,000 per-line Vecs) so every window comparison is O(T) two-pointer merge.
    let file_trimmed: Vec<&str> = spans
        .iter()
        .map(|s| text[s.start..s.content_end].trim())
        .collect();
    let mut flat_file_tokens: Vec<&str> = Vec::with_capacity(file_trimmed.len().saturating_mul(8));
    let mut file_token_ranges: Vec<(usize, usize)> = Vec::with_capacity(file_trimmed.len());
    for &l in &file_trimmed {
        if l.is_empty() {
            file_token_ranges.push((0, 0));
            continue;
        }
        let start = flat_file_tokens.len();
        tokenize_code_line_append(l, 64, &mut flat_file_tokens);
        let end = flat_file_tokens.len();
        flat_file_tokens[start..end].sort_unstable();
        file_token_ranges.push((start, end));
    }

    let mut best_score = 0.0f32;
    let mut best_idx = 0usize;

    for i in 0..spans.len() {
        if file_trimmed[i].is_empty() {
            continue;
        }
        let mut score = 0.0f32;
        let mut f_idx = i;
        let max_scan = (i + window + 4).min(spans.len());
        for off in 0..target_count {
            while f_idx < max_scan && file_trimmed[f_idx].is_empty() {
                f_idx += 1;
            }
            if f_idx >= max_scan {
                break;
            }
            let line = file_trimmed[f_idx];
            if line == target_lines[off] {
                score += 1.0;
            } else {
                let (ts, te) = file_token_ranges[f_idx];
                score += token_similarity_sorted_slices(
                    &flat_file_tokens[ts..te],
                    &target_tokens[off],
                );
            }
            f_idx += 1;
        }
        let avg = score / target_count as f32;
        if avg > best_score {
            best_score = avg;
            best_idx = i;
        }
    }

    if best_score < 0.35 {
        return None;
    }
    let start_line = best_idx.saturating_sub(1);
    let end_line = (best_idx + window + 1).min(spans.len());
    let mut hint = format!(
        "Closest lines ({}–{}, copy verbatim):\n",
        start_line + 1,
        end_line
    );
    for span in &spans[start_line..end_line] {
        hint.push_str(&text[span.start..span.content_end]);
        hint.push('\n');
    }
    Some(hint)
}

/// Generates a concise unified diff between `before` and `after`, capped at `max_lines`.
pub fn unified_diff(path: &str, before: &str, after: &str, context: usize, max_lines: usize) -> String {
    let a: Vec<&str> = before.lines().collect();
    let b: Vec<&str> = after.lines().collect();
    if a == b {
        return String::new();
    }

    // Trim shared prefix and suffix so LCS stays small and fast even on large files.
    let mut prefix = 0;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < (a.len() - prefix)
        && suffix < (b.len() - prefix)
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let a_mid = &a[prefix..a.len() - suffix];
    let b_mid = &b[prefix..b.len() - suffix];

    #[derive(Clone, Copy)]
    enum Op {
        Equal(usize, usize),
        Delete(usize),
        Insert(usize),
    }

    fn diff_lcs(a: &[&str], b: &[&str], a_off: usize, b_off: usize, ops: &mut Vec<Op>) {
        let m = a.len();
        let n = b.len();
        let mut dp = vec![0u32; (m + 1) * (n + 1)];
        let idx = |i: usize, j: usize| i * (n + 1) + j;
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[idx(i, j)] = if a[i] == b[j] {
                    dp[idx(i + 1, j + 1)] + 1
                } else {
                    dp[idx(i + 1, j)].max(dp[idx(i, j + 1)])
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < m && j < n {
            if a[i] == b[j] {
                ops.push(Op::Equal(a_off + i, b_off + j));
                i += 1;
                j += 1;
            } else if dp[idx(i + 1, j)] >= dp[idx(i, j + 1)] {
                ops.push(Op::Delete(a_off + i));
                i += 1;
            } else {
                ops.push(Op::Insert(b_off + j));
                j += 1;
            }
        }
        while i < m {
            ops.push(Op::Delete(a_off + i));
            i += 1;
        }
        while j < n {
            ops.push(Op::Insert(b_off + j));
            j += 1;
        }
    }

    /// Finds the longest strictly-increasing sequence of lines occurring exactly once in both `a`
    /// and `b` (Patience diff anchors), returning `(a_idx, b_idx)` pairs in ascending order.
    fn patience_anchors(a: &[&str], b: &[&str]) -> Vec<(usize, usize)> {
        use std::collections::HashMap;
        let mut a_counts: HashMap<&str, (usize, usize)> = HashMap::with_capacity(a.len());
        for (i, &line) in a.iter().enumerate() {
            a_counts
                .entry(line)
                .and_modify(|(c, _)| *c += 1)
                .or_insert((1, i));
        }
        let mut b_counts: HashMap<&str, (usize, usize)> = HashMap::with_capacity(b.len());
        for (j, &line) in b.iter().enumerate() {
            b_counts
                .entry(line)
                .and_modify(|(c, _)| *c += 1)
                .or_insert((1, j));
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (i, &line) in a.iter().enumerate() {
            if a_counts.get(line).is_some_and(|&(c, _)| c == 1)
                && let Some(&(1, j)) = b_counts.get(line)
            {
                pairs.push((i, j));
            }
        }
        if pairs.is_empty() {
            return Vec::new();
        }
        // Longest increasing subsequence on `b_idx` (since `a_idx` is already strictly ascending).
        let mut tails: Vec<usize> = Vec::new(); // indices into `pairs`
        let mut prev: Vec<Option<usize>> = vec![None; pairs.len()];
        for (idx, &(_, bj)) in pairs.iter().enumerate() {
            let pos = tails.partition_point(|&t_idx| pairs[t_idx].1 < bj);
            if pos > 0 {
                prev[idx] = Some(tails[pos - 1]);
            }
            if pos == tails.len() {
                tails.push(idx);
            } else {
                tails[pos] = idx;
            }
        }
        let mut anchors = Vec::with_capacity(tails.len());
        let mut cur = tails.last().copied();
        while let Some(idx) = cur {
            anchors.push(pairs[idx]);
            cur = prev[idx];
        }
        anchors.reverse();
        anchors
    }

    fn diff_mid_slices(
        a: &[&str],
        b: &[&str],
        a_off: usize,
        b_off: usize,
        depth: usize,
        ops: &mut Vec<Op>,
    ) {
        let mut p = 0;
        while p < a.len() && p < b.len() && a[p] == b[p] {
            ops.push(Op::Equal(a_off + p, b_off + p));
            p += 1;
        }
        let a = &a[p..];
        let b = &b[p..];
        let a_off = a_off + p;
        let b_off = b_off + p;

        let mut s = 0;
        while s < a.len() && s < b.len() && a[a.len() - 1 - s] == b[b.len() - 1 - s] {
            s += 1;
        }
        let a_mid = &a[..a.len() - s];
        let b_mid = &b[..b.len() - s];

        if a_mid.is_empty() {
            for j in 0..b_mid.len() {
                ops.push(Op::Insert(b_off + j));
            }
        } else if b_mid.is_empty() {
            for i in 0..a_mid.len() {
                ops.push(Op::Delete(a_off + i));
            }
        } else if a_mid.len().saturating_mul(b_mid.len()) <= 200_000 {
            diff_lcs(a_mid, b_mid, a_off, b_off, ops);
        } else if depth >= MAX_DIFF_RECURSION_DEPTH {
            for i in 0..a_mid.len() {
                ops.push(Op::Delete(a_off + i));
            }
            for j in 0..b_mid.len() {
                ops.push(Op::Insert(b_off + j));
            }
        } else {
            let anchors = patience_anchors(a_mid, b_mid);
            if anchors.is_empty() {
                for i in 0..a_mid.len() {
                    ops.push(Op::Delete(a_off + i));
                }
                for j in 0..b_mid.len() {
                    ops.push(Op::Insert(b_off + j));
                }
            } else {
                let mut prev_a = 0usize;
                let mut prev_b = 0usize;
                for (ai, bi) in anchors {
                    diff_mid_slices(
                        &a_mid[prev_a..ai],
                        &b_mid[prev_b..bi],
                        a_off + prev_a,
                        b_off + prev_b,
                        depth + 1,
                        ops,
                    );
                    ops.push(Op::Equal(a_off + ai, b_off + bi));
                    prev_a = ai + 1;
                    prev_b = bi + 1;
                }
                diff_mid_slices(
                    &a_mid[prev_a..],
                    &b_mid[prev_b..],
                    a_off + prev_a,
                    b_off + prev_b,
                    depth + 1,
                    ops,
                );
            }
        }

        for k in 0..s {
            ops.push(Op::Equal(a_off + a_mid.len() + k, b_off + b_mid.len() + k));
        }
    }

    let prefix_ctx_start = prefix.saturating_sub(context);
    let suffix_ctx_len = suffix.min(context);
    let mut ops: Vec<Op> = Vec::with_capacity(
        (prefix - prefix_ctx_start) + a_mid.len() + b_mid.len() + suffix_ctx_len,
    );
    for i in prefix_ctx_start..prefix {
        ops.push(Op::Equal(i, i));
    }

    // Use LCS directly for modest regions; for widely separated multi-hunk edits in large files,
    // split recursively on unique matching anchor lines (Patience diff) so unchanged middle lines
    // never degrade into giant fake delete/insert blocks.
    diff_mid_slices(a_mid, b_mid, prefix, prefix, 0, &mut ops);

    for k in 0..suffix_ctx_len {
        ops.push(Op::Equal(a.len() - suffix + k, b.len() - suffix + k));
    }

    // Group non-Equal ops into hunks with `context` surrounding lines.
    let changed: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (!matches!(op, Op::Equal(_, _))).then_some(i))
        .collect();
    if changed.is_empty() {
        return String::new();
    }

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for pos in changed {
        let start = pos.saturating_sub(context);
        let end = (pos + context + 1).min(ops.len());
        if let Some(last) = ranges.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            ranges.push((start, end));
        }
    }

    let mut out_lines = vec![format!("--- {path}"), format!("+++ {path}")];
    for (start, end) in ranges {
        let slice = &ops[start..end];
        let a_count = slice.iter().filter(|op| !matches!(op, Op::Insert(_))).count();
        let b_count = slice.iter().filter(|op| !matches!(op, Op::Delete(_))).count();
        let a_start = if a_count == 0 {
            ops[..start]
                .iter()
                .rev()
                .find_map(|op| match *op {
                    Op::Equal(ai, _) | Op::Delete(ai) => Some(ai + 1),
                    Op::Insert(_) => None,
                })
                .unwrap_or(prefix_ctx_start)
        } else {
            slice
                .iter()
                .find_map(|op| match *op {
                    Op::Equal(ai, _) | Op::Delete(ai) => Some(ai + 1),
                    Op::Insert(_) => None,
                })
                .unwrap_or(1)
        };
        let b_start = if b_count == 0 {
            ops[..start]
                .iter()
                .rev()
                .find_map(|op| match *op {
                    Op::Equal(_, bi) | Op::Insert(bi) => Some(bi + 1),
                    Op::Delete(_) => None,
                })
                .unwrap_or(prefix_ctx_start)
        } else {
            slice
                .iter()
                .find_map(|op| match *op {
                    Op::Equal(_, bi) | Op::Insert(bi) => Some(bi + 1),
                    Op::Delete(_) => None,
                })
                .unwrap_or(1)
        };
        out_lines.push(format!("@@ -{a_start},{a_count} +{b_start},{b_count} @@"));
        for op in slice {
            match *op {
                Op::Equal(ai, _) => out_lines.push(format!(" {}", a[ai])),
                Op::Delete(ai) => out_lines.push(format!("-{}", a[ai])),
                Op::Insert(bi) => out_lines.push(format!("+{}", b[bi])),
            }
            if out_lines.len() >= max_lines {
                out_lines.push("… [diff truncated]".into());
                return out_lines.join("\n");
            }
        }
    }
    out_lines.join("\n")
}

/// Default upper bound (2 MiB) on file sizes read for interactive diff previews.
pub const MAX_PREVIEW_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Result of computing a workspace-contained preview for a pending `edit` or `write` tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditPreview {
    /// Original `path` argument from the tool call (trimmed).
    pub rel_path: String,
    /// Resolved path joined against `workspace_root`.
    pub resolved_path: PathBuf,
    /// Previous text (`None` for a brand-new `write` target, `Some(...)` for an existing file or
    /// fallback `old_string`).
    pub old_text: Option<String>,
    /// Resulting preview text (or fallback `new_string`).
    pub new_text: String,
    /// Precomputed unified diff when an `edit` applied cleanly against the current file contents.
    pub applied_diff: Option<String>,
    /// `true` when an `edit` could not apply against the on-disk/virtual file and fell back to the
    /// raw `old_string` → `new_string` pair.
    pub is_fallback: bool,
}

/// Safely previews a pending `edit` or `write` tool call inside `workspace_root`, failing closed if
/// the target escapes the canonicalized workspace root or exceeds `max_file_bytes`.
///
/// When `virtual_files` is supplied (e.g. ACP chained edits before approval), updated file contents
/// within `max_file_bytes` are tracked under the canonicalized target path so subsequent edits to
/// the same file preview cumulatively.
pub fn preview_edit_or_write(
    workspace_root: &Path,
    name: &str,
    args: &Value,
    max_file_bytes: u64,
    virtual_files: Option<&mut HashMap<PathBuf, String>>,
) -> Option<EditPreview> {
    preview_edit_or_write_with_rules(
        workspace_root,
        name,
        args,
        max_file_bytes,
        virtual_files,
        None,
    )
}

/// Variant of [`preview_edit_or_write`] that also enforces workspace [`crate::path_rules::PathBoundaryRules`],
/// returning `None` if the target matches any `hidden_paths` or `write_protected_paths` rule so
/// hidden file contents never leak into approval diff previews.
pub fn preview_edit_or_write_with_rules(
    workspace_root: &Path,
    name: &str,
    args: &Value,
    max_file_bytes: u64,
    virtual_files: Option<&mut HashMap<PathBuf, String>>,
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
) -> Option<EditPreview> {
    if !matches!(name, "edit" | "write") {
        return None;
    }
    let rel_path = args.get("path").and_then(Value::as_str)?.trim();
    if rel_path.is_empty() {
        return None;
    }
    let candidate = Path::new(rel_path);
    let resolved = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        workspace_root.join(candidate)
    };
    // Enforce workspace containment before reading disk so a prompt-injected tool call targeting
    // outside files (including via dangling symlinks) can never escape containment or exfiltrate
    // file contents into a permission/diff preview.
    let ws_canon = std::fs::canonicalize(workspace_root).ok()?;
    let real_target = crate::fs_util::resolve_real_path(&resolved)?;
    if !real_target.starts_with(&ws_canon) {
        return None;
    }
    if let Some(rules) = path_rules
        && !rules.is_empty()
    {
        let lexical_target = crate::path_rules::lexical_normalize(&resolved);
        let lexical_root = crate::path_rules::lexical_normalize(workspace_root);
        let roots = [ws_canon.clone(), lexical_root];
        if rules.matching_write_protected_rule(&real_target, &roots).is_some()
            || rules.matching_write_protected_rule(&lexical_target, &roots).is_some()
        {
            return None;
        }
    }
    let on_disk_path = std::fs::canonicalize(&resolved)
        .ok()
        .filter(|c| c.starts_with(&ws_canon));
    let cache_key = on_disk_path.clone().unwrap_or(real_target);

    let existing: Option<String> = if let Some(cached) = virtual_files
        .as_deref()
        .and_then(|cache| cache.get(&cache_key).cloned())
    {
        Some(cached)
    } else if let Some(canon_path) = on_disk_path {
        Some(crate::fs_util::read_bounded_utf8(&canon_path, max_file_bytes as usize, true).ok()?)
    } else {
        None
    };

    match name {
        "write" => {
            let new_content = args.get("content").and_then(Value::as_str)?;
            let append = args.get("append").and_then(Value::as_bool).unwrap_or(false);
            let final_text = if append {
                match &existing {
                    Some(prev) => format!("{prev}{new_content}"),
                    None => new_content.to_string(),
                }
            } else {
                new_content.to_string()
            };
            if (final_text.len() as u64) > max_file_bytes {
                if let Some(cache) = virtual_files {
                    cache.remove(&cache_key);
                }
                return None;
            }
            if let Some(cache) = virtual_files {
                cache.insert(cache_key, final_text.clone());
            }
            Some(EditPreview {
                rel_path: rel_path.to_string(),
                resolved_path: resolved,
                old_text: existing,
                new_text: final_text,
                applied_diff: None,
                is_fallback: false,
            })
        }
        "edit" => {
            let base_text = existing.as_deref().unwrap_or("");
            let has_single_old = args
                .get("old_string")
                .and_then(Value::as_str)
                .is_some();
            let has_single_start_ref = args
                .get("start_ref")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if let Some(edits_arr) = args
                .get("edits")
                .and_then(Value::as_array)
                .filter(|arr| !((has_single_old || has_single_start_ref) && arr.is_empty()))
            {
                let is_hashline_batch = edits_arr
                    .first()
                    .and_then(Value::as_object)
                    .is_some_and(|o| o.contains_key("start_ref"));
                if is_hashline_batch {
                    let specs: Vec<HashlineEditSpec> = edits_arr
                        .iter()
                        .map(|item| serde_json::from_value(item.clone()).ok())
                        .collect::<Option<Vec<_>>>()?;
                    if specs.is_empty() {
                        return None;
                    }
                    let outcome = apply_hashline_edits(rel_path, base_text, &specs).ok()?;
                    if (outcome.updated.len() as u64) > max_file_bytes {
                        if let Some(cache) = virtual_files {
                            cache.remove(&cache_key);
                        }
                        return None;
                    }
                    if let Some(cache) = virtual_files {
                        cache.insert(cache_key, outcome.updated.clone());
                    }
                    return Some(EditPreview {
                        rel_path: rel_path.to_string(),
                        resolved_path: resolved,
                        old_text: Some(base_text.to_string()),
                        new_text: outcome.updated,
                        applied_diff: Some(outcome.diff),
                        is_fallback: false,
                    });
                }
                let specs: Vec<EditSpec> = edits_arr
                    .iter()
                    .map(|item| {
                        Some(EditSpec {
                            old_string: item.get("old_string")?.as_str()?.to_string(),
                            new_string: item.get("new_string")?.as_str()?.to_string(),
                            replace_all: item
                                .get("replace_all")
                                .and_then(Value::as_bool)
                                .unwrap_or(false),
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                if specs.is_empty() {
                    return None;
                }
                if let Ok(outcome) = apply_multi_edit(rel_path, base_text, &specs) {
                    if (outcome.updated.len() as u64) > max_file_bytes {
                        if let Some(cache) = virtual_files {
                            cache.remove(&cache_key);
                        }
                        return None;
                    }
                    if let Some(cache) = virtual_files {
                        cache.insert(cache_key, outcome.updated.clone());
                    }
                    return Some(EditPreview {
                        rel_path: rel_path.to_string(),
                        resolved_path: resolved,
                        old_text: Some(base_text.to_string()),
                        new_text: outcome.updated,
                        applied_diff: Some(outcome.diff),
                        is_fallback: false,
                    });
                }
                return Some(EditPreview {
                    rel_path: rel_path.to_string(),
                    resolved_path: resolved,
                    old_text: Some(specs[0].old_string.clone()),
                    new_text: specs[0].new_string.clone(),
                    applied_diff: None,
                    is_fallback: true,
                });
            }

            if has_single_start_ref
                && let Some(start_ref) = args.get("start_ref").and_then(Value::as_str)
            {
                let spec = HashlineEditSpec {
                    start_ref: start_ref.to_string(),
                    end_ref: args
                        .get("end_ref")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    new_string: args
                        .get("new_string")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    after: args.get("after").and_then(Value::as_bool).unwrap_or(false),
                };
                let outcome = apply_hashline_edits(rel_path, base_text, &[spec]).ok()?;
                if (outcome.updated.len() as u64) > max_file_bytes {
                    if let Some(cache) = virtual_files {
                        cache.remove(&cache_key);
                    }
                    return None;
                }
                if let Some(cache) = virtual_files {
                    cache.insert(cache_key, outcome.updated.clone());
                }
                return Some(EditPreview {
                    rel_path: rel_path.to_string(),
                    resolved_path: resolved,
                    old_text: Some(base_text.to_string()),
                    new_text: outcome.updated,
                    applied_diff: Some(outcome.diff),
                    is_fallback: false,
                });
            }

            let old_s = args.get("old_string").and_then(Value::as_str)?;
            let new_s = args.get("new_string").and_then(Value::as_str)?;
            let replace_all = args
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Ok(outcome) = apply_edit(rel_path, base_text, old_s, new_s, replace_all) {
                if (outcome.updated.len() as u64) > max_file_bytes {
                    if let Some(cache) = virtual_files {
                        cache.remove(&cache_key);
                    }
                    return None;
                }
                if let Some(cache) = virtual_files {
                    cache.insert(cache_key, outcome.updated.clone());
                }
                Some(EditPreview {
                    rel_path: rel_path.to_string(),
                    resolved_path: resolved,
                    old_text: Some(base_text.to_string()),
                    new_text: outcome.updated,
                    applied_diff: Some(outcome.diff),
                    is_fallback: false,
                })
            } else {
                Some(EditPreview {
                    rel_path: rel_path.to_string(),
                    resolved_path: resolved,
                    old_text: Some(old_s.to_string()),
                    new_text: new_s.to_string(),
                    applied_diff: None,
                    is_fallback: true,
                })
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_edit_produces_unified_diff() {
        let src = "fn one() {}\nfn two() {}\nfn three() {}\n";
        let out = apply_edit("src/lib.rs", src, "fn two() {}", "fn second() {}", false).unwrap();
        assert_eq!(out.strategy, MatchStrategy::Exact);
        assert_eq!(out.replacements, 1);
        assert!(out.updated.contains("fn second() {}"));
        assert!(out.diff.contains("-fn two() {}"));
        assert!(out.diff.contains("+fn second() {}"));
    }

    #[test]
    fn indentation_normalized_edit_preserves_file_indentation() {
        let src = "mod inner {\n    fn hello() {\n        println!(\"hi\");\n    }\n}\n";
        // Model omits the 4-space outer indent.
        let old = "fn hello() {\n    println!(\"hi\");\n}";
        let new = "fn hello() {\n    println!(\"hello world\");\n}";
        let out = apply_edit("src/lib.rs", src, old, new, false).unwrap();
        assert_eq!(out.strategy, MatchStrategy::IndentationNormalized);
        assert_eq!(
            out.updated,
            "mod inner {\n    fn hello() {\n        println!(\"hello world\");\n    }\n}\n"
        );
    }

    #[test]
    fn block_anchor_recovers_small_middle_typo() {
        let src = "fn compute(x: i32) -> i32 {\n    let a = x + 1;\n    let b = a * 2;\n    b\n}\n";
        let old = "fn compute(x: i32) -> i32 {\n    let a = x + 1;\n    let b = a * 3;\n    b\n}";
        let new = "fn compute(x: i32) -> i32 {\n    (x + 1) * 2\n}";
        let out = apply_edit("src/lib.rs", src, old, new, false).unwrap();
        assert_eq!(out.strategy, MatchStrategy::BlockAnchor);
        assert!(out.updated.contains("(x + 1) * 2"));
    }

    #[test]
    fn multi_edit_is_atomic_on_error() {
        let src = "let a = 1;\nlet b = 2;\n";
        let specs = vec![
            EditSpec { old_string: "let a = 1;".into(), new_string: "let a = 10;".into(), replace_all: false },
            EditSpec { old_string: "let z = 99;".into(), new_string: "let z = 0;".into(), replace_all: false },
        ];
        let err = apply_multi_edit("src/lib.rs", src, &specs).unwrap_err();
        assert!(err.contains("edit #2"), "{err}");
    }

    #[test]
    fn miss_returns_closest_snippet_hint() {
        let src = "fn alpha() {\n    let count = 42;\n    println!(\"{count}\");\n}\n";
        let err = apply_edit("src/lib.rs", src, "let count = 99;\nprintln!(\"{count}\");", "let count = 0;", false)
            .unwrap_err();
        assert!(err.contains("Closest lines"), "{err}");
        assert!(err.contains("let count = 42;"), "{err}");
    }

    #[test]
    fn indentation_normalized_handles_blank_and_unicode_ws_first_line() {
        // Leading empty line followed by 4-space indented line must not corrupt file or panic.
        let src = "\n    let x = 1;\n    let y = 2;\n";
        let old = "\nlet x = 1;\nlet y = 2;";
        let new = "\nlet x = 10;\nlet y = 20;";
        let out = apply_edit("src/lib.rs", src, old, new, false).unwrap();
        assert_eq!(out.updated, "\n    let x = 10;\n    let y = 20;\n");

        // Leading Unicode whitespace (`\u{3000}` is 3 UTF-8 bytes) with 2-space subsequent indent must not panic.
        let src_u = "\u{3000}\n  let a = 1;\n";
        let old_u = "\nlet a = 1;";
        let new_u = "\nlet a = 2;";
        let out_u = apply_edit("src/lib.rs", src_u, old_u, new_u, false).unwrap();
        assert_eq!(out_u.updated, "\n  let a = 2;\n");
    }

    #[test]
    fn indented_replacement_with_smaller_or_different_indent_is_not_double_indented() {
        let src = "mod inner {\n    fn hello() {\n        println!(\"hi\");\n    }\n}\n";
        // `old_string` has 8 spaces indent while `new_string` has 2 spaces indent.
        let old = "        fn hello() {\n            println!(\"hi\");\n        }";
        let new = "  fn hello() {\n      println!(\"bye\");\n  }";
        let out = apply_edit("src/lib.rs", src, old, new, false).unwrap();
        assert_eq!(out.strategy, MatchStrategy::IndentationNormalized);
        assert_eq!(
            out.updated,
            "mod inner {\n    fn hello() {\n        println!(\"bye\");\n    }\n}\n"
        );

        // Tab-indented `old_string` with space-indented `new_string` against a 2-space file.
        let src_sp = "fn outer() {\n  if cond {\n    work();\n  }\n}\n";
        let old_tab = "\tif cond {\n\t  work();\n\t}";
        let new_sp = "    if cond {\n      better();\n    }";
        let out_sp = apply_edit("src/lib.rs", src_sp, old_tab, new_sp, false).unwrap();
        assert_eq!(
            out_sp.updated,
            "fn outer() {\n  if cond {\n    better();\n  }\n}\n"
        );
    }

    #[test]
    fn indentation_sensitive_files_skip_line_trimmed_but_keep_indentation_normalized() {
        assert!(is_indentation_sensitive_path("scripts/deploy.py"));
        assert!(is_indentation_sensitive_path("config.yaml"));
        assert!(is_indentation_sensitive_path("Makefile"));
        assert!(!is_indentation_sensitive_path("src/main.rs"));

        // Mismatched relative indentation in Python must NOT match via `LineTrimmed`.
        let py = "def f():\n    if cond:\n        a = 1\n    b = 2\n";
        let wrong_rel_indent = "if cond:\n  a = 1\n  b = 2";
        assert!(
            apply_edit("scripts/app.py", py, wrong_rel_indent, "if cond:\n  a = 2\n  b = 3", false)
                .is_err(),
            "Python edit with flattened relative indentation must be rejected"
        );

        // Uniformly shifted Python block still succeeds via `IndentationNormalized`.
        let shifted = "if cond:\n    a = 1\nb = 2";
        let out = apply_edit("scripts/app.py", py, shifted, "if cond:\n    a = 9\nb = 2", false)
            .expect("uniformly shifted Python block should succeed");
        assert_eq!(out.strategy, MatchStrategy::IndentationNormalized);
        assert!(out.updated.contains("        a = 9\n    b = 2\n"));
    }

    #[test]
    fn mixed_eol_file_preserves_lf_on_exact_match_and_allows_crlf_to_lf_conversion() {
        let mixed = "fn a() {}\nconst HTTP: &str = \"GET / HTTP/1.1\\r\\n\";\nfn b() {\r\n}\nfn c() {}\nfn d() {}\n";
        let out = apply_edit("src/lib.rs", mixed, "fn c() {}\nfn d() {}", "fn c() {\n    ok();\n}\nfn d() {}", false)
            .expect("verbatim LF match in mixed-EOL file must succeed");
        assert_eq!(out.strategy, MatchStrategy::Exact);
        assert!(out.updated.contains("fn c() {\n    ok();\n}\nfn d() {}"));
        assert!(!out.updated.contains("ok();\r\n"));

        // Explicit CRLF -> LF conversion should actually convert rather than no-op.
        let crlf_file = "a\r\nb\r\nc\r\n";
        let conv = apply_edit("f.txt", crlf_file, "a\r\nb", "a\nb", false).unwrap();
        assert_eq!(conv.updated, "a\nb\r\nc\r\n");
    }

    #[test]
    fn single_line_to_multiline_exact_edit_preserves_pure_crlf_file() {
        let crlf = "fn main() {\r\n    let x = 1;\r\n}\r\n";
        let out = apply_edit(
            "src/main.rs",
            crlf,
            "let x = 1;",
            "let x = 1;\n    let y = 2;",
            false,
        )
        .unwrap();
        assert_eq!(out.strategy, MatchStrategy::Exact);
        assert_eq!(
            out.updated,
            "fn main() {\r\n    let x = 1;\r\n    let y = 2;\r\n}\r\n"
        );
    }

    #[test]
    fn unified_diff_emits_compact_hunks_for_widely_separated_edits_in_large_file() {
        let mut lines: Vec<String> = (1..=2_000)
            .map(|i| format!("fn item_{i}() -> usize {{ {i} }}"))
            .collect();
        let before = format!("{}\n", lines.join("\n"));
        lines[99] = "fn item_100() -> usize { 1000 }".into();
        lines[999] = "fn item_1000() -> usize { 9999 }".into();
        lines[1899] = "fn item_1900() -> usize { 19000 }".into();
        let after = format!("{}\n", lines.join("\n"));

        let diff = unified_diff("src/big.rs", &before, &after, 2, 160);
        let hunk_count = diff.lines().filter(|l| l.starts_with("@@ ")).count();
        assert_eq!(hunk_count, 3, "expected 3 crisp hunks, got:\n{diff}");
        assert!(diff.contains("-fn item_100() -> usize { 100 }"));
        assert!(diff.contains("+fn item_100() -> usize { 1000 }"));
        assert!(diff.contains("+fn item_1000() -> usize { 9999 }"));
        assert!(diff.contains("+fn item_1900() -> usize { 19000 }"));
        assert!(
            !diff.contains("-fn item_500()"),
            "unchanged middle lines must never be emitted as deletions:\n{diff}"
        );
        assert!(
            diff.lines().count() < 35,
            "diff should stay compact (<35 lines), got {}:\n{diff}",
            diff.lines().count()
        );
    }

    #[test]
    fn multi_edit_skips_unchanged_hunk_when_other_hunks_apply() {
        let src = "let a = 1;\nlet b = 2;\nlet c = 3;\n";
        let specs = vec![
            EditSpec {
                old_string: "let a = 1;".into(),
                new_string: "let a = 10;".into(),
                replace_all: false,
            },
            EditSpec {
                old_string: "let b = 2;".into(),
                new_string: "let b = 2;".into(),
                replace_all: false,
            },
            EditSpec {
                old_string: "let c = 3;".into(),
                new_string: "let c = 30;".into(),
                replace_all: false,
            },
        ];
        let out = apply_multi_edit("src/lib.rs", src, &specs).unwrap();
        assert_eq!(out.updated, "let a = 10;\nlet b = 2;\nlet c = 30;\n");
        assert_eq!(out.replacements, 2);
        assert_eq!(out.skipped_unchanged, vec![2]);
        assert!(out.diff.contains("+let a = 10;"));
        assert!(out.diff.contains("+let c = 30;"));
    }

    #[test]
    fn multi_edit_errors_when_all_hunks_are_unchanged() {
        let src = "let a = 1;\nlet b = 2;\n";
        let specs = vec![
            EditSpec {
                old_string: "let a = 1;".into(),
                new_string: "let a = 1;".into(),
                replace_all: false,
            },
            EditSpec {
                old_string: "let b = 2;".into(),
                new_string: "let b = 2;".into(),
                replace_all: false,
            },
        ];
        let err = apply_multi_edit("src/lib.rs", src, &specs).unwrap_err();
        assert!(err.contains("edit #1") && err.contains("same"), "{err}");
    }

    #[test]
    fn multi_edit_remains_atomic_when_later_hunk_fails_after_skipped_noop() {
        let src = "let a = 1;\nlet b = 2;\n";
        let specs = vec![
            EditSpec {
                old_string: "let a = 1;".into(),
                new_string: "let a = 1;".into(),
                replace_all: false,
            },
            EditSpec {
                old_string: "let missing = 99;".into(),
                new_string: "let missing = 100;".into(),
                replace_all: false,
            },
        ];
        let err = apply_multi_edit("src/lib.rs", src, &specs).unwrap_err();
        assert!(err.contains("edit #2"), "{err}");
    }

    #[test]
    fn fuzzy_indentation_match_rejects_noop_and_multi_edit_skips_it() {
        let src = "    let x = 1;\n    let y = 2;\n";
        // Different indentation in old_string vs new_string, but after indentation normalization
        // the replacement produces byte-identical output.
        let err = apply_edit("src/lib.rs", src, "        let x = 1;", "    let x = 1;", false)
            .unwrap_err();
        assert!(err.contains("no change"), "{err}");

        // In multi-edit, the fuzzy no-op hunk is skipped cleanly when another hunk applies.
        let specs = vec![
            EditSpec {
                old_string: "        let x = 1;".into(),
                new_string: "    let x = 1;".into(),
                replace_all: false,
            },
            EditSpec {
                old_string: "    let y = 2;".into(),
                new_string: "    let y = 20;".into(),
                replace_all: false,
            },
        ];
        let outcome = apply_multi_edit("src/lib.rs", src, &specs).unwrap();
        assert_eq!(outcome.skipped_unchanged, vec![1]);
        assert_eq!(outcome.updated, "    let x = 1;\n    let y = 20;\n");
    }

    #[test]
    fn mid_line_old_string_with_absolute_tail_indent_is_not_double_indented() {
        // Trailing whitespace in the file forces the LineTrimmed fallback.
        let src = "impl Foo {\n    fn bar(&self) {\n        let x = 1;  \n        self.baz(x);\n    }\n}\n";
        let old = "fn bar(&self) {\n        let x = 1;\n        self.baz(x);\n    }";
        let new = "fn bar(&self) {\n        let x = 2;\n        self.baz(x);\n    }";
        let outcome = apply_edit("src/lib.rs", src, old, new, false).unwrap();
        assert_eq!(outcome.strategy, MatchStrategy::LineTrimmed);
        assert_eq!(
            outcome.updated,
            "impl Foo {\n    fn bar(&self) {\n        let x = 2;\n        self.baz(x);\n    }\n}\n"
        );

        // Same shape via BlockAnchor (one interior line differs), including a new added line.
        let src = "mod m {\n    fn run() {\n        let a = compute(1, 2);\n        let b = a + 1;\n        finish(b);\n    }\n}\n";
        let old = "fn run() {\n        let a = compute(1, 3);\n        let b = a + 1;\n        finish(b);\n    }";
        let new = "fn run() {\n        let a = compute(1, 2);\n        let b = a + 1;\n        log(b);\n        finish(b);\n    }";
        let outcome = apply_edit("src/lib.rs", src, old, new, false).unwrap();
        assert_eq!(outcome.strategy, MatchStrategy::BlockAnchor);
        assert_eq!(
            outcome.updated,
            "mod m {\n    fn run() {\n        let a = compute(1, 2);\n        let b = a + 1;\n        log(b);\n        finish(b);\n    }\n}\n"
        );

        // A window that ends on a less-indented line keeps the first line's indentation too.
        let src = "impl Foo {\n    fn bar(&self) {\n        go();  \n    }\n}\n";
        let old = "fn bar(&self) {\n        go();\n    }\n}";
        let new = "fn bar(&self) {\n        go_fast();\n    }\n}";
        let outcome = apply_edit("src/lib.rs", src, old, new, false).unwrap();
        assert_eq!(
            outcome.updated,
            "impl Foo {\n    fn bar(&self) {\n        go_fast();\n    }\n}\n"
        );
    }

    #[test]
    fn zero_indent_old_string_does_not_double_indent_file_indented_replacement() {
        let src = "def f():\n    x = 1\n    y = 2\n";
        // Model omits outer 4-space indent in old_string but writes new_string at file's 4-space indent.
        let outcome = apply_edit("app.py", src, "x = 1\ny = 2", "    x = 10\n    y = 20", false).unwrap();
        assert_eq!(outcome.updated, "def f():\n    x = 10\n    y = 20\n");

        // Ambiguous matches report line numbers.
        let dup_src = "let a = 1;\nlet b = 2;\nlet a = 1;\n";
        let err = apply_edit("src/lib.rs", dup_src, "let a = 1;", "let a = 3;", false).unwrap_err();
        assert!(err.contains("lines 1, 3"), "{err}");

        // Pasted line-number prefixes get a clear hint on miss.
        let err = apply_edit("src/lib.rs", dup_src, "1: let a = 1;\n2: let b = 2;", "x", false)
            .unwrap_err();
        assert!(err.contains("line-number prefixes"), "{err}");

        // Closest-lines hint emits verbatim code without `{line_no:>6}\t` gutters that poison retries.
        let miss_src = "fn compute_total(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        let err = apply_edit(
            "src/lib.rs",
            miss_src,
            "fn compute_total(a: i32, b: i32) -> i64 {\n    a * b\n}",
            "x",
            false,
        )
        .unwrap_err();
        assert!(err.contains("Closest lines"), "{err}");
        assert!(err.contains("fn compute_total(a: i32, b: i32) -> i32 {"), "{err}");
        assert!(!err.contains("\tfn compute_total"), "closest snippet must not include tab line-number gutter: {err}");

        // Model omits 8-space outer indent in old_string and guesses 4-space indent in new_string:
        // must normalize cleanly to 8 spaces instead of double-indenting to 12 spaces.
        let deep = "def outer():\n    def inner():\n        x = 1\n        y = 2\n";
        let deep_out = apply_edit("app.py", deep, "x = 1\ny = 2", "    x = 10\n    y = 20", false).unwrap();
        assert_eq!(
            deep_out.updated,
            "def outer():\n    def inner():\n        x = 10\n        y = 20\n"
        );
    }

    #[test]
    fn unified_diff_caps_deep_patience_recursion_without_stack_overflow() {
        // Construct an input with 75 nested unique anchors that only become unique one level at a
        // time, with a 500x500 mismatching tail so every level exceeds the 200_000 LCS threshold.
        let levels = MAX_DIFF_RECURSION_DEPTH + 12;
        let mut a: Vec<String> = Vec::new();
        let mut b: Vec<String> = Vec::new();
        for k in 0..levels {
            a.push(format!("LEFT_A_{k}"));
            b.push(format!("LEFT_B_{k}"));
            if k + 1 < levels {
                let next_anchor = format!("ANCHOR_{}", k + 1);
                a.push(next_anchor.clone());
                b.push(next_anchor);
            }
            let anchor = format!("ANCHOR_{k}");
            a.push(anchor.clone());
            b.push(anchor);
        }
        for i in 0..500 {
            a.push(format!("TAIL_A_{i}"));
            b.push(format!("TAIL_B_{i}"));
        }
        let before = a.join("\n");
        let after = b.join("\n");

        let diff = unified_diff("deep.txt", &before, &after, 0, 10_000);
        // Depth 0..63 anchors are matched as Equal (not emitted as deletions).
        assert!(!diff.contains("-ANCHOR_0\n"), "depth 0 anchor should match");
        // Beyond MAX_DIFF_RECURSION_DEPTH, recursion stops and falls back to flat delete+insert.
        let deep_anchor = format!("-ANCHOR_{}", MAX_DIFF_RECURSION_DEPTH + 2);
        assert!(
            diff.contains(&deep_anchor),
            "anchor past recursion depth cap should fall back to flat delete+insert"
        );
    }

    #[test]
    fn token_similarity_sorted_slices_counts_multiset_overlap_accurately() {
        let a = tokenize_code_line_sorted("foo(x, x, y)", 64);
        let b = tokenize_code_line_sorted("foo(x, y, z)", 64);
        // 8 tokens each: foo, (, x, ,, x, ,, y, ) vs foo, (, x, ,, y, ,, z, )
        // Common multiset tokens: foo, (, x, ,, ,, y, ) -> 7 -> 2*7 / (8 + 8) = 14/16 = 0.875
        let sim = token_similarity_sorted_slices(&a, &b);
        assert!((sim - (14.0 / 16.0)).abs() < 1e-5, "got {sim}");
        assert_eq!(token_similarity_sorted_slices(&[], &b), 0.0);
    }

    #[test]
    fn hashline_edits_replace_insert_delete_and_reject_stale_hashes() {
        let src = "fn alpha() {\n    let x = 1;\n    let y = 2;\n    println!(\"{x} {y}\");\n}\n";
        let hash2 = line_content_hash("    let x = 1;");
        assert!(hash2.bytes().all(|b| b.is_ascii_lowercase()), "hash should be 2 letters: {hash2}");
        let h2 = format!("2:{hash2}");
        let h3 = format!("3:{}", line_content_hash("    let y = 2;"));
        let h4 = format!("4:{}", line_content_hash("    println!(\"{x} {y}\");"));

        // 1. Multi-hunk replace + insert_after applied atomically bottom-up with updated anchors.
        let out = apply_hashline_edits(
            "src/lib.rs",
            src,
            &[
                HashlineEditSpec {
                    start_ref: h2.clone(),
                    end_ref: Some(h3.clone()),
                    new_string: "    let x = 10;\n    let y = 20;".into(),
                    after: false,
                },
                HashlineEditSpec {
                    start_ref: h4.clone(),
                    end_ref: None,
                    new_string: "    // done".into(),
                    after: true,
                },
            ],
        )
        .unwrap();
        assert_eq!(out.strategy, MatchStrategy::Hashline);
        assert_eq!(
            out.updated,
            "fn alpha() {\n    let x = 10;\n    let y = 20;\n    println!(\"{x} {y}\");\n    // done\n}\n"
        );
        let anchors = out.updated_anchors.as_deref().expect("expected updated anchors");
        assert!(anchors.contains("Updated anchors (+1 lines, 6 total lines)"), "{anchors}");
        assert!(anchors.contains("// done"), "{anchors}");

        // 2. Shifted line number with unique exact hash safely auto-relocates (e.g. after earlier edit).
        let shifted = apply_hashline_edits(
            "src/lib.rs",
            src,
            &[HashlineEditSpec {
                start_ref: format!("4:{hash2}"), // actually on line 2
                end_ref: None,
                new_string: "    let x = 77;".into(),
                after: false,
            }],
        )
        .unwrap();
        assert!(shifted.updated.contains("    let x = 77;\n"), "{}", shifted.updated);

        // 3. Stale hash not present nearby is rejected with fresh nearby hashlines.
        let unused_hash = ["zz", "pp", "mm", "qq", "vv", "rr"]
            .into_iter()
            .find(|&cand| src.lines().all(|l| line_content_hash(l) != cand))
            .unwrap();
        let err = apply_hashline_edits(
            "src/lib.rs",
            src,
            &[HashlineEditSpec {
                start_ref: format!("2:{unused_hash}"),
                end_ref: None,
                new_string: "    let x = 99;".into(),
                after: false,
            }],
        )
        .unwrap_err();
        assert!(err.contains("stale hash"), "{err}");
        assert!(err.contains(&h2), "error should show fresh line anchor: {err}");

        // 4. Omitted `end_ref` guard catches multi-line replacement duplicating following lines.
        let dup_err = apply_hashline_edits(
            "src/lib.rs",
            src,
            &[HashlineEditSpec {
                start_ref: h2.clone(),
                end_ref: None,
                new_string: "    let x = 10;\n    let y = 2;\n    println!(\"{x} {y}\");".into(),
                after: false,
            }],
        )
        .unwrap_err();
        assert!(dup_err.contains("`end_ref` was omitted"), "{dup_err}");

        // 5. Accidental pasted hashline gutters in `new_string` are stripped cleanly.
        let stripped = apply_hashline_edits(
            "src/lib.rs",
            src,
            &[HashlineEditSpec {
                start_ref: h2,
                end_ref: None,
                new_string: "2:zm|    let x = 42;".into(),
                after: false,
            }],
        )
        .unwrap();
        assert!(stripped.updated.contains("    let x = 42;\n"));
        assert!(!stripped.updated.contains("2:zm|"));
    }

    #[test]
    fn hashline_edits_reject_interleaved_overlaps_preserve_majority_eol_and_allow_closing_braces() {
        let src = (1..=10)
            .map(|i| format!("line_{i}"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let href = |ln: usize| format!("{ln}:{}", line_content_hash(&format!("line_{ln}")));

        // 1. Overlapping replace ranges separated by an `after: true` hunk must return Err (never panic).
        let err = apply_hashline_edits(
            "a.rs",
            &src,
            &[
                HashlineEditSpec {
                    start_ref: href(1),
                    end_ref: Some(href(10)),
                    new_string: "all".into(),
                    after: false,
                },
                HashlineEditSpec {
                    start_ref: href(3),
                    end_ref: None,
                    new_string: "mid".into(),
                    after: true,
                },
                HashlineEditSpec {
                    start_ref: href(6),
                    end_ref: Some(href(10)),
                    new_string: "tail".into(),
                    after: false,
                },
            ],
        )
        .unwrap_err();
        assert!(err.contains("overlapping") || err.contains("inside replaced range"), "{err}");

        // 2. An `after: true` hunk strictly inside a multi-line replacement range must return Err.
        let inner_after_err = apply_hashline_edits(
            "a.rs",
            &src,
            &[
                HashlineEditSpec {
                    start_ref: href(2),
                    end_ref: Some(href(5)),
                    new_string: "replaced".into(),
                    after: false,
                },
                HashlineEditSpec {
                    start_ref: href(3),
                    end_ref: None,
                    new_string: "inserted".into(),
                    after: true,
                },
            ],
        )
        .unwrap_err();
        assert!(inner_after_err.contains("inside replaced range"), "{inner_after_err}");

        // 3. Majority-LF file with one stray CRLF line keeps LF on edited lines, preserves
        // untouched line endings verbatim, and still rejects no-op edits.
        let mixed = "a\nb\nc\r\nd\ne\n";
        let mixed_out = apply_hashline_edits(
            "mixed.txt",
            mixed,
            &[HashlineEditSpec {
                start_ref: format!("2:{}", line_content_hash("b")),
                end_ref: None,
                new_string: "B".into(),
                after: false,
            }],
        )
        .unwrap();
        assert_eq!(
            mixed_out.updated, "a\nB\nc\r\nd\ne\n",
            "should preserve majority LF on edited lines and untouched EOLs"
        );
        let mixed_noop = apply_hashline_edits(
            "mixed.txt",
            mixed,
            &[HashlineEditSpec {
                start_ref: format!("2:{}", line_content_hash("b")),
                end_ref: None,
                new_string: "b".into(),
                after: false,
            }],
        )
        .unwrap_err();
        assert!(mixed_noop.contains("made no changes"), "{mixed_noop}");

        // Inverted range (`end_ref < start_ref`) must be rejected immediately without relocation.
        let inverted = apply_hashline_edits(
            "mixed.txt",
            mixed,
            &[HashlineEditSpec {
                start_ref: format!("4:{}", line_content_hash("d")),
                end_ref: Some(format!("2:{}", line_content_hash("b"))),
                new_string: "X".into(),
                after: false,
            }],
        )
        .unwrap_err();
        assert!(inverted.contains("is before start line"), "{inverted}");

        // 4. Omitted-`end_ref` guard does not falsely reject expanding a statement before two `}` lines.
        let braces = "fn f() {\n    if ok {\n        do_work();\n    }\n}\n";
        let brace_out = apply_hashline_edits(
            "b.rs",
            braces,
            &[HashlineEditSpec {
                start_ref: format!("3:{}", line_content_hash("        do_work();")),
                end_ref: None,
                new_string: "        if ready {\n            do_work();\n        }".into(),
                after: false,
            }],
        )
        .unwrap();
        assert!(brace_out.updated.contains("if ready {\n"), "{}", brace_out.updated);
    }

    #[test]
    fn mixed_eol_indented_deletion_does_not_leave_stray_blank_line() {
        // Dominant EOL is `\n`, but the deleted indented line ends with `\r\n`.
        let content = "fn main() {\n    let a = 1;\n    let drop_me = 2;\r\n    let b = 3;\n}\n";
        let res = apply_edit(
            "mixed.rs",
            content,
            "  let drop_me = 2;\n",
            "",
            false,
        )
        .unwrap();
        assert_eq!(res.updated, "fn main() {\n    let a = 1;\n    let b = 3;\n}\n");
    }

    #[test]
    fn preview_edit_or_write_enforces_containment_and_virtual_chaining() {
        let base = std::env::temp_dir().join(format!(
            "entropy-edit-preview-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        std::fs::create_dir_all(ws.join("sub")).unwrap();
        let outside = base.join("secret.txt");
        std::fs::write(&outside, "SECRET").unwrap();
        std::fs::write(ws.join("a.txt"), "hello\n").unwrap();

        // Outside paths must fail closed.
        assert!(
            preview_edit_or_write(
                &ws,
                "write",
                &serde_json::json!({ "path": outside.display().to_string(), "content": "x" }),
                MAX_PREVIEW_FILE_BYTES,
                None,
            )
            .is_none()
        );
        assert!(
            preview_edit_or_write(
                &ws,
                "write",
                &serde_json::json!({ "path": "../secret.txt", "content": "x" }),
                MAX_PREVIEW_FILE_BYTES,
                None,
            )
            .is_none()
        );

        // Safe relative normalization through an existing subdir stays inside workspace.
        let nested_new = preview_edit_or_write(
            &ws,
            "write",
            &serde_json::json!({ "path": "sub/../created.txt", "content": "new\n" }),
            MAX_PREVIEW_FILE_BYTES,
            None,
        )
        .expect("safe sub/../created.txt inside workspace should preview");
        assert_eq!(nested_new.old_text, None);
        assert_eq!(nested_new.new_text, "new\n");

        // Oversized existing file returns None rather than pretending file is new.
        assert!(
            preview_edit_or_write(
                &ws,
                "write",
                &serde_json::json!({ "path": "a.txt", "content": "x" }),
                2,
                None,
            )
            .is_none()
        );

        // Chained virtual_files edits accumulate without touching disk.
        let mut virtual_files = HashMap::new();
        let p1 = preview_edit_or_write(
            &ws,
            "edit",
            &serde_json::json!({ "path": "a.txt", "old_string": "hello", "new_string": "hi" }),
            MAX_PREVIEW_FILE_BYTES,
            Some(&mut virtual_files),
        )
        .unwrap();
        assert_eq!(p1.old_text.as_deref(), Some("hello\n"));
        assert_eq!(p1.new_text, "hi\n");
        let p2 = preview_edit_or_write(
            &ws,
            "edit",
            &serde_json::json!({ "path": "a.txt", "old_string": "hi", "new_string": "hey" }),
            MAX_PREVIEW_FILE_BYTES,
            Some(&mut virtual_files),
        )
        .unwrap();
        assert_eq!(p2.old_text.as_deref(), Some("hi\n"));
        assert_eq!(p2.new_text, "hey\n");

        // Empty `edits: []` + blank `start_ref: ""` falls through to `old_string`/`new_string`, matching `Workspace::edit`.
        let p3 = preview_edit_or_write(
            &ws,
            "edit",
            &serde_json::json!({
                "path": "a.txt",
                "edits": [],
                "start_ref": "  ",
                "old_string": "hey",
                "new_string": "yo"
            }),
            MAX_PREVIEW_FILE_BYTES,
            Some(&mut virtual_files),
        )
        .unwrap();
        assert_eq!(p3.new_text, "yo\n");

        // Growing a cached virtual file past `max_file_bytes` fails closed and evicts the stale cache entry.
        assert!(
            preview_edit_or_write(
                &ws,
                "write",
                &serde_json::json!({ "path": "a.txt", "content": "0123456789abcdef" }),
                8,
                Some(&mut virtual_files),
            )
            .is_none()
        );
        assert!(virtual_files.is_empty());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn unified_diff_emits_standard_zero_count_hunk_starts() {
        let from_empty = unified_diff("f.txt", "", "a\nb\n", 3, 100);
        assert!(
            from_empty.contains("@@ -0,0 +1,2 @@"),
            "expected @@ -0,0 +1,2 @@, got:\n{from_empty}"
        );

        let to_empty = unified_diff("f.txt", "a\nb\n", "", 3, 100);
        assert!(
            to_empty.contains("@@ -1,2 +0,0 @@"),
            "expected @@ -1,2 +0,0 @@, got:\n{to_empty}"
        );

        let pure_insert = unified_diff("f.txt", "a\nb\nc\n", "a\nb\nX\nc\n", 0, 100);
        assert!(
            pure_insert.contains("@@ -2,0 +3,1 @@"),
            "expected @@ -2,0 +3,1 @@, got:\n{pure_insert}"
        );

        let pure_delete = unified_diff("f.txt", "a\nb\nX\nc\n", "a\nb\nc\n", 0, 100);
        assert!(
            pure_delete.contains("@@ -3,1 +2,0 @@"),
            "expected @@ -3,1 +2,0 @@, got:\n{pure_delete}"
        );
    }

    #[test]
    fn preview_edit_fails_closed_when_edits_array_contains_malformed_hunk() {
        let base = std::env::temp_dir().join(format!(
            "entropy-preview-malformed-hunk-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("a.txt"), "hello\nworld\n").unwrap();
        let mut virtual_files = std::collections::HashMap::new();

        // Replace-mode batch with one valid hunk and one malformed hunk (missing `new_string`)
        // must fail closed (`None`) and leave `virtual_files` untouched.
        assert!(
            preview_edit_or_write(
                &base,
                "edit",
                &serde_json::json!({
                    "path": "a.txt",
                    "edits": [
                        { "old_string": "hello", "new_string": "hi" },
                        { "old_string": "world" }
                    ]
                }),
                MAX_PREVIEW_FILE_BYTES,
                Some(&mut virtual_files),
            )
            .is_none()
        );
        assert!(virtual_files.is_empty());

        // Hashline batch with one valid hunk and one malformed hunk must also fail closed.
        let r1 = format!("1:{}", line_content_hash_raw("hello"));
        assert!(
            preview_edit_or_write(
                &base,
                "edit",
                &serde_json::json!({
                    "path": "a.txt",
                    "edits": [
                        { "start_ref": r1, "new_string": "hi" },
                        { "bad_field": 123 }
                    ]
                }),
                MAX_PREVIEW_FILE_BYTES,
                Some(&mut virtual_files),
            )
            .is_none()
        );
        assert!(virtual_files.is_empty());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn indentation_normalized_edit_preserves_intentional_dedent_below_old_indent() {
        let content = "if True:\n    if flag:\n        x = 1\n        y = 2\n";
        let outcome = apply_edit(
            "app.py",
            content,
            "    x = 1\n    y = 2",
            "    x = 1\ny = 2",
            false,
        )
        .expect("indentation-normalized edit should succeed");
        assert_eq!(outcome.strategy, MatchStrategy::IndentationNormalized);
        assert_eq!(
            outcome.updated,
            "if True:\n    if flag:\n        x = 1\n    y = 2\n"
        );
    }
}
