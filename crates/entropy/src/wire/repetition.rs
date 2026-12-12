//! Lightweight streaming repetition-loop guard for local and cloud model outputs.
//!
//! Monitors both assistant content and reasoning streams incrementally during SSE consumption
//! using two complementary detectors:
//! 1. **Line-level repeated-line detector** — catches consecutive identical lines and short
//!    multi-line cycles while ignoring benign short, blank, table, and code-fence lines.
//! 2. **Non-overlapping ~60-char sliding-window dominance check** — catches single-line or
//!    unformatted token/phrase loops without newlines over the recent output tail.
//!
//! When triggered, the caller aborts the stalled HTTP stream early, truncates to the preserved
//! non-degenerate prefix, drops any partial tool calls, and emits a clear notice.

use std::collections::{HashMap, VecDeque};

use crate::engine::{StopReason, StreamReply, ToolCall};

/// Minimum trimmed line length (in Unicode scalar values) considered by the line detector.
const MIN_LINE_CHARS: usize = 20;
/// Minimum alphanumeric characters required on a line before tracking it for repetition.
const MIN_LINE_ALNUM: usize = 6;
/// Consecutive identical non-ignored lines required to trigger an immediate abort.
const CONSECUTIVE_LINE_LIMIT: usize = 5;
/// Number of recent non-ignored lines tracked for cyclic repetition detection.
const RECENT_LINE_WINDOW: usize = 36;
/// Frequency threshold in the recent window when line diversity is low (e.g. A/B or A/B/C cycles).
const WINDOW_LINE_REPEAT_LOW_DIVERSITY: usize = 6;
/// Unconditional frequency threshold for a single normalized line in the recent window.
const WINDOW_LINE_REPEAT_HARD: usize = 8;

/// Probe length (in chars) for the non-overlapping sliding-window dominance detector.
const SLIDING_WINDOW_CHARS: usize = 60;
/// Maximum recent tail length (in chars) inspected by the sliding-window detector.
const TAIL_WINDOW_CHARS: usize = 1_800;
/// Minimum tail length (in chars) before running the sliding-window dominance check.
const MIN_TAIL_CHARS: usize = 480;
/// Byte stride between incremental sliding-window tail checks.
const TAIL_CHECK_STRIDE_BYTES: usize = 96;
/// Minimum non-overlapping probe matches required for the primary dominance threshold.
const SLIDING_MIN_OCCURRENCES: usize = 6;
/// Fraction of the inspected tail window dominated by non-overlapping probe matches.
const SLIDING_DOMINANCE_RATIO: f64 = 0.45;
/// Higher-count fallback for slightly longer repeating periods (~100-170 chars).
const SLIDING_HIGH_OCCURRENCES: usize = 8;
const SLIDING_HIGH_DOMINANCE_RATIO: f64 = 0.35;

/// Which output channel entered a degenerate repetition loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepetitionChannel {
    Content,
    Reasoning,
    ToolArgs,
}

impl RepetitionChannel {
    pub fn label(self) -> &'static str {
        match self {
            Self::Content => "assistant output",
            Self::Reasoning => "reasoning",
            Self::ToolArgs => "tool call arguments",
        }
    }
}

/// Which detector identified the repetition loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepetitionKind {
    RepeatedLines,
    SlidingWindow,
}

/// Metadata returned when the streaming repetition guard aborts a stalled generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepetitionAbort {
    pub channel: RepetitionChannel,
    pub kind: RepetitionKind,
    /// Byte offset within `channel`'s text buffer where the non-degenerate prefix ends.
    pub truncate_at_byte: usize,
    /// Short human-readable diagnostic summary.
    pub detail: String,
}

impl RepetitionAbort {
    /// Human-readable one-line summary suitable for [`crate::engine::HarnessEvent::Notice`].
    pub fn summary(&self) -> String {
        format!("{} — {}", self.channel.label(), self.detail)
    }
}

/// Incremental repetition detector for a single text channel (`content` or `reasoning`).
#[derive(Debug)]
pub struct RepetitionDetector {
    channel: RepetitionChannel,
    scanned_bytes: usize,
    newline_scan_offset: usize,
    in_code_fence: bool,
    recent_lines: VecDeque<(String, usize)>,
    recent_counts: HashMap<String, usize>,
    last_norm_line: Option<String>,
    consecutive_count: usize,
    consecutive_second_start: usize,
    last_tail_check_bytes: usize,
}

impl RepetitionDetector {
    pub fn new(channel: RepetitionChannel) -> Self {
        Self {
            channel,
            scanned_bytes: 0,
            newline_scan_offset: 0,
            in_code_fence: false,
            recent_lines: VecDeque::with_capacity(RECENT_LINE_WINDOW + 1),
            recent_counts: HashMap::new(),
            last_norm_line: None,
            consecutive_count: 0,
            consecutive_second_start: 0,
            last_tail_check_bytes: 0,
        }
    }

    /// Incrementally inspects `text` (the full accumulated channel buffer so far) and returns
    /// `Some(RepetitionAbort)` as soon as a degenerate repetition loop is detected.
    pub fn check(&mut self, text: &str) -> Option<RepetitionAbort> {
        if let Some(hit) = self.check_new_lines(text) {
            return Some(hit);
        }
        if text.len() >= self.last_tail_check_bytes.saturating_add(TAIL_CHECK_STRIDE_BYTES) {
            self.last_tail_check_bytes = text.len();
            if let Some(hit) = self.check_sliding_tail(text) {
                return Some(hit);
            }
        }
        None
    }

    fn check_new_lines(&mut self, text: &str) -> Option<RepetitionAbort> {
        if self.newline_scan_offset >= text.len() {
            return None;
        }
        let mut cursor = self.scanned_bytes;
        let mut search_from = self.newline_scan_offset.max(cursor);
        while let Some(rel_nl) = text[search_from..].find('\n') {
            let line_start = cursor;
            let line_end = search_from + rel_nl;
            let raw_line = &text[line_start..line_end];
            cursor = line_end + 1;
            search_from = cursor;
            self.scanned_bytes = cursor;
            self.newline_scan_offset = cursor;

            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                // Blank lines between repeated paragraphs should not reset a consecutive streak.
                continue;
            }
            if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                self.in_code_fence = !self.in_code_fence;
                self.last_norm_line = None;
                self.consecutive_count = 0;
                continue;
            }
            if is_ignored_line(trimmed) {
                // Benign structural lines (short code lines, fences, markdown tables) reset
                // consecutive streaks so normal code blocks never false-positive.
                self.last_norm_line = None;
                self.consecutive_count = 0;
                continue;
            }

            let norm = trimmed.to_string();
            if self.last_norm_line.as_deref() == Some(norm.as_str()) {
                self.consecutive_count += 1;
                if self.consecutive_count == 2 {
                    self.consecutive_second_start = line_start;
                }
            } else {
                self.last_norm_line = Some(norm.clone());
                self.consecutive_count = 1;
                self.consecutive_second_start = line_start;
            }

            self.recent_lines.push_back((norm.clone(), line_start));
            *self.recent_counts.entry(norm.clone()).or_insert(0) += 1;
            if self.recent_lines.len() > RECENT_LINE_WINDOW
                && let Some((evicted, _)) = self.recent_lines.pop_front()
                && let Some(cnt) = self.recent_counts.get_mut(&evicted)
            {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.recent_counts.remove(&evicted);
                }
            }

            if self.consecutive_count >= CONSECUTIVE_LINE_LIMIT {
                return Some(RepetitionAbort {
                    channel: self.channel,
                    kind: RepetitionKind::RepeatedLines,
                    truncate_at_byte: self.consecutive_second_start,
                    detail: format!("repeated identical line {}× in a row", self.consecutive_count),
                });
            }

            let count = self.recent_counts.get(&norm).copied().unwrap_or(0);
            let window_len = self.recent_lines.len();
            let unique_len = self.recent_counts.len();
            let low_diversity = unique_len * 2 <= window_len;
            let hard_outside_code = !self.in_code_fence
                && count >= WINDOW_LINE_REPEAT_HARD
                && unique_len * 3 <= window_len * 2;
            if hard_outside_code || (count >= WINDOW_LINE_REPEAT_LOW_DIVERSITY && low_diversity) {
                let truncate_at = self
                    .recent_lines
                    .iter()
                    .filter(|(l, _)| l == &norm)
                    .nth(1)
                    .map_or(line_start, |(_, pos)| *pos);
                return Some(RepetitionAbort {
                    channel: self.channel,
                    kind: RepetitionKind::RepeatedLines,
                    truncate_at_byte: truncate_at,
                    detail: format!(
                        "line repeated {count}× within last {window_len} lines"
                    ),
                });
            }
        }
        self.newline_scan_offset = text.len();
        None
    }

    fn check_sliding_tail(&self, text: &str) -> Option<RepetitionAbort> {
        let (tail_start, tail, tail_chars) = recent_tail_chars(text, TAIL_WINDOW_CHARS);
        if tail_chars < MIN_TAIL_CHARS {
            return None;
        }

        // Check up to 3 shifted ~60-char probes near the end of the tail so mid-word chunk
        // boundaries or single trailing glitches do not mask a repeating loop.
        for shift in [0usize, 30, 60] {
            if tail_chars < SLIDING_WINDOW_CHARS + shift {
                continue;
            }
            let end_char = tail_chars - shift;
            let start_char = end_char - SLIDING_WINDOW_CHARS;
            let Some(probe) = slice_by_char_range(tail, start_char, end_char) else {
                continue;
            };
            if is_ignored_probe(probe) {
                continue;
            }
            let matches: Vec<usize> = tail.match_indices(probe).map(|(idx, _)| idx).collect();
            let occ = matches.len();
            if occ < SLIDING_MIN_OCCURRENCES {
                continue;
            }
            let coverage = (occ * SLIDING_WINDOW_CHARS) as f64 / (tail_chars as f64);
            let dominated = (occ >= SLIDING_MIN_OCCURRENCES && coverage >= SLIDING_DOMINANCE_RATIO)
                || (occ >= SLIDING_HIGH_OCCURRENCES && coverage >= SLIDING_HIGH_DOMINANCE_RATIO);
            if dominated {
                // Verify the segments between consecutive occurrences actually repeat (a true loop
                // has identical or low-diversity periods, whereas repeated code boilerplate like
                // `#[serde(...)]` attributes precedes distinct field definitions on every period).
                let total_periods = matches.len().saturating_sub(1);
                let mut distinct_periods = std::collections::HashSet::with_capacity(total_periods);
                for w in matches.windows(2) {
                    distinct_periods.insert(&tail[w[0]..w[1]]);
                }
                if total_periods >= 2 && distinct_periods.len() * 2 > total_periods {
                    continue;
                }
                // Keep everything before the repetition plus the first clean period.
                let truncate_at = tail_start + matches[1];
                return Some(RepetitionAbort {
                    channel: self.channel,
                    kind: RepetitionKind::SlidingWindow,
                    truncate_at_byte: truncate_at,
                    detail: format!(
                        "~{SLIDING_WINDOW_CHARS}-char phrase repeated {occ}× ({}% of recent output)",
                        (coverage * 100.0).round() as usize
                    ),
                });
            }
        }
        None
    }
}

/// Multi-channel guard tracking assistant content, reasoning, and streaming tool-call arguments.
#[derive(Debug)]
pub struct StreamRepetitionGuard {
    content: RepetitionDetector,
    reasoning: RepetitionDetector,
    tool_args: Vec<RepetitionDetector>,
}

impl Default for StreamRepetitionGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamRepetitionGuard {
    pub fn new() -> Self {
        Self {
            content: RepetitionDetector::new(RepetitionChannel::Content),
            reasoning: RepetitionDetector::new(RepetitionChannel::Reasoning),
            tool_args: Vec::new(),
        }
    }

    /// Checks accumulated `content` and `reasoning` buffers and returns the first loop hit.
    pub fn check(&mut self, content: &str, reasoning: &str) -> Option<RepetitionAbort> {
        if let Some(hit) = self.reasoning.check(reasoning) {
            return Some(hit);
        }
        self.content.check(content)
    }

    /// Checks accumulated `content`, `reasoning`, and streaming `calls` argument buffers.
    pub fn check_with_calls(
        &mut self,
        content: &str,
        reasoning: &str,
        calls: &[ToolCall],
    ) -> Option<RepetitionAbort> {
        if let Some(hit) = self.check(content, reasoning) {
            return Some(hit);
        }
        if self.tool_args.len() < calls.len() {
            self.tool_args.resize_with(calls.len(), || {
                RepetitionDetector::new(RepetitionChannel::ToolArgs)
            });
        }
        for (idx, call) in calls.iter().enumerate() {
            if call.arguments.len() >= MIN_TAIL_CHARS
                && let Some(hit) = self.tool_args[idx].check(&call.arguments)
            {
                return Some(hit);
            }
        }
        None
    }
}

/// Applies a detected [`RepetitionAbort`] to an in-progress stream reply:
/// truncates the offending channel back to its non-degenerate prefix, discards any partial
/// tool calls so corrupted JSON never enters history, and sets [`StopReason::RepetitionLoop`].
pub fn apply_repetition_abort(
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
    abort: RepetitionAbort,
) {
    match abort.channel {
        RepetitionChannel::Content => {
            let cut = floor_char_boundary(&reply.content, abort.truncate_at_byte.min(reply.content.len()));
            reply.content.truncate(cut);
            let trimmed_len = reply.content.trim_end().len();
            reply.content.truncate(trimmed_len);
        }
        RepetitionChannel::Reasoning => {
            let cut = floor_char_boundary(&reply.reasoning, abort.truncate_at_byte.min(reply.reasoning.len()));
            reply.reasoning.truncate(cut);
            let trimmed_len = reply.reasoning.trim_end().len();
            reply.reasoning.truncate(trimmed_len);
            reply.reasoning_blocks.clear();
            reply.reasoning_signature = None;
        }
        RepetitionChannel::ToolArgs => {
            // Tool call arguments are dropped entirely below so no partial/looping JSON enters history.
        }
    }

    calls.clear();
    reply.calls.clear();
    reply.stop_reason = Some(StopReason::RepetitionLoop);
    reply.repetition_abort = Some(abort);
}

fn is_ignored_line(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
        return true;
    }
    // Markdown table rows or divider lines.
    if (trimmed.starts_with('|') && trimmed.ends_with('|'))
        || trimmed.chars().all(|c| {
            c.is_whitespace() || matches!(c, '|' | '-' | ':' | '+' | '=' | '_' | '*' | '~' | '#')
        })
    {
        return true;
    }
    let mut chars = 0usize;
    let mut alnum = 0usize;
    for ch in trimmed.chars() {
        chars += 1;
        if ch.is_alphanumeric() {
            alnum += 1;
        }
    }
    chars < MIN_LINE_CHARS || alnum < MIN_LINE_ALNUM
}

fn is_ignored_probe(probe: &str) -> bool {
    let mut non_ws = 0usize;
    let mut alnum = 0usize;
    for ch in probe.chars() {
        if !ch.is_whitespace() {
            non_ws += 1;
        }
        if ch.is_alphanumeric() {
            alnum += 1;
        }
    }
    non_ws < 12 || alnum < 8
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn recent_tail_chars(text: &str, max_chars: usize) -> (usize, &str, usize) {
    let mut count = 0usize;
    let mut start_byte = 0usize;
    for (byte_idx, _) in text.char_indices().rev() {
        count += 1;
        start_byte = byte_idx;
        if count >= max_chars {
            break;
        }
    }
    if count < max_chars {
        (0, text, count)
    } else {
        (start_byte, &text[start_byte..], count)
    }
}

fn slice_by_char_range(s: &str, start_char: usize, end_char: usize) -> Option<&str> {
    if start_char >= end_char {
        return None;
    }
    let mut start_byte = None;
    let mut end_byte = None;
    for (ci, (bi, _)) in s.char_indices().enumerate() {
        if ci == start_char {
            start_byte = Some(bi);
        }
        if ci == end_char {
            end_byte = Some(bi);
            break;
        }
    }
    let sb = start_byte?;
    let eb = end_byte.unwrap_or(s.len());
    (sb < eb).then_some(&s[sb..eb])
}
