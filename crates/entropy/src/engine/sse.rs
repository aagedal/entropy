//! OpenAI-compatible SSE stream parsing, token usage telemetry, and stop-reason normalization.

use std::collections::{HashMap, HashSet};

use anyhow::bail;
use serde_json::Value;

use super::ToolCall;

/// Per-stream state for OpenAI Chat Completions SSE tool-call slot tracking.
#[derive(Debug, Default)]
pub(crate) struct OpenAiStreamState {
    /// Maps provider wire `tool_calls[i].index` to the allocated slot in `calls` so gateways
    /// that reuse `index: 0` across distinct tool calls route continuation deltas accurately.
    index_to_slot: HashMap<usize, usize>,
    /// Tracks every slot in `calls` ever claimed via redirection so repeated reuse of `index: 0`
    /// never lets a later unnamed `index: k` collide with an earlier redirected slot.
    redirected_slots: HashSet<usize>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    /// Prompt tokens served from provider prompt cache (`cached_tokens` / `cache_read_input_tokens`)
    /// or local KV cache (`llama-server` `timings.cache_n`).
    pub cached_tokens: u64,
    /// Prompt tokens written into provider prompt cache (e.g. Anthropic `cache_creation_input_tokens`).
    pub cache_write_tokens: u64,
}

impl TokenUsage {
    /// Percentage of prompt tokens served from cache, when both prompt and cached tokens are known.
    pub fn cache_hit_percent(&self) -> Option<u64> {
        if self.prompt_tokens > 0 && self.cached_tokens > 0 {
            Some(((self.cached_tokens.min(self.prompt_tokens) as f64 / self.prompt_tokens as f64) * 100.0).round() as u64)
        } else {
            None
        }
    }
}

/// Normalized reason a model stopped generating a streamed reply across wire protocols.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Normal end of turn (`"stop"`, `"end_turn"`, `"stop_sequence"`, `"completed"`).
    Stop,
    /// Model paused to invoke tool calls (`"tool_calls"`, `"tool_use"`, `"function_call"`).
    ToolCalls,
    /// Output or context token limit reached (`"length"`, `"max_tokens"`, `"max_output_tokens"`).
    Length,
    /// Stream was aborted early by the harness after detecting a degenerate repetition loop.
    RepetitionLoop,
    /// Provider-specific or unrecognized stop reason (e.g. `"content_filter"`, `"refusal"`).
    Other(String),
}

impl StopReason {
    pub fn is_length(&self) -> bool {
        matches!(self, Self::Length)
    }

    pub fn is_refusal(&self) -> bool {
        match self {
            Self::Other(raw) => matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "refusal"
                    | "content_filter"
                    | "safety"
                    | "prohibited_content"
                    | "blocklist"
                    | "spii"
                    | "recitation"
                    | "image_safety"
            ),
            _ => false,
        }
    }

    pub fn from_openai_finish_reason(raw: &str) -> Self {
        match raw {
            "stop" => Self::Stop,
            "tool_calls" | "function_call" => Self::ToolCalls,
            "length" => Self::Length,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn from_anthropic_stop_reason(raw: &str) -> Self {
        match raw {
            "end_turn" | "stop_sequence" => Self::Stop,
            "tool_use" => Self::ToolCalls,
            "max_tokens" | "model_context_window_exceeded" => Self::Length,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn from_responses_status(
        status: Option<&str>,
        incomplete_reason: Option<&str>,
        has_calls: bool,
    ) -> Option<Self> {
        if matches!(incomplete_reason, Some("max_output_tokens" | "length")) {
            return Some(Self::Length);
        }
        match status {
            Some("incomplete") => Some(match incomplete_reason {
                Some(r) if !r.is_empty() => Self::Other(r.to_string()),
                _ => Self::Length,
            }),
            Some("completed") => Some(if has_calls {
                Self::ToolCalls
            } else {
                Self::Stop
            }),
            Some(other) if !other.is_empty() => Some(Self::Other(other.to_string())),
            _ => None,
        }
    }
}

#[derive(Debug, Default)]
pub struct StreamReply {
    pub content: String,
    pub reasoning: String,
    /// Optional cryptographic signature for Anthropic/Gemini thinking blocks (single-block or primary).
    pub reasoning_signature: Option<String>,
    /// Optional structured thinking / `redacted_thinking` blocks preserved verbatim for Anthropic
    /// multi-block interleaved thinking round-trips so signatures are never concatenated.
    pub reasoning_blocks: Vec<Value>,
    pub calls: Vec<ToolCall>,
    pub usage: Option<TokenUsage>,
    /// Normalized stop/finish reason reported by the wire adapter (`Stop`, `ToolCalls`, `Length`,
    /// `RepetitionLoop`, `Other`).
    pub stop_reason: Option<StopReason>,
    /// Set to `true` when an inline `<think>...</think>` block was left unclosed at stream end
    /// (typically because the model hit `max_tokens` mid-thought).
    pub cut_mid_thought: bool,
    /// Populated when the streaming repetition guard aborted the generation early.
    pub repetition_abort: Option<crate::wire::RepetitionAbort>,
    /// Provider-reported reasoning/thinking token count included in `usage.completion_tokens`
    /// (e.g. OpenAI `output_tokens_details.reasoning_tokens`, Gemini `thoughtsTokenCount`).
    pub reasoning_tokens: u64,
    /// Structured refusal message emitted by providers (e.g. OpenAI Chat Completions
    /// `delta.refusal` or Responses API `response.refusal.delta` / `refusal` content part).
    pub refusal: String,
}

impl StreamReply {
    /// Returns true when the server reported output or context truncation (`StopReason::Length`).
    pub fn is_truncated(&self) -> bool {
        self.stop_reason.as_ref().is_some_and(StopReason::is_length)
    }

    /// Returns true when the streaming repetition guard aborted generation early.
    pub fn is_repetition_aborted(&self) -> bool {
        self.repetition_abort.is_some()
            || matches!(self.stop_reason, Some(StopReason::RepetitionLoop))
    }

    /// Returns true when the provider explicitly refused or content-filtered the response.
    pub fn is_refusal(&self) -> bool {
        !self.refusal.trim().is_empty()
            || self.stop_reason.as_ref().is_some_and(StopReason::is_refusal)
    }

    /// Returns true when the model ran out of tokens mid-thought (`reasoning_content` or unclosed
    /// `<think>`) and produced neither visible final content nor tool calls.
    pub fn is_cut_mid_thought(&self) -> bool {
        if self.is_repetition_aborted() || !self.calls.is_empty() || !self.content.trim().is_empty()
        {
            return false;
        }
        self.cut_mid_thought || (self.is_truncated() && !self.reasoning.trim().is_empty())
    }

    /// Returns true when the model ended normally (`StopReason::Stop` / none) after producing only
    /// reasoning tokens with neither visible content nor tool calls (a known local thinking-model
    /// failure mode where EOS fires immediately after `</think>`).
    pub fn is_thinking_only_stop(&self) -> bool {
        if self.is_repetition_aborted()
            || self.is_refusal()
            || self.is_truncated()
            || self.cut_mid_thought
            || !self.calls.is_empty()
            || !self.content.trim().is_empty()
        {
            return false;
        }
        !self.reasoning.trim().is_empty()
    }

    /// Returns true when the provider explicitly stopped due to a malformed/unexpected tool call.
    pub fn is_malformed_tool_call_stop(&self) -> bool {
        matches!(
            &self.stop_reason,
            Some(StopReason::Other(r))
                if matches!(
                    r.trim().to_ascii_lowercase().as_str(),
                    "malformed_function_call" | "unexpected_tool_call"
                )
        )
    }
}

/// Finds a prompt-prefilled closing thinking tag (`</think>`, `</thought>`, `<|/thought|>`,
/// case-insensitive) that has no preceding opening tag and is outside Markdown code fences,
/// inline backtick spans, and quote characters.
///
/// Chat templates for Qwen3/Qwen4/DeepSeek-R1 often pre-fill `<think>\n` in the prompt so local
/// servers without a reasoning parser emit `...reasoning...\n</think>\nanswer` directly in
/// `content`. Requiring a line-start or newline/EOF boundary avoids false positives on normal
/// prose that merely mentions `</think>` mid-sentence.
pub(crate) fn find_unopened_closing_think_tag(raw: &str) -> Option<(usize, usize)> {
    const OPEN_TAGS: &[&str] = &["<think>", "<thought>", "<|thought|>"];
    const CLOSE_TAGS: &[&str] = &["</think>", "</thought>", "<|/thought|>"];

    let bytes = raw.as_bytes();
    // Track unmatched backtick run lengths on the current line (cleared on `\n`) so inline code
    // span detection stays strictly O(N) while a stray backtick in prose never crosses `\n` to
    // pair with backticks in the visible answer after `</think>` or inside a fenced block.
    let mut failed_backtick_runs: std::collections::HashSet<usize> =
        std::collections::HashSet::new();

    let mut i = 0usize;
    let mut at_line_start = true;
    let mut fence: Option<(u8, usize)> = None;

    while i < bytes.len() {
        let b = bytes[i];

        if at_line_start {
            let mut j = i;
            let mut spaces = 0usize;
            while j < bytes.len() && bytes[j] == b' ' && spaces < 3 {
                j += 1;
                spaces += 1;
            }
            if j < bytes.len() && (bytes[j] == b'`' || bytes[j] == b'~') {
                let ch = bytes[j];
                let mut k = j;
                while k < bytes.len() && bytes[k] == ch {
                    k += 1;
                }
                let run = k - j;
                if run >= 3 {
                    if let Some((fch, flen)) = fence {
                        if ch == fch && run >= flen {
                            // Closing fence line (only optional trailing whitespace).
                            let mut rest = k;
                            while rest < bytes.len()
                                && (bytes[rest] == b' ' || bytes[rest] == b'\t' || bytes[rest] == b'\r')
                            {
                                rest += 1;
                            }
                            if rest == bytes.len() || bytes[rest] == b'\n' {
                                fence = None;
                                failed_backtick_runs.clear();
                                i = if rest < bytes.len() { rest + 1 } else { rest };
                                at_line_start = true;
                                continue;
                            }
                        }
                    } else {
                        let mut line_end = k;
                        while line_end < bytes.len() && bytes[line_end] != b'\n' {
                            line_end += 1;
                        }
                        // CommonMark §4.5: a backtick fence info string cannot contain backticks
                        // (prevents inline spans like ```` ```foo``` ```` from opening a fence).
                        if ch == b'~' || !bytes[k..line_end].contains(&b'`') {
                            fence = Some((ch, run));
                            failed_backtick_runs.clear();
                            i = if line_end < bytes.len() {
                                line_end + 1
                            } else {
                                line_end
                            };
                            at_line_start = true;
                            continue;
                        }
                    }
                }
            }
        }

        if fence.is_some() {
            at_line_start = b == b'\n';
            i += 1;
            continue;
        }

        if b == b'`' {
            let mut k = i;
            while k < bytes.len() && bytes[k] == b'`' {
                k += 1;
            }
            let run = k - i;
            if !failed_backtick_runs.contains(&run) {
                let mut p = k;
                let mut found = false;
                while p < bytes.len() && bytes[p] != b'\n' {
                    if bytes[p] == b'`' {
                        let c_start = p;
                        while p < bytes.len() && bytes[p] == b'`' {
                            p += 1;
                        }
                        if p - c_start == run {
                            k = p;
                            found = true;
                            break;
                        }
                    } else {
                        p += 1;
                    }
                }
                if !found {
                    failed_backtick_runs.insert(run);
                }
            }
            at_line_start = false;
            i = k;
            continue;
        }

        if b == b'<' {
            for open in OPEN_TAGS {
                if bytes.len() - i >= open.len()
                    && bytes[i..i + open.len()].eq_ignore_ascii_case(open.as_bytes())
                {
                    let prev_char = i.checked_sub(1).map(|p| bytes[p]);
                    let next_char = bytes.get(i + open.len()).copied();
                    let quoted = matches!(prev_char, Some(b'"' | b'\'' | b'`'))
                        || matches!(next_char, Some(b'"' | b'\'' | b'`'));
                    if !quoted {
                        return None;
                    }
                }
            }
            for close in CLOSE_TAGS {
                if bytes.len() - i >= close.len()
                    && bytes[i..i + close.len()].eq_ignore_ascii_case(close.as_bytes())
                {
                    let prev_char = i.checked_sub(1).map(|p| bytes[p]);
                    let next_char = bytes.get(i + close.len()).copied();
                    let quoted = matches!(prev_char, Some(b'"' | b'\'' | b'`'))
                        && matches!(next_char, Some(b'"' | b'\'' | b'`'));
                    if !quoted {
                        let preceded_by_line_start = {
                            let line_start = raw[..i].rfind('\n').map_or(0, |p| p + 1);
                            raw[line_start..i].bytes().all(|c| c == b' ' || c == b'\t')
                        };
                        let after = &raw[i + close.len()..];
                        let followed_by_newline_or_eof = after
                            .bytes()
                            .find(|&c| c != b' ' && c != b'\t')
                            .is_none_or(|c| c == b'\n' || c == b'\r');
                        if preceded_by_line_start || followed_by_newline_or_eof {
                            return Some((i, close.len()));
                        }
                    }
                }
            }
        }

        if b == b'\n' {
            at_line_start = true;
            failed_backtick_runs.clear();
        } else if !matches!(b, b' ' | b'\t' | b'\r') {
            at_line_start = false;
        }
        i += 1;
    }
    None
}

/// Finds the first closing think tag (`close_tag`, case-insensitive) in `raw` that lies outside
/// Markdown fenced code blocks, inline backtick code spans, and direct quotes (`'...'` / `"..."`).
/// Used after an explicit opening `<think>` / `<thought>` / `<|thought|>` tag so prose mentioning
/// `` `</think>` `` or a fenced snippet containing `</think>` never splits the thought early.
pub(crate) fn find_closing_think_tag(raw: &str, close_tag: &str) -> Option<usize> {
    let bytes = raw.as_bytes();
    let close_bytes = close_tag.as_bytes();
    if bytes.len() < close_bytes.len() {
        return None;
    }
    let mut failed_backtick_runs: std::collections::HashSet<usize> =
        std::collections::HashSet::new();

    let mut i = 0usize;
    let mut at_line_start = true;
    let mut fence: Option<(u8, usize)> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if at_line_start {
            let mut j = i;
            let mut spaces = 0usize;
            while j < bytes.len() && bytes[j] == b' ' && spaces < 3 {
                j += 1;
                spaces += 1;
            }
            if j < bytes.len() && (bytes[j] == b'`' || bytes[j] == b'~') {
                let ch = bytes[j];
                let mut k = j;
                while k < bytes.len() && bytes[k] == ch {
                    k += 1;
                }
                let run = k - j;
                if run >= 3 {
                    if let Some((fch, flen)) = fence {
                        if ch == fch && run >= flen {
                            let mut rest = k;
                            while rest < bytes.len()
                                && (bytes[rest] == b' '
                                    || bytes[rest] == b'\t'
                                    || bytes[rest] == b'\r')
                            {
                                rest += 1;
                            }
                            if rest == bytes.len() || bytes[rest] == b'\n' {
                                fence = None;
                                failed_backtick_runs.clear();
                                i = if rest < bytes.len() { rest + 1 } else { rest };
                                at_line_start = true;
                                continue;
                            }
                        }
                    } else {
                        let mut line_end = k;
                        while line_end < bytes.len() && bytes[line_end] != b'\n' {
                            line_end += 1;
                        }
                        if ch == b'~' || !bytes[k..line_end].contains(&b'`') {
                            fence = Some((ch, run));
                            failed_backtick_runs.clear();
                            i = if line_end < bytes.len() {
                                line_end + 1
                            } else {
                                line_end
                            };
                            at_line_start = true;
                            continue;
                        }
                    }
                }
            }
        }

        if fence.is_some() {
            at_line_start = b == b'\n';
            i += 1;
            continue;
        }

        if b == b'`' {
            let mut k = i;
            while k < bytes.len() && bytes[k] == b'`' {
                k += 1;
            }
            let run = k - i;
            if !failed_backtick_runs.contains(&run) {
                let mut p = k;
                let mut found = false;
                while p < bytes.len() && bytes[p] != b'\n' {
                    if bytes[p] == b'`' {
                        let c_start = p;
                        while p < bytes.len() && bytes[p] == b'`' {
                            p += 1;
                        }
                        if p - c_start == run {
                            k = p;
                            found = true;
                            break;
                        }
                    } else {
                        p += 1;
                    }
                }
                if !found {
                    failed_backtick_runs.insert(run);
                }
            }
            at_line_start = false;
            i = k;
            continue;
        }

        if b == b'<'
            && bytes.len() - i >= close_bytes.len()
            && bytes[i..i + close_bytes.len()].eq_ignore_ascii_case(close_bytes)
        {
            let prev_char = i.checked_sub(1).map(|p| bytes[p]);
            let next_char = bytes.get(i + close_bytes.len()).copied();
            let quoted = matches!(prev_char, Some(b'"' | b'\'' | b'`'))
                && matches!(next_char, Some(b'"' | b'\'' | b'`'));
            if !quoted {
                return Some(i);
            }
        }

        if b == b'\n' {
            at_line_start = true;
            failed_backtick_runs.clear();
        } else if !matches!(b, b' ' | b'\t' | b'\r') {
            at_line_start = false;
        }
        i += 1;
    }
    None
}

/// Normalizes leading inline `<think>...</think>`, `<thought>...</thought>`, and
/// `<|thought|>...<|/thought|>` reasoning blocks (case-insensitive) emitted inside `reply.content`
/// by local servers that do not split thinking into `reasoning_content`.
///
/// - Closed thinking blocks are moved cleanly into `reply.reasoning` and stripped from
///   `reply.content` so downstream `<tool_call>` extraction and UI rendering never confuse thoughts
///   with final output.
/// - An unclosed leading thinking block (e.g. truncated at `max_tokens`) is cleanly closed into
///   `reply.reasoning`, `reply.content` is cleared, and `reply.cut_mid_thought` is set to `true`.
pub fn normalize_inline_thinking(reply: &mut StreamReply) {
    const TAGS: &[(&str, &str)] = &[
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<|thought|>", "<|/thought|>"),
    ];

    let mut rest = reply.content.as_str();
    let mut extracted_any = false;
    let mut unclosed = false;

    loop {
        let trimmed_start = rest.trim_start();
        let matched = TAGS.iter().copied().find(|(open, _)| {
            trimmed_start.len() >= open.len()
                && trimmed_start.as_bytes()[..open.len()].eq_ignore_ascii_case(open.as_bytes())
        });
        let Some((open, close)) = matched else {
            break;
        };
        let after_open = &trimmed_start[open.len()..];
        extracted_any = true;
        let close_pos = find_closing_think_tag(after_open, close);
        if let Some(close_pos) = close_pos {
            let thought = after_open[..close_pos].trim();
            if !thought.is_empty() {
                if !reply.reasoning.is_empty() && !reply.reasoning.ends_with('\n') {
                    reply.reasoning.push('\n');
                }
                reply.reasoning.push_str(thought);
            }
            rest = &after_open[close_pos + close.len()..];
        } else {
            // Unclosed leading thinking block at end of stream: move the partial thought into
            // `reasoning` and flag `cut_mid_thought` so the turn engine can recover cleanly.
            let thought = after_open.trim();
            if !thought.is_empty() {
                if !reply.reasoning.is_empty() && !reply.reasoning.ends_with('\n') {
                    reply.reasoning.push('\n');
                }
                reply.reasoning.push_str(thought);
            }
            rest = "";
            unclosed = true;
            break;
        }
    }

    if !extracted_any
        && reply.reasoning.is_empty()
        && let Some((close_pos, close_len)) = find_unopened_closing_think_tag(rest)
    {
        let thought = rest[..close_pos].trim();
        if !thought.is_empty() {
            reply.reasoning.push_str(thought);
        }
        rest = &rest[close_pos + close_len..];
        extracted_any = true;
    }

    if extracted_any {
        reply.content = rest.trim_start().to_string();
        if unclosed && reply.content.trim().is_empty() {
            reply.cut_mid_thought = true;
        }
    }
}

fn is_valid_json_object(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && serde_json::from_str::<Value>(trimmed).is_ok_and(|v| v.is_object())
}

pub(crate) fn is_truncated_tool_call(reply: &StreamReply, call: &ToolCall) -> bool {
    reply.is_truncated() && !is_valid_json_object(&call.arguments)
}

/// Finds the first SSE event boundary (`\n\n`, `\r\n\r\n`, `\n\r\n`, `\r\n\n`, or `\r\r`)
/// in a raw byte buffer so multi-byte UTF-8 characters split across HTTP chunks are never decoded mid-sequence.
pub fn find_sse_event_end(buf: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i + 1 < buf.len() {
        if buf[i] == b'\n' {
            if buf[i + 1] == b'\n' {
                return Some((i, i + 2));
            }
            if i + 2 < buf.len() && buf[i + 1] == b'\r' && buf[i + 2] == b'\n' {
                return Some((i, i + 3));
            }
        } else if buf[i] == b'\r' {
            if i + 3 < buf.len() && &buf[i..i + 4] == b"\r\n\r\n" {
                return Some((i, i + 4));
            }
            if i + 2 < buf.len() && buf[i + 1] == b'\n' && buf[i + 2] == b'\n' {
                return Some((i, i + 3));
            }
            if buf[i + 1] == b'\r' {
                return Some((i, i + 2));
            }
        }
        i += 1;
    }
    None
}

pub fn consume_sse_event(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
) -> anyhow::Result<()> {
    let mut state = OpenAiStreamState::default();
    consume_sse_event_with_state(raw, reply, calls, &mut state)
}

pub(crate) fn consume_sse_event_with_state(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
    state: &mut OpenAiStreamState,
) -> anyhow::Result<()> {
    for value in crate::wire::extract_sse_json_values(raw) {
        if let Some(error) = value.get("error").filter(|v| !v.is_null()) {
            let code_str: Option<String> = error
                .get("code")
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.as_i64().map(|n| format!("status {n}")))
                })
                .or_else(|| error.get("type").and_then(Value::as_str).map(str::to_string))
                .or_else(|| error.get("status").and_then(Value::as_str).map(str::to_string))
                .filter(|s| !s.trim().is_empty());
            let msg = error
                .get("message")
                .and_then(Value::as_str)
                .or_else(|| error.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| error.to_string());
            if let Some(code) = code_str {
                bail!("the model server said ({code}): {msg}");
            }
            bail!("the model server said: {msg}");
        }
        let mut usage_recorded = false;
        if let Some(usage) = value.get("usage").and_then(Value::as_object) {
            let prev = reply.usage;
            let raw_prompt = usage.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
            let raw_completion = usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let prompt_tokens = if raw_prompt > 0 {
                raw_prompt
            } else {
                prev.map_or(0, |u| u.prompt_tokens)
            };
            let completion_tokens = if raw_completion > 0 {
                raw_completion
            } else {
                prev.map_or(0, |u| u.completion_tokens)
            };
            let cached_tokens = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
                .or_else(|| {
                    usage
                        .get("prompt_cache_hit_tokens")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                })
                .or_else(|| {
                    value
                        .get("timings")
                        .and_then(|t| t.get("cache_n"))
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                })
                .unwrap_or_else(|| prev.map_or(0, |u| u.cached_tokens));
            if let Some(rt) = usage
                .get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_u64)
                && rt > 0
            {
                reply.reasoning_tokens = rt;
            }
            let computed_total = prompt_tokens.saturating_add(completion_tokens);
            let total_tokens = usage
                .get("total_tokens")
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
                .map(|n| n.max(computed_total))
                .unwrap_or(computed_total);
            if total_tokens > 0 {
                reply.usage = Some(TokenUsage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    cached_tokens,
                    cache_write_tokens: 0,
                });
                usage_recorded = true;
            }
        }
        if !usage_recorded
            && let Some(timings) = value.get("timings").and_then(Value::as_object)
        {
            let cache_n = timings.get("cache_n").and_then(Value::as_u64).unwrap_or(0);
            if let Some(u) = reply.usage.as_mut() {
                if cache_n > 0 {
                    u.cached_tokens = cache_n;
                }
            } else {
                let prompt_n = timings.get("prompt_n").and_then(Value::as_u64).unwrap_or(0);
                let pred_n = timings.get("predicted_n").and_then(Value::as_u64).unwrap_or(0);
                let prompt_tokens = cache_n.saturating_add(prompt_n);
                let total_tokens = prompt_tokens.saturating_add(pred_n);
                if total_tokens > 0 {
                    reply.usage = Some(TokenUsage {
                        prompt_tokens,
                        completion_tokens: pred_n,
                        total_tokens,
                        cached_tokens: cache_n,
                        cache_write_tokens: 0,
                    });
                }
            }
        }
        if let Some(choices) = value.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if let Some(reason) = choice
                    .get("finish_reason")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    && reply.refusal.trim().is_empty()
                {
                    reply.stop_reason = Some(StopReason::from_openai_finish_reason(reason));
                }
            }
        }
        read_delta_with_state(&value["choices"][0]["delta"], reply, calls, state);
    }
    Ok(())
}

pub fn read_delta(delta: &Value, reply: &mut StreamReply, calls: &mut Vec<ToolCall>) {
    let mut state = OpenAiStreamState::default();
    read_delta_with_state(delta, reply, calls, &mut state);
}

fn read_delta_with_state(
    delta: &Value,
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
    state: &mut OpenAiStreamState,
) {
    if let Some(text) = delta["content"].as_str() {
        reply.content.push_str(text);
    }
    if let Some(refusal) = delta["refusal"].as_str() {
        reply.refusal.push_str(refusal);
        if !refusal.trim().is_empty() {
            reply.stop_reason = Some(StopReason::Other("refusal".into()));
        }
    }
    if let Some(text) = delta["reasoning_content"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| delta["reasoning"].as_str())
    {
        reply.reasoning.push_str(text);
    }
    for part in delta["tool_calls"].as_array().into_iter().flatten() {
        let new_id = part["id"].as_str().filter(|s| !s.is_empty());
        let has_new_id = new_id.is_some();
        let incoming_name = part["function"]["name"]
            .as_str()
            .filter(|s| !s.is_empty());
        let slot_has_complete_json_args = |slot: &ToolCall| -> bool {
            let trimmed = slot.arguments.trim();
            !trimmed.is_empty()
                && trimmed.starts_with('{')
                && trimmed.ends_with('}')
                && serde_json::from_str::<serde::de::IgnoredAny>(trimmed).is_ok()
        };
        let index = match part["index"].as_u64() {
            Some(i) if i <= 256 => {
                let wire_idx = i as usize;
                // Some OpenAI-compatible gateways (e.g., Gemini OpenAI-compat, Ollama/proxies)
                // reuse `index: 0` across multiple distinct tool calls. Track `wire_idx -> slot`
                // so continuation chunks (whether they omit or repeat `id`) land on the right call.
                if let Some(id) = new_id {
                    if let Some(existing) = calls.iter().position(|c| c.id == id) {
                        state.index_to_slot.insert(wire_idx, existing);
                        existing
                    } else {
                        let mapped = state.index_to_slot.get(&wire_idx).copied().unwrap_or(wire_idx);
                        let claimed_by_other_wire = !state.index_to_slot.contains_key(&wire_idx)
                            && (state.redirected_slots.contains(&mapped)
                                || state.index_to_slot.values().any(|&s| s == mapped));
                        let slot_already_occupied = mapped < calls.len()
                            && (claimed_by_other_wire
                                || (!calls[mapped].id.is_empty() && calls[mapped].id != id)
                                || (calls[mapped].id.is_empty()
                                    && !calls[mapped].name.is_empty()
                                    && (incoming_name
                                        .is_some_and(|n| n != calls[mapped].name.as_str())
                                        || (incoming_name.is_some()
                                            && slot_has_complete_json_args(&calls[mapped])))));
                        if slot_already_occupied {
                            if calls.len() > 256 {
                                continue;
                            }
                            let new_slot = calls.len();
                            state.index_to_slot.insert(wire_idx, new_slot);
                            if new_slot != wire_idx {
                                state.redirected_slots.insert(new_slot);
                            }
                            new_slot
                        } else {
                            state.index_to_slot.insert(wire_idx, mapped);
                            mapped
                        }
                    }
                } else {
                    let mapped = match state.index_to_slot.get(&wire_idx).copied() {
                        Some(slot) => slot,
                        None if wire_idx < calls.len()
                            && (state.redirected_slots.contains(&wire_idx)
                                || state.index_to_slot.values().any(|&s| s == wire_idx)) =>
                        {
                            // Slot `wire_idx` was already claimed by an earlier redirected wire
                            // index; allocate a fresh slot so a new unnamed call doesn't collide
                            // and concatenate tool names.
                            if calls.len() > 256 {
                                continue;
                            }
                            let new_slot = calls.len();
                            state.index_to_slot.insert(wire_idx, new_slot);
                            if new_slot != wire_idx {
                                state.redirected_slots.insert(new_slot);
                            }
                            new_slot
                        }
                        None => wire_idx,
                    };
                    // Even when a gateway omits `id` entirely and reuses `index: 0`, a chunk
                    // carrying a new `function.name` after the current slot already has a
                    // complete JSON arguments object (or a different name with arguments) begins
                    // a distinct tool call rather than concatenating onto the previous one.
                    let starts_new_unnamed_call = mapped < calls.len()
                        && !calls[mapped].name.is_empty()
                        && incoming_name.is_some_and(|n| {
                            slot_has_complete_json_args(&calls[mapped])
                                || (n != calls[mapped].name.as_str()
                                    && !calls[mapped].arguments.is_empty())
                        });
                    if starts_new_unnamed_call {
                        if calls.len() > 256 {
                            continue;
                        }
                        let new_slot = calls.len();
                        state.index_to_slot.insert(wire_idx, new_slot);
                        if new_slot != wire_idx {
                            state.redirected_slots.insert(new_slot);
                        }
                        new_slot
                    } else {
                        mapped
                    }
                }
            }
            Some(_) => continue,
            None => {
                if let Some(id) = new_id {
                    if let Some(existing) = calls.iter().position(|c| c.id == id) {
                        existing
                    } else if calls.len() <= 256 {
                        calls.len()
                    } else {
                        continue;
                    }
                } else if !has_new_id && !calls.is_empty() {
                    let last_idx = calls.len() - 1;
                    let starts_new_unnamed_call = !calls[last_idx].name.is_empty()
                        && incoming_name.is_some_and(|n| {
                            slot_has_complete_json_args(&calls[last_idx])
                                || (n != calls[last_idx].name.as_str()
                                    && !calls[last_idx].arguments.is_empty())
                        });
                    if starts_new_unnamed_call {
                        if calls.len() > 256 {
                            continue;
                        }
                        calls.len()
                    } else {
                        last_idx
                    }
                } else if calls.len() <= 256 {
                    calls.len()
                } else {
                    continue;
                }
            }
        };
        if calls.len() <= index {
            calls.resize(index + 1, ToolCall::default());
        }
        let call = &mut calls[index];
        if let Some(id) = new_id {
            call.id = id.to_string();
        }
        if let Some(name) = part["function"]["name"].as_str()
            && !name.is_empty()
            && (call.name.is_empty() || call.name != name)
        {
            call.name.push_str(name);
        }
        match &part["function"]["arguments"] {
            Value::String(arguments) => call.arguments.push_str(arguments),
            Value::Object(_) if call.arguments.trim().is_empty() => {
                call.arguments = part["function"]["arguments"].to_string();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_chunk_followed_by_stop_finish_reason_preserves_refusal_stop_reason() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = OpenAiStreamState::default();

        let refusal_ev = br#"data: {"choices":[{"index":0,"delta":{"refusal":"I cannot assist with that request."},"finish_reason":null}]}"#;
        let finish_ev = br#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;

        consume_sse_event_with_state(refusal_ev, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(finish_ev, &mut reply, &mut calls, &mut state).unwrap();

        assert_eq!(reply.refusal, "I cannot assist with that request.");
        assert_eq!(reply.stop_reason, Some(StopReason::Other("refusal".into())));
        assert!(reply.is_refusal());
    }

    #[test]
    fn normal_text_chunk_followed_by_stop_finish_reason_sets_stop() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = OpenAiStreamState::default();

        let text_ev = br#"data: {"choices":[{"index":0,"delta":{"content":"All done."},"finish_reason":null}]}"#;
        let finish_ev = br#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;

        consume_sse_event_with_state(text_ev, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(finish_ev, &mut reply, &mut calls, &mut state).unwrap();

        assert_eq!(reply.content, "All done.");
        assert_eq!(reply.stop_reason, Some(StopReason::Stop));
        assert!(!reply.is_refusal());
    }

    #[test]
    fn refusal_and_stop_in_same_chunk_preserves_refusal_stop_reason() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();

        let combined_ev = br#"data: {"choices":[{"index":0,"delta":{"refusal":"Policy refusal."},"finish_reason":"stop"}]}"#;
        consume_sse_event(combined_ev, &mut reply, &mut calls).unwrap();

        assert_eq!(reply.stop_reason, Some(StopReason::Other("refusal".into())));
        assert!(reply.is_refusal());
    }

    #[test]
    fn unnamed_tool_calls_reusing_index_zero_split_into_separate_slots() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = OpenAiStreamState::default();

        let call1 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#;
        let call2 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"grep","arguments":"{\"pattern\":\"foo\"}"}}]}}]}"#;

        consume_sse_event_with_state(call1, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(call2, &mut reply, &mut calls, &mut state).unwrap();

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments, r#"{"path":"a.rs"}"#);
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[1].arguments, r#"{"pattern":"foo"}"#);
    }

    #[test]
    fn unnamed_tool_calls_without_index_split_into_separate_slots() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = OpenAiStreamState::default();

        let call1 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#;
        let call2 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"name":"grep","arguments":"{\"pattern\":\"foo\"}"}}]}}]}"#;

        consume_sse_event_with_state(call1, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(call2, &mut reply, &mut calls, &mut state).unwrap();

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments, r#"{"path":"a.rs"}"#);
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[1].arguments, r#"{"pattern":"foo"}"#);
    }

    #[test]
    fn partial_followup_usage_chunks_preserve_prior_prompt_tokens() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let ev1 = br#"data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":0,"total_tokens":1200,"prompt_tokens_details":{"cached_tokens":400}}}"#;
        let ev2 = br#"data: {"choices":[],"usage":{"completion_tokens":85,"total_tokens":85}}"#;
        consume_sse_event(ev1, &mut reply, &mut calls).unwrap();
        consume_sse_event(ev2, &mut reply, &mut calls).unwrap();

        let usage = reply.usage.expect("usage recorded");
        assert_eq!(usage.prompt_tokens, 1200);
        assert_eq!(usage.completion_tokens, 85);
        assert_eq!(usage.total_tokens, 1285);
        assert_eq!(usage.cached_tokens, 400);
    }

    #[test]
    fn unnamed_tool_call_index_does_not_collide_with_redirected_slot() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = OpenAiStreamState::default();

        // Call 0 completes on index 0; call 1 reuses index 0 and redirects to slot 1 (empty args).
        let c1 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#;
        let c2 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":""}}]}}]}"#;
        // Call 2 arrives unnamed on index 1 (which previously redirected slot 1 already occupies).
        let c3 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"name":"grep","arguments":"{\"pattern\":\"x\"}"}}]}}]}"#;

        consume_sse_event_with_state(c1, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(c2, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(c3, &mut reply, &mut calls, &mut state).unwrap();

        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[1].name, "read");
        assert_eq!(calls[2].name, "grep");
    }

    #[test]
    fn unnamed_tool_call_index_does_not_collide_after_multiple_redirects() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = OpenAiStreamState::default();

        // Three distinct calls reuse `index: 0` -> slots 0, 1, 2 (`index_to_slot[0]` becomes 2).
        let c0 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#;
        let c1 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read","arguments":""}}]}}]}"#;
        let c2 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"glob","arguments":"{\"pattern\":\"*.rs\"}"}}]}}]}"#;
        // A later unnamed call arrives on `index: 1`; slot 1 was previously claimed by `c1` and
        // must not be overwritten even though `index_to_slot[0]` now points to slot 2.
        let c3 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"name":"grep","arguments":"{\"pattern\":\"x\"}"}}]}}]}"#;

        consume_sse_event_with_state(c0, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(c1, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(c2, &mut reply, &mut calls, &mut state).unwrap();
        consume_sse_event_with_state(c3, &mut reply, &mut calls, &mut state).unwrap();

        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0].id, "c0");
        assert_eq!(calls[1].id, "c1");
        assert_eq!(calls[1].name, "read");
        assert_eq!(calls[1].arguments, "");
        assert_eq!(calls[2].id, "c2");
        assert_eq!(calls[3].name, "grep");
        assert_eq!(calls[3].arguments, r#"{"pattern":"x"}"#);
    }

    #[test]
    fn prompt_prefilled_thought_quoting_open_think_tag_still_splits_at_close_tag() {
        let mut reply = StreamReply {
            content: "Need to check how \"<think>\" and '<think>' are parsed.\n</think>\nFixed the parser.".into(),
            ..Default::default()
        };
        normalize_inline_thinking(&mut reply);
        assert_eq!(
            reply.reasoning,
            "Need to check how \"<think>\" and '<think>' are parsed."
        );
        assert_eq!(reply.content, "Fixed the parser.");
    }

    #[test]
    fn openai_sse_tool_call_accepts_json_object_arguments() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = OpenAiStreamState::default();

        let ev = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_obj","function":{"name":"read","arguments":{"path":"src/lib.rs"}}}]}}]}"#;
        consume_sse_event_with_state(ev, &mut reply, &mut calls, &mut state).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_obj");
        assert_eq!(calls[0].name, "read");
        let parsed: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed["path"], "src/lib.rs");
    }
}

