//! HTTP error classification, Retry-After / rate-limit header parsing, multimodal fallback
//! image stripping, and strict-server `max_tokens` window clamping.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::models::WireProtocol;

use super::{MAX_RETRY_AFTER, answer_headroom_tokens, is_openai_reasoning_model};

/// Maximum `Retry-After` duration (in seconds) that we will automatically wait and retry on a
/// transient HTTP 429/503. Longer values (e.g. multi-minute/hour plan resets) fail fast and
/// surface the reset window to the user instead of retrying blindly.
pub(super) const MAX_AUTO_RETRY_AFTER_SECS: u64 = 120;

const IMAGE_OMITTED_NOTE: &str =
    "[Image omitted: active model/server does not accept image inputs]";

pub(super) fn format_structured_json_error(err: &Value) -> String {
    let code = err
        .get("code")
        .and_then(|v| {
            v.as_str()
                .map(str::to_string)
                .or_else(|| v.as_i64().map(|n| format!("status {n}")))
        })
        .or_else(|| err.get("type").and_then(Value::as_str).map(str::to_string))
        .or_else(|| err.get("status").and_then(Value::as_str).map(str::to_string))
        .filter(|s| !s.trim().is_empty());
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| err.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| err.to_string());
    match code {
        Some(c) if !msg.to_ascii_lowercase().contains(&c.to_ascii_lowercase()) => {
            format!("({c}) {msg}")
        }
        _ => msg,
    }
}

pub(super) fn extract_json_error(val: &Value) -> Option<&Value> {
    val.get("error")
        .filter(|v| !v.is_null())
        .or_else(|| {
            val.as_array()
                .and_then(|arr| arr.first())
                .and_then(|item| item.get("error"))
                .filter(|v| !v.is_null())
        })
}

pub(super) fn is_transient_status(status: reqwest::StatusCode) -> bool {
    matches!(
        status.as_u16(),
        408 | 429 | 500 | 502 | 503 | 504 | 520 | 522 | 524 | 529
    )
}

/// Returns true when an error message indicates a permanent / non-retryable client, auth,
/// billing, or hard plan-quota failure that should fail fast instead of retrying.
pub(super) fn is_non_retryable_error_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    const NON_RETRYABLE: &[&str] = &[
        "invalid_api_key",
        "invalid api key",
        "unauthorized",
        "authentication",
        "permission",
        "forbidden",
        "invalid_request_error",
        "invalid request",
        "bad request",
        "billing",
        "insufficient_quota",
        "credit balance",
        "out of credits",
        "plan limit",
        "usage limit",
        "monthly limit",
        "weekly limit",
        "daily limit",
        "hard limit",
        "model_not_found",
        "does not exist",
    ];
    NON_RETRYABLE.iter().any(|p| lower.contains(p))
}

/// Returns true when an HTTP 200 SSE/JSON error payload represents a transient upstream failure
/// (overloaded, rate-limited, gateway/server error, or dropped upstream stream) that is safe to
/// retry automatically. Never retries context-window overflow or client/auth errors.
pub(super) fn is_transient_stream_error_message(msg: &str) -> bool {
    if is_context_overflow_message(msg) || is_non_retryable_error_message(msg) {
        return false;
    }
    let lower = msg.to_ascii_lowercase();
    const TRANSIENT: &[&str] = &[
        "overloaded",
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "too many requests",
        "service unavailable",
        "temporarily unavailable",
        "unavailable",
        "bad gateway",
        "gateway timeout",
        "internal server error",
        "server_error",
        "api_error",
        "upstream error",
        "upstream timeout",
        "upstream reset",
        "upstream unavailable",
        "connection reset",
        "broken pipe",
        "unexpected eof",
        "stream closed",
        "status 429",
        "status 500",
        "status 502",
        "status 503",
        "status 504",
        "status 529",
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "http 529",
        " 502 ",
        " 503 ",
        " 504 ",
        " 529 ",
    ];
    TRANSIENT.iter().any(|p| lower.contains(p))
}

/// Parses an RFC 9110 IMF-fixdate (`Wed, 21 Oct 2026 07:28:00 GMT`) into a UTC Unix timestamp.
pub(super) fn parse_http_date_unix_secs(raw: &str) -> Option<i64> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    if parts.len() != 6 || !parts[5].eq_ignore_ascii_case("GMT") {
        return None;
    }
    if !parts[1].bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let day: i64 = parts[1].parse().ok()?;
    let month: i64 = match parts[2].to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    if !parts[3].bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let year: i64 = parts[3].parse().ok()?;
    if !(1970..=9999).contains(&year) || !(1..=31).contains(&day) {
        return None;
    }
    let mut hms = parts[4].split(':');
    let hour_str = hms.next()?;
    let min_str = hms.next()?;
    let sec_str = hms.next()?;
    if hms.next().is_some()
        || !hour_str.bytes().all(|b| b.is_ascii_digit())
        || !min_str.bytes().all(|b| b.is_ascii_digit())
        || !sec_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let hour: i64 = hour_str.parse().ok()?;
    let min: i64 = min_str.parse().ok()?;
    let sec: i64 = sec_str.parse().ok()?;
    if !(0..=23).contains(&hour) || !(0..=59).contains(&min) || !(0..=60).contains(&sec) {
        return None;
    }
    // Howard Hinnant's civil-from-date days since 1970-01-01.
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * m + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hour * 3_600 + min * 60 + sec)
}

pub(super) fn parse_retry_after_raw_secs(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<u64>() {
        return Some(secs);
    }
    if let Ok(secs_f) = raw.parse::<f64>()
        && secs_f.is_finite()
        && secs_f >= 0.0
    {
        return Some(secs_f.ceil() as u64);
    }
    if let Some(target_unix) = parse_http_date_unix_secs(raw) {
        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_secs() as i64;
        return Some(target_unix.saturating_sub(now_unix).max(0) as u64);
    }
    None
}

pub(super) fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let secs = parse_retry_after_raw_secs(headers)?;
    Some(Duration::from_secs(secs.min(MAX_AUTO_RETRY_AFTER_SECS)))
}

pub(super) fn format_duration_brief(secs: u64) -> String {
    if secs >= 3_600 {
        let h = secs / 3_600;
        let m = (secs % 3_600) / 60;
        if m > 0 { format!("{h}h {m}m") } else { format!("{h}h") }
    } else if secs >= 60 {
        let m = secs / 60;
        let s = secs % 60;
        if s > 0 { format!("{m}m {s}s") } else { format!("{m}m") }
    } else {
        format!("{secs}s")
    }
}

/// Latest observed HTTP rate-limit & quota headers from a provider or gateway response
/// (`x-ratelimit-*` and `anthropic-ratelimit-*`), surfaced in `/status` with zero token cost.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimitSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_limit: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_remaining: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_reset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_limit: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_remaining: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_reset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_reset: Option<String>,
    /// Unix timestamp (seconds) when these headers were observed.
    pub observed_at_unix: u64,
}

impl RateLimitSnapshot {
    pub fn requests_remaining_pct(&self) -> Option<u64> {
        let limit = self.requests_limit.filter(|&l| l > 0)?;
        let rem = self.requests_remaining?;
        Some(((rem.min(limit) as f64 / limit as f64) * 100.0).round() as u64)
    }

    pub fn tokens_remaining_pct(&self) -> Option<u64> {
        let limit = self.tokens_limit.filter(|&l| l > 0)?;
        let rem = self.tokens_remaining?;
        Some(((rem.min(limit) as f64 / limit as f64) * 100.0).round() as u64)
    }

    pub fn is_low(&self) -> bool {
        self.requests_remaining_pct().is_some_and(|p| p <= 10)
            || self.tokens_remaining_pct().is_some_and(|p| p <= 10)
            || self
                .unified_status
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("rejected") || s.eq_ignore_ascii_case("allowed_warning"))
    }

    /// Formats a concise one-line summary (e.g. `RPM 48/50 (96%) · TPM 38k/40k (95%)`).
    pub fn summary_line(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(rem) = self.requests_remaining {
            if let Some(limit) = self.requests_limit.filter(|&l| l > 0) {
                let pct = self.requests_remaining_pct().unwrap_or(0);
                parts.push(format!("RPM {rem}/{limit} ({pct}%)"));
            } else {
                parts.push(format!("RPM {rem} left"));
            }
        }
        if let Some(rem) = self.tokens_remaining {
            if let Some(limit) = self.tokens_limit.filter(|&l| l > 0) {
                let pct = self.tokens_remaining_pct().unwrap_or(0);
                parts.push(format!(
                    "TPM {}/{} ({pct}%)",
                    format_compact_count(rem),
                    format_compact_count(limit)
                ));
            } else {
                parts.push(format!("TPM {} left", format_compact_count(rem)));
            }
        }
        if let Some(ref st) = self.unified_status {
            parts.push(format!("plan: {st}"));
        }
        if parts.is_empty()
            && let Some(ref reset) = self
                .unified_reset
                .as_ref()
                .or(self.requests_reset.as_ref())
                .or(self.tokens_reset.as_ref())
        {
            return format!("resets {reset}");
        }
        parts.join(" · ")
    }
}

fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{}k", (n + 500) / 1_000)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn header_u64(headers: &reqwest::header::HeaderMap, names: &[&str]) -> Option<u64> {
    for &name in names {
        if let Some(val) = headers
            .get(name)
            .and_then(|h| h.to_str().ok())
            .map(str::trim)
            && let Ok(n) = val.parse::<u64>()
        {
            return Some(n);
        }
    }
    None
}

fn header_str(headers: &reqwest::header::HeaderMap, names: &[&str]) -> Option<String> {
    for &name in names {
        if let Some(val) = headers
            .get(name)
            .and_then(|h| h.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(val.to_string());
        }
    }
    None
}

/// Parses OpenAI/gateway (`x-ratelimit-*`) and Anthropic (`anthropic-ratelimit-*`) response
/// headers into a [`RateLimitSnapshot`]. Returns `None` when no rate-limit headers are present.
pub fn parse_rate_limit_headers(headers: &reqwest::header::HeaderMap) -> Option<RateLimitSnapshot> {
    let requests_limit = header_u64(
        headers,
        &[
            "anthropic-ratelimit-requests-limit",
            "x-ratelimit-limit-requests",
            "x-ratelimit-limit",
        ],
    );
    let requests_remaining = header_u64(
        headers,
        &[
            "anthropic-ratelimit-requests-remaining",
            "x-ratelimit-remaining-requests",
            "x-ratelimit-remaining",
        ],
    );
    let requests_reset = header_str(
        headers,
        &[
            "anthropic-ratelimit-requests-reset",
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset",
        ],
    );
    let tokens_limit = header_u64(
        headers,
        &[
            "anthropic-ratelimit-tokens-limit",
            "anthropic-ratelimit-input-tokens-limit",
            "x-ratelimit-limit-tokens",
        ],
    );
    let tokens_remaining = header_u64(
        headers,
        &[
            "anthropic-ratelimit-tokens-remaining",
            "anthropic-ratelimit-input-tokens-remaining",
            "x-ratelimit-remaining-tokens",
        ],
    );
    let tokens_reset = header_str(
        headers,
        &[
            "anthropic-ratelimit-tokens-reset",
            "anthropic-ratelimit-input-tokens-reset",
            "x-ratelimit-reset-tokens",
        ],
    );
    let unified_status = header_str(headers, &["anthropic-ratelimit-unified-status"]);
    let unified_reset = header_str(headers, &["anthropic-ratelimit-unified-reset"]);

    if requests_limit.is_none()
        && requests_remaining.is_none()
        && tokens_limit.is_none()
        && tokens_remaining.is_none()
        && unified_status.is_none()
        && unified_reset.is_none()
    {
        return None;
    }

    let observed_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    Some(RateLimitSnapshot {
        requests_limit,
        requests_remaining,
        requests_reset,
        tokens_limit,
        tokens_remaining,
        tokens_reset,
        unified_status,
        unified_reset,
        observed_at_unix,
    })
}

/// Extracts a human-readable rate-limit/quota reset hint from response headers when available.
pub(super) fn format_rate_limit_reset(headers: &reqwest::header::HeaderMap) -> Option<String> {
    for name in [
        "anthropic-ratelimit-unified-reset",
        "anthropic-ratelimit-requests-reset",
        "anthropic-ratelimit-tokens-reset",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "x-ratelimit-reset",
    ] {
        if let Some(val) = headers.get(name).and_then(|h| h.to_str().ok()) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                if let Ok(secs) = trimmed.parse::<u64>()
                    && secs < 1_000_000_000
                {
                    return Some(format!("resets in {}", format_duration_brief(secs)));
                }
                return Some(format!("resets at {trimmed}"));
            }
        }
    }
    if let Some(secs) = parse_retry_after_raw_secs(headers) {
        return Some(format!("resets in {}", format_duration_brief(secs)));
    }
    if let Some(raw) = headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|h| h.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(format!("retry after {raw}"));
    }
    None
}

pub(super) fn retry_backoff(base: Duration, attempt: usize) -> Duration {
    if base.is_zero() {
        return Duration::ZERO;
    }
    let mult = 1u32.checked_shl((attempt.saturating_sub(1)).min(4) as u32).unwrap_or(16);
    let raw = base.saturating_mul(mult).min(MAX_RETRY_AFTER);
    // Apply bounded ±20% jitter so concurrent subagents / background compaction don't retry in lockstep.
    let mut byte = [0u8; 1];
    let _ = getrandom::fill(&mut byte);
    // Scale in [0.80, 1.20] using integer millis.
    let jitter_pct = 80u128 + (u128::from(byte[0]) * 41) / 256;
    let ms = (raw.as_millis().saturating_mul(jitter_pct) / 100).max(1);
    Duration::from_millis(ms.min(u64::MAX as u128) as u64).min(MAX_RETRY_AFTER)
}

/// Returns true when an error indicates the model server rejected the request because the prompt
/// exceeded its context window (across llama.cpp, Ollama, vLLM, OpenAI, Anthropic, and gateways).
pub fn is_context_overflow_error(err: &anyhow::Error) -> bool {
    is_context_overflow_message(&format!("{err:#}"))
}

/// String-level matcher for context-window overflow errors.
pub fn is_context_overflow_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "context_length_exceeded",
        "maximum context length",
        "exceeds the available context",
        "exceed context limit",
        "prompt is too long",
        "input is too long",
        "too many tokens",
        "context window",
        "n_ctx",
        "context size",
        "reduce the length of the messages",
        "token limit exceeded",
        "prompt too long",
        "exceeds the maximum number of tokens",
        "input token count",
        "token count exceeds",
        "request_too_large",
        "request too large",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Returns `true` when an HTTP error indicates the server rejected multimodal image content
/// (text-only model/server rejecting image parts with 400/422, or oversized image payload 413).
pub(crate) fn is_image_unsupported_error(status: reqwest::StatusCode, msg: &str) -> bool {
    match status.as_u16() {
        413 => true,
        400 | 422 => {
            let lower = msg.to_ascii_lowercase();
            let mentions_media = [
                "image",
                "vision",
                "multimodal",
                "mmproj",
                "inline_data",
                "inlinedata",
            ]
            .iter()
            .any(|k| lower.contains(k));
            let mentions_rejection = [
                "not supported",
                "unsupported",
                "does not support",
                "doesn't support",
                "do not support",
                "not enabled",
                "text only",
                "text-only",
                "no mmproj",
                "cannot read",
                "can't read",
                "cannot process",
                "invalid",
                "unknown variant",
                "expected a string",
                "expected string",
                "must be a string",
                "not a multimodal",
            ]
            .iter()
            .any(|k| lower.contains(k));
            mentions_media && mentions_rejection
        }
        _ => false,
    }
}

/// Returns `true` when a 400/422 image error indicates the endpoint/model fundamentally lacks
/// vision support (safe to cache as text-only), rather than a single invalid/corrupt image.
pub(super) fn is_model_lacks_vision_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    [
        "not supported",
        "unsupported",
        "does not support",
        "doesn't support",
        "do not support",
        "not enabled",
        "text only",
        "text-only",
        "no mmproj",
        "unknown variant",
        "expected a string",
        "expected string",
        "must be a string",
        "not a multimodal",
    ]
    .iter()
    .any(|k| lower.contains(k))
}

pub(super) async fn read_bounded_error_text(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> String {
    let mut buf = Vec::with_capacity(
        response
            .content_length()
            .map(|n| (n as usize).min(max_bytes))
            .unwrap_or(0),
    );
    while let Ok(Some(chunk)) = response.chunk().await {
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
        if buf.len() >= max_bytes {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// Read-only check matching [`strip_images_from_body`] so callers avoid cloning an entire
/// outgoing request payload via `Cow::to_mut()` when no image parts are present.
pub(super) fn body_has_images(wire: WireProtocol, body: &Value) -> bool {
    match wire {
        WireProtocol::OpenAiCompletions => body
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| {
                messages.iter().any(|msg| {
                    msg.get("content")
                        .and_then(Value::as_array)
                        .is_some_and(|parts| {
                            parts.iter().any(|p| {
                                matches!(
                                    p.get("type").and_then(Value::as_str),
                                    Some("image_url" | "input_image" | "image")
                                )
                            })
                        })
                })
            }),
        WireProtocol::OpenAiResponses => body
            .get("input")
            .and_then(Value::as_array)
            .is_some_and(|input| {
                input.iter().any(|item| {
                    ["content", "output"].into_iter().any(|field| {
                        item.get(field)
                            .and_then(Value::as_array)
                            .is_some_and(|parts| {
                                parts.iter().any(|p| {
                                    matches!(
                                        p.get("type").and_then(Value::as_str),
                                        Some("input_image" | "image_url" | "image")
                                    )
                                })
                            })
                    })
                })
            }),
        WireProtocol::AnthropicMessages => body
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| {
                messages.iter().any(|msg| {
                    msg.get("content")
                        .and_then(Value::as_array)
                        .is_some_and(|parts| {
                            parts.iter().any(|p| match p.get("type").and_then(Value::as_str) {
                                Some("image") => true,
                                Some("tool_result") => p
                                    .get("content")
                                    .and_then(Value::as_array)
                                    .is_some_and(|inner| {
                                        inner.iter().any(|sub| {
                                            sub.get("type").and_then(Value::as_str) == Some("image")
                                        })
                                    }),
                                _ => false,
                            })
                        })
                })
            }),
        WireProtocol::GoogleGenAi => body
            .get("contents")
            .and_then(Value::as_array)
            .is_some_and(|contents| {
                contents.iter().any(|c| {
                    c.get("parts")
                        .and_then(Value::as_array)
                        .is_some_and(|parts| {
                            parts.iter().any(|p| {
                                p.get("inlineData").is_some() || p.get("inline_data").is_some()
                            })
                        })
                })
            }),
    }
}

/// Replaces multimodal image parts in an outgoing request payload with a plain-text omission note
/// across all four wire protocols. Returns `true` when at least one image part was stripped.
pub(crate) fn strip_images_from_body(wire: WireProtocol, body: &mut Value) -> bool {
    let mut stripped = false;
    match wire {
        WireProtocol::OpenAiCompletions => {
            if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
                for msg in messages {
                    if let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) {
                        let mut changed = false;
                        for part in parts.iter_mut() {
                            if matches!(
                                part.get("type").and_then(Value::as_str),
                                Some("image_url" | "input_image" | "image")
                            ) {
                                *part = json!({ "type": "text", "text": IMAGE_OMITTED_NOTE });
                                changed = true;
                                stripped = true;
                            }
                        }
                        if changed {
                            // Collapse text-only content arrays back to a plain string for maximal
                            // compatibility with strict text-only OpenAI-compatible servers.
                            let all_text = parts.iter().all(|p| {
                                p.get("type").and_then(Value::as_str) == Some("text")
                                    && p.get("text").and_then(Value::as_str).is_some()
                            });
                            if all_text {
                                let joined = parts
                                    .iter()
                                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                msg["content"] = Value::String(joined);
                            }
                        }
                    }
                }
            }
        }
        WireProtocol::OpenAiResponses => {
            if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
                for item in input {
                    for field in ["content", "output"] {
                        if let Some(parts) = item.get_mut(field).and_then(Value::as_array_mut) {
                            for part in parts.iter_mut() {
                                if matches!(
                                    part.get("type").and_then(Value::as_str),
                                    Some("input_image" | "image_url" | "image")
                                ) {
                                    *part =
                                        json!({ "type": "input_text", "text": IMAGE_OMITTED_NOTE });
                                    stripped = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        WireProtocol::AnthropicMessages => {
            if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
                for msg in messages {
                    if let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) {
                        for part in parts.iter_mut() {
                            match part.get("type").and_then(Value::as_str) {
                                Some("image") => {
                                    *part = json!({ "type": "text", "text": IMAGE_OMITTED_NOTE });
                                    stripped = true;
                                }
                                Some("tool_result") => {
                                    if let Some(inner) =
                                        part.get_mut("content").and_then(Value::as_array_mut)
                                    {
                                        for sub in inner.iter_mut() {
                                            if sub.get("type").and_then(Value::as_str)
                                                == Some("image")
                                            {
                                                *sub = json!({ "type": "text", "text": IMAGE_OMITTED_NOTE });
                                                stripped = true;
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        WireProtocol::GoogleGenAi => {
            if let Some(contents) = body.get_mut("contents").and_then(Value::as_array_mut) {
                for content in contents {
                    if let Some(parts) = content.get_mut("parts").and_then(Value::as_array_mut) {
                        for part in parts.iter_mut() {
                            if part.get("inlineData").is_some() || part.get("inline_data").is_some()
                            {
                                *part = json!({ "text": IMAGE_OMITTED_NOTE });
                                stripped = true;
                            }
                        }
                    }
                }
            }
        }
    }
    stripped
}

/// Returns `true` when an HTTP 400/422 message indicates the combined `input + max_tokens`
/// exceeded the server's context window (so clamping the reply limit can recover without
/// discarding conversation history).
pub(crate) fn is_max_tokens_window_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    let mentions_limit = [
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "maxoutputtokens",
        "in the completion",
        "for the completion",
        "completion tokens",
    ]
    .iter()
    .any(|k| lower.contains(k));
    if !mentions_limit {
        return false;
    }
    is_context_overflow_message(&lower)
        || [
            "exceed",
            "exceeds",
            "too large",
            "must be <=",
            "must be less",
            "at most",
            "maximum",
        ]
        .iter()
        .any(|k| lower.contains(k))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParsedStrictRoom {
    Enough(u64),
    Insufficient,
    Unknown,
}

fn parse_strict_window_room_status(msg: &str) -> ParsedStrictRoom {
    let lower = msg.to_ascii_lowercase();
    let extract_first_num = |slice: &str| -> Option<u64> {
        let mut digits = String::new();
        for ch in slice.chars() {
            if ch.is_ascii_digit() {
                digits.push(ch);
            } else if ch == ',' && !digits.is_empty() {
                continue;
            } else if !digits.is_empty() {
                break;
            }
        }
        digits.parse::<u64>().ok()
    };
    let extract_last_num = |slice: &str| -> Option<u64> {
        let mut digits_rev = String::new();
        for ch in slice.chars().rev() {
            if ch.is_ascii_digit() {
                digits_rev.push(ch);
            } else if ch == ',' && !digits_rev.is_empty() {
                continue;
            } else if !digits_rev.is_empty() {
                break;
            }
        }
        let digits: String = digits_rev.chars().rev().collect();
        digits.parse::<u64>().ok()
    };

    // Pattern A (vLLM / OpenAI):
    // "... maximum context length is 262144 tokens. However, you requested 262500 tokens (200000 in the messages, 62500 in the completion)"
    // SGLang:
    // "... maximum context length is 32768 tokens on this server. You requested a total of 34000 tokens: 26000 tokens from the input messages and 8000 tokens for the completion. ..."
    // (older SGLang: "... maximum context length of 32768 tokens. You requested ...")
    let window_start = ["maximum context length is ", "maximum context length of "]
        .iter()
        .find_map(|p| lower.find(p).map(|pos| pos + p.len()));
    let messages_pos = lower
        .find(" in the messages")
        .or_else(|| lower.find(" tokens from the input messages"));
    if let Some(ws) = window_start
        && let Some(window) = extract_first_num(&lower[ws..])
        && let Some(msg_pos) = messages_pos
        && let Some(input) = extract_last_num(&lower[..msg_pos])
    {
        let room = window.saturating_sub(input).saturating_sub(256);
        return if room >= 1_024 {
            ParsedStrictRoom::Enough(room)
        } else {
            ParsedStrictRoom::Insufficient
        };
    }

    // Pattern B (Anthropic / strict gateways):
    // "input length and `max_tokens` exceed context limit: 195000 + 16384 > 200000"
    if let Some(gt_pos) = lower.find(" > ")
        && let Some(plus_pos) = lower[..gt_pos].rfind(" + ")
        && let Some(input) = extract_last_num(&lower[..plus_pos])
        && let Some(window) = extract_first_num(&lower[gt_pos + 3..])
        && window > 0
    {
        let room = window.saturating_sub(input).saturating_sub(256);
        return if room >= 1_024 {
            ParsedStrictRoom::Enough(room)
        } else {
            ParsedStrictRoom::Insufficient
        };
    }

    ParsedStrictRoom::Unknown
}

/// Parses exact remaining output-token room (`window - input - 256`) from common strict-server
/// overflow errors (SGLang, vLLM, OpenAI, Anthropic). Returns `None` if no counts can be parsed
/// or if fewer than `1,024` tokens of room remain (meaning the prompt itself fills the window).
#[cfg(test)]
pub(crate) fn parse_strict_window_room(msg: &str) -> Option<u64> {
    match parse_strict_window_room_status(msg) {
        ParsedStrictRoom::Enough(room) => Some(room),
        ParsedStrictRoom::Insufficient | ParsedStrictRoom::Unknown => None,
    }
}

/// Lowers an explicit reply-token limit in `body` (or inserts one when the server reported exact
/// remaining context room and the request omitted an explicit ceiling) after a strict-server
/// HTTP 400/422 window rejection, keeping Anthropic/Gemini thinking budgets strictly below the
/// new ceiling. Returns `true` if `body` was updated with a strictly smaller or newly bounded limit.
pub(crate) fn clamp_reply_limit_in_body(
    wire: WireProtocol,
    body: &mut Value,
    server_msg: &str,
) -> bool {
    const MIN_CLAMPED_MAX: u64 = 1_024;
    let parsed_room = parse_strict_window_room_status(server_msg);
    if parsed_room == ParsedStrictRoom::Insufficient {
        return false;
    }
    let compute_new = |current: u64| -> Option<u64> {
        if current <= MIN_CLAMPED_MAX {
            return None;
        }
        let target = match parsed_room {
            ParsedStrictRoom::Enough(room) => room.clamp(MIN_CLAMPED_MAX, current.saturating_sub(1)),
            ParsedStrictRoom::Unknown => (current / 2).max(MIN_CLAMPED_MAX),
            ParsedStrictRoom::Insufficient => return None,
        };
        (target < current).then_some(target)
    };

    match wire {
        WireProtocol::OpenAiCompletions => {
            let mut has_explicit = false;
            for field in ["max_completion_tokens", "max_tokens"] {
                if let Some(cur) = body.get(field).and_then(Value::as_u64) {
                    has_explicit = true;
                    if let Some(next) = compute_new(cur) {
                        body[field] = json!(next);
                        return true;
                    }
                }
            }
            if !has_explicit
                && let ParsedStrictRoom::Enough(room) = parsed_room
            {
                let target = room.max(MIN_CLAMPED_MAX);
                let field = if body
                    .get("model")
                    .and_then(Value::as_str)
                    .is_some_and(is_openai_reasoning_model)
                {
                    "max_completion_tokens"
                } else {
                    "max_tokens"
                };
                body[field] = json!(target);
                return true;
            }
            false
        }
        WireProtocol::OpenAiResponses => {
            if let Some(cur) = body.get("max_output_tokens").and_then(Value::as_u64) {
                if let Some(next) = compute_new(cur) {
                    body["max_output_tokens"] = json!(next);
                    return true;
                }
                return false;
            }
            if let ParsedStrictRoom::Enough(room) = parsed_room {
                body["max_output_tokens"] = json!(room.max(MIN_CLAMPED_MAX));
                return true;
            }
            false
        }
        WireProtocol::AnthropicMessages => {
            if let Some(cur) = body.get("max_tokens").and_then(Value::as_u64)
                && let Some(next) = compute_new(cur)
            {
                body["max_tokens"] = json!(next);
                // Keep Anthropic's `thinking.budget_tokens < max_tokens` invariant valid.
                if let Some(budget) = body
                    .get("thinking")
                    .and_then(|t| t.get("budget_tokens"))
                    .and_then(Value::as_u64)
                {
                    let headroom =
                        u64::from(answer_headroom_tokens(next.min(u32::MAX as u64) as u32));
                    let max_budget = next.saturating_sub(headroom);
                    if max_budget < 1_024 {
                        if let Some(obj) = body.as_object_mut() {
                            obj.remove("thinking");
                        }
                    } else if budget > max_budget {
                        body["thinking"]["budget_tokens"] = json!(max_budget);
                    }
                }
                return true;
            }
            false
        }
        WireProtocol::GoogleGenAi => {
            let reconcile_gemini_thinking =
                |gen_cfg: &mut serde_json::Map<String, Value>, next: u64| {
                    let mut remove_thinking_cfg = false;
                    if let Some(tcfg) = gen_cfg
                        .get_mut("thinkingConfig")
                        .and_then(Value::as_object_mut)
                        && let Some(budget) = tcfg.get("thinkingBudget").and_then(Value::as_u64)
                        && budget > 0
                    {
                        let headroom =
                            u64::from(answer_headroom_tokens(next.min(u32::MAX as u64) as u32));
                        let max_budget = next.saturating_sub(headroom);
                        if max_budget < 512 {
                            remove_thinking_cfg = true;
                        } else if budget > max_budget {
                            tcfg.insert("thinkingBudget".into(), json!(max_budget));
                        }
                    }
                    if remove_thinking_cfg {
                        gen_cfg.remove("thinkingConfig");
                    }
                };
            if let Some(cur) = body
                .get("generationConfig")
                .and_then(|g| g.get("maxOutputTokens"))
                .and_then(Value::as_u64)
            {
                if let Some(next) = compute_new(cur)
                    && let Some(gen_cfg) = body
                        .get_mut("generationConfig")
                        .and_then(Value::as_object_mut)
                {
                    gen_cfg.insert("maxOutputTokens".into(), json!(next));
                    reconcile_gemini_thinking(gen_cfg, next);
                    return true;
                }
                return false;
            }
            if let ParsedStrictRoom::Enough(room) = parsed_room {
                let next = room.max(MIN_CLAMPED_MAX);
                if !body.get("generationConfig").is_some_and(Value::is_object) {
                    body["generationConfig"] = json!({});
                }
                if let Some(gen_cfg) = body
                    .get_mut("generationConfig")
                    .and_then(Value::as_object_mut)
                {
                    gen_cfg.insert("maxOutputTokens".into(), json!(next));
                    reconcile_gemini_thinking(gen_cfg, next);
                    return true;
                }
            }
            false
        }
    }
}
