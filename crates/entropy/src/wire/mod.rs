//! Native multi-protocol LLM wire adapters:
//!
//! - [`WireProtocol::OpenAiCompletions`]: standard `/v1/chat/completions` (default for local servers
//!   and OpenAI-compatible gateways like OpenRouter, Groq, DeepSeek, Gemini, Ollama, llama-server).
//! - [`WireProtocol::AnthropicMessages`]: native `/v1/messages` with automatic ephemeral prompt
//!   caching (`cache_control`) on system prompt, tool catalog, and latest user turn, plus native
//!   `tool_use`/`tool_result`, `thinking` deltas, and base64 image blocks.
//! - [`WireProtocol::OpenAiResponses`]: native `/v1/responses` with `instructions`, flat function
//!   tools, `function_call`/`function_call_output` items, reasoning summary deltas, and usage.
//! - [`WireProtocol::GoogleGenAi`]: native `/v1beta/models/{model}:streamGenerateContent?alt=sse`
//!   with `systemInstruction`, signed `thought`/`thoughtSignature` round-tripping,
//!   `functionCall`/`functionResponse`, inline base64 images, and `cachedContentTokenCount` telemetry.
//!
//! Internal transcripts remain in canonical OpenAI message JSON (`Chat.messages`), so switching
//! models/providers mid-session across local and cloud APIs works seamlessly.


mod anthropic;
mod arg_check;
mod capabilities;
mod model_caps;
pub(crate) mod gemini;
mod recovery;
mod repair;
mod repetition;
mod responses;
#[cfg(test)]
mod tests;

pub use anthropic::{
    AnthropicStreamState, build_anthropic_request, build_anthropic_request_for_window,
    build_anthropic_request_with_effort, consume_anthropic_sse,
};
pub(crate) use capabilities::is_local_props_probed;
pub use model_caps::{
    LocalModelCapabilities, cached_local_model_capabilities, local_tool_support_warning,
    parse_llama_props_capabilities, parse_ollama_show_capabilities,
    record_local_model_capabilities, take_local_tool_support_notice,
};
pub use capabilities::{
    LocalServerTelemetry, cached_local_server_n_ctx, cached_local_telemetry,
    cached_local_thinking_levels, cached_local_total_slots, clear_endpoint_capability_caches,
    latest_endpoint_rate_limit, parse_llama_props_n_ctx, parse_llama_props_telemetry,
    parse_llama_props_thinking_levels, parse_llama_slots_busy, parse_ollama_ps_telemetry,
    probe_local_telemetry, probe_local_total_slots, record_endpoint_rate_limit,
    record_local_server_n_ctx, record_local_telemetry, record_local_total_slots,
};
use capabilities::{
    LocalCacheSupport, is_endpoint_text_only, is_likely_slot_or_field_error,
    is_single_slot_rejection_error, is_stream_options_unsupported, local_cache_support,
    mark_endpoint_text_only, mark_stream_options_unsupported, set_local_cache_support,
};
pub use gemini::{
    build_gemini_request, build_gemini_request_for_model_and_window,
    build_gemini_request_for_window, build_gemini_request_with_effort, consume_gemini_sse,
};
pub use recovery::{
    RateLimitSnapshot, is_context_overflow_error, is_context_overflow_message,
    parse_rate_limit_headers,
};
#[cfg(test)]
pub(crate) use recovery::parse_strict_window_room;
pub(crate) use recovery::{
    clamp_reply_limit_in_body, is_image_unsupported_error, is_max_tokens_window_error,
    strip_images_from_body,
};
use recovery::{
    MAX_AUTO_RETRY_AFTER_SECS, body_has_images, extract_json_error, format_rate_limit_reset,
    format_structured_json_error, is_model_lacks_vision_error, is_non_retryable_error_message,
    is_transient_status, is_transient_stream_error_message, parse_retry_after,
    parse_retry_after_raw_secs, read_bounded_error_text, retry_backoff,
};
#[cfg(test)]
use capabilities::{get_cached_ttl, insert_cached_ttl};
#[cfg(test)]
use recovery::parse_http_date_unix_secs;
#[allow(unused_imports)]
pub(crate) use repair::{find_inline_code_span_ranges, is_valid_json_object};
pub use arg_check::{ArgDiagnostics, diagnose_tool_arguments, unknown_tool_message};
pub use repair::{
    coerce_value_with_schema, extract_text_tool_calls, find_tool_parameters_schema,
    parse_tool_args_object, repair_tool_arguments, repair_tool_arguments_with_schema,
    visible_stream_prefix,
};
pub use repetition::{
    RepetitionAbort, RepetitionChannel, RepetitionDetector, RepetitionKind, StreamRepetitionGuard,
    apply_repetition_abort,
};
pub use responses::{
    ResponsesStreamState, build_responses_request, build_responses_request_with_effort,
    build_responses_request_with_options, consume_responses_sse,
};

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::engine::{ModelEndpoint, StreamReply, TokenUsage, ToolCall, find_sse_event_end};
use crate::models::{ReasoningEffort, ReasoningSummary, WireProtocol, is_local_url};

const ANTHROPIC_VERSION: &str = "2023-06-01";
const ANTHROPIC_DEFAULT_MAX_TOKENS: u32 = 16_384;
/// Generous default output-token ceiling applied to local OpenAI-compatible servers (`llama-server`,
/// Ollama, LM Studio, oMLX, Agent Superviser) where omitting `max_tokens` leaves generation
/// unbounded (`n_predict = -1`). Bounds non-verbatim reasoning spirals cleanly into
/// `StopReason::Length` recovery without truncating normal turns on larger models.
pub const LOCAL_OPENAI_DEFAULT_MAX_TOKENS: u32 = 32_768;
/// Minimum tokens reserved for the final answer / tool call when passing explicit thinking budgets.
pub const MIN_ANSWER_HEADROOM_TOKENS: u32 = 1_024;
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Returns the minimum output tokens reserved for the final answer/tool call given `max_tokens`:
/// at least 25% of `max_tokens` or [`MIN_ANSWER_HEADROOM_TOKENS`] (1,024), whichever is larger
/// (capped at `max_tokens`).
pub fn answer_headroom_tokens(max_tokens: u32) -> u32 {
    (max_tokens / 4)
        .max(MIN_ANSWER_HEADROOM_TOKENS)
        .min(max_tokens)
}

/// Computes a window-aware thinking token budget for `effort`, `max_tokens`, and optional
/// `remaining_window` (remaining tokens in the model's context window after the prompt).
///
/// Always reserves at least `max(25%, 1,024)` tokens of the effective output budget for the
/// final answer/tool call. Returns `None` when `effort` is `Auto`/`Off` or when the remaining
/// budget after answer headroom falls below `min_budget`.
pub fn compute_thinking_budget(
    effort: ReasoningEffort,
    max_tokens: u32,
    remaining_window: Option<u64>,
    min_budget: u32,
    high_cap: u32,
) -> Option<u32> {
    let desired = match effort {
        ReasoningEffort::Auto | ReasoningEffort::Off => return None,
        ReasoningEffort::Low => 2_048,
        ReasoningEffort::Medium => 8_192,
        ReasoningEffort::High | ReasoningEffort::XHigh => high_cap,
    };
    let effective_out = remaining_window.map_or(max_tokens, |rem| {
        max_tokens.min(rem.min(u32::MAX as u64) as u32)
    });
    let headroom = answer_headroom_tokens(effective_out);
    let max_thinking = effective_out.saturating_sub(headroom);
    if max_thinking < min_budget {
        return None;
    }
    Some(desired.min(max_thinking))
}
const HTTP_TCP_KEEPALIVE: Duration = Duration::from_secs(30);
/// Default maximum time to wait for the next SSE chunk before treating a stream as stalled.
/// Generous enough for slow local prompt prefill (32k+ tokens on CPU/GPU) and servers (vLLM/SGLang)
/// that buffer long tool-call JSON payloads before streaming deltas.
pub const DEFAULT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const STREAM_TIMEOUT_HINT: &str = "set `stream_idle_timeout_secs` in config.toml or pass `--stream-idle-timeout` (0 disables) for slow/CPU local models";
const MAX_RETRY_AFTER: Duration = Duration::from_secs(15);
/// Default `llama-server` KV-cache slot reserved for main-session turns.
pub const MAIN_CACHE_SLOT: i32 = 0;
/// Default `llama-server` KV-cache slot reserved for isolated sub-agents so they avoid evicting
/// the main conversation's KV cache on multi-slot local servers.
pub const SUBAGENT_CACHE_SLOT: i32 = 1;
const MAX_PROMPT_CACHE_KEY_LEN: usize = 64;

/// Optional KV-cache / prompt-cache affinity hints attached to streaming LLM requests.
///
/// - On local OpenAI-compatible servers (`llama-server`, Agent Superviser, etc.), emits
///   `cache_prompt: true` and optional `id_slot` affinity (`0` main / `1` sub-agent). If a server
///   rejects `id_slot` (e.g. single-slot `-np 1`) or `cache_prompt` with HTTP 400/422, Entropy
///   automatically downgrades and remembers that capability per endpoint URL.
/// - On OpenAI endpoints (`api.openai.com` or non-local `OpenAiResponses`), emits
///   `prompt_cache_key` for improved server-side prompt-cache routing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheHint {
    pub prompt_cache_key: Option<String>,
    pub local_slot: Option<i32>,
}

impl CacheHint {
    /// Cache affinity hint for a main conversation turn (`id_slot: 0`, `entropy:main:<chat_id>`).
    pub fn main(chat_id: &str) -> Self {
        Self {
            prompt_cache_key: normalize_cache_key("entropy:main:", chat_id),
            local_slot: Some(MAIN_CACHE_SLOT),
        }
    }

    /// Cache affinity hint for an isolated sub-agent (`id_slot: 1`, `entropy:sub:<subagent_id>`).
    pub fn subagent(subagent_id: &str) -> Self {
        Self::subagent_with_slot(subagent_id, Some(SUBAGENT_CACHE_SLOT))
    }

    /// Cache affinity hint for an isolated sub-agent with an explicit optional `llama-server`
    /// `id_slot` (use `None` when multiple local sub-agents run concurrently so they don't
    /// fight over the same KV slot).
    pub fn subagent_with_slot(subagent_id: &str, local_slot: Option<i32>) -> Self {
        Self {
            prompt_cache_key: normalize_cache_key("entropy:sub:", subagent_id),
            local_slot,
        }
    }
}

fn normalize_cache_key(prefix: &str, raw_id: &str) -> Option<String> {
    let trimmed = raw_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let full = format!("{prefix}{trimmed}");
    if full.len() <= MAX_PROMPT_CACHE_KEY_LEN {
        Some(full)
    } else {
        let mut end = MAX_PROMPT_CACHE_KEY_LEN;
        while end > 0 && !full.is_char_boundary(end) {
            end -= 1;
        }
        Some(full[..end].to_string())
    }
}

fn is_openai_api_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let lower = host.to_ascii_lowercase();
    lower == "api.openai.com" || lower.ends_with(".openai.com")
}

/// Applies provider-appropriate KV-cache / prompt-cache hints onto an outgoing streaming request body.
/// Environment variable enabling opt-in diagnostic dumps of failed HTTP 400/422 wire requests
/// and provider refusals (`"1"`/`"true"` writes to `~/.config/entropy/logs/http-errors/`, or set
/// to an explicit directory path). Credentials and URL query strings are always stripped.
pub const DUMP_WIRE_ERRORS_ENV: &str = "ENTROPY_DUMP_WIRE_ERRORS";
const MAX_WIRE_ERROR_DUMPS: usize = 25;
const MAX_WIRE_ERROR_DUMP_BYTES: usize = 512 * 1024;

fn resolve_wire_error_dump_dir() -> Option<PathBuf> {
    let raw = std::env::var(DUMP_WIRE_ERRORS_ENV).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    {
        return None;
    }
    if matches!(trimmed.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on") {
        directories::BaseDirs::new()
            .map(|b| b.home_dir().join(".config").join("entropy").join("logs").join("http-errors"))
    } else {
        Some(PathBuf::from(trimmed))
    }
}

pub(crate) fn redact_url_for_dump(raw: &str) -> String {
    match reqwest::Url::parse(raw) {
        Ok(mut parsed) => {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.set_query(None);
            parsed.set_fragment(None);
            parsed.into()
        }
        Err(_) => raw.split('?').next().unwrap_or(raw).to_string(),
    }
}

fn scrub_large_base64_for_dump(val: &Value, depth: usize) -> Value {
    if depth > 24 {
        return json!("[truncated]");
    }
    match val {
        Value::String(s) if s.len() > 2_048 && s.starts_with("data:image/") => {
            json!(format!("[redacted inline image ({} chars)]", s.len()))
        }
        Value::String(s) if s.len() > 16_384 && !s.contains(' ') && !s.contains('\n') => {
            json!(format!("[redacted large blob ({} chars)]", s.len()))
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|item| scrub_large_base64_for_dump(item, depth + 1))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), scrub_large_base64_for_dump(v, depth + 1)))
                .collect(),
        ),
        other => other.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_wire_diagnostic_dump(
    dir: &Path,
    kind: &str,
    wire: WireProtocol,
    model: &str,
    url: &str,
    status: Option<u16>,
    error: Option<&str>,
    refusal: Option<&str>,
    partial_content: Option<&str>,
    request_body: &Value,
) -> Option<PathBuf> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if std::fs::create_dir_all(dir).is_err() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let safe_kind: String = kind
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    let filename = format!("{ts_ms:016}-{seq:04}-{safe_kind}.json");
    let path = dir.join(filename);
    let mut payload_val = json!({
        "timestamp_ms": ts_ms,
        "kind": kind,
        "wire": wire.label(),
        "model": model,
        "url": redact_url_for_dump(url),
        "status": status,
        "error": error,
        "refusal": refusal,
        "partial_content": partial_content,
        "request_body": scrub_large_base64_for_dump(request_body, 0),
    });
    let mut bytes = serde_json::to_vec_pretty(&payload_val).ok()?;
    if bytes.len() > MAX_WIRE_ERROR_DUMP_BYTES {
        payload_val["request_body"] = json!(format!(
            "[request_body omitted: serialized dump exceeded {} KiB]",
            MAX_WIRE_ERROR_DUMP_BYTES / 1024
        ));
        bytes = serde_json::to_vec_pretty(&payload_val).ok()?;
    }
    #[cfg(unix)]
    let write_ok = {
        use std::io::Write as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .and_then(|mut f| f.write_all(&bytes))
            .is_ok()
    };
    #[cfg(not(unix))]
    let write_ok = std::fs::write(&path, &bytes).is_ok();
    if !write_ok {
        return None;
    }

    // Rotate oldest `.json` dumps so the directory stays bounded.
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        if files.len() > MAX_WIRE_ERROR_DUMPS {
            files.sort();
            let drop_count = files.len().saturating_sub(MAX_WIRE_ERROR_DUMPS);
            for old in files.into_iter().take(drop_count) {
                let _ = std::fs::remove_file(old);
            }
        }
    }
    Some(path)
}

#[allow(clippy::too_many_arguments)]
async fn write_wire_diagnostic_dump_async(
    dir: PathBuf,
    kind: String,
    wire: WireProtocol,
    model: String,
    url: String,
    status: Option<u16>,
    error: Option<String>,
    refusal: Option<String>,
    partial_content: Option<String>,
    request_body: Value,
) -> Option<PathBuf> {
    tokio::task::spawn_blocking(move || {
        write_wire_diagnostic_dump(
            &dir,
            &kind,
            wire,
            &model,
            &url,
            status,
            error.as_deref(),
            refusal.as_deref(),
            partial_content.as_deref(),
            &request_body,
        )
    })
    .await
    .ok()
    .flatten()
}

const RESERVED_EXTRA_BODY_KEYS: &[&str] = &[
    "model",
    "messages",
    "input",
    "contents",
    "system",
    "systemInstruction",
    "instructions",
    "tools",
    "stream",
    "stream_options",
];

/// Merges `endpoint.request_overrides.extra_body` onto `body` while guarding core structural keys.
pub(crate) fn apply_extra_body_overrides(body: &mut Value, endpoint: &ModelEndpoint) {
    merge_extra_body(body, &endpoint.request_overrides.extra_body);
}

fn merge_extra_body(body: &mut Value, extra: &std::collections::BTreeMap<String, Value>) {
    if extra.is_empty() {
        return;
    }
    if let Some(obj) = body.as_object_mut() {
        for (k, v) in extra {
            if RESERVED_EXTRA_BODY_KEYS.contains(&k.as_str()) {
                continue;
            }
            obj.insert(k.clone(), v.clone());
        }
    }
}

/// Applies optional per-profile/endpoint sampling overrides (`temperature`, `top_p`) and
/// `extra_body` JSON parameters onto an outgoing wire request body without overwriting core
/// structural fields (`model`, `messages`, `input`, `contents`, `system`, `tools`, `stream`).
/// A `sampling_by_effort` entry matching the request's effective reasoning effort
/// (`endpoint.reasoning_effort`, already swapped for `first_step_effort` on first steps) takes
/// precedence. Sampling fields never touch the prompt prefix, so prompt/KV caches stay warm.
pub(crate) fn apply_endpoint_request_overrides(
    body: &mut Value,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
) {
    let ov = &endpoint.request_overrides;
    if ov.is_empty() {
        return;
    }
    let (temperature, top_p, extra_body) = ov.sampling_for_effort(endpoint.reasoning_effort);
    // Anthropic rejects `temperature != 1.0` and `top_p` when extended thinking is active;
    // OpenAI reasoning models (o1/o3/o4/gpt-5+) reject `temperature`/`top_p` while reasoning is active.
    let anthropic_thinking =
        wire == WireProtocol::AnthropicMessages && body.get("thinking").is_some();
    let openai_reasoning_active = is_openai_reasoning_model(&endpoint.model)
        && match wire {
            WireProtocol::OpenAiResponses => {
                body.pointer("/reasoning/effort").and_then(Value::as_str) != Some("none")
            }
            WireProtocol::OpenAiCompletions => {
                body.get("reasoning_effort").and_then(Value::as_str) != Some("none")
            }
            WireProtocol::AnthropicMessages | WireProtocol::GoogleGenAi => false,
        };

    if let Some(temp) = temperature.filter(|t| t.is_finite()) {
        let allow_temp = !openai_reasoning_active
            && (!anthropic_thinking || (temp - 1.0).abs() <= f64::EPSILON);
        if allow_temp {
            match wire {
                WireProtocol::GoogleGenAi => {
                    if !body["generationConfig"].is_object() {
                        body["generationConfig"] = json!({});
                    }
                    body["generationConfig"]["temperature"] = json!(temp);
                }
                _ => {
                    body["temperature"] = json!(temp);
                }
            }
        }
    }
    if let Some(top_p) = top_p.filter(|p| p.is_finite())
        && !anthropic_thinking
        && !openai_reasoning_active
    {
        match wire {
            WireProtocol::GoogleGenAi => {
                if !body["generationConfig"].is_object() {
                    body["generationConfig"] = json!({});
                }
                body["generationConfig"]["topP"] = json!(top_p);
            }
            _ => {
                body["top_p"] = json!(top_p);
            }
        }
    }
    merge_extra_body(body, &extra_body);
}

pub(crate) fn apply_local_default_max_tokens(
    body: &mut Value,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    remaining_window: Option<u64>,
) {
    if !is_local_url(&endpoint.completions_url) {
        return;
    }
    let field = match wire {
        WireProtocol::OpenAiCompletions => {
            if body.get("max_tokens").is_some()
                || body.get("max_completion_tokens").is_some()
                || body.get("n_predict").is_some()
            {
                return;
            }
            "max_tokens"
        }
        WireProtocol::OpenAiResponses => {
            if body.get("max_output_tokens").is_some() || body.get("max_tokens").is_some() {
                return;
            }
            "max_output_tokens"
        }
        WireProtocol::AnthropicMessages | WireProtocol::GoogleGenAi => return,
    };
    let ceiling = u64::from(LOCAL_OPENAI_DEFAULT_MAX_TOKENS);
    let floor = u64::from(MIN_ANSWER_HEADROOM_TOKENS);
    let max_tokens = match remaining_window {
        Some(rem) => rem.clamp(floor, ceiling),
        None if endpoint.context_window > 0 => endpoint.context_window.clamp(floor, ceiling),
        None => ceiling,
    };
    body[field] = json!(max_tokens);
}

pub fn apply_cache_hints(
    body: &mut Value,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    hint: Option<&CacheHint>,
) {
    let local = is_local_url(&endpoint.completions_url);
    match wire {
        WireProtocol::OpenAiCompletions => {
            if local {
                match local_cache_support(&endpoint.completions_url) {
                    LocalCacheSupport::Full => {
                        body["cache_prompt"] = json!(true);
                        if let Some(slot) = hint.and_then(|h| h.local_slot) {
                            body["id_slot"] = json!(slot);
                        }
                    }
                    LocalCacheSupport::PromptOnly => {
                        body["cache_prompt"] = json!(true);
                    }
                    LocalCacheSupport::None => {}
                }
            } else if is_openai_api_url(&endpoint.completions_url)
                && let Some(key) = hint
                    .and_then(|h| h.prompt_cache_key.as_deref())
                    .filter(|k| !k.is_empty())
            {
                body["prompt_cache_key"] = json!(key);
            }
        }
        WireProtocol::OpenAiResponses => {
            if !local
                && let Some(key) = hint
                    .and_then(|h| h.prompt_cache_key.as_deref())
                    .filter(|k| !k.is_empty())
            {
                body["prompt_cache_key"] = json!(key);
            }
        }
        WireProtocol::AnthropicMessages | WireProtocol::GoogleGenAi => {}
    }
}

/// Streaming callback receiving `(content_so_far, reasoning_so_far)` periodically during generation.
pub type DeltaCallback<'a> = &'a mut (dyn FnMut(&str, &str) + Send);

/// Optional callback invoked before sleeping on a transient retry: `(attempt, max_retries, delay, reason)`.
pub type RetryCallback<'a> = &'a mut (dyn FnMut(usize, usize, Duration, &str) + Send);
type BorrowedRetryCallback<'a, 'b> = &'a mut (dyn FnMut(usize, usize, Duration, &str) + Send + 'b);

/// Resilience settings for HTTP streaming requests (retries, backoff, and per-chunk idle timeout).
#[derive(Debug, Clone, Copy)]
pub struct StreamOptions {
    pub max_retries: usize,
    pub base_backoff: Duration,
    pub idle_timeout: Duration,
    /// Optional precomputed (already calibrated) prompt token estimate so callers that have
    /// already estimated `system + messages + tools` avoid re-walking the full transcript.
    pub precomputed_prompt_tokens: Option<u64>,
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_backoff: Duration::from_millis(500),
            idle_timeout: DEFAULT_STREAM_IDLE_TIMEOUT,
            precomputed_prompt_tokens: None,
        }
    }
}

impl StreamOptions {
    /// Builds [`StreamOptions`] with the endpoint's effective idle timeout (e.g. 600s on
    /// DeepSeek/Gemini cloud thinking endpoints, or explicit `stream_idle_timeout_secs`).
    pub fn for_endpoint(endpoint: &ModelEndpoint) -> Self {
        Self {
            idle_timeout: endpoint.effective_idle_timeout(),
            ..Self::default()
        }
    }

    /// Attaches a precomputed calibrated prompt token estimate to avoid redundant token estimation.
    pub fn with_precomputed_prompt_tokens(mut self, prompt_tokens: u64) -> Self {
        self.precomputed_prompt_tokens = Some(prompt_tokens);
        self
    }
}

/// Returns a shared `reqwest::Client` configured with connect timeout and TCP keepalive.
///
/// Reuses a process-wide connection pool and TLS configuration (`reqwest::Client` is `Arc`-backed).
pub fn http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(HTTP_CONNECT_TIMEOUT)
                .tcp_keepalive(HTTP_TCP_KEEPALIVE)
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .unwrap_or_else(|_| reqwest::Client::new())
        })
        .clone()
}

/// Shared `reqwest::Client` with a 60-second overall request timeout for short one-shot calls
/// (commit/PR drafts, skill drafting, etc.).
pub(crate) fn short_http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(HTTP_CONNECT_TIMEOUT)
                .tcp_keepalive(HTTP_TCP_KEEPALIVE)
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new())
        })
        .clone()
}

/// Returns `http_client()` (which enforces `endpoint.effective_idle_timeout()` per phase) when the
/// user explicitly configured `stream_idle_timeout_secs` or when the endpoint's effective idle
/// timeout exceeds 60s (e.g. local/reasoning models), otherwise `short_http_client()` (60s cap).
pub(crate) fn short_http_client_for_endpoint(endpoint: &ModelEndpoint) -> reqwest::Client {
    let eff = endpoint.effective_idle_timeout();
    if endpoint.stream_idle_timeout_secs.is_some()
        || eff.is_zero()
        || eff > Duration::from_secs(60)
    {
        http_client()
    } else {
        short_http_client()
    }
}

/// Awaits `fut` with `timeout`, treating `Duration::ZERO` as no timeout.
async fn with_optional_timeout<F: std::future::Future>(
    timeout: Duration,
    fut: F,
) -> Result<F::Output, tokio::time::error::Elapsed> {
    if timeout.is_zero() {
        Ok(fut.await)
    } else {
        tokio::time::timeout(timeout, fut).await
    }
}

/// Streams a chat turn over whichever [`WireProtocol`] matches `endpoint.wire_protocol()`.
pub async fn stream_chat(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    delta_every: Duration,
    on_delta: Option<DeltaCallback<'_>>,
) -> anyhow::Result<StreamReply> {
    stream_chat_with_options(
        client,
        endpoint,
        system_prompt,
        messages,
        tools,
        delta_every,
        StreamOptions::for_endpoint(endpoint),
        on_delta,
        None,
    )
    .await
}

/// Streams a chat turn with configurable retry/backoff, per-chunk idle timeout, local tool-call
/// repair, and optional retry notifications.
#[allow(clippy::too_many_arguments)]
pub async fn stream_chat_with_options(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    delta_every: Duration,
    options: StreamOptions,
    on_delta: Option<DeltaCallback<'_>>,
    on_retry: Option<RetryCallback<'_>>,
) -> anyhow::Result<StreamReply> {
    stream_chat_with_cache(
        client,
        endpoint,
        system_prompt,
        messages,
        tools,
        delta_every,
        options,
        None,
        on_delta,
        on_retry,
    )
    .await
}

/// Streams a chat turn with explicit KV-cache / prompt-cache affinity hints (`CacheHint`),
/// configurable retry/backoff, per-chunk idle timeout, and local tool-call repair.
#[allow(clippy::too_many_arguments)]
pub async fn stream_chat_with_cache(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    delta_every: Duration,
    options: StreamOptions,
    cache_hint: Option<&CacheHint>,
    on_delta: Option<DeltaCallback<'_>>,
    on_retry: Option<RetryCallback<'_>>,
) -> anyhow::Result<StreamReply> {
    stream_chat_with_cache_and_tool_choice(
        client,
        endpoint,
        system_prompt,
        messages,
        tools,
        delta_every,
        options,
        cache_hint,
        false,
        on_delta,
        on_retry,
    )
    .await
}

fn compute_remaining_window(
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    precomputed_prompt_tokens: Option<u64>,
) -> Option<u64> {
    if endpoint.context_window == 0 {
        return None;
    }
    let est_prompt = match precomputed_prompt_tokens {
        Some(tokens) => tokens,
        None => {
            let sys_val = json!({ "role": "system", "content": system_prompt });
            let raw_est = crate::context::estimate_request_tokens(&sys_val, messages, tools);
            let calibrator = crate::context::load_cached_calibrator(
                &endpoint.completions_url,
                &endpoint.model,
            );
            calibrator.adjust(raw_est)
        }
    };
    Some(endpoint.context_window.saturating_sub(est_prompt))
}

/// Consumes one retry from the shared retry budget and returns the 1-based retry number
/// (`1..=max_retries`), or `None` if the budget is exhausted.
fn consume_retry_budget(remaining_retries: &mut usize, max_retries: usize) -> Option<usize> {
    if *remaining_retries == 0 {
        return None;
    }
    *remaining_retries -= 1;
    Some(max_retries.saturating_sub(*remaining_retries).max(1))
}

/// Unconditionally emits `(content, reasoning)` through `on_delta` (e.g. on repetition-abort
/// flush) and updates the tracked emitted lengths.
fn emit_delta_force(
    on_delta: &mut Option<DeltaCallback<'_>>,
    content: &str,
    reasoning: &str,
    last_content_len: &mut usize,
    last_reasoning_len: &mut usize,
) -> bool {
    if let Some(cb) = on_delta.as_deref_mut() {
        cb(content, reasoning);
        *last_content_len = content.len();
        *last_reasoning_len = reasoning.len();
        true
    } else {
        false
    }
}

/// Emits `(content, reasoning)` through `on_delta` only when either buffer's length changed since
/// the last emission, updating the tracked lengths when emitted.
fn emit_delta_if_changed(
    on_delta: &mut Option<DeltaCallback<'_>>,
    content: &str,
    reasoning: &str,
    last_content_len: &mut usize,
    last_reasoning_len: &mut usize,
) -> bool {
    if content.len() == *last_content_len && reasoning.len() == *last_reasoning_len {
        return false;
    }
    emit_delta_force(on_delta, content, reasoning, last_content_len, last_reasoning_len)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn stream_chat_with_cache_and_tool_choice(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    delta_every: Duration,
    options: StreamOptions,
    cache_hint: Option<&CacheHint>,
    disable_tool_calls: bool,
    mut on_delta: Option<DeltaCallback<'_>>,
    mut on_retry: Option<RetryCallback<'_>>,
) -> anyhow::Result<StreamReply> {
    let wire = endpoint.wire_protocol();
    let remaining_window = compute_remaining_window(
        endpoint,
        system_prompt,
        messages,
        tools,
        options.precomputed_prompt_tokens,
    );
    let mut body = build_stream_request_for_window_with_summary(
        wire,
        &endpoint.model,
        system_prompt,
        messages,
        tools,
        endpoint.reasoning_effort,
        endpoint.reasoning_summary,
        remaining_window,
    );
    if wire == WireProtocol::OpenAiResponses
        && endpoint.text_verbosity != crate::models::TextVerbosity::Auto
    {
        if let Some(obj) = body.get_mut("text").and_then(Value::as_object_mut) {
            obj.insert(
                "verbosity".into(),
                json!(endpoint.text_verbosity.config_value()),
            );
        } else {
            body["text"] = json!({ "verbosity": endpoint.text_verbosity.config_value() });
        }
    }
    if disable_tool_calls && !tools.is_empty() {
        match wire {
            WireProtocol::OpenAiCompletions | WireProtocol::OpenAiResponses => {
                body["tool_choice"] = json!("none");
            }
            WireProtocol::AnthropicMessages => {
                body["tool_choice"] = json!({ "type": "none" });
            }
            WireProtocol::GoogleGenAi => {
                body["toolConfig"] = json!({
                    "functionCallingConfig": { "mode": "NONE" }
                });
            }
        }
    }
    // `chat_template_kwargs` is a local-server extension (llama.cpp / vLLM / SGLang); strict cloud
    // OpenAI-compatible APIs reject unknown top-level parameters (and `"reasoning_effort": "none"`)
    // with HTTP 400.
    if wire == WireProtocol::OpenAiCompletions
        && !crate::models::is_local_url(&endpoint.completions_url)
        && let Some(obj) = body.as_object_mut()
    {
        obj.remove("chat_template_kwargs");
        if obj.get("reasoning_effort").and_then(Value::as_str) == Some("none")
            && !(is_openai_api_url(&endpoint.completions_url)
                && supports_openai_none_effort(&endpoint.model))
        {
            obj.remove("reasoning_effort");
        } else if obj.get("reasoning_effort").and_then(Value::as_str) == Some("xhigh")
            && is_openai_reasoning_model(&endpoint.model)
            && !supports_openai_xhigh_effort(&endpoint.model)
        {
            obj.insert("reasoning_effort".into(), json!("high"));
        }
    }
    if wire == WireProtocol::OpenAiCompletions
        && is_stream_options_unsupported(&endpoint.completions_url)
        && let Some(obj) = body.as_object_mut()
    {
        obj.remove("stream_options");
    }
    if wire == WireProtocol::OpenAiCompletions
        && requires_reasoning_content_in_tool_turns(&endpoint.completions_url, &endpoint.model)
    {
        fill_missing_reasoning_content_in_body(&mut body, true);
    }
    apply_cache_hints(&mut body, endpoint, wire, cache_hint);
    apply_endpoint_request_overrides(&mut body, endpoint, wire);
    apply_local_default_max_tokens(&mut body, endpoint, wire, remaining_window);

    let mut remaining_retries = options.max_retries;
    let (mut reply, mut calls, saw_terminal) = loop {
        let response = send_request_with_retry_budget(
            client,
            endpoint,
            wire,
            &mut body,
            true,
            options,
            &mut remaining_retries,
            on_retry.as_deref_mut(),
        )
        .await?;

        let mut reply = StreamReply::default();
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut openai_state = crate::engine::sse::OpenAiStreamState::default();
        let mut anthropic_state = AnthropicStreamState::default();
        let mut responses_state = ResponsesStreamState::default();
        let mut repetition_guard = StreamRepetitionGuard::new();
        let mut buffer: Vec<u8> = Vec::new();
        let mut saw_sse_event = false;
        let mut saw_terminal = false;
        let mut emitted_delta = false;
        let mut last_emitted_content_len = 0usize;
        let mut last_emitted_reasoning_len = 0usize;
        let mut raw_non_sse: Vec<u8> = Vec::new();
        const MAX_NON_SSE_CAPTURE: usize = 8 * 1024;
        const MAX_SSE_TOTAL_BYTES: usize = 64 * 1024 * 1024;
        let mut total_stream_bytes = 0usize;
        let mut last = Instant::now();
        let mut last_progress_at = Instant::now();
        let mut stream = response.bytes_stream();

        let stream_outcome: Result<(), (anyhow::Error, Option<String>)> = 'attempt: {
            'stream_loop: loop {
                let wait_budget = if options.idle_timeout.is_zero() {
                    Duration::ZERO
                } else {
                    match options.idle_timeout.checked_sub(last_progress_at.elapsed()) {
                        Some(rem) if !rem.is_zero() => rem,
                        _ => {
                            let secs = options.idle_timeout.as_secs();
                            let err = anyhow::anyhow!(
                                "model stream timed out after {secs}s with no data ({STREAM_TIMEOUT_HINT})"
                            );
                            let reason = format!("stream timed out after {}s", secs.max(1));
                            break 'attempt Err((err, Some(reason)));
                        }
                    }
                };
                let next = match with_optional_timeout(wait_budget, stream.next()).await {
                    Ok(item) => item,
                    Err(_) => {
                        let secs = options.idle_timeout.as_secs();
                        let err = anyhow::anyhow!(
                            "model stream timed out after {secs}s with no data ({STREAM_TIMEOUT_HINT})"
                        );
                        let reason = format!("stream timed out after {}s", secs.max(1));
                        break 'attempt Err((err, Some(reason)));
                    }
                };
                let Some(chunk) = next else {
                    break;
                };
                let prev_len = buffer.len();
                let bytes = match chunk.context("the reply was cut off") {
                    Ok(b) => b,
                    Err(err) => break 'attempt Err((err, Some("stream interrupted".to_string()))),
                };
                total_stream_bytes = total_stream_bytes.saturating_add(bytes.len());
                if total_stream_bytes > MAX_SSE_TOTAL_BYTES {
                    let err = anyhow::anyhow!(
                        "model stream exceeded {} MiB total output limit",
                        MAX_SSE_TOTAL_BYTES / (1024 * 1024)
                    );
                    break 'attempt Err((err, None));
                }
                const MAX_SSE_BUFFER_BYTES: usize = 32 * 1024 * 1024;
                if buffer.len().saturating_add(bytes.len()) > MAX_SSE_BUFFER_BYTES {
                    let err = anyhow::anyhow!(
                        "model stream event exceeded {} MiB buffer limit",
                        MAX_SSE_BUFFER_BYTES / (1024 * 1024)
                    );
                    break 'attempt Err((err, None));
                }
                buffer.extend_from_slice(&bytes);
                let mut consumed = 0usize;
                let progress_before = stream_progress_fingerprint(&reply, &calls);
                // Start scanning just before the newly appended bytes so incomplete large events
                // aren't rescanned from byte 0 on every chunk (`\r\n\r\n` is 4 bytes, so back up 3).
                let mut scan_from = prev_len.saturating_sub(3);
                while let Some((rel_start, rel_end)) = find_sse_event_end(&buffer[scan_from..]) {
                    let start = scan_from + rel_start;
                    let end = scan_from + rel_end;
                    let event = &buffer[consumed..start];
                    if !saw_sse_event {
                        if has_sse_field_line(event) {
                            saw_sse_event = true;
                            raw_non_sse.clear();
                        } else {
                            capture_non_sse_skipping_comments(
                                &mut raw_non_sse,
                                &buffer[consumed..end],
                                MAX_NON_SSE_CAPTURE,
                            );
                        }
                    }
                    let parse_res = match wire {
                        WireProtocol::OpenAiCompletions => {
                            crate::engine::sse::consume_sse_event_with_state(
                                event,
                                &mut reply,
                                &mut calls,
                                &mut openai_state,
                            )
                        }
                        WireProtocol::AnthropicMessages => consume_anthropic_sse(
                            event,
                            &mut reply,
                            &mut calls,
                            &mut anthropic_state,
                        ),
                        WireProtocol::OpenAiResponses => consume_responses_sse(
                            event,
                            &mut reply,
                            &mut calls,
                            &mut responses_state,
                        ),
                        WireProtocol::GoogleGenAi => consume_gemini_sse(event, &mut reply, &mut calls),
                    };
                    if let Err(err) = parse_res {
                        let retry_reason = is_transient_stream_error_message(&err.to_string())
                            .then(|| "transient stream error".to_string());
                        break 'attempt Err((err, retry_reason));
                    }
                    let is_terminal = match wire {
                        WireProtocol::AnthropicMessages => {
                            anthropic_state.saw_terminal || is_terminal_sse_header(wire, event)
                        }
                        WireProtocol::OpenAiResponses => {
                            responses_state.saw_terminal || is_terminal_sse_header(wire, event)
                        }
                        WireProtocol::OpenAiCompletions | WireProtocol::GoogleGenAi => {
                            is_terminal_sse_header(wire, event)
                        }
                    };
                    consumed = end;
                    scan_from = end;
                    if let Some(abort) =
                        repetition_guard.check_with_calls(&reply.content, &reply.reasoning, &calls)
                    {
                        apply_repetition_abort(&mut reply, &mut calls, abort);
                        if emit_delta_force(
                            &mut on_delta,
                            &reply.content,
                            &reply.reasoning,
                            &mut last_emitted_content_len,
                            &mut last_emitted_reasoning_len,
                        ) {
                            emitted_delta = true;
                        }
                        break 'stream_loop;
                    }
                    if is_terminal {
                        if emit_delta_if_changed(
                            &mut on_delta,
                            &reply.content,
                            &reply.reasoning,
                            &mut last_emitted_content_len,
                            &mut last_emitted_reasoning_len,
                        ) {
                            emitted_delta = true;
                        }
                        saw_terminal = true;
                        buffer.drain(..consumed);
                        break 'stream_loop;
                    }
                }
                if consumed > 0 {
                    buffer.drain(..consumed);
                }
                if stream_progress_fingerprint(&reply, &calls) != progress_before {
                    last_progress_at = Instant::now();
                }
                if last.elapsed() >= delta_every
                    && emit_delta_if_changed(
                        &mut on_delta,
                        &reply.content,
                        &reply.reasoning,
                        &mut last_emitted_content_len,
                        &mut last_emitted_reasoning_len,
                    )
                {
                    emitted_delta = true;
                    last = Instant::now();
                }
            }
            if !saw_terminal && !reply.is_repetition_aborted() && !buffer.is_empty() {
                if !saw_sse_event {
                    if has_sse_field_line(&buffer) {
                        saw_sse_event = true;
                        raw_non_sse.clear();
                    } else {
                        capture_non_sse_skipping_comments(
                            &mut raw_non_sse,
                            &buffer,
                            MAX_NON_SSE_CAPTURE,
                        );
                    }
                }
                let parse_res = match wire {
                    WireProtocol::OpenAiCompletions => {
                        crate::engine::sse::consume_sse_event_with_state(
                            &buffer,
                            &mut reply,
                            &mut calls,
                            &mut openai_state,
                        )
                    }
                    WireProtocol::AnthropicMessages => consume_anthropic_sse(
                        &buffer,
                        &mut reply,
                        &mut calls,
                        &mut anthropic_state,
                    ),
                    WireProtocol::OpenAiResponses => consume_responses_sse(
                        &buffer,
                        &mut reply,
                        &mut calls,
                        &mut responses_state,
                    ),
                    WireProtocol::GoogleGenAi => consume_gemini_sse(&buffer, &mut reply, &mut calls),
                };
                if let Err(err) = parse_res {
                    let retry_reason = is_transient_stream_error_message(&err.to_string())
                        .then(|| "transient stream error".to_string());
                    break 'attempt Err((err, retry_reason));
                }
                let is_terminal = match wire {
                    WireProtocol::AnthropicMessages => {
                        anthropic_state.saw_terminal || is_terminal_sse_header(wire, &buffer)
                    }
                    WireProtocol::OpenAiResponses => {
                        responses_state.saw_terminal || is_terminal_sse_header(wire, &buffer)
                    }
                    WireProtocol::OpenAiCompletions | WireProtocol::GoogleGenAi => {
                        is_terminal_sse_header(wire, &buffer)
                    }
                };
                if is_terminal {
                    saw_terminal = true;
                }
                if let Some(abort) =
                    repetition_guard.check_with_calls(&reply.content, &reply.reasoning, &calls)
                {
                    apply_repetition_abort(&mut reply, &mut calls, abort);
                    if emit_delta_force(
                        &mut on_delta,
                        &reply.content,
                        &reply.reasoning,
                        &mut last_emitted_content_len,
                        &mut last_emitted_reasoning_len,
                    ) {
                        emitted_delta = true;
                    }
                }
            }
            // Surface HTTP 200 non-SSE JSON error bodies (e.g. gateways returning `{"error": ...}`
            // or `{"error": ...}\n\n` without `data:`/`event:` prefixes) instead of silently
            // succeeding with an empty reply; retry transient gateway/upstream errors cleanly.
            if !saw_sse_event
                && reply.content.is_empty()
                && reply.reasoning.is_empty()
                && calls.is_empty()
                && !raw_non_sse.is_empty()
                && let Ok(val) = serde_json::from_slice::<Value>(&raw_non_sse)
                && let Some(err) = extract_json_error(&val)
            {
                let msg = err["message"]
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| err.to_string());
                let full_text = err.to_string();
                let retry_reason = (is_transient_stream_error_message(&msg)
                    || is_transient_stream_error_message(&full_text))
                .then(|| "transient HTTP 200 error response".to_string());
                break 'attempt Err((anyhow::anyhow!("the model server said: {msg}"), retry_reason));
            }
            if !saw_terminal
                && reply.stop_reason.is_none()
                && reply.content.is_empty()
                && reply.reasoning.is_empty()
                && calls.is_empty()
                && reply.refusal.is_empty()
            {
                break 'attempt Err((
                    anyhow::anyhow!("model stream closed before producing a response"),
                    Some("empty stream closed before completion".to_string()),
                ));
            }
            // If an upstream proxy or server cleanly closes an SSE stream mid-tool-call without
            // sending a terminal sentinel (`[DONE]` / `message_stop` / `response.completed`) or a
            // `finish_reason`/`stop_reason`, treat incomplete/unparseable tool call arguments as a
            // retryable premature stream close rather than synthesizing closing JSON and executing
            // a truncated tool call.
            if !saw_terminal
                && reply.stop_reason.is_none()
                && !reply.is_repetition_aborted()
                && calls
                    .iter()
                    .any(|c| !(c.id.is_empty() && c.name.is_empty() && c.arguments.is_empty()))
                && calls.iter().any(|c| {
                    !(c.id.is_empty() && c.name.is_empty() && c.arguments.is_empty())
                        && (c.name.is_empty()
                            || c.arguments.trim().is_empty()
                            || !is_valid_json_object(&c.arguments))
                })
            {
                break 'attempt Err((
                    anyhow::anyhow!("model stream closed before completing tool call"),
                    Some("stream closed mid-tool-call".to_string()),
                ));
            }
            // Anthropic Messages (`message_stop`) and OpenAI Responses (`response.completed` /
            // `response.incomplete`) always send a mandatory terminal SSE frame on normal
            // completion. If a proxy or upstream server cleanly drops the connection mid-text
            // without a terminal frame or `stop_reason`, treat it as a retryable premature EOF
            // instead of silently committing a half-sentence as a finished reply.
            if matches!(
                wire,
                WireProtocol::AnthropicMessages | WireProtocol::OpenAiResponses
            ) && !saw_terminal
                && reply.stop_reason.is_none()
                && !reply.is_repetition_aborted()
            {
                break 'attempt Err((
                    anyhow::anyhow!("model stream closed before terminal completion event"),
                    Some("stream closed mid-response".to_string()),
                ));
            }
            Ok(())
        };

        match stream_outcome {
            Ok(()) => break (reply, calls, saw_terminal),
            Err((err, Some(reason))) => {
                let Some(retry_num) =
                    consume_retry_budget(&mut remaining_retries, options.max_retries)
                else {
                    return Err(err);
                };
                let delay = retry_backoff(options.base_backoff, retry_num);
                if emitted_delta && let Some(cb) = on_delta.as_deref_mut() {
                    cb("", "");
                }
                if let Some(cb) = on_retry.as_deref_mut() {
                    cb(retry_num, options.max_retries, delay, &reason);
                }
                tokio::time::sleep(delay).await;
            }
            Err((err, None)) => return Err(err),
        }
    };
    if reply.is_repetition_aborted() {
        // Normalize any partial `<think>` tag in the preserved prefix, keep `calls` empty.
        crate::engine::sse::normalize_inline_thinking(&mut reply);
        if (reply.cut_mid_thought
            || (reply.content.trim().is_empty() && !reply.reasoning.trim().is_empty()))
            && let Some(abort) = reply.repetition_abort.as_mut()
            && abort.channel == RepetitionChannel::Content
        {
            abort.channel = RepetitionChannel::Reasoning;
        }
        return Ok(reply);
    }

    if reply.is_refusal()
        && let Some(dir) = resolve_wire_error_dump_dir()
    {
        let req_url = resolve_request_url(endpoint, wire, true);
        let _ = write_wire_diagnostic_dump_async(
            dir,
            "refusal".to_string(),
            wire,
            endpoint.model.clone(),
            req_url,
            Some(200),
            None,
            (!reply.refusal.trim().is_empty()).then(|| reply.refusal.clone()),
            (!reply.content.trim().is_empty()).then(|| reply.content.clone()),
            body.clone(),
        )
        .await;
    }

    // Separate inline `<think>...</think>` blocks (and detect unclosed `<think>` cut mid-thought)
    // before extracting fallback text `<tool_call>` blocks so thoughts never trigger tool calls.
    crate::engine::sse::normalize_inline_thinking(&mut reply);

    let preserve_final_call =
        reply.is_truncated() || (!saw_terminal && reply.stop_reason.is_none());
    // Drop unnamed placeholder slots BEFORE computing `last_call_idx` and deduplicate call IDs.
    calls.retain(|c| !c.name.is_empty());
    let last_call_idx = calls.len().saturating_sub(1);
    let mut seen_ids = std::collections::HashSet::with_capacity(calls.len());
    for (i, call) in calls.iter_mut().enumerate() {
        if call.id.is_empty() || !seen_ids.insert(call.id.clone()) {
            call.id = next_synthetic_call_id("call");
            seen_ids.insert(call.id.clone());
        }
        if call.arguments.trim().is_empty() {
            // If the stream hit the output/context limit or closed without a terminal frame right
            // after starting the final tool call before any arguments arrived, keep it empty so
            // `run_turn` emits a truncation error instead of running the tool with `{}`.
            if !(preserve_final_call && i == last_call_idx) {
                call.arguments = "{}".to_string();
            }
        } else if !(preserve_final_call && i == last_call_idx) {
            // Do not synthesize closing braces onto a truncated/incomplete final tool call; leave
            // invalid JSON intact so `is_truncated_tool_call` asks the model to retry cleanly.
            let schema = find_tool_parameters_schema(tools, &call.name);
            call.arguments = repair_tool_arguments_with_schema(&call.arguments, schema);
        } else if let Some(schema) = find_tool_parameters_schema(tools, &call.name)
            && let Ok(mut parsed) = serde_json::from_str::<Value>(call.arguments.trim())
            && parsed.is_object()
            && coerce_value_with_schema(&mut parsed, schema)
        {
            // The final tool call's JSON object closed cleanly before `max_tokens` hit; still
            // apply schema coercion without performing structural delimiter repair.
            call.arguments = parsed.to_string();
        }
    }
    reply.calls = calls;

    // Fallback for local models that occasionally emit `<tool_call>{...}</tool_call>`,
    // Qwen3 XML `<function=...>`, or Mistral `[TOOL_CALLS]` in text when server-side
    // tool-call parsing slips.
    if reply.calls.is_empty()
        && !disable_tool_calls
        && !tools.is_empty()
        && (reply.content.contains("<tool_call>")
            || reply.content.contains("<function=")
            || reply.content.contains("[TOOL_CALLS]")
            || reply.content.contains("<|content_invoke_tool_json|>"))
    {
        let (cleaned, extracted) =
            repair::extract_text_tool_calls_with_truncation(&reply.content, tools, !preserve_final_call);
        if !extracted.is_empty() {
            reply.content = cleaned;
            reply.calls = extracted;
        }
    }
    Ok(reply)
}

/// Applies endpoint-specific overrides to a non-streaming `complete_text` request body (local
/// thinking/cache flags vs. stripping `"reasoning_effort": "none"` on third-party cloud gateways).
pub(crate) fn finalize_text_request_body(
    wire: WireProtocol,
    endpoint: &ModelEndpoint,
    body: &mut Value,
) {
    if wire == WireProtocol::OpenAiCompletions {
        if is_local_url(&endpoint.completions_url) {
            // Avoid evicting a cached conversation KV slot on one-shot compaction/commit/PR requests.
            if local_cache_support(&endpoint.completions_url) != LocalCacheSupport::None {
                body["cache_prompt"] = json!(false);
            }
            // Keep local thinking models snappy and prevent thinking tokens from exhausting short
            // `max_tokens` budgets (e.g. 1024-token compaction summaries, commit/PR drafts, skills).
            body["reasoning_effort"] = json!("none");
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        } else if let Some(obj) = body.as_object_mut()
            && obj.get("reasoning_effort").and_then(Value::as_str) == Some("none")
            && !(is_openai_api_url(&endpoint.completions_url)
                && supports_openai_none_effort(&endpoint.model))
        {
            // Cloud non-reasoning / third-party OpenAI-compatible gateways often reject
            // `"reasoning_effort": "none"` with HTTP 400.
            obj.remove("reasoning_effort");
        }
    }
    apply_extra_body_overrides(body, endpoint);
}

/// Runs a non-streaming, tool-free text completion (used by compaction, commit/PR drafting, skills).
pub async fn complete_text(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    temperature: Option<f32>,
) -> anyhow::Result<String> {
    let wire = endpoint.wire_protocol();
    let mut body = build_text_request_with_effort(
        wire,
        &endpoint.model,
        system_prompt,
        user_prompt,
        max_tokens,
        temperature,
        endpoint.reasoning_effort,
    );
    finalize_text_request_body(wire, endpoint, &mut body);
    let opts = StreamOptions::for_endpoint(endpoint);
    let payload = execute_json_completion_with_retry(client, endpoint, wire, &mut body, opts).await?;
    Ok(extract_text_response(wire, &payload))
}

/// Runs a non-streaming JSON completion with full retry support across HTTP headers, bounded
/// response body reading (32 MiB cap + `idle_timeout`), and transient HTTP 200 JSON error bodies.
async fn execute_json_completion_with_retry(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    body: &mut Value,
    opts: StreamOptions,
) -> anyhow::Result<Value> {
    const MAX_JSON_COMPLETION_BYTES: usize = 32 * 1024 * 1024;
    let mut remaining_retries = opts.max_retries;
    loop {
        let response = send_request_with_retry_budget(
            client,
            endpoint,
            wire,
            body,
            false,
            opts,
            &mut remaining_retries,
            None,
        )
        .await?;

        let read_res: Result<Vec<u8>, (anyhow::Error, bool)> = async {
            let mut buf = Vec::new();
            let mut stream = response.bytes_stream();
            let mut last_progress_at = Instant::now();
            loop {
                let wait_budget = if opts.idle_timeout.is_zero() {
                    Duration::ZERO
                } else {
                    match opts.idle_timeout.checked_sub(last_progress_at.elapsed()) {
                        Some(rem) if !rem.is_zero() => rem,
                        _ => {
                            return Err((
                                anyhow::anyhow!(
                                    "timed out reading completion response after {}s ({STREAM_TIMEOUT_HINT})",
                                    opts.idle_timeout.as_secs().max(1)
                                ),
                                true,
                            ));
                        }
                    }
                };
                let next = match with_optional_timeout(wait_budget, stream.next()).await {
                    Ok(item) => item,
                    Err(_) => {
                        return Err((
                            anyhow::anyhow!(
                                "timed out reading completion response after {}s ({STREAM_TIMEOUT_HINT})",
                                opts.idle_timeout.as_secs().max(1)
                            ),
                            true,
                        ));
                    }
                };
                let Some(chunk) = next else {
                    break;
                };
                let bytes = match chunk.context("completion response was cut off") {
                    Ok(b) => b,
                    Err(e) => return Err((e, true)),
                };
                if buf.len().saturating_add(bytes.len()) > MAX_JSON_COMPLETION_BYTES {
                    return Err((
                        anyhow::anyhow!(
                            "completion response exceeded {} MiB limit",
                            MAX_JSON_COMPLETION_BYTES / (1024 * 1024)
                        ),
                        false,
                    ));
                }
                if bytes.iter().any(|b| !b.is_ascii_whitespace()) {
                    last_progress_at = Instant::now();
                }
                buf.extend_from_slice(&bytes);
            }
            Ok(buf)
        }
        .await;

        let raw_bytes = match read_res {
            Ok(bytes) => bytes,
            Err((err, true)) => {
                let Some(retry_num) =
                    consume_retry_budget(&mut remaining_retries, opts.max_retries)
                else {
                    return Err(err);
                };
                tokio::time::sleep(retry_backoff(opts.base_backoff, retry_num)).await;
                continue;
            }
            Err((err, false)) => return Err(err),
        };

        let payload: Value = match serde_json::from_slice(&raw_bytes) {
            Ok(v) => v,
            Err(e) => {
                if (raw_bytes.is_empty() || e.is_eof())
                    && let Some(retry_num) =
                        consume_retry_budget(&mut remaining_retries, opts.max_retries)
                {
                    tokio::time::sleep(retry_backoff(opts.base_backoff, retry_num)).await;
                    continue;
                }
                return Err(anyhow::Error::new(e).context("invalid JSON response from model"));
            }
        };
        if let Some(err) = extract_json_error(&payload) {
            let msg = format_structured_json_error(err);
            let full_text = err.to_string();
            if (is_transient_stream_error_message(&msg)
                || is_transient_stream_error_message(&full_text))
                && let Some(retry_num) =
                    consume_retry_budget(&mut remaining_retries, opts.max_retries)
            {
                tokio::time::sleep(retry_backoff(opts.base_backoff, retry_num)).await;
                continue;
            }
            anyhow::bail!("the model server said: {msg}");
        }
        return Ok(payload);
    }
}

pub(crate) fn is_gemini_thinking_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("2.5")
        || lower.contains("gemini-3")
        || lower.contains("gemini-4")
        || lower.contains("thinking")
}

pub(crate) fn is_openai_reasoning_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(lower.as_str());
    base.starts_with("gpt-5")
        || base.starts_with("gpt-6")
        || base == "o1"
        || base.starts_with("o1-")
        || base == "o3"
        || base.starts_with("o3-")
        || base == "o4"
        || base.starts_with("o4-")
}

/// Returns `true` when an OpenAI reasoning model accepts `reasoning.effort = "none"` /
/// `reasoning_effort = "none"` to disable thinking.
///
/// `o1`/`o3`/`o4` and active-reasoning-only models such as `gpt-6.3-astra` reject `"none"` with
/// HTTP 400, whereas `gpt-5*` and earlier `gpt-6` / `gpt-6.1` / `gpt-6.2` accept `"none"`.
pub(crate) fn supports_openai_none_effort(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(lower.as_str());
    if base.starts_with("gpt-6.3") || base.contains("astra") {
        return false;
    }
    base.starts_with("gpt-5") || base.starts_with("gpt-6")
}

/// Returns `true` when an OpenAI reasoning model accepts `reasoning.effort = "xhigh"`.
/// `o1`/`o3`/`o4` and early `gpt-5` / `gpt-5.1` models only accept `low|medium|high` and return
/// HTTP 400 on `"xhigh"`, whereas `gpt-5.2`+, `gpt-6`+, and `codex-max` accept `"xhigh"`.
pub(crate) fn supports_openai_xhigh_effort(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(lower.as_str());
    base.contains("codex-max")
        || base.starts_with("gpt-6")
        || base
            .strip_prefix("gpt-5.")
            .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|minor| minor.parse::<u32>().ok())
            .is_some_and(|minor| minor >= 2)
}

/// Builds a non-streaming text completion payload that preserves the conversation's exact
/// `system_prompt`, `tools`, and message prefix (with tool calling disabled via `tool_choice: none`)
/// so prompt-caching cloud APIs and local `llama-server` KV caches hit on the warm prefix during
/// compaction.
pub fn build_cached_prefix_text_request(
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    max_tokens: u32,
    cache_hint: Option<&CacheHint>,
) -> Value {
    let is_openai_reasoning = is_openai_reasoning_model(&endpoint.model);
    let mut body = match wire {
        WireProtocol::OpenAiCompletions => {
            let local_endpoint = is_local_url(&endpoint.completions_url);
            let mut body = build_stream_request_for_window_with_summary(
                wire,
                &endpoint.model,
                system_prompt,
                messages,
                tools,
                ReasoningEffort::Auto,
                ReasoningSummary::Auto,
                None,
            );
            if let Some(obj) = body.as_object_mut() {
                obj.insert("stream".into(), json!(false));
                obj.remove("stream_options");
                if is_openai_reasoning {
                    obj.insert("max_completion_tokens".into(), json!(max_tokens.saturating_add(1_024)));
                    if !local_endpoint {
                        obj.insert("reasoning_effort".into(), json!("low"));
                    }
                } else if (local_endpoint || is_reasoning_content_required_model(&endpoint.model))
                    && endpoint.reasoning_effort != ReasoningEffort::Off
                {
                    // Grant thinking headroom on local and cloud OpenAI-compatible thinking models
                    // (Qwen3/Qwen4, DeepSeek-Reasoner, Kimi-K2-Thinking, GLM-4.7/5) when thinking
                    // stays enabled so reasoning tokens don't exhaust `max_tokens`.
                    obj.insert("max_tokens".into(), json!(max_tokens.saturating_add(1_024)));
                } else {
                    obj.insert("max_tokens".into(), json!(max_tokens));
                }
                if !tools.is_empty() {
                    obj.insert("tool_choice".into(), json!("none"));
                }
            }
            if requires_reasoning_content_in_tool_turns(&endpoint.completions_url, &endpoint.model) {
                fill_missing_reasoning_content_in_body(&mut body, true);
            }
            apply_cache_hints(&mut body, endpoint, wire, cache_hint);
            // Match the active turn's local thinking template so `id_slot: 0` keeps a valid KV
            // prefix cache (toggling `enable_thinking` mutates token 0 on Qwen/DeepSeek templates).
            if local_endpoint {
                match endpoint.reasoning_effort {
                    ReasoningEffort::Auto => {}
                    ReasoningEffort::Off => {
                        body["reasoning_effort"] = json!("none");
                        body["chat_template_kwargs"] = json!({ "enable_thinking": false });
                    }
                    ReasoningEffort::Low
                    | ReasoningEffort::Medium
                    | ReasoningEffort::High
                    | ReasoningEffort::XHigh => {
                        body["reasoning_effort"] = json!(endpoint.reasoning_effort.config_value());
                        body["chat_template_kwargs"] = json!({ "enable_thinking": true });
                    }
                }
            }
            body
        }
        WireProtocol::AnthropicMessages => {
            // Preserve the active turn's `thinking` toggle so Anthropic's ephemeral prompt cache
            // stays warm, while capping `budget_tokens` to the minimum (1,024) so compaction never
            // inflates `max_tokens` to 21k+ right when context is near full.
            let mut body = build_anthropic_request_with_effort(
                &endpoint.model,
                system_prompt,
                messages,
                tools,
                false,
                max_tokens,
                endpoint.reasoning_effort,
            );
            if body.get("thinking").is_some() {
                body["thinking"] = json!({
                    "type": "enabled",
                    "budget_tokens": 1_024,
                });
                body["max_tokens"] = json!(max_tokens.saturating_add(1_024).max(1_536));
            }
            if !tools.is_empty() {
                body["tool_choice"] = json!({ "type": "none" });
            }
            body
        }
        WireProtocol::OpenAiResponses => {
            let effective_max = if is_openai_reasoning {
                max_tokens.saturating_add(1_024)
            } else {
                max_tokens
            };
            let mut body = build_responses_request(
                &endpoint.model,
                system_prompt,
                messages,
                tools,
                false,
                Some(effective_max),
            );
            if is_openai_reasoning {
                body["reasoning"] = json!({ "effort": "low" });
            }
            if !tools.is_empty() {
                body["tool_choice"] = json!("none");
            }
            apply_cache_hints(&mut body, endpoint, wire, cache_hint);
            body
        }
        WireProtocol::GoogleGenAi => {
            let thinking_active = is_gemini_thinking_model(&endpoint.model)
                && (endpoint.reasoning_effort != ReasoningEffort::Off
                    || gemini::is_always_thinking_gemini_model(&endpoint.model));
            let effective_max = if thinking_active {
                max_tokens.saturating_add(1_024)
            } else {
                max_tokens
            };
            let mut body = build_gemini_request_for_model_and_window(
                &endpoint.model,
                system_prompt,
                messages,
                tools,
                Some(effective_max),
                None,
                endpoint.reasoning_effort,
                None,
            );
            if let Some(budget) = body
                .pointer_mut("/generationConfig/thinkingConfig/thinkingBudget")
                && budget.as_u64().is_some_and(|b| b > 1_024)
            {
                *budget = json!(1_024);
            }
            if !tools.is_empty() {
                body["toolConfig"] = json!({
                    "functionCallingConfig": { "mode": "NONE" }
                });
            }
            body
        }
    };
    apply_extra_body_overrides(&mut body, endpoint);
    body
}

/// Executes a non-streaming text completion reusing an existing conversation's warm KV/prompt cache
/// prefix (`system_prompt + tools + messages`, with tool calling disabled).
#[allow(clippy::too_many_arguments)]
pub async fn complete_cached_prefix_text(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    max_tokens: u32,
    cache_hint: Option<&CacheHint>,
) -> anyhow::Result<String> {
    let wire = endpoint.wire_protocol();
    let mut body = build_cached_prefix_text_request(
        endpoint,
        wire,
        system_prompt,
        messages,
        tools,
        max_tokens,
        cache_hint,
    );
    let opts = StreamOptions::for_endpoint(endpoint);
    let payload = execute_json_completion_with_retry(client, endpoint, wire, &mut body, opts).await?;
    Ok(extract_text_response(wire, &payload))
}

/// Resolves the concrete POST URL for `endpoint` and `wire`.
///
/// For [`WireProtocol::GoogleGenAi`], appends `/models/{model}:streamGenerateContent?alt=sse`
/// (or `:generateContent` for non-streaming text calls) unless `endpoint.completions_url`
/// already specifies a concrete Gemini action URL.
pub fn resolve_request_url(endpoint: &ModelEndpoint, wire: WireProtocol, streaming: bool) -> String {
    if wire != WireProtocol::GoogleGenAi {
        return endpoint.completions_url.clone();
    }
    let raw = endpoint.completions_url.trim().trim_end_matches('/');
    let (path_part, query_part) = match raw.split_once('?') {
        Some((p, q)) => (p.trim_end_matches('/'), Some(q)),
        None => (raw, None),
    };
    let lower_path = path_part.to_ascii_lowercase();
    let append_query = |base: String, extra_alt_sse: bool| -> String {
        let mut params: Vec<&str> = query_part
            .into_iter()
            .flat_map(|q| q.split('&'))
            .filter(|kv| !kv.is_empty())
            .filter(|kv| extra_alt_sse || !kv.eq_ignore_ascii_case("alt=sse"))
            .collect();
        if extra_alt_sse && !params.iter().any(|kv| kv.eq_ignore_ascii_case("alt=sse")) {
            params.push("alt=sse");
        }
        if params.is_empty() {
            base
        } else {
            format!("{base}?{}", params.join("&"))
        }
    };
    if lower_path.ends_with(":streamgeneratecontent") || lower_path.ends_with(":generatecontent") {
        if streaming {
            let base = if lower_path.ends_with(":streamgeneratecontent") {
                path_part.to_string()
            } else {
                let prefix = &path_part[..path_part.len() - ":generateContent".len()];
                format!("{prefix}:streamGenerateContent")
            };
            append_query(base, true)
        } else {
            let base = if lower_path.ends_with(":generatecontent") {
                path_part.to_string()
            } else {
                let prefix = &path_part[..path_part.len() - ":streamGenerateContent".len()];
                format!("{prefix}:generateContent")
            };
            append_query(base, false)
        }
    } else {
        let model = endpoint
            .model
            .trim()
            .strip_prefix("models/")
            .unwrap_or(endpoint.model.trim());
        if streaming {
            append_query(format!("{path_part}/models/{model}:streamGenerateContent"), true)
        } else {
            append_query(format!("{path_part}/models/{model}:generateContent"), false)
        }
    }
}

async fn send_request_with_retry<'a, 'b>(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    body: &Value,
    streaming: bool,
    options: StreamOptions,
    on_retry: Option<BorrowedRetryCallback<'a, 'b>>,
) -> anyhow::Result<reqwest::Response> {
    let mut remaining_retries = options.max_retries;
    let mut body_owned = body.clone();
    send_request_with_retry_budget(
        client,
        endpoint,
        wire,
        &mut body_owned,
        streaming,
        options,
        &mut remaining_retries,
        on_retry,
    )
    .await
}

const OPENROUTER_REFERER: &str = "https://github.com/aagedal/entropy";
const OPENROUTER_TITLE: &str = "Entropy";

pub(crate) fn is_reserved_transport_header(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "host"
            | "content-length"
            | "transfer-encoding"
            | "connection"
            | "keep-alive"
            | "proxy-connection"
            | "te"
            | "trailer"
            | "upgrade"
    )
}

/// Applies provider-appropriate authentication headers, default gateway attribution headers
/// (e.g. OpenRouter `HTTP-Referer`/`X-Title`), and user-configured custom HTTP headers onto an
/// outgoing model API or `/models` discovery request.
///
/// Reserved hop-by-hop transport headers and invalid HTTP header names/values are skipped.
/// Credentials and auth-looking custom header values are marked sensitive in `reqwest`.
pub(crate) fn apply_request_auth_and_headers(
    req: reqwest::RequestBuilder,
    url: &str,
    api_key: &str,
    wire: Option<WireProtocol>,
    custom_headers: &BTreeMap<String, String>,
) -> reqwest::RequestBuilder {
    let mut headers = reqwest::header::HeaderMap::new();
    let key = api_key.trim();
    let mut sensitive_key = (!key.is_empty())
        .then(|| reqwest::header::HeaderValue::from_str(key).ok())
        .flatten();
    if let Some(ref mut v) = sensitive_key {
        v.set_sensitive(true);
    }

    let effective_wire = wire.or_else(|| {
        if crate::models::is_native_gemini_url(url) {
            Some(WireProtocol::GoogleGenAi)
        } else if crate::models::is_anthropic_api_url(url) {
            Some(WireProtocol::AnthropicMessages)
        } else {
            None
        }
    });

    match effective_wire {
        Some(WireProtocol::AnthropicMessages) => {
            if wire == Some(WireProtocol::AnthropicMessages) || !key.is_empty() {
                headers.insert(
                    reqwest::header::HeaderName::from_static("anthropic-version"),
                    reqwest::header::HeaderValue::from_static(ANTHROPIC_VERSION),
                );
            }
            if let Some(v) = sensitive_key {
                headers.insert(reqwest::header::HeaderName::from_static("x-api-key"), v);
            }
        }
        Some(WireProtocol::GoogleGenAi) => {
            if let Some(v) = sensitive_key {
                headers.insert(reqwest::header::HeaderName::from_static("x-goog-api-key"), v);
            }
        }
        Some(WireProtocol::OpenAiCompletions | WireProtocol::OpenAiResponses) | None => {
            if !key.is_empty() {
                if crate::models::is_azure_openai_url(url) {
                    if let Some(v) = sensitive_key {
                        headers.insert(reqwest::header::HeaderName::from_static("api-key"), v);
                    }
                } else if let Ok(mut bearer) =
                    reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
                {
                    bearer.set_sensitive(true);
                    headers.insert(reqwest::header::AUTHORIZATION, bearer);
                }
            }
        }
    }

    if crate::models::is_openrouter_url(url) {
        headers.insert(
            reqwest::header::HeaderName::from_static("http-referer"),
            reqwest::header::HeaderValue::from_static(OPENROUTER_REFERER),
        );
        headers.insert(
            reqwest::header::HeaderName::from_static("x-title"),
            reqwest::header::HeaderValue::from_static(OPENROUTER_TITLE),
        );
    }

    for (raw_name, raw_val) in custom_headers {
        let name = raw_name.trim();
        let val = raw_val.trim();
        if name.is_empty() || val.is_empty() || is_reserved_transport_header(name) {
            continue;
        }
        let Ok(header_name) = reqwest::header::HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        let Ok(mut header_val) = reqwest::header::HeaderValue::from_str(val) else {
            continue;
        };
        if crate::secrets::is_auth_header_name(name) {
            header_val.set_sensitive(true);
        }
        headers.insert(header_name, header_val);
    }
    req.headers(headers)
}

#[allow(clippy::too_many_arguments)]
async fn send_request_with_retry_budget<'a, 'b>(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    body: &mut Value,
    streaming: bool,
    options: StreamOptions,
    remaining_retries: &mut usize,
    mut on_retry: Option<BorrowedRetryCallback<'a, 'b>>,
) -> anyhow::Result<reqwest::Response> {
    const MAX_TOKENS_CLAMP_ATTEMPTS: u8 = 5;
    let url = resolve_request_url(endpoint, wire, streaming);
    let mut outgoing: Cow<'_, Value> = Cow::Borrowed(body);
    let mut pending_downgrade: Option<LocalCacheSupport> = None;
    let mut pending_single_slot = false;
    let mut pending_mark_stream_options_unsupported = false;
    let mut images_stripped = false;
    let mut pending_mark_text_only = false;
    let mut max_tokens_clamp_attempts = 0u8;
    let mut reasoning_content_filled = false;
    if is_endpoint_text_only(&endpoint.completions_url, &endpoint.model)
        && body_has_images(wire, outgoing.as_ref())
        && strip_images_from_body(wire, outgoing.to_mut())
    {
        images_stripped = true;
    }
    loop {
        let req = apply_request_auth_and_headers(
            client.post(&url).json(outgoing.as_ref()),
            &url,
            &endpoint.api_key,
            Some(wire),
            &endpoint.request_overrides.headers,
        );
        match with_optional_timeout(options.idle_timeout, req.send()).await {
            Ok(Ok(response)) if response.status().is_success() => {
                if let Some(rl) = parse_rate_limit_headers(response.headers()) {
                    record_endpoint_rate_limit(&endpoint.completions_url, rl);
                }
                // Persist any HTTP 400/422 payload repairs into `body` so subsequent mid-stream
                // retries don't repeat the same rejected payload and 400/422 round-trips.
                if let Cow::Owned(repaired) = outgoing {
                    *body = repaired;
                }
                if let Some(level) = pending_downgrade {
                    set_local_cache_support(&endpoint.completions_url, level);
                    if level == LocalCacheSupport::PromptOnly && pending_single_slot {
                        record_local_total_slots(&endpoint.completions_url, 1);
                    }
                }
                if pending_mark_text_only {
                    mark_endpoint_text_only(&endpoint.completions_url, &endpoint.model);
                }
                if pending_mark_stream_options_unsupported {
                    mark_stream_options_unsupported(&endpoint.completions_url);
                }
                return Ok(response);
            }
            Ok(Ok(response)) => {
                let status = response.status();
                if let Some(rl) = parse_rate_limit_headers(response.headers()) {
                    record_endpoint_rate_limit(&endpoint.completions_url, rl);
                }
                let retry_after_raw_secs = parse_retry_after_raw_secs(response.headers());
                let retry_after = parse_retry_after(response.headers());
                let rate_limit_reset =
                    (status.as_u16() == 429).then(|| format_rate_limit_reset(response.headers())).flatten();
                const MAX_ERROR_BODY_BYTES: usize = 256 * 1024;
                let err_body_timeout = if options.idle_timeout.is_zero() {
                    Duration::from_secs(30)
                } else {
                    options.idle_timeout
                };
                let text = tokio::time::timeout(
                    err_body_timeout,
                    read_bounded_error_text(response, MAX_ERROR_BODY_BYTES),
                )
                .await
                .unwrap_or_default();
                let message = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|v| {
                        extract_json_error(&v)
                            .map(format_structured_json_error)
                            .or_else(|| v["message"].as_str().map(str::to_string))
                    })
                    .unwrap_or(text);
                // Gracefully strip image payloads if a text-only model/server rejects multimodal
                // parts (HTTP 400/422) or an oversized image request hits HTTP 413.
                // Only permanently mark the endpoint text-only when the error indicates the model
                // lacks vision support—not on a single corrupt/invalid image payload.
                if !images_stripped
                    && is_image_unsupported_error(status, &message)
                    && body_has_images(wire, outgoing.as_ref())
                    && strip_images_from_body(wire, outgoing.to_mut())
                {
                    images_stripped = true;
                    if status.as_u16() != 413 && is_model_lacks_vision_error(&message) {
                        pending_mark_text_only = true;
                    }
                    continue;
                }
                // Strict servers (SGLang, vLLM, Anthropic/Gemini proxies) refuse requests whose
                // `input_tokens + max_tokens > context_window` or whose `max_tokens` exceeds a
                // fixed per-model ceiling (e.g. 4096). Allow up to 4 halving/clamping steps
                // (e.g. 16384 -> 8192 -> 4096) before surfacing context overflow to compaction.
                if matches!(status.as_u16(), 400 | 422)
                    && max_tokens_clamp_attempts < MAX_TOKENS_CLAMP_ATTEMPTS
                    && is_max_tokens_window_error(&message)
                    && clamp_reply_limit_in_body(wire, outgoing.to_mut(), &message)
                {
                    max_tokens_clamp_attempts += 1;
                    continue;
                }
                // Gracefully downgrade optional KV-cache / prompt-cache hint fields if a server
                // rejects them (e.g. single-slot `llama-server -np 1` rejecting `id_slot: 1` or
                // strict OpenAI-compatible proxies rejecting unknown fields).
                if matches!(status.as_u16(), 400 | 422) && !is_context_overflow_message(&message) {
                    let lower_msg = message.to_ascii_lowercase();
                    // Strip specifically complained-about optional fields BEFORE downgrading local
                    // KV-cache hints so an unrelated 400 (e.g. rejected `reasoning_content` or
                    // `chat_template_kwargs`) never permanently disables `cache_prompt` / `id_slot`.
                    if wire == WireProtocol::OpenAiCompletions
                        && lower_msg.contains("reasoning_content")
                        && !lower_msg.contains("missing")
                        && !lower_msg.contains("required")
                        && strip_reasoning_content_from_body(outgoing.to_mut())
                    {
                        continue;
                    }
                    // DeepSeek Thinking Mode (and DeepSeek-compatible gateways) require
                    // `reasoning_content` on assistant `tool_calls` messages within the active
                    // turn; if Stage 1 pruning or an interrupted turn omitted it, populate `""`
                    // and retry once automatically.
                    if wire == WireProtocol::OpenAiCompletions
                        && !reasoning_content_filled
                        && lower_msg.contains("reasoning_content")
                        && (lower_msg.contains("missing") || lower_msg.contains("required"))
                        && fill_missing_reasoning_content_in_body(outgoing.to_mut(), false)
                    {
                        reasoning_content_filled = true;
                        continue;
                    }
                    let is_local = is_local_url(&endpoint.completions_url);
                    let strip_chat_template = is_local
                        && outgoing.get("chat_template_kwargs").is_some()
                        && (lower_msg.contains("chat_template_kwargs") || !streaming);
                    let strip_reasoning_effort = outgoing.get("reasoning_effort").is_some()
                        && (lower_msg.contains("reasoning_effort")
                            || (is_local
                                && !streaming
                                && outgoing
                                    .get("reasoning_effort")
                                    .and_then(Value::as_str)
                                    == Some("none")));
                    if wire == WireProtocol::OpenAiCompletions
                        && (strip_chat_template || strip_reasoning_effort)
                    {
                        if let Some(map) = outgoing.to_mut().as_object_mut() {
                            if strip_chat_template {
                                map.remove("chat_template_kwargs");
                            }
                            if strip_reasoning_effort {
                                map.remove("reasoning_effort");
                            }
                        }
                        continue;
                    }
                    // Strict OpenAI-compatible gateways (e.g. Mistral, older Azure versions) reject
                    // `stream_options` with HTTP 400/422 (`extra_forbidden` / `Extra inputs are not permitted`).
                    // Check before generic local KV-cache downgrades so a specific `stream_options`
                    // rejection never permanently disables `cache_prompt` / `id_slot`.
                    if wire == WireProtocol::OpenAiCompletions
                        && outgoing.get("stream_options").is_some()
                        && (lower_msg.contains("stream_options")
                            || (!is_local
                                && (lower_msg.contains("extra_forbidden")
                                    || lower_msg.contains("extra inputs are not permitted"))))
                    {
                        if let Some(map) = outgoing.to_mut().as_object_mut() {
                            map.remove("stream_options");
                        }
                        pending_mark_stream_options_unsupported = true;
                        continue;
                    }
                    if wire == WireProtocol::OpenAiCompletions
                        && is_local_url(&endpoint.completions_url)
                    {
                        let likely_slot_or_field_err = is_likely_slot_or_field_error(&lower_msg);
                        if likely_slot_or_field_err && outgoing.get("id_slot").is_some() {
                            if let Some(map) = outgoing.to_mut().as_object_mut() {
                                map.remove("id_slot");
                            }
                            pending_downgrade = Some(LocalCacheSupport::PromptOnly);
                            pending_single_slot = is_single_slot_rejection_error(&lower_msg);
                            continue;
                        }
                        if likely_slot_or_field_err && outgoing.get("cache_prompt").is_some() {
                            if let Some(map) = outgoing.to_mut().as_object_mut() {
                                map.remove("cache_prompt");
                            }
                            pending_downgrade = Some(LocalCacheSupport::None);
                            pending_single_slot = false;
                            continue;
                        }
                    } else if outgoing.get("prompt_cache_key").is_some()
                        && lower_msg.contains("prompt_cache_key")
                    {
                        if let Some(map) = outgoing.to_mut().as_object_mut() {
                            map.remove("prompt_cache_key");
                        }
                        continue;
                    }
                    // OpenAI Responses: strip `reasoning` / `include` if the selected model rejects
                    // reasoning parameters (e.g. non-reasoning or proxy-aliased models).
                    if wire == WireProtocol::OpenAiResponses
                        && (outgoing.get("reasoning").is_some() || outgoing.get("include").is_some())
                        && (lower_msg.contains("reasoning")
                            || lower_msg.contains("encrypted_content")
                            || lower_msg.contains("unsupported_parameter"))
                    {
                        if let Some(map) = outgoing.to_mut().as_object_mut() {
                            map.remove("reasoning");
                            map.remove("include");
                        }
                        continue;
                    }
                    // Anthropic Messages: strip `thinking` when a non-thinking Claude model rejects it.
                    if wire == WireProtocol::AnthropicMessages
                        && outgoing.get("thinking").is_some()
                        && lower_msg.contains("thinking")
                    {
                        if let Some(map) = outgoing.to_mut().as_object_mut() {
                            map.remove("thinking");
                        }
                        continue;
                    }
                    // Google GenAI: strip `generationConfig.thinkingConfig` when a Gemini model rejects
                    // an explicit thinking budget (e.g. `thinkingBudget: 0` on Pro or non-thinking models).
                    if wire == WireProtocol::GoogleGenAi
                        && outgoing
                            .get("generationConfig")
                            .and_then(|g| g.get("thinkingConfig"))
                            .is_some()
                        && (lower_msg.contains("thinking") || lower_msg.contains("budget"))
                    {
                        if let Some(gen_cfg) = outgoing
                            .to_mut()
                            .get_mut("generationConfig")
                            .and_then(Value::as_object_mut)
                        {
                            gen_cfg.remove("thinkingConfig");
                        }
                        continue;
                    }
                }
                let long_wait_limit = retry_after_raw_secs
                    .is_some_and(|secs| secs > MAX_AUTO_RETRY_AFTER_SECS);
                if is_transient_status(status)
                    && !is_non_retryable_error_message(&message)
                    && !long_wait_limit
                    && let Some(retry_num) =
                        consume_retry_budget(remaining_retries, options.max_retries)
                {
                    let delay =
                        retry_after.unwrap_or_else(|| retry_backoff(options.base_backoff, retry_num));
                    let reason = format!("HTTP {status}");
                    if let Some(cb) = on_retry.as_deref_mut() {
                        cb(retry_num, options.max_retries, delay, &reason);
                    }
                    tokio::time::sleep(delay).await;
                    continue;
                }
                if matches!(status.as_u16(), 400 | 422)
                    && let Some(dir) = resolve_wire_error_dump_dir()
                {
                    let _ = write_wire_diagnostic_dump_async(
                        dir,
                        format!("http-{}", status.as_u16()),
                        wire,
                        endpoint.model.clone(),
                        url.clone(),
                        Some(status.as_u16()),
                        Some(message.clone()),
                        None,
                        None,
                        outgoing.as_ref().clone(),
                    )
                    .await;
                }
                if let Some(reset) = rate_limit_reset {
                    bail!("the model server said {status}: {message} ({reset})");
                }
                if status.as_u16() == 413 && !is_context_overflow_message(&message) {
                    bail!("the model server said {status} (request_too_large): {message}");
                }
                bail!("the model server said {status}: {message}");
            }
            Ok(Err(err)) => {
                let retryable = err.is_connect() || err.is_timeout() || err.is_request();
                if retryable
                    && let Some(retry_num) =
                        consume_retry_budget(remaining_retries, options.max_retries)
                {
                    let delay = retry_backoff(options.base_backoff, retry_num);
                    let reason = if err.is_timeout() {
                        "connection timed out"
                    } else {
                        "connection error"
                    };
                    if let Some(cb) = on_retry.as_deref_mut() {
                        cb(retry_num, options.max_retries, delay, reason);
                    }
                    tokio::time::sleep(delay).await;
                    continue;
                }
                return Err(err.without_url()).context("couldn't reach the model server");
            }
            Err(_elapsed) => {
                if let Some(retry_num) =
                    consume_retry_budget(remaining_retries, options.max_retries)
                {
                    let delay = retry_backoff(options.base_backoff, retry_num);
                    let reason = format!(
                        "request timed out after {}s",
                        options.idle_timeout.as_secs().max(1)
                    );
                    if let Some(cb) = on_retry.as_deref_mut() {
                        cb(retry_num, options.max_retries, delay, &reason);
                    }
                    tokio::time::sleep(delay).await;
                    continue;
                }
                bail!(
                    "the model server timed out waiting for response headers after {}s ({STREAM_TIMEOUT_HINT})",
                    options.idle_timeout.as_secs().max(1)
                );
            }
        }
    }
}

/// Builds a streaming request payload for the selected [`WireProtocol`] with default reasoning effort.
pub fn build_stream_request(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
) -> Value {
    build_stream_request_with_effort(
        wire,
        model,
        system_prompt,
        messages,
        tools,
        ReasoningEffort::Auto,
    )
}

/// Formats a single canonical OpenAI-style tool definition into the exact JSON object sent to the
/// model for `wire` (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, or Google
/// GenAI `functionDeclarations` entry).
pub fn format_tool_for_wire(wire: WireProtocol, tool: &Value) -> Option<Value> {
    match wire {
        WireProtocol::OpenAiCompletions => Some(tool.clone()),
        WireProtocol::OpenAiResponses => responses::format_responses_tool(tool),
        WireProtocol::AnthropicMessages => anthropic::format_anthropic_tool(tool),
        WireProtocol::GoogleGenAi => gemini::format_gemini_tool(tool),
    }
}

/// Formats a list of canonical OpenAI-style tool definitions into the exact `tools` array sent in
/// request bodies for `wire`.
pub fn format_tools_for_wire(wire: WireProtocol, tools: &[Value]) -> Vec<Value> {
    match wire {
        WireProtocol::OpenAiCompletions => tools.to_vec(),
        WireProtocol::OpenAiResponses => tools
            .iter()
            .filter_map(responses::format_responses_tool)
            .collect(),
        WireProtocol::AnthropicMessages => {
            let mut out: Vec<Value> = tools
                .iter()
                .filter_map(anthropic::format_anthropic_tool)
                .collect();
            if let Some(last) = out.last_mut()
                && let Some(obj) = last.as_object_mut()
            {
                obj.insert("cache_control".into(), json!({ "type": "ephemeral" }));
            }
            out
        }
        WireProtocol::GoogleGenAi => {
            let decls: Vec<Value> = tools.iter().filter_map(gemini::format_gemini_tool).collect();
            if decls.is_empty() {
                Vec::new()
            } else {
                vec![json!({ "functionDeclarations": decls })]
            }
        }
    }
}

/// Builds a streaming request payload for the selected [`WireProtocol`] and [`ReasoningEffort`].
pub fn build_stream_request_with_effort(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    reasoning_effort: ReasoningEffort,
) -> Value {
    build_stream_request_for_window(
        wire,
        model,
        system_prompt,
        messages,
        tools,
        reasoning_effort,
        None,
    )
}

/// Window-aware variant of [`build_stream_request_with_effort`] that scales or clamps thinking
/// budgets against `remaining_window` so at least `max(25%, 1,024)` output tokens remain reserved
/// for the final answer / tool call.
pub fn build_stream_request_for_window(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    reasoning_effort: ReasoningEffort,
    remaining_window: Option<u64>,
) -> Value {
    build_stream_request_for_window_with_summary(
        wire,
        model,
        system_prompt,
        messages,
        tools,
        reasoning_effort,
        ReasoningSummary::Auto,
        remaining_window,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_stream_request_for_window_with_summary(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    reasoning_effort: ReasoningEffort,
    reasoning_summary: ReasoningSummary,
    remaining_window: Option<u64>,
) -> Value {
    match wire {
        WireProtocol::OpenAiCompletions => {
            let mut full = Vec::with_capacity(1 + messages.len());
            if !system_prompt.is_empty() {
                full.push(json!({ "role": "system", "content": system_prompt }));
            }
            // OpenAI Chat Completions (and most OpenAI-compatible gateways / local templates)
            // reject `image_url` parts inside `role: "tool"` messages. Keep plain text in `tool`
            // messages and hoist any tool-read images into a follow-up `role: "user"` message
            // right after each contiguous tool-result block.
            let mut pending_tool_images: Vec<Value> = Vec::new();
            for msg in messages {
                let role = msg["role"].as_str().unwrap_or("");
                if role != "tool" && !pending_tool_images.is_empty() {
                    let mut parts = vec![json!({
                        "type": "text",
                        "text": "[Image(s) loaded by the preceding tool call(s)]"
                    })];
                    parts.append(&mut pending_tool_images);
                    push_openai_message(&mut full, json!({ "role": "user", "content": parts }));
                }
                if role == "tool"
                    && let Some(arr) = msg["content"].as_array()
                {
                    let mut text_parts = Vec::new();
                    for item in arr {
                        match item["type"].as_str().unwrap_or("") {
                            "text" | "input_text" => {
                                if let Some(t) = item["text"].as_str() {
                                    text_parts.push(t);
                                }
                            }
                            "image_url" => {
                                pending_tool_images.push(item.clone());
                            }
                            "input_image" => {
                                if let Some(url) = item["image_url"].as_str() {
                                    pending_tool_images.push(json!({
                                        "type": "image_url",
                                        "image_url": { "url": url }
                                    }));
                                } else if item["image_url"].is_object() {
                                    pending_tool_images.push(json!({
                                        "type": "image_url",
                                        "image_url": item["image_url"].clone()
                                    }));
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut flat = msg.clone();
                    flat["content"] = Value::String(text_parts.join("\n"));
                    push_openai_message(&mut full, flat);
                } else {
                    push_openai_message(&mut full, msg.clone());
                }
            }
            if !pending_tool_images.is_empty() {
                let mut parts = vec![json!({
                    "type": "text",
                    "text": "[Image(s) loaded by the preceding tool call(s)]"
                })];
                parts.append(&mut pending_tool_images);
                push_openai_message(&mut full, json!({ "role": "user", "content": parts }));
            }
            let mut body = json!({
                "model": model,
                "messages": full,
                "stream": true,
                "stream_options": { "include_usage": true }
            });
            if !tools.is_empty() {
                body["tools"] = json!(tools);
            }
            // Dynamically temper explicit reasoning effort when the remaining context window
            // leaves barely enough headroom for the final answer / tool call.
            let effective_effort = match (reasoning_effort, remaining_window) {
                (
                    ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::XHigh,
                    Some(rem),
                )
                    if rem < u64::from(MIN_ANSWER_HEADROOM_TOKENS) + 512 =>
                {
                    ReasoningEffort::Off
                }
                (
                    ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::XHigh,
                    Some(rem),
                )
                    if rem < u64::from(MIN_ANSWER_HEADROOM_TOKENS) * 3 =>
                {
                    ReasoningEffort::Low
                }
                (other, _) => other,
            };
            match effective_effort {
                ReasoningEffort::Auto => {}
                ReasoningEffort::Off => {
                    if !is_openai_reasoning_model(model) || supports_openai_none_effort(model) {
                        body["reasoning_effort"] = json!("none");
                    }
                    body["chat_template_kwargs"] = json!({ "enable_thinking": false });
                }
                ReasoningEffort::Low
                | ReasoningEffort::Medium
                | ReasoningEffort::High
                | ReasoningEffort::XHigh => {
                    body["reasoning_effort"] = json!(effective_effort.config_value());
                    body["chat_template_kwargs"] = json!({ "enable_thinking": true });
                }
            }
            if is_reasoning_content_required_model(model) {
                fill_missing_reasoning_content_in_body(&mut body, true);
            }
            body
        }
        WireProtocol::AnthropicMessages => build_anthropic_request_for_window(
            model,
            system_prompt,
            messages,
            tools,
            true,
            ANTHROPIC_DEFAULT_MAX_TOKENS,
            reasoning_effort,
            remaining_window,
        ),
        WireProtocol::OpenAiResponses => build_responses_request_with_options(
            model,
            system_prompt,
            messages,
            tools,
            true,
            None,
            reasoning_effort,
            reasoning_summary,
        ),
        WireProtocol::GoogleGenAi => build_gemini_request_for_model_and_window(
            model,
            system_prompt,
            messages,
            tools,
            None,
            None,
            reasoning_effort,
            remaining_window,
        ),
    }
}

/// Builds a non-streaming single-turn text completion payload for the selected [`WireProtocol`].
pub fn build_text_request(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    temperature: Option<f32>,
) -> Value {
    build_text_request_with_effort(
        wire,
        model,
        system_prompt,
        user_prompt,
        max_tokens,
        temperature,
        ReasoningEffort::Auto,
    )
}

/// Variant of [`build_text_request`] that honors an explicit [`ReasoningEffort`] override (e.g.
/// `[classifier].reasoning_effort = "off"` on cloud reasoning or Gemini thinking models).
pub fn build_text_request_with_effort(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    temperature: Option<f32>,
    reasoning_effort: ReasoningEffort,
) -> Value {
    match wire {
        WireProtocol::OpenAiCompletions => {
            let is_reasoning_model = is_openai_reasoning_model(model);
            let mut body = json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ],
                "stream": false
            });
            if is_reasoning_model {
                if reasoning_effort == ReasoningEffort::Off && supports_openai_none_effort(model) {
                    body["max_completion_tokens"] = json!(max_tokens);
                    body["reasoning_effort"] = json!("none");
                    if let Some(t) = temperature {
                        body["temperature"] = json!(t);
                    }
                } else {
                    body["max_completion_tokens"] = json!(max_tokens.saturating_add(1_024));
                    let effort_str = match reasoning_effort {
                        ReasoningEffort::Auto | ReasoningEffort::Off => "low",
                        ReasoningEffort::XHigh if !supports_openai_xhigh_effort(model) => "high",
                        other => other.config_value(),
                    };
                    body["reasoning_effort"] = json!(effort_str);
                }
            } else if is_reasoning_content_required_model(model) {
                body["max_tokens"] = json!(max_tokens.saturating_add(1_024));
                if let Some(t) = temperature {
                    body["temperature"] = json!(t);
                }
            } else {
                body["max_tokens"] = json!(max_tokens);
                if let Some(t) = temperature {
                    body["temperature"] = json!(t);
                }
                if reasoning_effort == ReasoningEffort::Off {
                    body["reasoning_effort"] = json!("none");
                }
            }
            body
        }
        WireProtocol::AnthropicMessages => {
            let msgs = vec![json!({ "role": "user", "content": user_prompt })];
            let mut body = build_anthropic_request(model, system_prompt, &msgs, &[], false, max_tokens);
            if let Some(t) = temperature {
                body["temperature"] = json!(t);
            }
            body
        }
        WireProtocol::OpenAiResponses => {
            let msgs = vec![json!({ "role": "user", "content": user_prompt })];
            // OpenAI reasoning models (gpt-5, gpt-6, o1, o3, o4) reject explicit `temperature` and charge
            // reasoning tokens against `max_output_tokens`, which can starve short 350–1024 budgets.
            let is_reasoning_model = is_openai_reasoning_model(model);
            let none_effort =
                is_reasoning_model && reasoning_effort == ReasoningEffort::Off && supports_openai_none_effort(model);
            let effective_max = if is_reasoning_model && !none_effort {
                max_tokens.saturating_add(1_024)
            } else {
                max_tokens
            };
            let mut body = build_responses_request(
                model,
                system_prompt,
                &msgs,
                &[],
                false,
                Some(effective_max),
            );
            // Stateless single-turn text completions never round-trip encrypted reasoning blocks,
            // and OpenAI `/v1/responses` rejects `include: ["reasoning.encrypted_content"]` when
            // `reasoning.effort == "none"`.
            if let Some(obj) = body.as_object_mut() {
                obj.remove("include");
            }
            if none_effort {
                body["reasoning"] = json!({ "effort": "none" });
                if let Some(t) = temperature {
                    body["temperature"] = json!(t);
                }
            } else if is_reasoning_model {
                let effort_str = match reasoning_effort {
                    ReasoningEffort::Auto | ReasoningEffort::Off => "low",
                    ReasoningEffort::XHigh if !supports_openai_xhigh_effort(model) => "high",
                    other => other.config_value(),
                };
                body["reasoning"] = json!({ "effort": effort_str });
            } else if let Some(t) = temperature {
                body["temperature"] = json!(t);
            }
            body
        }
        WireProtocol::GoogleGenAi => {
            let msgs = vec![json!({ "role": "user", "content": user_prompt })];
            // `gemini-2.5-pro` / `gemini-3` / `gemini-4` charge thinking tokens against
            // `maxOutputTokens` and reject `thinkingBudget: 0`, so add headroom whenever thinking
            // remains active (including `Off` on always-thinking Gemini Pro models).
            let thinking_active = is_gemini_thinking_model(model)
                && (reasoning_effort != ReasoningEffort::Off
                    || gemini::is_always_thinking_gemini_model(model));
            let effective_max = if thinking_active {
                max_tokens.saturating_add(1_024)
            } else {
                max_tokens
            };
            build_gemini_request_for_model_and_window(
                model,
                system_prompt,
                &msgs,
                &[],
                Some(effective_max),
                temperature,
                reasoning_effort,
                None,
            )
        }
    }
}

/// Strips leading inline `<think>...</think>` / `<thought>...</thought>` reasoning blocks emitted
/// by local thinking models inside non-streaming `content` fields so raw thoughts never leak into
/// compaction summaries, `/learn` memory, commit messages, or skill drafts—while leaving later
/// prose or code references to `<think>` / `<thought>` untouched.
fn strip_inline_think_blocks(raw: &str) -> String {
    let mut rest = raw.trim_start();
    let mut stripped_any = false;
    loop {
        let matched = [
            ("<think>", "</think>"),
            ("<thought>", "</thought>"),
            ("<|thought|>", "<|/thought|>"),
        ]
        .into_iter()
        .find(|(open, _)| {
            rest.len() >= open.len()
                && rest.as_bytes()[..open.len()].eq_ignore_ascii_case(open.as_bytes())
        });
        let Some((open, close)) = matched else {
            break;
        };
        stripped_any = true;
        let after_open = &rest[open.len()..];
        if let Some(rel_end) = crate::engine::sse::find_closing_think_tag(after_open, close) {
            rest = after_open[rel_end + close.len()..].trim_start();
        } else {
            // Unclosed leading thinking block (truncated mid-thought): drop the unclosed thought.
            return String::new();
        }
    }
    if !stripped_any
        && let Some((close_pos, close_len)) =
            crate::engine::sse::find_unopened_closing_think_tag(rest)
    {
        rest = rest[close_pos + close_len..].trim_start();
    }
    rest.trim().to_string()
}

/// Extracts plain text from a non-streaming response payload for any [`WireProtocol`].
pub fn extract_text_response(wire: WireProtocol, payload: &Value) -> String {
    match wire {
        WireProtocol::OpenAiCompletions => {
            let raw = payload["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("");
            strip_inline_think_blocks(raw)
        }
        WireProtocol::AnthropicMessages => payload["content"]
            .as_array()
            .map(|blocks| {
                blocks
                    .iter()
                    .filter(|b| b["type"].as_str() == Some("text"))
                    .filter_map(|b| b["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
            .trim()
            .to_string(),
        WireProtocol::OpenAiResponses => {
            if let Some(direct) = payload["output_text"].as_str()
                && !direct.trim().is_empty()
            {
                return direct.trim().to_string();
            }
            payload["output"]
                .as_array()
                .map(|items| {
                    let mut out = String::new();
                    for item in items {
                        if item["type"].as_str() != Some("message") {
                            continue;
                        }
                        if let Some(parts) = item["content"].as_array() {
                            for p in parts {
                                if p["type"].as_str() == Some("output_text")
                                    && let Some(t) = p["text"].as_str()
                                {
                                    out.push_str(t);
                                }
                            }
                        }
                    }
                    out
                })
                .unwrap_or_default()
                .trim()
                .to_string()
        }
        WireProtocol::GoogleGenAi => payload["candidates"][0]["content"]["parts"]
            .as_array()
            .map(|parts| {
                parts
                    .iter()
                    .filter(|p| p["thought"].as_bool() != Some(true))
                    .filter_map(|p| p["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
            .trim()
            .to_string(),
    }
}


/// Splits an SSE text block into lines across `\r\n`, `\n`, and bare `\r` (matching WHATWG SSE
/// framing in `engine::sse::find_sse_event_end`).
fn sse_lines(text: &str) -> impl Iterator<Item = &str> {
    text.split('\n')
        .flat_map(|line| line.strip_suffix('\r').unwrap_or(line).split('\r'))
}

/// Iterates over JSON payload string(s) in one `\n\n`-delimited SSE event block without
/// allocating a `serde_json::Value` DOM or `Vec<Value>` on the common single-`data:`-line path.
///
/// The callback `parse_and_handle` returns `Ok(true)` when the payload parsed and was consumed,
/// `Ok(false)` when the payload was not valid JSON (so multi-line `data:` blocks can fall back to
/// per-line parsing), or `Err(e)` to abort immediately (e.g. provider error event).
pub(crate) fn for_each_sse_json_payload<F>(raw: &[u8], mut parse_and_handle: F) -> anyhow::Result<()>
where
    F: FnMut(&str) -> anyhow::Result<bool>,
{
    let event = String::from_utf8_lossy(raw);
    let mut lines = sse_lines(&event)
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .filter(|d| !d.is_empty() && *d != "[DONE]");

    let Some(first) = lines.next() else {
        return Ok(());
    };
    let Some(second) = lines.next() else {
        let _ = parse_and_handle(first)?;
        return Ok(());
    };

    let mut data_lines = vec![first, second];
    data_lines.extend(lines);
    let joined = data_lines.join("\n");
    if parse_and_handle(&joined)? {
        return Ok(());
    }
    for d in data_lines {
        let _ = parse_and_handle(d)?;
    }
    Ok(())
}

/// Decodes JSON payload(s) from one `\n\n`-delimited SSE event block.
/// Joins multiple `data:` lines with `\n` per the SSE specification first; if that isn't a single
/// JSON value (e.g. a server packed multiple JSON objects on consecutive `data:` lines), falls
/// back to parsing each `data:` line individually.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn extract_sse_json_values(raw: &[u8]) -> Vec<Value> {
    let mut out = Vec::new();
    let _ = for_each_sse_json_payload(raw, |payload| {
        if let Ok(val) = serde_json::from_str::<Value>(payload) {
            out.push(val);
            Ok(true)
        } else {
            Ok(false)
        }
    });
    out
}

/// Generates a globally unique synthetic tool-call ID when a model omits `id` (e.g. Gemini
/// `functionCall` or local text-extracted tool calls), preventing cross-turn ID collisions in
/// `PruneState`, Gemini `functionResponse.name` lookups, and offload files.
pub(crate) fn next_synthetic_call_id(prefix: &str) -> String {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static RUN_SALT: OnceLock<String> = OnceLock::new();
    static SEQ: AtomicU64 = AtomicU64::new(1);

    let salt = RUN_SALT.get_or_init(|| {
        let mut bytes = [0u8; 4];
        let _ = getrandom::fill(&mut bytes);
        hex::encode(bytes)
    });
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{salt}_{seq}")
}

pub(super) fn parse_data_image_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (header, data) = rest.split_once(',')?;
    let media_type = header.strip_suffix(";base64")?;
    if media_type.is_empty() || data.is_empty() {
        return None;
    }
    Some((media_type, data))
}

fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn has_sse_field_line(raw: &[u8]) -> bool {
    raw.split(|&b| b == b'\n' || b == b'\r')
        .any(|l| l.starts_with(b"data:") || l.starts_with(b"event:"))
}

/// Fast header/sentinel check for protocol-level terminal SSE frames without re-decoding UTF-8
/// or re-parsing JSON payloads (JSON `type` terminal checks are tracked during `consume_*_sse`).
fn is_terminal_sse_header(wire: WireProtocol, raw: &[u8]) -> bool {
    match wire {
        WireProtocol::OpenAiCompletions => raw
            .split(|&b| b == b'\n' || b == b'\r')
            .filter_map(|l| l.strip_prefix(b"data:"))
            .any(|d| trim_ascii_bytes(d) == b"[DONE]"),
        WireProtocol::AnthropicMessages => raw
            .split(|&b| b == b'\n' || b == b'\r')
            .filter_map(|l| l.strip_prefix(b"event:"))
            .any(|e| trim_ascii_bytes(e) == b"message_stop"),
        WireProtocol::OpenAiResponses => raw
            .split(|&b| b == b'\n' || b == b'\r')
            .filter_map(|l| l.strip_prefix(b"event:"))
            .any(|e| matches!(trim_ascii_bytes(e), b"response.completed" | b"response.incomplete")),
        WireProtocol::GoogleGenAi => false,
    }
}

/// Captures non-SSE body bytes while skipping SSE comment lines (`:` prefix, such as OpenRouter's
/// `: OPENROUTER PROCESSING` keepalive) so an HTTP 200 JSON error body following a comment still
/// parses cleanly.
fn capture_non_sse_skipping_comments(dst: &mut Vec<u8>, bytes: &[u8], cap: usize) {
    let text = String::from_utf8_lossy(bytes);
    for line in sse_lines(&text) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let line_bytes = line.as_bytes();
        let remaining = cap.saturating_sub(dst.len());
        if remaining == 0 {
            break;
        }
        if !dst.is_empty() {
            dst.push(b'\n');
        }
        let remaining = cap.saturating_sub(dst.len());
        let take = line_bytes.len().min(remaining);
        dst.extend_from_slice(&line_bytes[..take]);
    }
}

/// Pushes an OpenAI Chat Completions message, merging adjacent `role: "user"` messages cleanly
/// (string+string, string+array, array+string, and array+array multimodal contents) so strict
/// chat templates and gateways never reject consecutive user turns.
fn push_openai_message(out: &mut Vec<Value>, mut msg: Value) {
    if let Some(obj) = msg.as_object_mut() {
        obj.remove("entropy_display");
    }
    if msg["role"].as_str() == Some("user")
        && let Some(prev) = out.last_mut()
        && prev["role"].as_str() == Some("user")
        && let Some(obj) = prev.as_object_mut()
    {
        let next_content = msg.get("content").cloned().unwrap_or(Value::Null);
        let prev_content = obj
            .entry("content".to_string())
            .or_insert_with(|| Value::String(String::new()));
        merge_openai_user_content(prev_content, next_content);
        return;
    }
    out.push(msg);
}

fn merge_openai_user_content(prev: &mut Value, next: Value) {
    match (prev, next) {
        (Value::String(a), Value::String(b)) => {
            if a.is_empty() {
                *a = b;
            } else if !b.is_empty() {
                a.push_str("\n\n");
                a.push_str(&b);
            }
        }
        (prev_slot, next_val) => {
            let mut parts = content_to_parts(std::mem::replace(prev_slot, Value::Null));
            let next_parts = content_to_parts(next_val);
            for part in next_parts {
                if let Some(last) = parts.last_mut()
                    && is_plain_text_part(last)
                    && is_plain_text_part(&part)
                    && let (Some(a), Some(b)) =
                        (last["text"].as_str().map(str::to_string), part["text"].as_str())
                {
                    if a.is_empty() {
                        last["text"] = Value::String(b.to_string());
                    } else if !b.is_empty() {
                        last["text"] = Value::String(format!("{a}\n\n{b}"));
                    }
                    continue;
                }
                parts.push(part);
            }
            *prev_slot = Value::Array(parts);
        }
    }
}

fn content_to_parts(content: Value) -> Vec<Value> {
    match content {
        Value::String(s) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![json!({ "type": "text", "text": s })]
            }
        }
        Value::Array(arr) => arr,
        _ => Vec::new(),
    }
}

fn is_plain_text_part(part: &Value) -> bool {
    part.as_object().is_some_and(|obj| {
        obj.len() == 2
            && obj.get("type").and_then(Value::as_str) == Some("text")
            && obj.get("text").is_some_and(Value::is_string)
    })
}

fn strip_reasoning_content_from_body(body: &mut Value) -> bool {
    let mut removed = false;
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in messages {
            if let Some(obj) = msg.as_object_mut()
                && obj.remove("reasoning_content").is_some()
            {
                removed = true;
            }
        }
    }
    removed
}

pub(crate) fn is_reasoning_content_required_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("deepseek-reasoner")
        || lower.contains("deepseek-r1")
        || lower.contains("deepseek-v3.2")
        || lower.contains("deepseek-v4")
        || lower.contains("kimi-k2.5")
        || lower.contains("kimi-k2-thinking")
        || lower.contains("glm-4.7")
        || lower.contains("glm-5")
}

fn requires_reasoning_content_in_tool_turns(url: &str, model: &str) -> bool {
    let u = url.to_ascii_lowercase();
    u.contains("deepseek") || u.contains("moonshot.ai") || is_reasoning_content_required_model(model)
}

/// Populates `"reasoning_content": ""` on OpenAI Chat Completions assistant `tool_calls`
/// messages that lack a string `reasoning_content` field (e.g. after Stage 1 reasoning pruning or
/// interrupted turns). When `active_turn_only` is `true`, only assistant messages after the
/// latest `role: "user"` boundary are touched; when `false` (HTTP 400 recovery), any assistant
/// `tool_calls` message lacking `reasoning_content` is populated.
fn is_hoisted_tool_image_user_message(msg: &Value) -> bool {
    msg.get("role").and_then(Value::as_str) == Some("user")
        && msg.get("content").and_then(Value::as_array).is_some_and(|parts| {
            parts
                .first()
                .and_then(|first| first.get("text"))
                .and_then(Value::as_str)
                == Some("[Image(s) loaded by the preceding tool call(s)]")
                && parts[1..]
                    .iter()
                    .all(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
        })
}

pub(crate) fn fill_missing_reasoning_content_in_body(
    body: &mut Value,
    active_turn_only: bool,
) -> bool {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return false;
    };
    let start_idx = if active_turn_only {
        messages
            .iter()
            .rposition(|m| {
                m.get("role").and_then(Value::as_str) == Some("user")
                    && !is_hoisted_tool_image_user_message(m)
            })
            .map_or(0, |pos| pos + 1)
    } else {
        0
    };
    let mut changed = false;
    for msg in &mut messages[start_idx..] {
        let is_asst_with_calls = msg.get("role").and_then(Value::as_str) == Some("assistant")
            && msg
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
        if is_asst_with_calls
            && let Some(obj) = msg.as_object_mut()
            && !obj.get("reasoning_content").is_some_and(Value::is_string)
        {
            obj.insert("reasoning_content".into(), Value::String(String::new()));
            changed = true;
        }
    }
    changed
}

/// Sends a minimal non-streaming cache-warming ping (`max_tokens: 1`) on Anthropic Messages
/// endpoints to keep the 5-minute ephemeral prompt cache alive while the user is idle.
///
/// No-op (`Ok(None)`) for local endpoints or non-Anthropic wire protocols.
pub async fn warm_prompt_cache(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
) -> anyhow::Result<Option<TokenUsage>> {
    let wire = endpoint.wire_protocol();
    if wire != WireProtocol::AnthropicMessages
        || is_local_url(&endpoint.completions_url)
        || messages.is_empty()
    {
        return Ok(None);
    }
    // Trim any trailing assistant reply so Anthropic Messages (especially Claude 4.6+, which
    // rejects assistant prefill / trailing whitespace) receives the exact user-ended prefix where
    // the prompt-cache breakpoint sits.
    let Some(last_user_idx) = messages
        .iter()
        .rposition(|m| matches!(m["role"].as_str(), Some("user" | "tool")))
    else {
        return Ok(None);
    };
    let prefix = &messages[..=last_user_idx];
    // Preserve the active `reasoning_effort` toggle so Anthropic extended-thinking sessions warm
    // the exact same prompt-cache key, while clamping `budget_tokens` to Anthropic's minimum
    // (1,024) and `max_tokens` to 1,025 so a keepalive ping never burns 6k-21.8k output tokens.
    let mut body = build_anthropic_request_with_effort(
        &endpoint.model,
        system_prompt,
        prefix,
        tools,
        false,
        1,
        endpoint.reasoning_effort,
    );
    if body.get("thinking").is_some() {
        body["thinking"] = json!({
            "type": "enabled",
            "budget_tokens": 1_024,
        });
        body["max_tokens"] = json!(1_025);
    }
    apply_endpoint_request_overrides(&mut body, endpoint, wire);
    let opts = StreamOptions {
        max_retries: 0,
        base_backoff: Duration::from_millis(500),
        idle_timeout: Duration::from_secs(30),
        ..StreamOptions::default()
    };
    let resp = send_request_with_retry(client, endpoint, wire, &body, false, opts, None).await?;
    const MAX_WARM_RESPONSE_BYTES: usize = 1024 * 1024;
    let val: Value =
        read_bounded_json_response(resp, MAX_WARM_RESPONSE_BYTES, opts.idle_timeout)
            .await
            .context("reading cache-warm response JSON")?;
    let u = &val["usage"];
    let cache_read = u["cache_read_input_tokens"].as_u64().unwrap_or(0);
    let cache_write = u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
    let base_in = u["input_tokens"].as_u64().unwrap_or(0);
    let prompt_tokens = base_in
        .saturating_add(cache_read)
        .saturating_add(cache_write);
    let completion_tokens = u["output_tokens"].as_u64().unwrap_or(0);
    let total_tokens = prompt_tokens.saturating_add(completion_tokens);
    if total_tokens > 0 {
        Ok(Some(TokenUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens: cache_read,
            cache_write_tokens: cache_write,
        }))
    } else {
        Ok(None)
    }
}

pub(super) const MAX_STREAM_TOOL_CALLS: usize = 256;

fn stream_progress_fingerprint(
    reply: &StreamReply,
    calls: &[ToolCall],
) -> (usize, usize, usize, usize, usize, usize, bool, bool) {
    let call_bytes: usize = calls
        .iter()
        .map(|c| c.id.len() + c.name.len() + c.arguments.len())
        .sum();
    (
        reply.content.len(),
        reply.reasoning.len(),
        reply.refusal.len(),
        reply.reasoning_blocks.len(),
        calls.len(),
        call_bytes,
        reply.usage.is_some(),
        reply.stop_reason.is_some(),
    )
}

async fn read_bounded_json_response(
    resp: reqwest::Response,
    max_bytes: usize,
    timeout: Duration,
) -> anyhow::Result<Value> {
    let deadline = Instant::now();
    let mut bytes = Vec::new();
    let mut stream = resp.bytes_stream();
    loop {
        let wait_budget = if timeout.is_zero() {
            Duration::ZERO
        } else {
            match timeout.checked_sub(deadline.elapsed()) {
                Some(rem) if !rem.is_zero() => rem,
                _ => {
                    anyhow::bail!(
                        "timed out reading JSON response after {}s",
                        timeout.as_secs().max(1)
                    );
                }
            }
        };
        let next = with_optional_timeout(wait_budget, stream.next())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "timed out reading JSON response after {}s",
                    timeout.as_secs().max(1)
                )
            })?;
        let Some(chunk) = next else {
            break;
        };
        let chunk = chunk.context("reading JSON response stream")?;
        if bytes.len().saturating_add(chunk.len()) > max_bytes {
            anyhow::bail!("JSON response exceeded {} byte limit", max_bytes);
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).context("parsing JSON response")
}

pub(super) fn update_usage_with_cache(
    reply: &mut StreamReply,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
) {
    let total_tokens = prompt_tokens.saturating_add(completion_tokens);
    if total_tokens > 0 {
        reply.usage = Some(TokenUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens,
            cache_write_tokens,
        });
    }
}
