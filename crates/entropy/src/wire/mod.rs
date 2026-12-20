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
mod gemini;
mod repair;
mod repetition;
mod responses;
#[cfg(test)]
mod tests;

pub use anthropic::{
    AnthropicStreamState, build_anthropic_request, build_anthropic_request_for_window,
    build_anthropic_request_with_effort, consume_anthropic_sse,
};
pub use gemini::{
    build_gemini_request, build_gemini_request_for_model_and_window,
    build_gemini_request_for_window, build_gemini_request_with_effort, consume_gemini_sse,
};
#[allow(unused_imports)]
pub(crate) use repair::find_inline_code_span_ranges;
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
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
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

const CAPABILITY_CACHE_MAX_ENTRIES: usize = 256;
const CAPABILITY_CACHE_TTL: Duration = Duration::from_secs(10 * 60);

fn get_cached_ttl<V: Clone>(
    map: &mut HashMap<String, (V, Instant)>,
    key: &str,
    now: Instant,
    ttl: Duration,
) -> Option<V> {
    if let Some((val, inserted_at)) = map.get(key) {
        if now.saturating_duration_since(*inserted_at) < ttl {
            return Some(val.clone());
        }
        map.remove(key);
    }
    None
}

fn insert_cached_ttl<V>(
    map: &mut HashMap<String, (V, Instant)>,
    key: String,
    val: V,
    now: Instant,
    max_entries: usize,
    ttl: Duration,
) {
    if max_entries == 0 {
        return;
    }
    if map.len() >= max_entries && !map.contains_key(&key) {
        map.retain(|_, (_, ts)| now.saturating_duration_since(*ts) < ttl);
        if map.len() >= max_entries
            && let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
        {
            map.remove(&oldest_key);
        }
    }
    map.insert(key, (val, now));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalCacheSupport {
    Full,
    PromptOnly,
    None,
}

fn local_cache_table() -> &'static Mutex<HashMap<String, (LocalCacheSupport, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (LocalCacheSupport, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn local_cache_support(url: &str) -> LocalCacheSupport {
    let mut table = local_cache_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, url, Instant::now(), CAPABILITY_CACHE_TTL)
        .unwrap_or(LocalCacheSupport::Full)
}

fn set_local_cache_support(url: &str, support: LocalCacheSupport) {
    let mut table = local_cache_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    insert_cached_ttl(
        &mut table,
        url.to_string(),
        support,
        Instant::now(),
        CAPABILITY_CACHE_MAX_ENTRIES,
        CAPABILITY_CACHE_TTL,
    );
}

/// Returns `true` when an HTTP 400/422 error specifically indicates a single-slot / slot-ID
/// range rejection (e.g. `llama-server -np 1` returning `"Invalid slot ID"`) rather than a
/// non-`llama-server` backend rejecting `id_slot` as an unknown/extra request parameter.
fn is_single_slot_rejection_error(lower_msg: &str) -> bool {
    lower_msg.contains("slot")
        && ![
            "unknown",
            "extra",
            "unrecognized",
            "unexpected",
            "not allowed",
            "not permitted",
            "unsupported",
        ]
        .iter()
        .any(|k| lower_msg.contains(k))
}

/// Returns `true` when an HTTP 400/422 error message specifically indicates a rejected local
/// KV-cache slot or unknown/extra request field (avoiding broad words like bare `"invalid"`
/// that falsely match unrelated errors such as `"invalid model"` or `"invalid JSON"`).
fn is_likely_slot_or_field_error(lower_msg: &str) -> bool {
    [
        "slot",
        "id_slot",
        "cache_prompt",
        "unknown field",
        "extra_forbidden",
        "unrecognized",
        "unexpected keyword",
        "additional properties",
        "not permitted",
    ]
    .iter()
    .any(|k| lower_msg.contains(k))
}

fn local_slots_table() -> &'static Mutex<HashMap<String, (usize, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (usize, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn local_n_ctx_table() -> &'static Mutex<HashMap<String, (u64, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (u64, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stream_options_unsupported_table() -> &'static Mutex<HashMap<String, (bool, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (bool, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn is_stream_options_unsupported(url: &str) -> bool {
    let mut table = stream_options_unsupported_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, url, Instant::now(), CAPABILITY_CACHE_TTL).unwrap_or(false)
}

fn mark_stream_options_unsupported(url: &str) {
    let mut table = stream_options_unsupported_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    insert_cached_ttl(
        &mut table,
        url.to_string(),
        true,
        Instant::now(),
        CAPABILITY_CACHE_MAX_ENTRIES,
        CAPABILITY_CACHE_TTL,
    );
}

/// Returns the cached runtime per-slot context window (`default_generation_settings.n_ctx`)
/// discovered from a local `llama-server` `/props` endpoint, if known and not expired.
pub fn cached_local_server_n_ctx(url: &str) -> Option<u64> {
    if !is_local_url(url) {
        return None;
    }
    let key = local_origin_key(url)?;
    let mut table = local_n_ctx_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, &key, Instant::now(), CAPABILITY_CACHE_TTL)
}

/// Records the known runtime per-slot context window (`n_ctx`) for a local server origin.
pub fn record_local_server_n_ctx(url: &str, n_ctx: u64) {
    if !is_local_url(url) || n_ctx == 0 {
        return;
    }
    if let Some(key) = local_origin_key(url) {
        let mut table = local_n_ctx_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        insert_cached_ttl(
            &mut table,
            key,
            n_ctx,
            Instant::now(),
            CAPABILITY_CACHE_MAX_ENTRIES,
            CAPABILITY_CACHE_TTL,
        );
    }
}

/// Extracts the active runtime per-slot context window (`default_generation_settings.n_ctx` or
/// top-level `n_ctx`) from a `llama-server` `GET /props` JSON payload.
pub fn parse_llama_props_n_ctx(body: &Value) -> Option<u64> {
    body.pointer("/default_generation_settings/n_ctx")
        .or_else(|| body.get("n_ctx"))
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
}

fn local_origin_key(url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(url.trim())
        .or_else(|_| reqwest::Url::parse(&format!("http://{}", url.trim())))
        .ok()?;
    let host = parsed.host_str()?;
    let scheme = parsed.scheme();
    let origin = match parsed.port() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    };
    Some(origin.to_ascii_lowercase())
}

/// Returns the cached KV-cache slot count (`total_slots`) discovered for a local inference server
/// (e.g. `llama-server` `/props`), if known and not expired.
pub fn cached_local_total_slots(url: &str) -> Option<usize> {
    if !is_local_url(url) {
        return None;
    }
    let key = local_origin_key(url)?;
    let mut table = local_slots_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, &key, Instant::now(), CAPABILITY_CACHE_TTL)
}

/// Records the known KV-cache slot count (`total_slots`) for a local inference server origin.
pub fn record_local_total_slots(url: &str, total_slots: usize) {
    if !is_local_url(url) || total_slots == 0 {
        return;
    }
    if let Some(key) = local_origin_key(url) {
        let mut table = local_slots_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        insert_cached_ttl(
            &mut table,
            key,
            total_slots,
            Instant::now(),
            CAPABILITY_CACHE_MAX_ENTRIES,
            CAPABILITY_CACHE_TTL,
        );
    }
}

type LocalThinkingLevelsMap = HashMap<String, (Vec<ReasoningEffort>, Instant)>;

fn local_thinking_levels_table() -> &'static Mutex<LocalThinkingLevelsMap> {
    static TABLE: OnceLock<Mutex<LocalThinkingLevelsMap>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns cached thinking effort levels advertised by a local `llama-server` `/props` chat
/// template for `url`, when discovered.
pub fn cached_local_thinking_levels(url: &str) -> Option<Vec<ReasoningEffort>> {
    let key = local_origin_key(url)?;
    let mut table = local_thinking_levels_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, &key, Instant::now(), CAPABILITY_CACHE_TTL)
}

fn record_local_thinking_levels(url: &str, levels: Vec<ReasoningEffort>) {
    if levels.is_empty() {
        return;
    }
    if let Some(key) = local_origin_key(url) {
        let mut table = local_thinking_levels_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        insert_cached_ttl(
            &mut table,
            key,
            levels,
            Instant::now(),
            CAPABILITY_CACHE_MAX_ENTRIES,
            CAPABILITY_CACHE_TTL,
        );
    }
}

/// Extracts supported reasoning effort levels from a `llama-server` `GET /props` JSON payload.
///
/// Inspects explicit `effort_levels` / `reasoning_efforts` arrays when provided, or scans the
/// model's Jinja `chat_template` for explicit `reasoning_effort` comparisons (e.g. Qwen3.8
/// templates exposing `low`, `medium`, `xhigh`) or `enable_thinking` support.
pub fn parse_llama_props_thinking_levels(body: &Value) -> Option<Vec<ReasoningEffort>> {
    let mut found: Vec<ReasoningEffort> = Vec::new();
    fn push_unique(found: &mut Vec<ReasoningEffort>, e: ReasoningEffort) {
        if !matches!(e, ReasoningEffort::Auto | ReasoningEffort::Off) && !found.contains(&e) {
            found.push(e);
        }
    }

    for ptr in [
        "/reasoning_efforts",
        "/effort_levels",
        "/chat_template_caps/reasoning_efforts",
        "/default_generation_settings/reasoning_efforts",
    ] {
        if let Some(arr) = body.pointer(ptr).and_then(Value::as_array) {
            for item in arr {
                if let Some(effort) = item.as_str().and_then(ReasoningEffort::parse) {
                    push_unique(&mut found, effort);
                }
            }
        }
    }
    if !found.is_empty() {
        return Some(found);
    }

    let tpl = body
        .get("chat_template")
        .and_then(Value::as_str)
        .unwrap_or("");
    if tpl.is_empty() {
        return None;
    }
    let lower = tpl.to_ascii_lowercase();
    if lower.contains("reasoning_effort") {
        for (needle, effort) in [
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::Medium),
            ("high", ReasoningEffort::High),
            ("xhigh", ReasoningEffort::XHigh),
        ] {
            let quoted_double = format!("\"{needle}\"");
            let quoted_single = format!("'{needle}'");
            if lower.contains(&quoted_double) || lower.contains(&quoted_single) {
                push_unique(&mut found, effort);
            }
        }
        if !found.is_empty() {
            return Some(found);
        }
    }
    if lower.contains("enable_thinking") {
        return Some(vec![
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ]);
    }
    None
}

/// Best-effort probe of `GET <origin>/props` on a local `llama-server`-compatible endpoint to learn
/// its configured `total_slots` (`-np N`) and advertised chat-template thinking effort levels
/// without stalling startup or turns. Results are cached per local server origin.
pub async fn probe_local_total_slots(url: &str, api_key: &str) -> Option<usize> {
    if !is_local_url(url) {
        return None;
    }
    if let Some(cached) = cached_local_total_slots(url) {
        return Some(cached);
    }
    let origin = local_origin_key(url)?;
    let props_url = format!("{origin}/props");
    let mut req = http_client()
        .get(&props_url)
        .timeout(Duration::from_millis(350));
    let key = api_key.trim();
    if !key.is_empty() {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    const MAX_PROPS_BYTES: usize = 256 * 1024;
    let body: Value = read_bounded_json_response(resp, MAX_PROPS_BYTES, Duration::from_millis(350))
        .await
        .ok()?;
    if let Some(levels) = parse_llama_props_thinking_levels(&body) {
        record_local_thinking_levels(url, levels);
    }
    if let Some(n_ctx) = parse_llama_props_n_ctx(&body) {
        record_local_server_n_ctx(url, n_ctx);
    }
    let slots = body
        .get("total_slots")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)?;
    record_local_total_slots(url, slots);
    Some(slots)
}

fn text_only_endpoints() -> &'static Mutex<HashMap<String, ((), Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, ((), Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn endpoint_model_key(url: &str, model: &str) -> String {
    format!("{url}\0{model}")
}

fn is_endpoint_text_only(url: &str, model: &str) -> bool {
    let key = endpoint_model_key(url, model);
    let mut table = text_only_endpoints()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, &key, Instant::now(), CAPABILITY_CACHE_TTL).is_some()
}

fn mark_endpoint_text_only(url: &str, model: &str) {
    let key = endpoint_model_key(url, model);
    let mut table = text_only_endpoints()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    insert_cached_ttl(
        &mut table,
        key,
        (),
        Instant::now(),
        CAPABILITY_CACHE_MAX_ENTRIES,
        CAPABILITY_CACHE_TTL,
    );
}

/// Clears cached local KV-cache support, `total_slots`, and text-only vision capability flags for
/// `url` (and for all paths sharing the same local origin when `url` is a local endpoint), so
/// restarting `llama-server` with `-np 4` or loading `mmproj` takes effect immediately.
pub fn clear_endpoint_capability_caches(url: &str) {
    let local = is_local_url(url);
    let origin = local.then(|| local_origin_key(url)).flatten();

    {
        let mut table = local_thinking_levels_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table.retain(|k, _| {
            k != url && !(origin.is_some() && local_origin_key(k) == origin)
        });
    }
    {
        let mut table = local_cache_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table.retain(|k, _| {
            k != url && !(origin.is_some() && local_origin_key(k) == origin)
        });
    }
    if let Some(ref orig) = origin {
        let mut table = local_slots_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table.remove(orig);
        let mut n_ctx_table = local_n_ctx_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        n_ctx_table.remove(orig);
    }
    {
        let mut table = text_only_endpoints()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table.retain(|k, _| {
            let entry_url = k.split('\0').next().unwrap_or(k.as_str());
            entry_url != url
                && !(origin.is_some() && local_origin_key(entry_url) == origin)
        });
    }
    {
        let mut table = stream_options_unsupported_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table.retain(|k, _| {
            k != url && !(origin.is_some() && local_origin_key(k) == origin)
        });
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

fn redact_url_for_dump(raw: &str) -> String {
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
    let extra = &endpoint.request_overrides.extra_body;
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
pub(crate) fn apply_endpoint_request_overrides(
    body: &mut Value,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
) {
    let ov = &endpoint.request_overrides;
    if ov.is_empty() {
        return;
    }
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

    if let Some(temp) = ov.temperature.filter(|t| t.is_finite()) {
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
    if let Some(top_p) = ov.top_p.filter(|p| p.is_finite())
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
    apply_extra_body_overrides(body, endpoint);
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
        && is_deepseek_endpoint(&endpoint.completions_url, &endpoint.model)
    {
        fill_missing_reasoning_content_in_body(&mut body, true);
    }
    apply_cache_hints(&mut body, endpoint, wire, cache_hint);
    apply_endpoint_request_overrides(&mut body, endpoint, wire);
    apply_local_default_max_tokens(&mut body, endpoint, wire, remaining_window);

    let mut remaining_retries = options.max_retries;
    let (mut reply, mut calls) = loop {
        let response = send_request_with_retry_budget(
            client,
            endpoint,
            wire,
            &body,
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
            if !reply.is_repetition_aborted() && !buffer.is_empty() {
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
            Ok(())
        };

        match stream_outcome {
            Ok(()) => break (reply, calls),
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

    let truncated = reply.is_truncated();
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
            // If the stream hit the output/context limit right after starting the final tool call
            // before any arguments arrived, keep it empty so `run_turn` emits a truncation error
            // instead of running the tool with `{}`.
            if !(truncated && i == last_call_idx) {
                call.arguments = "{}".to_string();
            }
        } else if !(truncated && i == last_call_idx) {
            // Do not synthesize closing braces onto a truncated final tool call; leave invalid
            // truncated JSON intact so `is_truncated_tool_call` asks the model to retry cleanly.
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
        let (cleaned, extracted) = extract_text_tool_calls(&reply.content, tools);
        if !extracted.is_empty() {
            reply.content = cleaned;
            reply.calls = extracted;
        }
    }
    Ok(reply)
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
    let mut body = build_text_request(wire, &endpoint.model, system_prompt, user_prompt, max_tokens, temperature);
    if wire == WireProtocol::OpenAiCompletions && is_local_url(&endpoint.completions_url) {
        // Avoid evicting a cached conversation KV slot on one-shot compaction/commit/PR requests.
        if local_cache_support(&endpoint.completions_url) != LocalCacheSupport::None {
            body["cache_prompt"] = json!(false);
        }
        // Keep local thinking models snappy and prevent thinking tokens from exhausting short
        // `max_tokens` budgets (e.g. 1024-token compaction summaries, commit/PR drafts, skills).
        body["reasoning_effort"] = json!("none");
        body["chat_template_kwargs"] = json!({ "enable_thinking": false });
    }
    apply_extra_body_overrides(&mut body, endpoint);
    let opts = StreamOptions::for_endpoint(endpoint);
    let payload = execute_json_completion_with_retry(client, endpoint, wire, &body, opts).await?;
    Ok(extract_text_response(wire, &payload))
}

/// Runs a non-streaming JSON completion with full retry support across HTTP headers, bounded
/// response body reading (32 MiB cap + `idle_timeout`), and transient HTTP 200 JSON error bodies.
async fn execute_json_completion_with_retry(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    body: &Value,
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
            loop {
                let next = match with_optional_timeout(opts.idle_timeout, stream.next()).await {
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

        let payload: Value =
            serde_json::from_slice(&raw_bytes).context("invalid JSON response from model")?;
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

fn format_structured_json_error(err: &Value) -> String {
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

fn extract_json_error(val: &Value) -> Option<&Value> {
    val.get("error")
        .filter(|v| !v.is_null())
        .or_else(|| {
            val.as_array()
                .and_then(|arr| arr.first())
                .and_then(|item| item.get("error"))
                .filter(|v| !v.is_null())
        })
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
                } else if local_endpoint && endpoint.reasoning_effort != ReasoningEffort::Off {
                    // Grant thinking headroom on local endpoints when thinking stays enabled so
                    // models like Qwen3/Qwen4/DeepSeek don't exhaust `max_tokens` inside `<think>`.
                    obj.insert("max_tokens".into(), json!(max_tokens.saturating_add(1_024)));
                } else {
                    obj.insert("max_tokens".into(), json!(max_tokens));
                }
                if !tools.is_empty() {
                    obj.insert("tool_choice".into(), json!("none"));
                }
            }
            if is_deepseek_endpoint(&endpoint.completions_url, &endpoint.model) {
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
            let effective_max = if is_gemini_thinking_model(&endpoint.model) {
                max_tokens.saturating_add(1_024)
            } else {
                max_tokens
            };
            let mut body = build_gemini_request_with_effort(
                system_prompt,
                messages,
                tools,
                Some(effective_max),
                None,
                ReasoningEffort::Auto,
            );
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
    let body = build_cached_prefix_text_request(
        endpoint,
        wire,
        system_prompt,
        messages,
        tools,
        max_tokens,
        cache_hint,
    );
    let opts = StreamOptions::for_endpoint(endpoint);
    let payload = execute_json_completion_with_retry(client, endpoint, wire, &body, opts).await?;
    Ok(extract_text_response(wire, &payload))
}

fn is_transient_status(status: reqwest::StatusCode) -> bool {
    matches!(
        status.as_u16(),
        408 | 429 | 500 | 502 | 503 | 504 | 520 | 522 | 524 | 529
    )
}

/// Maximum `Retry-After` duration (in seconds) that we will automatically wait and retry on a
/// transient HTTP 429/503. Longer values (e.g. multi-minute/hour plan resets) fail fast and
/// surface the reset window to the user instead of retrying blindly.
const MAX_AUTO_RETRY_AFTER_SECS: u64 = 120;

/// Returns true when an error message indicates a permanent / non-retryable client, auth,
/// billing, or hard plan-quota failure that should fail fast instead of retrying.
fn is_non_retryable_error_message(msg: &str) -> bool {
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
fn is_transient_stream_error_message(msg: &str) -> bool {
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
fn parse_http_date_unix_secs(raw: &str) -> Option<i64> {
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

fn parse_retry_after_raw_secs(headers: &reqwest::header::HeaderMap) -> Option<u64> {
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

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let secs = parse_retry_after_raw_secs(headers)?;
    Some(Duration::from_secs(secs.min(MAX_AUTO_RETRY_AFTER_SECS)))
}

fn format_duration_brief(secs: u64) -> String {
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

/// Extracts a human-readable rate-limit/quota reset hint from response headers when available.
fn format_rate_limit_reset(headers: &reqwest::header::HeaderMap) -> Option<String> {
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

fn retry_backoff(base: Duration, attempt: usize) -> Duration {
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
    send_request_with_retry_budget(
        client,
        endpoint,
        wire,
        body,
        streaming,
        options,
        &mut remaining_retries,
        on_retry,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn send_request_with_retry_budget<'a, 'b>(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    body: &Value,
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
        let mut req = client.post(&url).json(outgoing.as_ref());
        let key = endpoint.api_key.trim();
        let mut sensitive_key = (!key.is_empty())
            .then(|| reqwest::header::HeaderValue::from_str(key).ok())
            .flatten();
        if let Some(ref mut v) = sensitive_key {
            v.set_sensitive(true);
        }
        match wire {
            WireProtocol::AnthropicMessages => {
                req = req.header("anthropic-version", ANTHROPIC_VERSION);
                if let Some(v) = sensitive_key {
                    req = req.header("x-api-key", v);
                }
            }
            WireProtocol::GoogleGenAi => {
                if let Some(v) = sensitive_key {
                    req = req.header("x-goog-api-key", v);
                }
            }
            WireProtocol::OpenAiCompletions | WireProtocol::OpenAiResponses => {
                if !key.is_empty() {
                    if crate::models::is_azure_openai_url(&url) {
                        if let Some(v) = sensitive_key {
                            req = req.header("api-key", v);
                        }
                    } else {
                        req = req.bearer_auth(key);
                    }
                }
            }
        }
        match with_optional_timeout(options.idle_timeout, req.send()).await {
            Ok(Ok(response)) if response.status().is_success() => {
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
                return Err(err).context("couldn't reach the model server");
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
            if is_deepseek_thinking_model(model) {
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
                body["max_completion_tokens"] = json!(max_tokens.saturating_add(1_024));
            } else {
                body["max_tokens"] = json!(max_tokens);
                if let Some(t) = temperature {
                    body["temperature"] = json!(t);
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
            let effective_max = if is_reasoning_model {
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
            if is_reasoning_model {
                body["reasoning"] = json!({ "effort": "low" });
            } else if let Some(t) = temperature {
                body["temperature"] = json!(t);
            }
            body
        }
        WireProtocol::GoogleGenAi => {
            let msgs = vec![json!({ "role": "user", "content": user_prompt })];
            // `gemini-2.5-pro` / `gemini-3` / `gemini-4` charge thinking tokens against
            // `maxOutputTokens` and reject `thinkingBudget: 0`, so add headroom on thinking models.
            let effective_max = if is_gemini_thinking_model(model) {
                max_tokens.saturating_add(1_024)
            } else {
                max_tokens
            };
            build_gemini_request_with_effort(
                system_prompt,
                &msgs,
                &[],
                Some(effective_max),
                temperature,
                ReasoningEffort::Auto,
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
        if let Some(rel_end) = after_open
            .as_bytes()
            .windows(close.len())
            .position(|w| w.eq_ignore_ascii_case(close.as_bytes()))
        {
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

/// Decodes JSON payload(s) from one `\n\n`-delimited SSE event block.
/// Joins multiple `data:` lines with `\n` per the SSE specification first; if that isn't a single
/// JSON value (e.g. a server packed multiple JSON objects on consecutive `data:` lines), falls
/// back to parsing each `data:` line individually.
pub(crate) fn extract_sse_json_values(raw: &[u8]) -> Vec<Value> {
    let event = String::from_utf8_lossy(raw);
    let mut lines = sse_lines(&event)
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .filter(|d| !d.is_empty() && *d != "[DONE]");

    let Some(first) = lines.next() else {
        return Vec::new();
    };
    let Some(second) = lines.next() else {
        return serde_json::from_str::<Value>(first)
            .ok()
            .into_iter()
            .collect();
    };

    let mut data_lines = vec![first, second];
    data_lines.extend(lines);
    let joined = data_lines.join("\n");
    if let Ok(val) = serde_json::from_str::<Value>(&joined) {
        return vec![val];
    }
    data_lines
        .into_iter()
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .collect()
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

fn has_sse_field_line(raw: &[u8]) -> bool {
    let text = String::from_utf8_lossy(raw);
    sse_lines(&text).any(|l| l.starts_with("data:") || l.starts_with("event:"))
}

/// Fast header/sentinel check for protocol-level terminal SSE frames without re-parsing JSON
/// payloads (JSON `type` terminal checks are tracked during `consume_*_sse` state updates).
fn is_terminal_sse_header(wire: WireProtocol, raw: &[u8]) -> bool {
    let text = String::from_utf8_lossy(raw);
    match wire {
        WireProtocol::OpenAiCompletions => sse_lines(&text)
            .filter_map(|l| l.strip_prefix("data:"))
            .any(|d| d.trim() == "[DONE]"),
        WireProtocol::AnthropicMessages => sse_lines(&text)
            .filter_map(|l| l.strip_prefix("event:"))
            .any(|e| e.trim() == "message_stop"),
        WireProtocol::OpenAiResponses => sse_lines(&text)
            .filter_map(|l| l.strip_prefix("event:"))
            .any(|e| matches!(e.trim(), "response.completed" | "response.incomplete")),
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

fn is_deepseek_thinking_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("deepseek-reasoner")
        || lower.contains("deepseek-r1")
        || lower.contains("deepseek-v3.2")
        || lower.contains("deepseek-v4")
}

fn is_deepseek_endpoint(url: &str, model: &str) -> bool {
    url.to_ascii_lowercase().contains("deepseek") || is_deepseek_thinking_model(model)
}

/// Populates `"reasoning_content": ""` on OpenAI Chat Completions assistant `tool_calls`
/// messages that lack a string `reasoning_content` field (e.g. after Stage 1 reasoning pruning or
/// interrupted turns). When `active_turn_only` is `true`, only assistant messages after the
/// latest `role: "user"` boundary are touched; when `false` (HTTP 400 recovery), any assistant
/// `tool_calls` message lacking `reasoning_content` is populated.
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
            .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"))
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

const IMAGE_OMITTED_NOTE: &str =
    "[Image omitted: active model/server does not accept image inputs]";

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
fn is_model_lacks_vision_error(msg: &str) -> bool {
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

async fn read_bounded_error_text(mut response: reqwest::Response, max_bytes: usize) -> String {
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
fn body_has_images(wire: WireProtocol, body: &Value) -> bool {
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
                                    *part = json!({ "type": "input_text", "text": IMAGE_OMITTED_NOTE });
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
                                            if sub.get("type").and_then(Value::as_str) == Some("image")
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

    // Pattern A (SGLang / vLLM / OpenAI):
    // "... maximum context length is 262144 tokens. However, you requested 262500 tokens (200000 in the messages, 62500 in the completion)"
    if let Some(win_pos) = lower.find("maximum context length is ")
        && let Some(window) = extract_first_num(&lower[win_pos + "maximum context length is ".len()..])
        && let Some(msg_pos) = lower.find(" in the messages")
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
                    let headroom = u64::from(answer_headroom_tokens(next.min(u32::MAX as u64) as u32));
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
