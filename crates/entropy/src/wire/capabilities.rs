//! Per-endpoint TTL capability caches and local `llama-server` `/props` discovery.
//!
//! Tracks learned runtime capabilities per endpoint URL / local origin (KV-cache slot support,
//! `total_slots`, runtime `n_ctx`, chat-template thinking effort levels, `stream_options`
//! compatibility, and text-only vision fallback) with bounded size and automatic TTL expiration.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::models::{ReasoningEffort, is_local_url};

use super::recovery::RateLimitSnapshot;
use super::{http_client, read_bounded_json_response};

const CAPABILITY_CACHE_MAX_ENTRIES: usize = 256;
const CAPABILITY_CACHE_TTL: Duration = Duration::from_secs(10 * 60);
const RATE_LIMIT_CACHE_TTL: Duration = Duration::from_secs(15 * 60);

pub(super) fn get_cached_ttl<V: Clone>(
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

pub(super) fn insert_cached_ttl<V>(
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
pub(super) enum LocalCacheSupport {
    Full,
    PromptOnly,
    None,
}

fn local_cache_table() -> &'static Mutex<HashMap<String, (LocalCacheSupport, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (LocalCacheSupport, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn local_cache_support(url: &str) -> LocalCacheSupport {
    let mut table = local_cache_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, url, Instant::now(), CAPABILITY_CACHE_TTL)
        .unwrap_or(LocalCacheSupport::Full)
}

pub(super) fn set_local_cache_support(url: &str, support: LocalCacheSupport) {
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
pub(super) fn is_single_slot_rejection_error(lower_msg: &str) -> bool {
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
pub(super) fn is_likely_slot_or_field_error(lower_msg: &str) -> bool {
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

fn local_props_probed_table() -> &'static Mutex<HashMap<String, ((), Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, ((), Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn is_local_props_probed(url: &str) -> bool {
    let Some(origin) = local_origin_key(url) else {
        return false;
    };
    let mut table = local_props_probed_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, &origin, Instant::now(), CAPABILITY_CACHE_TTL).is_some()
}

fn mark_local_props_probed(url: &str) {
    let Some(origin) = local_origin_key(url) else {
        return;
    };
    let mut table = local_props_probed_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    insert_cached_ttl(
        &mut table,
        origin,
        (),
        Instant::now(),
        CAPABILITY_CACHE_MAX_ENTRIES,
        CAPABILITY_CACHE_TTL,
    );
}

fn local_n_ctx_table() -> &'static Mutex<HashMap<String, (u64, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (u64, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stream_options_unsupported_table() -> &'static Mutex<HashMap<String, (bool, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (bool, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn is_stream_options_unsupported(url: &str) -> bool {
    let mut table = stream_options_unsupported_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, url, Instant::now(), CAPABILITY_CACHE_TTL).unwrap_or(false)
}

pub(super) fn mark_stream_options_unsupported(url: &str) {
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
    if is_local_props_probed(url) {
        return cached_local_total_slots(url);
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
        mark_local_props_probed(url);
        return cached_local_total_slots(url);
    }
    const MAX_PROPS_BYTES: usize = 256 * 1024;
    let body: Value = read_bounded_json_response(resp, MAX_PROPS_BYTES, Duration::from_millis(350))
        .await
        .ok()?;
    mark_local_props_probed(url);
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
        .filter(|&n| n > 0);
    if let Some(s) = slots {
        record_local_total_slots(url, s);
    }
    slots.or_else(|| cached_local_total_slots(url))
}

fn text_only_endpoints() -> &'static Mutex<HashMap<String, ((), Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, ((), Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn endpoint_model_key(url: &str, model: &str) -> String {
    format!("{url}\0{model}")
}

pub(super) fn is_endpoint_text_only(url: &str, model: &str) -> bool {
    let key = endpoint_model_key(url, model);
    let mut table = text_only_endpoints()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, &key, Instant::now(), CAPABILITY_CACHE_TTL).is_some()
}

pub(super) fn mark_endpoint_text_only(url: &str, model: &str) {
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
fn endpoint_rate_limit_table() -> &'static Mutex<HashMap<String, (RateLimitSnapshot, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (RateLimitSnapshot, Instant)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Stores the latest observed HTTP rate-limit/quota headers for `completions_url`.
pub fn record_endpoint_rate_limit(completions_url: &str, snapshot: RateLimitSnapshot) {
    let mut table = endpoint_rate_limit_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    insert_cached_ttl(
        &mut table,
        completions_url.to_string(),
        snapshot,
        Instant::now(),
        CAPABILITY_CACHE_MAX_ENTRIES,
        RATE_LIMIT_CACHE_TTL,
    );
}

/// Returns the latest non-expired HTTP rate-limit/quota snapshot observed for `completions_url`.
pub fn latest_endpoint_rate_limit(completions_url: &str) -> Option<RateLimitSnapshot> {
    let mut table = endpoint_rate_limit_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, completions_url, Instant::now(), RATE_LIMIT_CACHE_TTL)
}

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
        let mut probed_table = local_props_probed_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        probed_table.remove(orig);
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
    {
        let mut table = endpoint_rate_limit_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table.retain(|k, _| {
            k != url && !(origin.is_some() && local_origin_key(k) == origin)
        });
    }
}
