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

pub(super) const CAPABILITY_CACHE_MAX_ENTRIES: usize = 256;
pub(super) const CAPABILITY_CACHE_TTL: Duration = Duration::from_secs(10 * 60);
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

/// Live local inference server telemetry discovered from `llama-server` (`/props`, `/slots`),
/// Ollama (`/api/ps`), or Unsloth Studio (`:8888`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalServerTelemetry {
    pub backend_kind: Option<String>,
    pub model_quant: Option<String>,
    pub parameter_size: Option<String>,
    pub vram_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
    pub total_slots: Option<usize>,
    pub busy_slots: Option<usize>,
    pub n_ctx: Option<u64>,
    pub kv_quant: Option<String>,
}

impl LocalServerTelemetry {
    pub fn is_empty(&self) -> bool {
        self.model_quant.is_none()
            && self.parameter_size.is_none()
            && self.vram_bytes.is_none()
            && self.total_bytes.is_none()
            && self.total_slots.is_none()
            && self.n_ctx.is_none()
            && self.kv_quant.is_none()
    }

    pub fn merge(&mut self, other: Self) {
        if self.backend_kind.is_none() {
            self.backend_kind = other.backend_kind;
        }
        if other.model_quant.is_some() {
            self.model_quant = other.model_quant;
        }
        if other.parameter_size.is_some() {
            self.parameter_size = other.parameter_size;
        }
        if other.vram_bytes.is_some() {
            self.vram_bytes = other.vram_bytes;
        }
        if other.total_bytes.is_some() {
            self.total_bytes = other.total_bytes;
        }
        if other.total_slots.is_some() {
            self.total_slots = other.total_slots;
        }
        if other.busy_slots.is_some() {
            self.busy_slots = other.busy_slots;
        }
        if other.n_ctx.is_some() {
            self.n_ctx = other.n_ctx;
        }
        if other.kv_quant.is_some() {
            self.kv_quant = other.kv_quant;
        }
    }

    /// Formats a concise single-line telemetry summary for `/status` and `/context`.
    pub fn summary(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(params) = self.parameter_size.as_deref() {
            parts.push(params.to_string());
        }
        if let Some(quant) = self.model_quant.as_deref() {
            parts.push(quant.to_string());
        }
        if let Some(vram) = self.vram_bytes.filter(|&b| b > 0) {
            let gib = (vram as f64) / (1024.0 * 1024.0 * 1024.0);
            parts.push(format!("{gib:.1} GiB VRAM"));
        } else if let Some(total) = self.total_bytes.filter(|&b| b > 0) {
            let gib = (total as f64) / (1024.0 * 1024.0 * 1024.0);
            parts.push(format!("{gib:.1} GiB RAM"));
        }
        if let Some(total) = self.total_slots.filter(|&n| n > 0) {
            if let Some(busy) = self.busy_slots {
                parts.push(format!("{busy}/{total} slots busy"));
            } else {
                parts.push(format!("{total} slot{}", if total == 1 { "" } else { "s" }));
            }
        }
        if let Some(kv) = self.kv_quant.as_deref() {
            parts.push(format!("KV {kv}"));
        }
        if let Some(n_ctx) = self.n_ctx.filter(|&n| n > 0) {
            if n_ctx >= 1_024 && n_ctx.is_multiple_of(1_024) {
                parts.push(format!("{}k n_ctx", n_ctx / 1_024));
            } else {
                parts.push(format!("{n_ctx} n_ctx"));
            }
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    }
}

fn infer_quant_tag(text: &str) -> Option<String> {
    let upper = text.to_ascii_uppercase();
    for token in upper.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let quant_digits_rest = token
            .strip_prefix("IQ")
            .or_else(|| token.strip_prefix('Q'));
        let is_quant = quant_digits_rest
            .is_some_and(|rest| rest.as_bytes().first().is_some_and(u8::is_ascii_digit))
            && token.len() >= 2
            && token.len() <= 12
            && (token.contains('_')
                || token.ends_with("BIT")
                || matches!(
                    token,
                    "Q4_0" | "Q4_1" | "Q5_0" | "Q5_1" | "Q8_0" | "Q4KM" | "Q8" | "Q4"
                ));
        if is_quant
            || matches!(
                token,
                "BF16" | "FP16" | "F16" | "FP8" | "MXFP4" | "NVFP4"
            )
        {
            return Some(token.to_string());
        }
    }
    None
}

/// Extracts [`LocalServerTelemetry`] from a `llama-server` (or Unsloth Studio) `GET /props` payload.
pub fn parse_llama_props_telemetry(body: &Value) -> LocalServerTelemetry {
    let mut out = LocalServerTelemetry {
        backend_kind: Some("llama-server".into()),
        n_ctx: parse_llama_props_n_ctx(body),
        total_slots: body
            .get("total_slots")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0),
        ..Default::default()
    };
    if let Some(model_path) = body
        .get("model_path")
        .or_else(|| body.get("model_alias"))
        .and_then(Value::as_str)
    {
        out.model_quant = infer_quant_tag(model_path);
    }
    if let Some(kv) = body
        .pointer("/default_generation_settings/cache_type_k")
        .or_else(|| body.get("cache_type_k"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.kv_quant = Some(kv.to_string());
    }
    if let Some(vram) = body
        .get("vram_bytes")
        .or_else(|| body.pointer("/gpu/vram_used_bytes"))
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
    {
        out.vram_bytes = Some(vram);
    }
    out
}

/// Parses `llama-server` `GET /slots` JSON array into `(busy_slots, total_slots)`.
pub fn parse_llama_slots_busy(body: &Value) -> Option<(usize, usize)> {
    let arr = body.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let busy = arr
        .iter()
        .filter(|s| {
            s.get("is_processing")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || s.get("state").and_then(Value::as_u64).is_some_and(|st| st > 0)
        })
        .count();
    Some((busy, arr.len()))
}

/// Extracts [`LocalServerTelemetry`] from an Ollama `GET /api/ps` JSON response for `model`
/// (falling back to the first running model when `model` is empty or unmatched).
pub fn parse_ollama_ps_telemetry(body: &Value, model: &str) -> Option<LocalServerTelemetry> {
    let models = body.get("models").and_then(Value::as_array)?;
    if models.is_empty() {
        return None;
    }
    let needle = model.trim();
    let entry = if needle.is_empty() {
        models.first()?
    } else {
        models
            .iter()
            .find(|m| {
                let name = m.get("name").and_then(Value::as_str).unwrap_or("");
                let mid = m.get("model").and_then(Value::as_str).unwrap_or("");
                name.eq_ignore_ascii_case(needle)
                    || mid.eq_ignore_ascii_case(needle)
                    || name.strip_suffix(":latest").is_some_and(|s| s.eq_ignore_ascii_case(needle))
            })
            .or_else(|| models.first())?
    };

    let mut out = LocalServerTelemetry {
        backend_kind: Some("ollama".into()),
        vram_bytes: entry.get("size_vram").and_then(Value::as_u64).filter(|&v| v > 0),
        total_bytes: entry.get("size").and_then(Value::as_u64).filter(|&v| v > 0),
        n_ctx: entry
            .get("context_length")
            .and_then(Value::as_u64)
            .filter(|&n| n > 0),
        parameter_size: entry
            .pointer("/details/parameter_size")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        model_quant: entry
            .pointer("/details/quantization_level")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        ..Default::default()
    };
    if out.model_quant.is_none()
        && let Some(name) = entry.get("name").and_then(Value::as_str)
    {
        out.model_quant = infer_quant_tag(name);
    }
    (!out.is_empty()).then_some(out)
}

fn local_telemetry_table() -> &'static Mutex<HashMap<String, (LocalServerTelemetry, Instant)>> {
    static TABLE: OnceLock<Mutex<HashMap<String, (LocalServerTelemetry, Instant)>>> =
        OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns cached [`LocalServerTelemetry`] for `url`'s local server origin, if known and fresh.
pub fn cached_local_telemetry(url: &str) -> Option<LocalServerTelemetry> {
    if !is_local_url(url) {
        return None;
    }
    let key = local_origin_key(url)?;
    let mut table = local_telemetry_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    get_cached_ttl(&mut table, &key, Instant::now(), CAPABILITY_CACHE_TTL)
}

/// Records or merges [`LocalServerTelemetry`] for `url`'s local server origin.
pub fn record_local_telemetry(url: &str, telemetry: LocalServerTelemetry) {
    if !is_local_url(url) || telemetry.is_empty() {
        return;
    }
    if let Some(key) = local_origin_key(url) {
        let mut table = local_telemetry_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let mut merged = get_cached_ttl(&mut table, &key, now, CAPABILITY_CACHE_TTL)
            .unwrap_or_default();
        merged.merge(telemetry);
        insert_cached_ttl(
            &mut table,
            key,
            merged,
            now,
            CAPABILITY_CACHE_MAX_ENTRIES,
            CAPABILITY_CACHE_TTL,
        );
    }
}

/// Best-effort probe of live local server telemetry (`llama-server` `/slots`, Ollama `/api/ps`,
/// or Unsloth Studio `/props`) with tight 350ms timeouts so startup and turns never stall.
pub async fn probe_local_telemetry(
    url: &str,
    api_key: &str,
    model: &str,
) -> Option<LocalServerTelemetry> {
    if !is_local_url(url) {
        return None;
    }
    let origin = local_origin_key(url)?;
    let key = api_key.trim();

    let is_ollama = origin.ends_with(":11434");
    if is_ollama {
        let ps_url = format!("{origin}/api/ps");
        let mut req = http_client().get(&ps_url).timeout(Duration::from_millis(350));
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
        if let Ok(resp) = req.send().await
            && resp.status().is_success()
            && let Ok(body) =
                read_bounded_json_response(resp, 128 * 1024, Duration::from_millis(350)).await
            && let Some(tel) = parse_ollama_ps_telemetry(&body, model)
        {
            // Do NOT stamp a single Ollama model's `n_ctx` into the origin-wide
            // `local_n_ctx_table` — Ollama serves multiple models with distinct context windows
            // (handled per-model by `probe_ollama_ps_contexts` and `enrich_ollama_model_info`).
            record_local_telemetry(url, tel);
        }
    } else {
        // Probe `/slots` on `llama-server` / Unsloth Studio for live slot occupancy.
        let slots_url = format!("{origin}/slots");
        let mut req = http_client()
            .get(&slots_url)
            .timeout(Duration::from_millis(350));
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
        if let Ok(resp) = req.send().await
            && resp.status().is_success()
            && let Ok(body) =
                read_bounded_json_response(resp, 128 * 1024, Duration::from_millis(350)).await
            && let Some((busy, total)) = parse_llama_slots_busy(&body)
        {
            record_local_total_slots(url, total);
            record_local_telemetry(
                url,
                LocalServerTelemetry {
                    busy_slots: Some(busy),
                    total_slots: Some(total),
                    ..Default::default()
                },
            );
        }
    }
    cached_local_telemetry(url)
}

pub(super) fn local_origin_key(url: &str) -> Option<String> {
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
    super::model_caps::record_local_model_capabilities(
        url,
        None,
        super::model_caps::parse_llama_props_capabilities(&body),
    );
    let props_tel = parse_llama_props_telemetry(&body);
    if !props_tel.is_empty() {
        record_local_telemetry(url, props_tel);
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
    if super::model_caps::reports_no_vision(url, model) {
        return true;
    }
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
    if local {
        super::model_caps::clear_local_model_capabilities(url);
    }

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
        let mut tel_table = local_telemetry_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tel_table.remove(orig);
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

#[cfg(test)]
mod telemetry_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_llama_props_slots_and_ollama_ps_telemetry() {
        let llama_props = json!({
            "model_path": "/models/Qwen4-35B-A3B-UD-IQ4_XS.gguf",
            "total_slots": 2,
            "default_generation_settings": {
                "n_ctx": 65536,
                "cache_type_k": "q8_0"
            }
        });
        let mut tel = parse_llama_props_telemetry(&llama_props);
        assert_eq!(tel.model_quant.as_deref(), Some("IQ4_XS"));
        assert_eq!(tel.kv_quant.as_deref(), Some("q8_0"));
        assert_eq!(tel.n_ctx, Some(65_536));
        assert_eq!(tel.total_slots, Some(2));

        let slots = json!([
            { "id": 0, "is_processing": true },
            { "id": 1, "is_processing": false }
        ]);
        let (busy, total) = parse_llama_slots_busy(&slots).unwrap();
        assert_eq!((busy, total), (1, 2));
        tel.busy_slots = Some(busy);
        let summary = tel.summary().unwrap();
        assert!(summary.contains("IQ4_XS"), "{summary}");
        assert!(summary.contains("1/2 slots busy"), "{summary}");
        assert!(summary.contains("KV q8_0"), "{summary}");
        assert!(summary.contains("64k n_ctx"), "{summary}");

        let ollama_ps = json!({
            "models": [{
                "name": "qwen3.5:9b",
                "model": "qwen3.5:9b",
                "size": 6_442_450_944u64,
                "size_vram": 5_905_580_032u64,
                "context_length": 32768,
                "details": {
                    "parameter_size": "9.0B",
                    "quantization_level": "Q4_K_M"
                }
            }]
        });
        let ol = parse_ollama_ps_telemetry(&ollama_ps, "qwen3.5:9b").unwrap();
        assert_eq!(ol.parameter_size.as_deref(), Some("9.0B"));
        assert_eq!(ol.model_quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(ol.n_ctx, Some(32_768));
        let ol_summary = ol.summary().unwrap();
        assert!(ol_summary.contains("9.0B"), "{ol_summary}");
        assert!(ol_summary.contains("Q4_K_M"), "{ol_summary}");
        assert!(ol_summary.contains("5.5 GiB VRAM"), "{ol_summary}");
        assert!(ol_summary.contains("32k n_ctx"), "{ol_summary}");

        // Model family tokens like `Qwen3_5` must not be misidentified as quantization tags.
        assert_eq!(
            infer_quant_tag("/models/Qwen3_5-35B-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            infer_quant_tag("/models/qwen_32b/model-BF16.gguf").as_deref(),
            Some("BF16")
        );
        assert_eq!(infer_quant_tag("/models/Qwen3_5-35B.gguf"), None);
    }
}
