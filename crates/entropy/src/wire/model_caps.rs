//! Provider-reported model capabilities (native tool calling, vision, audio, thinking) read from
//! payloads Entropy already fetches from local servers — `llama-server` `GET /props`
//! (`chat_template_caps`, `modalities`) and Ollama `POST /api/show` (`capabilities`).
//!
//! Nothing here issues its own request: the existing best-effort probes record what they parsed,
//! and readers consult the TTL cache. An unknown capability stays `None` so callers never treat a
//! missing field as "unsupported".

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use serde_json::Value;

use super::capabilities::{
    CAPABILITY_CACHE_MAX_ENTRIES, CAPABILITY_CACHE_TTL, get_cached_ttl, insert_cached_ttl,
    local_origin_key,
};
use crate::models::is_local_url;

/// Capabilities a local inference server reports for its loaded model. `None` means the server
/// didn't say; only `Some(false)` is evidence that a capability is absent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalModelCapabilities {
    /// Chat template / model accepts native OpenAI-style `tools` and emits structured tool calls.
    pub tools: Option<bool>,
    /// Chat template supports several tool calls in one assistant turn.
    pub parallel_tool_calls: Option<bool>,
    /// Model accepts image input (`llama-server` loaded with `--mmproj`, Ollama `vision`).
    pub vision: Option<bool>,
    /// Model accepts audio input.
    pub audio: Option<bool>,
    /// Model supports a thinking/reasoning mode.
    pub thinking: Option<bool>,
}

impl LocalModelCapabilities {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Fills fields that are still unknown in `self` from `other`.
    fn fill_from(&mut self, other: Self) {
        self.tools = self.tools.or(other.tools);
        self.parallel_tool_calls = self.parallel_tool_calls.or(other.parallel_tool_calls);
        self.vision = self.vision.or(other.vision);
        self.audio = self.audio.or(other.audio);
        self.thinking = self.thinking.or(other.thinking);
    }
}

/// Parses `chat_template_caps` and `modalities` from a `llama-server` `GET /props` payload.
///
/// `supports_tools` / `supports_tool_calls` count as native tool support when either is `true`;
/// when the caps object lists them and neither is `true`, tools are reported unsupported.
pub fn parse_llama_props_capabilities(body: &Value) -> LocalModelCapabilities {
    let mut caps = LocalModelCapabilities::default();
    if let Some(tpl) = body.get("chat_template_caps").and_then(Value::as_object) {
        let flags: Vec<bool> = ["supports_tools", "supports_tool_calls"]
            .iter()
            .filter_map(|k| tpl.get(*k).and_then(Value::as_bool))
            .collect();
        if !flags.is_empty() {
            caps.tools = Some(flags.iter().any(|&b| b));
        }
        caps.parallel_tool_calls = tpl
            .get("supports_parallel_tool_calls")
            .and_then(Value::as_bool);
        caps.thinking = tpl
            .get("supports_thinking")
            .or_else(|| tpl.get("supports_reasoning"))
            .and_then(Value::as_bool);
    }
    if let Some(modalities) = body.get("modalities").and_then(Value::as_object) {
        caps.vision = modalities.get("vision").and_then(Value::as_bool);
        caps.audio = modalities.get("audio").and_then(Value::as_bool);
    }
    caps
}

/// Parses Ollama's `POST /api/show` `capabilities` list (e.g. `["completion", "tools", "vision"]`).
///
/// Only a non-empty list is treated as authoritative; absent tokens then mean "unsupported".
/// Embedding-only models report nothing so they aren't flagged as tool-less chat models.
pub fn parse_ollama_show_capabilities(body: &Value) -> LocalModelCapabilities {
    let Some(list) = body.get("capabilities").and_then(Value::as_array) else {
        return LocalModelCapabilities::default();
    };
    let tokens: HashSet<String> = list
        .iter()
        .filter_map(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase().replace('-', "_"))
        .filter(|s| !s.is_empty())
        .collect();
    let is_chat = tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "completion" | "chat" | "tools" | "tool" | "vision" | "thinking" | "insert"
        )
    });
    if !is_chat {
        return LocalModelCapabilities::default();
    }
    let has = |names: &[&str]| Some(names.iter().any(|n| tokens.contains(*n)));
    LocalModelCapabilities {
        tools: has(&["tools", "tool"]),
        parallel_tool_calls: None,
        vision: has(&["vision"]),
        audio: has(&["audio"]),
        thinking: has(&["thinking", "reasoning"]),
    }
}

type CapsTable = HashMap<String, (LocalModelCapabilities, Instant)>;

fn caps_table() -> &'static Mutex<CapsTable> {
    static TABLE: OnceLock<Mutex<CapsTable>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn caps_key(origin: &str, model: Option<&str>) -> String {
    match model.map(str::trim).filter(|m| !m.is_empty()) {
        Some(m) => format!("{origin}\0{m}"),
        None => origin.to_string(),
    }
}

/// Records provider-reported capabilities for a local server. `model: None` stores them for the
/// whole origin (single-model `llama-server`); `Some(model)` scopes them to one model (Ollama).
pub fn record_local_model_capabilities(
    url: &str,
    model: Option<&str>,
    caps: LocalModelCapabilities,
) {
    if caps.is_empty() || !is_local_url(url) {
        return;
    }
    let Some(origin) = local_origin_key(url) else {
        return;
    };
    let mut table = caps_table().lock().unwrap_or_else(|e| e.into_inner());
    insert_cached_ttl(
        &mut table,
        caps_key(&origin, model),
        caps,
        Instant::now(),
        CAPABILITY_CACHE_MAX_ENTRIES,
        CAPABILITY_CACHE_TTL,
    );
}

/// Returns cached provider-reported capabilities for `model` on the local server behind `url`,
/// preferring model-scoped entries and falling back to origin-wide ones.
pub fn cached_local_model_capabilities(url: &str, model: &str) -> Option<LocalModelCapabilities> {
    if !is_local_url(url) {
        return None;
    }
    let origin = local_origin_key(url)?;
    let now = Instant::now();
    let mut table = caps_table().lock().unwrap_or_else(|e| e.into_inner());
    let scoped = get_cached_ttl(
        &mut table,
        &caps_key(&origin, Some(model)),
        now,
        CAPABILITY_CACHE_TTL,
    );
    let global = get_cached_ttl(&mut table, &origin, now, CAPABILITY_CACHE_TTL);
    match (scoped, global) {
        (Some(mut s), Some(g)) => {
            s.fill_from(g);
            Some(s)
        }
        (s, g) => s.or(g),
    }
}

/// `true` when the local server explicitly reports that `model` can't take image input.
pub(super) fn reports_no_vision(url: &str, model: &str) -> bool {
    cached_local_model_capabilities(url, model).is_some_and(|c| c.vision == Some(false))
}

/// Drops cached capabilities for every model on the local origin behind `url`.
pub(super) fn clear_local_model_capabilities(url: &str) {
    let Some(origin) = local_origin_key(url) else {
        return;
    };
    let prefix = format!("{origin}\0");
    let mut table = caps_table().lock().unwrap_or_else(|e| e.into_inner());
    table.retain(|k, _| k != &origin && !k.starts_with(&prefix));
    let mut noticed = noticed_table().lock().unwrap_or_else(|e| e.into_inner());
    noticed.retain(|k| k != &origin && !k.starts_with(&prefix));
}

/// User-facing explanation when the server reports that `model`'s chat template has no native
/// tool calling, or `None` when tools are supported or unknown.
pub fn local_tool_support_warning(url: &str, model: &str) -> Option<String> {
    let caps = cached_local_model_capabilities(url, model)?;
    (caps.tools == Some(false)).then(|| {
        format!(
            "The server reports that `{model}`'s chat template has no native tool-call support, so \
             Entropy can only recover tool calls the model writes as text (`<tool_call>…`), which is \
             less reliable. For llama-server, start it with `--jinja` or use a GGUF whose template \
             supports tools; on Ollama, pick a model tagged `tools`."
        )
    })
}

fn noticed_table() -> &'static Mutex<HashSet<String>> {
    static TABLE: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Like [`local_tool_support_warning`], but returns the notice only the first time per local
/// origin and model in this process, so reconnects don't repeat it.
pub fn take_local_tool_support_notice(url: &str, model: &str) -> Option<String> {
    let warning = local_tool_support_warning(url, model)?;
    let key = caps_key(&local_origin_key(url)?, Some(model));
    let mut noticed = noticed_table().lock().unwrap_or_else(|e| e.into_inner());
    noticed.insert(key).then_some(warning)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_llama_props_template_caps_and_modalities() {
        let props = json!({
            "total_slots": 1,
            "chat_template_caps": {
                "supports_tools": false,
                "supports_tool_calls": true,
                "supports_parallel_tool_calls": false,
                "supports_system_role": true
            },
            "modalities": { "vision": false, "audio": false }
        });
        let caps = parse_llama_props_capabilities(&props);
        assert_eq!(caps.tools, Some(true));
        assert_eq!(caps.parallel_tool_calls, Some(false));
        assert_eq!(caps.vision, Some(false));
        assert_eq!(caps.audio, Some(false));
        assert_eq!(caps.thinking, None);

        let no_tools = json!({
            "chat_template_caps": { "supports_tools": false, "supports_tool_calls": false },
            "modalities": { "vision": true }
        });
        let caps = parse_llama_props_capabilities(&no_tools);
        assert_eq!(caps.tools, Some(false));
        assert_eq!(caps.vision, Some(true));
        assert_eq!(caps.audio, None);

        // Older builds without these fields report nothing rather than "unsupported".
        let legacy = json!({ "default_generation_settings": { "n_ctx": 4096 } });
        assert!(parse_llama_props_capabilities(&legacy).is_empty());
    }

    #[test]
    fn parses_ollama_show_capabilities_list() {
        let show = json!({
            "capabilities": ["completion", "tools", "thinking"],
            "model_info": { "qwen3.context_length": 40960 }
        });
        let caps = parse_ollama_show_capabilities(&show);
        assert_eq!(caps.tools, Some(true));
        assert_eq!(caps.vision, Some(false));
        assert_eq!(caps.thinking, Some(true));

        let vision =
            parse_ollama_show_capabilities(&json!({ "capabilities": ["completion", "vision"] }));
        assert_eq!(vision.tools, Some(false));
        assert_eq!(vision.vision, Some(true));

        assert!(
            parse_ollama_show_capabilities(&json!({ "capabilities": ["embedding"] })).is_empty()
        );
        assert!(parse_ollama_show_capabilities(&json!({ "capabilities": [] })).is_empty());
        assert!(parse_ollama_show_capabilities(&json!({ "details": {} })).is_empty());
    }

    #[test]
    fn caches_model_scoped_caps_over_origin_caps_and_notices_once() {
        let url = "http://127.0.0.1:18931/v1";
        record_local_model_capabilities(
            url,
            None,
            LocalModelCapabilities {
                tools: Some(true),
                vision: Some(true),
                ..Default::default()
            },
        );
        record_local_model_capabilities(
            url,
            Some("tiny:1b"),
            LocalModelCapabilities {
                tools: Some(false),
                ..Default::default()
            },
        );
        let caps = cached_local_model_capabilities(
            "http://127.0.0.1:18931/v1/chat/completions",
            "tiny:1b",
        )
        .unwrap();
        assert_eq!(caps.tools, Some(false));
        assert_eq!(caps.vision, Some(true), "origin-wide fields fill gaps");
        assert!(!reports_no_vision(url, "tiny:1b"));
        assert!(local_tool_support_warning(url, "other").is_none());

        assert!(take_local_tool_support_notice(url, "tiny:1b").is_some());
        assert!(take_local_tool_support_notice(url, "tiny:1b").is_none());
        assert!(local_tool_support_warning(url, "tiny:1b").is_some());

        clear_local_model_capabilities(url);
        assert!(cached_local_model_capabilities(url, "tiny:1b").is_none());
        // Remote endpoints are never cached.
        record_local_model_capabilities(
            "https://api.example.com/v1",
            None,
            LocalModelCapabilities {
                vision: Some(false),
                ..Default::default()
            },
        );
        assert!(cached_local_model_capabilities("https://api.example.com/v1", "m").is_none());
    }
}
