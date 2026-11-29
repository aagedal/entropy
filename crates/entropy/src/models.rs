//! OpenAI-compatible model endpoint helpers: built-in provider presets, URL normalization,
//! context-window inference, and `/v1/models` discovery.

use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Desired reasoning / thinking budget for models that support configurable thinking.
///
/// - [`ReasoningEffort::Auto`] leaves server/model defaults untouched (safest across all gateways).
/// - [`ReasoningEffort::Off`] disables thinking tokens where supported (e.g. `reasoning_effort: "none"`
///   and `chat_template_kwargs.enable_thinking = false` on local Qwen3/Gemma/DeepSeek servers).
/// - [`ReasoningEffort::Low`] / [`ReasoningEffort::Medium`] / [`ReasoningEffort::High`] configure
///   native thinking budgets across OpenAI Completions, Anthropic Messages, and OpenAI Responses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReasoningEffort {
    #[default]
    Auto,
    Off,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "off" | "none" | "false" | "0" | "disabled" => Some(Self::Off),
            "low" | "min" | "minimal" => Some(Self::Low),
            "medium" | "med" | "normal" => Some(Self::Medium),
            "high" | "max" => Some(Self::High),
            _ => None,
        }
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn short_label(self) -> &'static str {
        self.config_value()
    }
}

/// Wire protocol used to talk to a model server or cloud API.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WireProtocol {
    /// Standard OpenAI `/v1/chat/completions` (default for local servers & OpenAI-compat gateways).
    #[default]
    OpenAiCompletions,
    /// Native Anthropic `/v1/messages` API (prompt caching, native tool_use/tool_result, thinking).
    AnthropicMessages,
    /// Native OpenAI `/v1/responses` API (Responses streaming, reasoning summaries, function_call).
    OpenAiResponses,
}

impl WireProtocol {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai-completions" | "completions" | "chat" | "chat-completions" => {
                Some(Self::OpenAiCompletions)
            }
            "anthropic-messages" | "anthropic" | "messages" => Some(Self::AnthropicMessages),
            "openai-responses" | "responses" => Some(Self::OpenAiResponses),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenAiCompletions => "chat/completions",
            Self::AnthropicMessages => "anthropic/messages",
            Self::OpenAiResponses => "openai/responses",
        }
    }

    /// Infers the wire protocol from a full endpoint URL.
    pub fn from_endpoint_url(url: &str) -> Self {
        let trimmed = url.trim().trim_end_matches('/').to_ascii_lowercase();
        if trimmed.ends_with("/messages") {
            Self::AnthropicMessages
        } else if trimmed.ends_with("/responses") {
            Self::OpenAiResponses
        } else {
            Self::OpenAiCompletions
        }
    }
}

/// A built-in local or cloud provider preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderPreset {
    /// Short canonical identifier used in CLI flags, `/connect <id>`, and `config.toml`.
    pub id: &'static str,
    /// Human-readable display name shown in the TUI header and provider switcher.
    pub label: &'static str,
    /// Normalized API base URL.
    pub base_url: &'static str,
    /// Native wire protocol for this provider.
    pub wire: WireProtocol,
    /// Standard environment variable holding the API key (`None` for local keyless servers).
    pub api_key_env: Option<&'static str>,
    /// Suggested fallback model ID when `/v1/models` is empty or the user hasn't picked one yet.
    pub default_model: Option<&'static str>,
    /// Whether this preset targets a local inference server.
    pub is_local: bool,
}

/// Built-in local and cloud provider presets.
///
/// Local servers are listed first (matching Entropy's local-model-first focus), followed by
/// major cloud API providers. Anthropic uses native Messages API (with prompt caching) and
/// OpenAI uses native Responses API by default; both can be overridden via `wire = ...`.
pub const BUILTIN_PROVIDERS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "superviser",
        label: "Agent Superviser",
        base_url: "http://127.0.0.1:8787/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "llama-server",
        label: "llama-server",
        base_url: "http://127.0.0.1:8080/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "lmstudio",
        label: "LM Studio",
        base_url: "http://127.0.0.1:1234/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "ollama",
        label: "Ollama",
        base_url: "http://127.0.0.1:11434/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "omlx",
        label: "oMLX",
        base_url: "http://127.0.0.1:8000/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "openai",
        label: "OpenAI",
        base_url: "https://api.openai.com/v1",
        wire: WireProtocol::OpenAiResponses,
        api_key_env: Some("OPENAI_API_KEY"),
        default_model: Some("gpt-5"),
        is_local: false,
    },
    ProviderPreset {
        id: "anthropic",
        label: "Anthropic",
        base_url: "https://api.anthropic.com/v1",
        wire: WireProtocol::AnthropicMessages,
        api_key_env: Some("ANTHROPIC_API_KEY"),
        default_model: Some("claude-sonnet-4-5"),
        is_local: false,
    },
    ProviderPreset {
        id: "openrouter",
        label: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("OPENROUTER_API_KEY"),
        default_model: Some("anthropic/claude-sonnet-4.5"),
        is_local: false,
    },
    ProviderPreset {
        id: "gemini",
        label: "Google Gemini",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("GEMINI_API_KEY"),
        default_model: Some("gemini-2.5-pro"),
        is_local: false,
    },
    ProviderPreset {
        id: "deepseek",
        label: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("DEEPSEEK_API_KEY"),
        default_model: Some("deepseek-chat"),
        is_local: false,
    },
    ProviderPreset {
        id: "groq",
        label: "Groq",
        base_url: "https://api.groq.com/openai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("GROQ_API_KEY"),
        default_model: Some("llama-3.3-70b-versatile"),
        is_local: false,
    },
    ProviderPreset {
        id: "xai",
        label: "xAI",
        base_url: "https://api.x.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("XAI_API_KEY"),
        default_model: Some("grok-3"),
        is_local: false,
    },
    ProviderPreset {
        id: "mistral",
        label: "Mistral",
        base_url: "https://api.mistral.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("MISTRAL_API_KEY"),
        default_model: Some("codestral-latest"),
        is_local: false,
    },
    ProviderPreset {
        id: "together",
        label: "Together",
        base_url: "https://api.together.xyz/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("TOGETHER_API_KEY"),
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "fireworks",
        label: "Fireworks",
        base_url: "https://api.fireworks.ai/inference/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("FIREWORKS_API_KEY"),
        default_model: None,
        is_local: false,
    },
];

/// Looks up a built-in provider preset by canonical ID or common alias (case-insensitive).
pub fn find_provider_preset(name: &str) -> Option<&'static ProviderPreset> {
    let key = name.trim().to_ascii_lowercase();
    let canonical = match key.as_str() {
        "claude" => "anthropic",
        "google" | "google-gemini" => "gemini",
        "llama" | "llamacpp" | "llama.cpp" => "llama-server",
        "lm-studio" | "lm_studio" => "lmstudio",
        "agent-superviser" | "agent_superviser" => "superviser",
        "grok" => "xai",
        other => other,
    };
    BUILTIN_PROVIDERS.iter().find(|p| p.id == canonical)
}

/// Finds a built-in provider preset matching a normalized base URL, if any.
pub fn find_provider_by_url(base_url: &str) -> Option<&'static ProviderPreset> {
    let norm = normalize_base_url(base_url).to_ascii_lowercase();
    BUILTIN_PROVIDERS.iter().find(|p| {
        let p_norm = p.base_url.to_ascii_lowercase();
        norm == p_norm || (p.is_local && norm.replace("localhost", "127.0.0.1") == p_norm)
    })
}

/// Best-effort context window hint for well-known cloud models when `/v1/models` omits it.
pub fn infer_context_window(model_id: &str) -> Option<u64> {
    let m = model_id.trim().to_ascii_lowercase();
    if m.is_empty() {
        return None;
    }
    if m.contains("gemini-2") || m.contains("gemini-1.5") || m.contains("gemini-3") {
        return Some(1_048_576);
    }
    if m.contains("claude-") {
        return Some(200_000);
    }
    if m.contains("gpt-5") {
        return Some(272_000);
    }
    if m.contains("gpt-4.1") {
        return Some(1_047_576);
    }
    if m.contains("gpt-4o") || m.contains("o1") || m.contains("o3") || m.contains("o4") {
        return Some(128_000);
    }
    if m.contains("deepseek") {
        return Some(128_000);
    }
    if m.contains("grok-3") || m.contains("grok-4") {
        return Some(131_072);
    }
    if m.contains("codestral") || m.contains("devstral") || m.contains("mistral-large") {
        return Some(128_000);
    }
    if m.contains("llama-3.3") || m.contains("llama-3.1") || m.contains("qwen3") {
        return Some(128_000);
    }
    None
}

/// A model reported by an OpenAI-compatible `/v1/models` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    /// Optional context window reported by llama.cpp (`meta.n_ctx_train`) or compatible servers.
    pub context_window: Option<u64>,
}

/// Normalizes a base URL (`http://host:port`, `http://host:port/v1`, `.../v1beta/openai`, or a
/// full `/chat/completions`, `/messages`, or `/responses` URL) into its API root (without trailing slash).
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    for suffix in ["/chat/completions", "/messages", "/responses"] {
        if let Some(root) = trimmed.strip_suffix(suffix) {
            return root.to_string();
        }
    }
    if has_api_root_suffix(trimmed) {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    }
}

fn has_api_root_suffix(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.ends_with("/v1")
        || lower.ends_with("/v2")
        || lower.ends_with("/v3")
        || lower.ends_with("/v4")
        || lower.ends_with("/openai")
        || lower.ends_with("/v1beta")
}

/// Returns the `/chat/completions` endpoint URL for `base_url`.
pub fn completions_url(base_url: &str) -> String {
    endpoint_url(base_url, WireProtocol::OpenAiCompletions)
}

/// Returns the full request endpoint URL for `base_url` and `wire`.
pub fn endpoint_url(base_url: &str, wire: WireProtocol) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    match wire {
        WireProtocol::OpenAiCompletions => {
            if trimmed.ends_with("/chat/completions") {
                trimmed.to_string()
            } else {
                format!("{}/chat/completions", normalize_base_url(trimmed))
            }
        }
        WireProtocol::AnthropicMessages => {
            if trimmed.ends_with("/messages") {
                trimmed.to_string()
            } else {
                format!("{}/messages", normalize_base_url(trimmed))
            }
        }
        WireProtocol::OpenAiResponses => {
            if trimmed.ends_with("/responses") {
                trimmed.to_string()
            } else {
                format!("{}/responses", normalize_base_url(trimmed))
            }
        }
    }
}

/// Returns the `/models` endpoint URL for `base_url`.
pub fn models_url(base_url: &str) -> String {
    format!("{}/models", normalize_base_url(base_url))
}

/// Queries `GET /models` on an OpenAI-compatible server with a short timeout.
pub async fn fetch_models(base_url: &str, api_key: &str) -> anyhow::Result<Vec<ModelInfo>> {
    fetch_models_with_timeout(base_url, api_key, Duration::from_secs(5)).await
}

/// Queries `GET /models` with a custom request timeout (useful for fast local probing).
pub async fn fetch_models_with_timeout(
    base_url: &str,
    api_key: &str,
    timeout: Duration,
) -> anyhow::Result<Vec<ModelInfo>> {
    let url = models_url(base_url);
    let client = reqwest::Client::builder().timeout(timeout).build()?;
    let mut req = client.get(&url);
    let key = api_key.trim();
    if !key.is_empty() {
        req = req.bearer_auth(key);
        // Anthropic's `/v1/models` endpoint uses `x-api-key` + `anthropic-version`.
        if url.contains("api.anthropic.com") {
            req = req
                .header("x-api-key", key)
                .header("anthropic-version", "2023-06-01");
        }
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("couldn't reach {url}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        bail!("GET {url} returned {status}: {text}");
    }
    let body: Value = resp.json().await.context("invalid JSON from /v1/models")?;
    Ok(parse_models_response(&body))
}

/// Parses OpenAI `/v1/models` (`{"data": [...]}`) or llama.cpp (`{"models": [...]}`) responses.
pub fn parse_models_response(body: &Value) -> Vec<ModelInfo> {
    let items = body["data"]
        .as_array()
        .or_else(|| body["models"].as_array());
    let Some(items) = items else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let Some(id) = item["id"]
            .as_str()
            .or_else(|| item["model"].as_str())
            .or_else(|| item["name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let context_window = item["context_window"]
            .as_u64()
            .or_else(|| item["context_length"].as_u64())
            .or_else(|| item["max_context_length"].as_u64())
            .or_else(|| item["meta"]["n_ctx"].as_u64())
            .or_else(|| item["meta"]["n_ctx_train"].as_u64())
            .or_else(|| infer_context_window(id));
        out.push(ModelInfo {
            id: id.to_string(),
            context_window,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_base_and_completions_urls() {
        assert_eq!(normalize_base_url("http://127.0.0.1:8787"), "http://127.0.0.1:8787/v1");
        assert_eq!(normalize_base_url("http://127.0.0.1:8787/v1/"), "http://127.0.0.1:8787/v1");
        assert_eq!(
            normalize_base_url("https://generativelanguage.googleapis.com/v1beta/openai/"),
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
        assert_eq!(
            completions_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert_eq!(
            completions_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            completions_url("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(models_url("http://127.0.0.1:8787/v1"), "http://127.0.0.1:8787/v1/models");
    }

    #[test]
    fn finds_provider_presets_and_aliases() {
        assert_eq!(find_provider_preset("claude").unwrap().id, "anthropic");
        assert_eq!(find_provider_preset("OpenRouter").unwrap().api_key_env, Some("OPENROUTER_API_KEY"));
        assert_eq!(find_provider_preset("google").unwrap().id, "gemini");
        assert_eq!(find_provider_preset("llama.cpp").unwrap().id, "llama-server");
        assert_eq!(
            find_provider_by_url("http://localhost:11434").unwrap().id,
            "ollama"
        );
    }

    #[test]
    fn parses_openai_and_llamacpp_models() {
        let payload = json!({
            "data": [
                { "id": "qwen3-coder", "meta": { "n_ctx": 65536, "n_ctx_train": 262144 } },
                { "id": "gemma-4", "context_length": 32768 },
                { "id": "claude-sonnet-4-5" }
            ]
        });
        let models = parse_models_response(&payload);
        assert_eq!(models.len(), 3);
        assert_eq!(models[0], ModelInfo { id: "qwen3-coder".into(), context_window: Some(65536) });
        assert_eq!(models[1], ModelInfo { id: "gemma-4".into(), context_window: Some(32768) });
        assert_eq!(models[2], ModelInfo { id: "claude-sonnet-4-5".into(), context_window: Some(200_000) });
    }
}
