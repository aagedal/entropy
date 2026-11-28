//! OpenAI-compatible model endpoint helpers: URL normalization and `/v1/models` discovery.

use std::time::Duration;

use anyhow::{Context, bail};
use serde_json::Value;

/// A model reported by an OpenAI-compatible `/v1/models` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    /// Optional context window reported by llama.cpp (`meta.n_ctx_train`) or compatible servers.
    pub context_window: Option<u64>,
}

/// Normalizes a base URL (`http://host:port`, `http://host:port/v1`, or a full completions URL)
/// into its `/v1` API root (without trailing slash).
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if let Some(root) = trimmed.strip_suffix("/chat/completions") {
        return root.to_string();
    }
    if trimmed.ends_with("/v1") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    }
}

/// Returns the `/v1/chat/completions` endpoint URL for `base_url`.
pub fn completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{}/chat/completions", normalize_base_url(trimmed))
    }
}

/// Returns the `/v1/models` endpoint URL for `base_url`.
pub fn models_url(base_url: &str) -> String {
    format!("{}/models", normalize_base_url(base_url))
}

/// Queries `GET /v1/models` on an OpenAI-compatible server with a short timeout.
pub async fn fetch_models(base_url: &str, api_key: &str) -> anyhow::Result<Vec<ModelInfo>> {
    fetch_models_with_timeout(base_url, api_key, Duration::from_secs(5)).await
}

/// Queries `GET /v1/models` with a custom request timeout (useful for fast local probing).
pub async fn fetch_models_with_timeout(
    base_url: &str,
    api_key: &str,
    timeout: Duration,
) -> anyhow::Result<Vec<ModelInfo>> {
    let url = models_url(base_url);
    let client = reqwest::Client::builder().timeout(timeout).build()?;
    let mut req = client.get(&url);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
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
            .or_else(|| item["meta"]["n_ctx_train"].as_u64());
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
    fn parses_openai_and_llamacpp_models() {
        let payload = json!({
            "data": [
                { "id": "qwen3-coder", "meta": { "n_ctx_train": 65536 } },
                { "id": "gemma-4", "context_length": 32768 }
            ]
        });
        let models = parse_models_response(&payload);
        assert_eq!(models.len(), 2);
        assert_eq!(models[0], ModelInfo { id: "qwen3-coder".into(), context_window: Some(65536) });
        assert_eq!(models[1], ModelInfo { id: "gemma-4".into(), context_window: Some(32768) });
    }
}
