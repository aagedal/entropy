//! Endpoint resolution and local server auto-discovery for the standalone Entropy TUI.
//!
//! When `--url` / `ENTROPY_BASE_URL` / `OPENAI_BASE_URL` isn't explicitly set (or when the user
//! runs `/connect` with no arguments), probes common local servers in parallel:
//! 1. Agent Superviser guarded API (`http://127.0.0.1:8787/v1`, automatically reading its local key)
//! 2. `llama-server` (`http://127.0.0.1:8080/v1`)
//! 3. LM Studio (`http://127.0.0.1:1234/v1`)
//! 4. Ollama (`http://127.0.0.1:11434/v1`)
//! 5. oMLX (`http://127.0.0.1:8000/v1`)

use std::time::Duration;

use entropy::{ModelEndpoint, ModelInfo, completions_url, models};
use futures_util::future::join_all;

pub const DEFAULT_CONTEXT_WINDOW: u64 = 65_536;

/// Resolved connection configuration for the TUI.
#[derive(Debug, Clone)]
pub struct Connection {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub context_window: u64,
    pub available_models: Vec<ModelInfo>,
    /// Human-readable source label, e.g. `"Agent Superviser"`, `"llama-server"`, `"configured"`.
    pub source_label: String,
    /// Whether the last `/v1/models` probe reached this server.
    pub reachable: bool,
    /// Optional status note if the server was unreachable or had no loaded models.
    pub startup_warning: Option<String>,
}

impl Connection {
    pub fn endpoint(&self) -> ModelEndpoint {
        ModelEndpoint {
            completions_url: completions_url(&self.base_url),
            api_key: self.api_key.clone(),
            model: self.model.clone(),
            context_window: self.context_window,
        }
    }

    pub fn is_ready(&self) -> bool {
        !self.base_url.trim().is_empty() && !self.model.trim().is_empty()
    }
}

/// Resolves the model endpoint from explicit arguments or parallel local probes.
pub async fn resolve_connection(
    url_arg: Option<String>,
    api_key_arg: Option<String>,
    model_arg: Option<String>,
    context_arg: Option<u64>,
) -> Connection {
    if let Some(raw_url) = url_arg.filter(|s| !s.trim().is_empty()) {
        let base_url = models::normalize_base_url(&raw_url);
        let api_key = api_key_arg
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                if base_url.contains("127.0.0.1:8787") || base_url.contains("localhost:8787") {
                    read_superviser_local_key()
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let label = label_for_url(&base_url);
        return finalize_connection(base_url, api_key, model_arg, context_arg, label).await;
    }

    // Auto-probe common local endpoints in parallel (preserves priority order without adding latency).
    let probe_timeout = Duration::from_millis(650);
    let superviser_key = api_key_arg
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(read_superviser_local_key)
        .unwrap_or_default();
    let generic_key = api_key_arg.unwrap_or_default();

    let candidates: Vec<(&str, String, &str)> = vec![
        ("http://127.0.0.1:8787/v1", superviser_key.clone(), "Agent Superviser"),
        ("http://127.0.0.1:8080/v1", generic_key.clone(), "llama-server"),
        ("http://127.0.0.1:1234/v1", generic_key.clone(), "LM Studio"),
        ("http://127.0.0.1:11434/v1", generic_key.clone(), "Ollama"),
        ("http://127.0.0.1:8000/v1", generic_key, "oMLX"),
    ];

    let probes = candidates.iter().map(|(base, key, _)| {
        models::fetch_models_with_timeout(base, key, probe_timeout)
    });
    let results = join_all(probes).await;

    // Prefer the first reachable server that actually has at least one loaded model.
    let mut reachable_empty: Option<(&str, &str, &str)> = None;
    for ((base, key, label), res) in candidates.iter().zip(results) {
        if let Ok(found) = res {
            if !found.is_empty() {
                let picked = pick_model(model_arg.as_deref(), &found);
                let ctx = context_arg
                    .or_else(|| {
                        found
                            .iter()
                            .find(|m| m.id == picked)
                            .and_then(|m| m.context_window)
                    })
                    .unwrap_or(DEFAULT_CONTEXT_WINDOW);
                return Connection {
                    base_url: (*base).to_string(),
                    api_key: key.clone(),
                    model: picked,
                    context_window: ctx,
                    available_models: found,
                    source_label: (*label).to_string(),
                    reachable: true,
                    startup_warning: None,
                };
            } else if reachable_empty.is_none() {
                reachable_empty = Some((base, key.as_str(), label));
            }
        }
    }

    if let Some((base, key, label)) = reachable_empty {
        return Connection {
            base_url: base.to_string(),
            api_key: key.to_string(),
            model: model_arg.unwrap_or_default(),
            context_window: context_arg.unwrap_or(DEFAULT_CONTEXT_WINDOW),
            available_models: Vec::new(),
            source_label: label.to_string(),
            reachable: true,
            startup_warning: Some(format!(
                "Connected to {label} ({base}), but no model is loaded yet. Load a model and press Ctrl+O (or run `/model`)."
            )),
        };
    }

    // Fallback: open cleanly even if no local server is running yet.
    Connection {
        base_url: "http://127.0.0.1:8787/v1".to_string(),
        api_key: superviser_key,
        model: model_arg.unwrap_or_default(),
        context_window: context_arg.unwrap_or(DEFAULT_CONTEXT_WINDOW),
        available_models: Vec::new(),
        source_label: "offline".into(),
        reachable: false,
        startup_warning: Some(
            "No local model server detected (probed Agent Superviser :8787, llama-server :8080, LM Studio :1234, Ollama :11434, oMLX :8000). Start a server and run `/connect` or `/connect <url>`."
                .into(),
        ),
    }
}

async fn finalize_connection(
    base_url: String,
    api_key: String,
    model_arg: Option<String>,
    context_arg: Option<u64>,
    source_label: String,
) -> Connection {
    match models::fetch_models_with_timeout(&base_url, &api_key, Duration::from_secs(2)).await {
        Ok(found) => {
            let picked = pick_model(model_arg.as_deref(), &found);
            let ctx = context_arg
                .or_else(|| {
                    found
                        .iter()
                        .find(|m| m.id == picked)
                        .and_then(|m| m.context_window)
                })
                .unwrap_or(DEFAULT_CONTEXT_WINDOW);
            let warning = if picked.is_empty() {
                Some(format!(
                    "Connected to {base_url}, but `/v1/models` returned no loaded models. Load a model and run `/model`."
                ))
            } else {
                None
            };
            Connection {
                base_url,
                api_key,
                model: picked,
                context_window: ctx,
                available_models: found,
                source_label,
                reachable: true,
                startup_warning: warning,
            }
        }
        Err(err) => {
            let model = model_arg.unwrap_or_default();
            let warning = Some(format!(
                "Server at {base_url} is unreachable ({err:#}). Start it, or run `/connect` to auto-detect a running local server (or `/connect <url>`)."
            ));
            Connection {
                base_url,
                api_key,
                model,
                context_window: context_arg.unwrap_or(DEFAULT_CONTEXT_WINDOW),
                available_models: Vec::new(),
                source_label,
                reachable: false,
                startup_warning: warning,
            }
        }
    }
}

fn label_for_url(base_url: &str) -> String {
    if base_url.contains(":8787") {
        "Agent Superviser".into()
    } else if base_url.contains(":8080") {
        "llama-server".into()
    } else if base_url.contains(":1234") {
        "LM Studio".into()
    } else if base_url.contains(":11434") {
        "Ollama".into()
    } else if base_url.contains(":8000") {
        "oMLX".into()
    } else {
        "configured".into()
    }
}

fn pick_model(requested: Option<&str>, available: &[ModelInfo]) -> String {
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return req.to_string();
    }
    available
        .first()
        .map(|m| m.id.clone())
        .unwrap_or_default()
}

/// Opportunistically reads Agent Superviser's local API key file if present on this machine.
fn read_superviser_local_key() -> Option<String> {
    let dirs = directories::ProjectDirs::from("me", "aagedal", "AgentSuperviser")?;
    let key_path = dirs.data_dir().join("keys").join("local-api-key");
    let raw = std::fs::read_to_string(key_path).ok()?;
    let key = raw.trim();
    (!key.is_empty()).then(|| key.to_string())
}
