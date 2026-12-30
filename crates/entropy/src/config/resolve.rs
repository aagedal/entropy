use crate::engine::ModelEndpoint;
use crate::models::{
    ExternalHarnessPreset, ReasoningEffort, ReasoningSummary, RequestOverrides, WireProtocol,
    endpoint_url, find_harness_preset, find_provider_by_url, find_provider_preset,
    infer_context_window, normalize_base_url,
};

use super::{EntropyConfig, ProfileConfig, ResolvedEndpointConfig};

impl EntropyConfig {
    /// Resolves effective endpoint settings from an optional CLI profile/provider override,
    /// the config's active `profile` / `provider`, and any matching built-in provider preset.
    pub fn resolve_endpoint(
        &self,
        cli_profile: Option<&str>,
        cli_provider: Option<&str>,
    ) -> ResolvedEndpointConfig {
        let mut out = ResolvedEndpointConfig::default();

        // 1. Explicit `--provider` beats config profile/provider.
        if let Some(prov_name) = cli_provider.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(preset) = find_provider_preset(prov_name) {
                apply_preset(&mut out, preset);
            } else if let Some(harness_preset) = find_harness_preset(prov_name) {
                apply_harness_preset(&mut out, harness_preset);
            } else if let Some(prof) = self.profiles.get(prov_name) {
                out.profile = Some(prov_name.to_string());
                apply_profile(&mut out, prof, prov_name);
            }
            if out.minimal_context.is_none() {
                out.minimal_context = self.minimal_context;
            }
            return out;
        }

        // 2. Named profile (`--profile` or config `profile = "..."`).
        let cli_profile = cli_profile.map(str::trim).filter(|s| !s.is_empty());
        let selected_profile =
            cli_profile.or_else(|| self.profile.as_deref().map(str::trim).filter(|s| !s.is_empty()));

        if let Some(name) = selected_profile {
            if let Some(prof) = self.profiles.get(name) {
                out.profile = Some(name.to_string());
                apply_profile(&mut out, prof, name);
                // Allow a project config's top-level `model` / `context_window` to refine a profile
                // (e.g. `profile = "openrouter"` + `model = "google/gemini-2.5-pro"` in `.entropy/config.toml`)
                // when the profile itself wasn't overridden via `--profile`.
                if cli_profile.is_none() {
                    self.apply_top_level_refinements(&mut out);
                }
                if out.minimal_context.is_none() {
                    out.minimal_context = self.minimal_context;
                }
                return out;
            }
            // Convenience: if `--profile openrouter` or `profile = "openrouter"` matches a built-in
            // provider or external harness preset, use it and apply top-level refinements when not overridden via CLI.
            if let Some(preset) = find_provider_preset(name) {
                apply_preset(&mut out, preset);
                if cli_profile.is_none() {
                    self.apply_top_level_refinements(&mut out);
                }
                if out.minimal_context.is_none() {
                    out.minimal_context = self.minimal_context;
                }
                return out;
            }
            if let Some(harness_preset) = find_harness_preset(name) {
                apply_harness_preset(&mut out, harness_preset);
                if cli_profile.is_none() {
                    self.apply_top_level_refinements(&mut out);
                }
                if out.minimal_context.is_none() {
                    out.minimal_context = self.minimal_context;
                }
                return out;
            }
            // Do not silently fall through to top-level cloud endpoint/credentials when the user
            // explicitly requested an unknown `--profile` on the CLI (matching `--provider`).
            if cli_profile.is_some() {
                if out.minimal_context.is_none() {
                    out.minimal_context = self.minimal_context;
                }
                return out;
            }
        }

        // 3. Top-level `provider` preset + top-level overrides (`base_url`, `api_key`, `api_key_env`, `model`).
        if let Some(prov_name) = self.provider.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(preset) = find_provider_preset(prov_name) {
                apply_preset(&mut out, preset);
            } else if let Some(harness_preset) = find_harness_preset(prov_name) {
                apply_harness_preset(&mut out, harness_preset);
            }
        }
        if let Some(wire) = self.wire {
            out.wire = Some(wire);
        }
        if let Some(url) = self.base_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            apply_endpoint_url_wire(&mut out, url, self.wire.is_some());
        }
        if let Some(env_name) = self.api_key_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.api_key_env = Some(env_name.to_string());
            // Explicit `api_key_env` overrides any preset's default env var key; clear first so
            // an unset custom env var never falls back to a different default key.
            out.api_key = std::env::var(env_name)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty());
        }
        if let Some(key) = self.api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.api_key = Some(key.to_string());
        }
        if let Some(m) = self.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.model = Some(m.to_string());
        }
        if let Some(ctx) = self.context_window {
            out.context_window = Some(ctx);
        }
        if let Some(effort) = self.reasoning_effort {
            out.reasoning_effort = Some(effort);
        }
        if let Some(first_effort) = self.first_step_effort {
            out.first_step_effort = Some(first_effort);
        }
        if let Some(summary) = self.reasoning_summary {
            out.reasoning_summary = Some(summary);
        }
        if let Some(verbosity) = self.verbosity {
            out.verbosity = Some(verbosity);
        }
        if let Some(warming) = self.cache_warming {
            out.cache_warming = Some(warming);
        }
        if let Some(timeout) = self.stream_idle_timeout_secs {
            out.stream_idle_timeout_secs = Some(timeout);
        }
        if let Some(mc) = self.minimal_context {
            out.minimal_context = Some(mc);
        }
        out.request_overrides.merge_from(&self.top_level_request_overrides());
        out
    }

    /// Resolves a dedicated [`ModelEndpoint`] for read-only sub-agents from `[subagent]`,
    /// falling back to `parent` for any unspecified fields. Returns `None` if `[subagent]` does
    /// not override any endpoint parameters.
    pub fn resolve_subagent_endpoint(&self, parent: &ModelEndpoint) -> Option<ModelEndpoint> {
        let sub = &self.subagent;
        let has_non_empty = |o: &Option<String>| o.as_deref().is_some_and(|s| !s.trim().is_empty());
        let has_endpoint_override = has_non_empty(&sub.profile)
            || has_non_empty(&sub.provider)
            || sub.wire.is_some()
            || has_non_empty(&sub.base_url)
            || has_non_empty(&sub.api_key)
            || has_non_empty(&sub.api_key_env)
            || has_non_empty(&sub.model)
            || sub.context_window.is_some()
            || sub.reasoning_effort.is_some();
        if !has_endpoint_override {
            return None;
        }

        let mut resolved = ResolvedEndpointConfig::default();

        if let Some(name) = sub.profile.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(prof) = self.profiles.get(name) {
                if prof.is_external_harness() {
                    tracing::warn!(
                        profile = name,
                        "ignoring external CLI harness [subagent].profile; sub-agents require an HTTP model endpoint"
                    );
                    return None;
                }
                resolved.profile = Some(name.to_string());
                apply_profile(&mut resolved, prof, name);
            } else if let Some(preset) = find_provider_preset(name) {
                apply_preset(&mut resolved, preset);
            } else {
                tracing::warn!(
                    profile = name,
                    "ignoring unknown [subagent].profile; neither a configured profile nor a built-in preset"
                );
                return None;
            }
        }
        if let Some(prov_name) = sub.provider.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(preset) = find_provider_preset(prov_name) {
                apply_preset(&mut resolved, preset);
            } else {
                tracing::warn!(
                    provider = prov_name,
                    "ignoring unknown [subagent].provider; not a built-in provider preset"
                );
                return None;
            }
        }
        if let Some(wire) = sub.wire {
            resolved.wire = Some(wire);
        }
        if let Some(url) = sub.base_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let new_norm = normalize_base_url(url);
            let target_changed = resolved
                .base_url
                .as_deref()
                .is_some_and(|prev| prev != new_norm)
                || (resolved.base_url.is_none() && resolved.provider.is_some());
            if target_changed {
                resolved.provider = None;
                resolved.wire = sub.wire;
                resolved.raw_endpoint_url = None;
                resolved.api_key = None;
                resolved.api_key_env = None;
                resolved.model = None;
                resolved.context_window = None;
                resolved.request_overrides.headers.clear();
                resolved.request_overrides.extra_body.clear();
            }
            apply_endpoint_url_wire(&mut resolved, url, sub.wire.is_some());
        }
        if let Some(env_name) = sub.api_key_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            resolved.api_key_env = Some(env_name.to_string());
            resolved.api_key = std::env::var(env_name)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty());
        }
        if let Some(key) = sub.api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            resolved.api_key = Some(key.to_string());
        }
        if let Some(m) = sub.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            resolved.model = Some(m.to_string());
        }
        if let Some(ctx) = sub.context_window {
            resolved.context_window = Some(ctx);
        }
        if let Some(effort) = sub.reasoning_effort {
            resolved.reasoning_effort = Some(effort);
        }

        if resolved.external_harness.is_some() {
            return None;
        }
        Some(Self::finalize_resolved_endpoint(resolved, parent))
    }

    /// Resolves a named `[profiles.<name>]` (or built-in provider preset) into a concrete
    /// [`ModelEndpoint`], optionally overriding `model` and `reasoning_effort`, falling back to
    /// `parent` for omitted fields. Used by `/oracle`, custom agent roles, and `[modes]` routing.
    pub fn resolve_profile_endpoint(
        &self,
        profile_name: Option<&str>,
        model_override: Option<&str>,
        effort_override: Option<ReasoningEffort>,
        parent: &ModelEndpoint,
    ) -> Option<ModelEndpoint> {
        let trimmed_prof = profile_name.map(str::trim).filter(|s| !s.is_empty());
        let trimmed_model = model_override.map(str::trim).filter(|s| !s.is_empty());
        if trimmed_prof.is_none() && trimmed_model.is_none() && effort_override.is_none() {
            return None;
        }
        let mut resolved = ResolvedEndpointConfig::default();
        if let Some(name) = trimmed_prof {
            if let Some(prof) = self.profiles.get(name) {
                if prof.is_external_harness() {
                    tracing::warn!(
                        profile = name,
                        "ignoring external CLI harness profile for HTTP endpoint resolution"
                    );
                    return None;
                }
                resolved.profile = Some(name.to_string());
                apply_profile(&mut resolved, prof, name);
            } else {
                let preset = find_provider_preset(name)?;
                apply_preset(&mut resolved, preset);
            }
        }
        if resolved.external_harness.is_some() {
            return None;
        }
        if let Some(m) = trimmed_model {
            resolved.model = Some(m.to_string());
        }
        if let Some(effort) = effort_override {
            resolved.reasoning_effort = Some(effort);
        }

        Some(Self::finalize_resolved_endpoint(resolved, parent))
    }

    /// Resolves the `[oracle]` advisor endpoint if configured, defaulting reasoning effort to
    /// `High` when neither `[oracle]` nor its referenced profile specifies an explicit effort.
    pub fn resolve_oracle_endpoint(&self, parent: &ModelEndpoint) -> Option<ModelEndpoint> {
        let trimmed_prof = self
            .oracle
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let trimmed_model = self
            .oracle
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if trimmed_prof.is_none()
            && trimmed_model.is_none()
            && self.oracle.reasoning_effort.is_none()
        {
            return None;
        }
        let profile_has_effort = trimmed_prof
            .and_then(|n| self.profiles.get(n))
            .is_some_and(|p| p.reasoning_effort.is_some());
        let effort = self
            .oracle
            .reasoning_effort
            .or_else(|| (!profile_has_effort).then_some(ReasoningEffort::High));
        self.resolve_profile_endpoint(trimmed_prof, trimmed_model, effort, parent)
    }

    /// Resolves the optional `[classifier]` fast auxiliary model endpoint (defaulting reasoning
    /// effort to `Off` when unset so approval triage and commit drafting stay fast).
    pub fn resolve_classifier_endpoint(&self, parent: &ModelEndpoint) -> Option<ModelEndpoint> {
        let trimmed_prof = self
            .classifier
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let trimmed_model = self
            .classifier
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if trimmed_prof.is_none()
            && trimmed_model.is_none()
            && self.classifier.reasoning_effort.is_none()
        {
            return None;
        }
        let profile_has_effort = trimmed_prof
            .and_then(|n| self.profiles.get(n))
            .is_some_and(|p| p.reasoning_effort.is_some());
        let effort = self
            .classifier
            .reasoning_effort
            .or_else(|| (!profile_has_effort).then_some(ReasoningEffort::Off));
        self.resolve_profile_endpoint(trimmed_prof, trimmed_model, effort, parent)
    }

/// Assembles a [`ModelEndpoint`] from a partially specified [`ResolvedEndpointConfig`] and a
/// fallback `parent` endpoint.
///
/// When switching to a different base URL (`switched_base && completions_url != parent.completions_url`),
/// never leak `parent.model` or `parent.context_window` inferred from `parent.model` onto the
/// unrelated endpoint.
fn finalize_resolved_endpoint(
    resolved: ResolvedEndpointConfig,
    parent: &ModelEndpoint,
) -> ModelEndpoint {
    let switched_base = resolved.base_url.is_some();
    let (completions_url, resolved_wire) = if let Some(base) = resolved.base_url {
        let target_url = resolved.raw_endpoint_url.as_deref().unwrap_or(&base);
        let wire = resolved.wire.unwrap_or_else(|| {
            WireProtocol::explicit_from_endpoint_url(target_url)
                .or_else(|| find_provider_by_url(target_url).map(|p| p.wire))
                .unwrap_or(WireProtocol::OpenAiCompletions)
        });
        (endpoint_url(target_url, wire), Some(wire))
    } else if let Some(wire) = resolved.wire {
        (endpoint_url(&parent.completions_url, wire), Some(wire))
    } else {
        (parent.completions_url.clone(), None)
    };

    let different_endpoint = switched_base && completions_url != parent.completions_url;
    let api_key = if different_endpoint || resolved.api_key_env.is_some() {
        resolved.api_key.unwrap_or_default()
    } else {
        resolved.api_key.unwrap_or_else(|| parent.api_key.clone())
    };

    let model_explicit = resolved.model.is_some();
    let model_changed = resolved
        .model
        .as_deref()
        .is_some_and(|m| m != parent.model);
    let model = if different_endpoint {
        resolved.model.unwrap_or_default()
    } else {
        resolved.model.unwrap_or_else(|| parent.model.clone())
    };
    let context_window = resolved
        .context_window
        .or_else(|| {
            if different_endpoint {
                if model_explicit {
                    infer_context_window(&model)
                } else {
                    Some(if crate::models::is_local_url(&completions_url) {
                        32_768
                    } else {
                        128_000
                    })
                }
            } else {
                model_changed
                    .then(|| infer_context_window(&model))
                    .flatten()
            }
        })
        .unwrap_or_else(|| {
            if different_endpoint {
                if crate::models::is_local_url(&completions_url) {
                    32_768
                } else {
                    128_000
                }
            } else {
                parent.context_window
            }
        });
    let reasoning_effort = resolved.reasoning_effort.unwrap_or_else(|| {
        if different_endpoint {
            ReasoningEffort::default()
        } else {
            parent.reasoning_effort
        }
    });

    ModelEndpoint {
        completions_url,
        api_key,
        model,
        context_window,
        reasoning_effort,
        first_step_effort: resolved.first_step_effort,
        reasoning_summary: resolved.reasoning_summary.unwrap_or_else(|| {
            if different_endpoint {
                ReasoningSummary::default()
            } else {
                parent.reasoning_summary
            }
        }),
        text_verbosity: resolved.verbosity.unwrap_or_else(|| {
            if different_endpoint {
                crate::models::TextVerbosity::default()
            } else {
                parent.text_verbosity
            }
        }),
        wire: resolved_wire.or_else(|| (!switched_base).then(|| parent.wire_protocol())),
        stream_idle_timeout_secs: resolved.stream_idle_timeout_secs.or_else(|| {
            (!different_endpoint)
                .then_some(parent.stream_idle_timeout_secs)
                .flatten()
        }),
        request_overrides: if !switched_base {
            let mut merged = parent.request_overrides.clone();
            merged.merge_from(&resolved.request_overrides);
            merged
        } else {
            resolved.request_overrides
        },
    }
}

    fn apply_top_level_refinements(&self, out: &mut ResolvedEndpointConfig) {
        if let Some(m) = self.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.model = Some(m.to_string());
        }
        if let Some(ctx) = self.context_window {
            out.context_window = Some(ctx);
        }
        if let Some(effort) = self.reasoning_effort {
            out.reasoning_effort = Some(effort);
        }
        if let Some(first_effort) = self.first_step_effort {
            out.first_step_effort = Some(first_effort);
        }
        if let Some(summary) = self.reasoning_summary {
            out.reasoning_summary = Some(summary);
        }
        if let Some(verbosity) = self.verbosity {
            out.verbosity = Some(verbosity);
        }
        if let Some(warming) = self.cache_warming {
            out.cache_warming = Some(warming);
        }
        if let Some(timeout) = self.stream_idle_timeout_secs {
            out.stream_idle_timeout_secs = Some(timeout);
        }
        let mut top_overrides = self.top_level_request_overrides();
        // Never leak top-level `[headers]` into a profile that defines its own endpoint or when
        // top-level `provider` / `base_url` points to a different endpoint than `out`.
        let top_base = self
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(normalize_base_url);
        let top_provider = self
            .provider
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let profile_owns_endpoint =
            out.profile.is_some() && (out.base_url.is_some() || out.provider.is_some());
        let top_conflicts_base = top_base
            .as_deref()
            .is_some_and(|tb| out.base_url.as_deref() != Some(tb));
        let top_conflicts_provider = top_provider.is_some_and(|tp| {
            out.provider
                .as_deref()
                .is_none_or(|op| !op.eq_ignore_ascii_case(tp))
        });
        if profile_owns_endpoint || top_conflicts_base || top_conflicts_provider {
            top_overrides.headers.clear();
        } else {
            // Preserve profile-specific headers rather than overwriting them with top-level ones.
            top_overrides
                .headers
                .retain(|k, _| !out.request_overrides.headers.contains_key(k));
        }
        out.request_overrides.merge_from(&top_overrides);
    }
}

fn apply_endpoint_url_wire(out: &mut ResolvedEndpointConfig, url: &str, has_explicit_wire: bool) {
    if !has_explicit_wire {
        if let Some(explicit_url_wire) = WireProtocol::explicit_from_endpoint_url(url) {
            out.wire = Some(explicit_url_wire);
        } else if out.wire.is_none() {
            out.wire = find_provider_by_url(url).map(|p| p.wire);
        }
    }
    out.raw_endpoint_url = preserve_raw_endpoint_url(url);
    out.base_url = Some(normalize_base_url(url));
}

fn preserve_raw_endpoint_url(url: &str) -> Option<String> {
    let trimmed = url.trim().trim_end_matches('/');
    (trimmed.contains('?') || WireProtocol::explicit_from_endpoint_url(trimmed).is_some())
        .then(|| trimmed.to_string())
}

fn apply_preset(out: &mut ResolvedEndpointConfig, preset: &crate::models::ProviderPreset) {
    out.provider = Some(preset.id.to_string());
    out.wire = Some(preset.wire);
    out.label = Some(preset.label.to_string());
    out.base_url = Some(preset.base_url.to_string());
    out.raw_endpoint_url = None;
    // Always clear any prior provider's credentials, headers, extra_body, model, and context
    // window before applying the new preset so settings never leak across providers.
    out.api_key = None;
    out.api_key_env = None;
    out.model = preset.default_model.map(str::to_string);
    out.context_window = None;
    out.request_overrides.headers.clear();
    out.request_overrides.extra_body.clear();
    if let Some((env_name, val)) = preset.resolve_api_key_from_env() {
        out.api_key_env = Some(env_name.to_string());
        out.api_key = Some(val);
    } else if let Some(env_name) = preset.api_key_env {
        out.api_key_env = Some(env_name.to_string());
    }
}

fn apply_harness_preset(out: &mut ResolvedEndpointConfig, preset: &ExternalHarnessPreset) {
    out.provider = Some(preset.id.to_string());
    out.wire = None;
    out.label = Some(preset.label.to_string());
    out.base_url = None;
    out.raw_endpoint_url = None;
    out.api_key = None;
    out.api_key_env = None;
    out.model = preset.default_model.map(str::to_string);
    out.context_window = None;
    out.request_overrides.headers.clear();
    out.request_overrides.extra_body.clear();
    out.external_harness = Some(preset.to_spec());
}

fn apply_profile(out: &mut ResolvedEndpointConfig, prof: &ProfileConfig, name: &str) {
    if let Some(prov_name) = prof.provider.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(preset) = find_provider_preset(prov_name) {
            apply_preset(out, preset);
        } else if let Some(harness_preset) = find_harness_preset(prov_name) {
            apply_harness_preset(out, harness_preset);
        }
    }
    if let Some(spec) = prof.external_harness_spec() {
        out.external_harness = Some(spec);
        out.base_url = None;
        out.raw_endpoint_url = None;
        out.api_key = None;
        out.api_key_env = None;
    }
    if let Some(wire) = prof.wire {
        out.wire = Some(wire);
    }
    if let Some(url) = prof.base_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        apply_endpoint_url_wire(out, url, prof.wire.is_some());
    }
    if let Some(env_name) = prof.api_key_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        out.api_key_env = Some(env_name.to_string());
        out.api_key = std::env::var(env_name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
    }
    if let Some(key) = prof.api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        out.api_key = Some(key.to_string());
    }
    if let Some(m) = prof.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        out.model = Some(m.to_string());
    }
    if let Some(ctx) = prof.context_window {
        out.context_window = Some(ctx);
    }
    if let Some(effort) = prof.reasoning_effort {
        out.reasoning_effort = Some(effort);
    }
    if let Some(first_effort) = prof.first_step_effort {
        out.first_step_effort = Some(first_effort);
    }
    if let Some(summary) = prof.reasoning_summary {
        out.reasoning_summary = Some(summary);
    }
    if let Some(verbosity) = prof.verbosity {
        out.verbosity = Some(verbosity);
    }
    if let Some(warming) = prof.cache_warming {
        out.cache_warming = Some(warming);
    }
    if let Some(timeout) = prof.stream_idle_timeout_secs {
        out.stream_idle_timeout_secs = Some(timeout);
    }
    if let Some(mc) = prof.minimal_context {
        out.minimal_context = Some(mc);
    }
    out.request_overrides.merge_from(&RequestOverrides {
        temperature: prof.temperature,
        top_p: prof.top_p,
        extra_body: prof.extra_body.clone(),
        headers: prof.headers.clone(),
        sampling_by_effort: prof.sampling_by_effort.clone(),
    });
    out.label = Some(match &out.label {
        Some(provider_label) => format!("{name} ({provider_label})"),
        None => name.to_string(),
    });
}
