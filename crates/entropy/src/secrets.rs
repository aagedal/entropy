//! Harness/provider API-key environment stripping and upstream secret masking.
//!
//! Two complementary defenses against accidental credential disclosure:
//! 1. **Env stripping at spawn** ([`strip_provider_env`]): removes Entropy's own LLM/search/MCP
//!    provider credential variables from agent-spawned shell processes even when `--sandbox off`,
//!    without stripping general project dev variables (such as `GH_TOKEN` or `AWS_*`).
//! 2. **Upstream secret masking** ([`SecretMasker`]): scrubs known provider secret values from
//!    tool outputs before they enter `Chat.messages`, JSONL transcripts, TUI output, or outgoing
//!    model requests, using deterministic fixed-length hash markers (`⟦VAR: REDACTED:a1b2c3d4⟧`)
//!    so models can still verify presence/equality without leaking secret bytes or length.

use std::borrow::Cow;
use std::collections::BTreeSet;

use aho_corasick::{AhoCorasick, MatchKind};
use base64::Engine as _;
use serde_json::Value;
use zeroize::Zeroize;

/// Minimum length (in bytes and Unicode scalar values) required before a secret value is masked.
///
/// Prevents short placeholder values (e.g. `KEY=dev` or `KEY=test`) from shredding normal tool
/// output.
pub const MIN_MASKABLE_SECRET_LEN: usize = 8;

/// Built-in LLM, web-search, and harness API key environment variables owned by Entropy itself.
///
/// Stripped from child shells spawned by [`crate::tools::LocalShellRunner`] by default so shell
/// commands do not accidentally inherit or echo the host's model/search keys.
pub const PROVIDER_SECRET_ENV_VARS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "XAI_API_KEY",
    "MISTRAL_API_KEY",
    "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY",
    "CEREBRAS_API_KEY",
    "MOONSHOT_API_KEY",
    "KIMI_API_KEY",
    "ZAI_API_KEY",
    "ZHIPU_API_KEY",
    "MINIMAX_API_KEY",
    "DASHSCOPE_API_KEY",
    "QWEN_API_KEY",
    "NVIDIA_API_KEY",
    "SAMBANOVA_API_KEY",
    "DEEPINFRA_API_KEY",
    "NEBIUS_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "AI_GATEWAY_API_KEY",
    "VERCEL_AI_GATEWAY_API_KEY",
    "CHUTES_API_KEY",
    "VENICE_API_KEY",
    "BASETEN_API_KEY",
    "OLLAMA_API_KEY",
    "UNSLOTH_API_KEY",
    "ENTROPY_API_KEY",
    "BRAVE_API_KEY",
    "TAVILY_API_KEY",
    "EXA_API_KEY",
    "KAGI_API_KEY",
    "KAGI_API_TOKEN",
    "FIRECRAWL_API_KEY",
];

/// Collects additional custom secret environment variable names referenced in `config`
/// (`api_key_env`, `subagent.api_key_env`, `profiles.*.api_key_env`, `web_search.api_key_env`,
/// `mcp.*.bearer_token_env`, and `mcp.*.oauth.client_secret_env`).
pub fn collect_config_secret_env_vars(config: &crate::config::EntropyConfig) -> Vec<String> {
    let mut vars = BTreeSet::new();
    let mut insert = |raw: Option<&str>| {
        if let Some(var) = raw.map(str::trim)
            && !var.is_empty()
        {
            vars.insert(var.to_string());
        }
    };
    insert(config.api_key_env.as_deref());
    insert(config.subagent.api_key_env.as_deref());
    for profile in config.profiles.values() {
        insert(profile.api_key_env.as_deref());
    }
    insert(config.web_search.api_key_env.as_deref());
    for server in config.mcp.values() {
        insert(server.bearer_token_env.as_deref());
        if let Some(oauth) = server.oauth.as_ref() {
            insert(oauth.client_secret_env.as_deref());
        }
    }
    vars.into_iter().collect()
}

/// Collects literal secret values configured directly in `cfg` (`api_key`, `profiles.*.api_key`,
/// `subagent.api_key`, `web_search.api_key`, MCP `bearer_token`, MCP `oauth.client_secret`,
/// auth-looking MCP HTTP headers, and secret-looking MCP `env` entries) so they can be masked
/// even when not sourced from process environment variables.
pub fn collect_config_direct_secrets(cfg: &crate::config::EntropyConfig) -> Vec<String> {
    let mut secrets = BTreeSet::new();
    let mut insert = |raw: Option<&str>| {
        if let Some(val) = raw.map(str::trim)
            && is_maskable_secret(val)
        {
            secrets.insert(val.to_string());
        }
    };

    insert(cfg.api_key.as_deref());
    for (header_name, header_val) in &cfg.headers {
        if is_auth_header_name(header_name) {
            let trimmed = header_val.trim();
            insert(Some(trimmed));
            if let Some(token) = strip_auth_scheme_prefix(trimmed) {
                insert(Some(token));
            }
        }
    }
    for profile in cfg.profiles.values() {
        insert(profile.api_key.as_deref());
        for (header_name, header_val) in &profile.headers {
            if is_auth_header_name(header_name) {
                let trimmed = header_val.trim();
                insert(Some(trimmed));
                if let Some(token) = strip_auth_scheme_prefix(trimmed) {
                    insert(Some(token));
                }
            }
        }
        for (env_name, env_val) in &profile.env {
            if is_secret_env_name(env_name) {
                insert(Some(env_val.as_str()));
            }
        }
    }
    insert(cfg.subagent.api_key.as_deref());
    insert(cfg.web_search.api_key.as_deref());

    for server in cfg.mcp.values() {
        insert(server.bearer_token.as_deref());
        if let Some(oauth) = server.oauth.as_ref() {
            insert(oauth.client_secret.as_deref());
        }
        for (header_name, header_val) in &server.headers {
            if is_auth_header_name(header_name) {
                let trimmed = header_val.trim();
                insert(Some(trimmed));
                if let Some(token) = strip_auth_scheme_prefix(trimmed) {
                    insert(Some(token));
                }
            }
        }
        for (env_name, env_val) in &server.env {
            if is_secret_env_name(env_name) {
                insert(Some(env_val.as_str()));
            }
        }
    }

    for server in cfg.lsp.values() {
        for (env_name, env_val) in &server.env {
            if is_secret_env_name(env_name) {
                insert(Some(env_val.as_str()));
            }
        }
    }

    secrets.into_iter().collect()
}

/// Collects literal secret values carried directly on a resolved [`crate::engine::ModelEndpoint`]
/// (`endpoint.api_key` and auth-looking custom HTTP headers in `endpoint.request_overrides.headers`,
/// including stripped scheme tokens such as `Bearer <token>`).
pub fn collect_endpoint_direct_secrets(endpoint: &crate::engine::ModelEndpoint) -> Vec<String> {
    let mut secrets = BTreeSet::new();
    let mut insert = |raw: &str| {
        let trimmed = raw.trim();
        if is_maskable_secret(trimmed) {
            secrets.insert(trimmed.to_string());
        }
    };
    insert(&endpoint.api_key);
    for (header_name, header_val) in &endpoint.request_overrides.headers {
        if is_auth_header_name(header_name) {
            let trimmed = header_val.trim();
            insert(trimmed);
            if let Some(token) = strip_auth_scheme_prefix(trimmed) {
                insert(token);
            }
        }
    }
    secrets.into_iter().collect()
}

pub fn is_auth_header_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization"
            | "proxy-authorization"
            | "cookie"
            | "x-api-key"
            | "api-key"
            | "apikey"
            | "x-auth-token"
            | "x-access-token"
    ) || lower.contains("token")
        || lower.contains("secret")
        || lower.contains("key")
        || lower.contains("auth")
        || lower.contains("password")
        || lower.contains("credential")
}

fn strip_auth_scheme_prefix(value: &str) -> Option<&str> {
    let (scheme, rest) = value.split_once(char::is_whitespace)?;
    let lower_scheme = scheme.to_ascii_lowercase();
    if matches!(
        lower_scheme.as_str(),
        "bearer" | "basic" | "token" | "apikey" | "api-key" | "bot" | "digest"
    ) {
        let token = rest.trim();
        if !token.is_empty() {
            return Some(token);
        }
    }
    None
}

pub(crate) fn is_secret_env_name(name: &str) -> bool {
    let upper = name.trim().to_ascii_uppercase();
    if upper.is_empty() || upper.ends_with("PUBLIC_KEY") {
        return false;
    }
    if PROVIDER_SECRET_ENV_VARS
        .iter()
        .any(|&v| v.eq_ignore_ascii_case(&upper))
    {
        return true;
    }
    matches!(
        upper.as_str(),
        "API_KEY"
            | "APIKEY"
            | "TOKEN"
            | "SECRET"
            | "PASSWORD"
            | "PASSWD"
            | "CREDENTIAL"
            | "CREDENTIALS"
            | "AUTH"
            | "BEARER"
            | "PRIVATE_KEY"
            | "ACCESS_TOKEN"
            | "REFRESH_TOKEN"
            | "CLIENT_SECRET"
    ) || upper.ends_with("_KEY")
        || upper.ends_with("_APIKEY")
        || upper.ends_with("_TOKEN")
        || upper.ends_with("_SECRET")
        || upper.ends_with("_PASSWORD")
        || upper.ends_with("_PASSWD")
        || upper.ends_with("_CREDENTIAL")
        || upper.ends_with("_CREDENTIALS")
        || upper.ends_with("_AUTH")
        || upper.ends_with("_PAT")
        || upper.ends_with("_BEARER")
}

fn process_stripped_env_vars() -> &'static std::sync::RwLock<BTreeSet<String>> {
    static VARS: std::sync::OnceLock<std::sync::RwLock<BTreeSet<String>>> =
        std::sync::OnceLock::new();
    VARS.get_or_init(|| std::sync::RwLock::new(BTreeSet::new()))
}

/// Registers additional custom secret environment variable names (e.g. from
/// [`collect_config_secret_env_vars`]) so every subprocess spawned through
/// [`strip_provider_env`] (shell, MCP, LSP, git, checkpointing, and skill import) strips them
/// automatically in addition to any per-call `extra_vars`.
pub fn register_process_stripped_env_vars(vars: &[String]) {
    if vars.is_empty() {
        return;
    }
    let mut guard = process_stripped_env_vars()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    for var in vars {
        let trimmed = var.trim();
        if !trimmed.is_empty() {
            guard.insert(trimmed.to_string());
        }
    }
}

/// Removes [`PROVIDER_SECRET_ENV_VARS`], process-registered secret env vars, plus `extra_vars`
/// from `cmd`'s child environment.
pub fn strip_provider_env(cmd: &mut std::process::Command, extra_vars: &[String]) {
    for &var in PROVIDER_SECRET_ENV_VARS {
        cmd.env_remove(var);
    }
    {
        let guard = process_stripped_env_vars()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for var in guard.iter() {
            cmd.env_remove(var);
        }
    }
    for var in extra_vars {
        let trimmed = var.trim();
        if !trimmed.is_empty() {
            cmd.env_remove(trimmed);
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct SecretNeedle {
    needle: String,
    marker: String,
}

impl Drop for SecretNeedle {
    fn drop(&mut self) {
        self.needle.zeroize();
    }
}

/// Deterministic, single-pass secret masker for tool output text.
///
/// Generates needles for raw values, multiline body lines, JSON-escaped strings, URL
/// percent-encoded strings, 3-phase standard and URL-safe base64 alignments, and lowercase/uppercase
/// hex encodings. Needles are compiled into a single `LeftmostLongest` Aho-Corasick automaton and
/// applied in one O(N) left-to-right pass advancing past each emitted marker so shorter needles
/// never match inside an emitted marker.
#[derive(Clone, Default)]
pub struct SecretMasker {
    needles: Vec<SecretNeedle>,
    /// Long needles (> 512 bytes) retained for linear fallback when Aho-Corasick retries with
    /// shorter needles, so oversized single-line secrets (e.g. JWTs) are never silently dropped.
    overflow_needles: Vec<SecretNeedle>,
    automaton: Option<AhoCorasick>,
    min_needle_len: usize,
    max_needle_len: usize,
}

impl std::fmt::Debug for SecretMasker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecretMasker")
            .field("needle_count", &self.needles.len())
            .field("overflow_needle_count", &self.overflow_needles.len())
            .field("automaton_ready", &self.automaton.is_some())
            .field("min_needle_len", &self.min_needle_len)
            .field("max_needle_len", &self.max_needle_len)
            .finish()
    }
}

impl SecretMasker {
    /// Builds a masker from explicit `(var_name, secret_value)` pairs.
    pub fn new<I, K, V>(entries: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let mut needles: Vec<SecretNeedle> = Vec::new();
        for (raw_name, raw_val) in entries {
            let name = raw_name.into();
            let mut val = raw_val.into();
            if !is_maskable_secret(&val) {
                val.zeroize();
                continue;
            }
            let marker = format_secret_marker(&name, &val);
            for needle in build_needles(&val) {
                needles.push(SecretNeedle {
                    needle,
                    marker: marker.clone(),
                });
            }
            val.zeroize();
        }
        // Longest needle first, then lexicographic for deterministic tie-breaking.
        needles.sort_by(|a, b| {
            b.needle
                .len()
                .cmp(&a.needle.len())
                .then_with(|| a.needle.cmp(&b.needle))
                .then_with(|| a.marker.cmp(&b.marker))
        });
        needles.dedup_by(|a, b| a.needle == b.needle);
        let mut overflow_needles: Vec<SecretNeedle> = Vec::new();
        let automaton = if needles.is_empty() {
            None
        } else {
            match AhoCorasick::builder()
                .match_kind(MatchKind::LeftmostLongest)
                .build(needles.iter().map(|n| n.needle.as_str()))
            {
                Ok(ac) => Some(ac),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        needle_count = needles.len(),
                        "Aho-Corasick build for secret needles failed; retrying with shorter needles"
                    );
                    let (short_needles, long_needles): (Vec<SecretNeedle>, Vec<SecretNeedle>) =
                        needles.iter().cloned().partition(|n| n.needle.len() <= 512);
                    match AhoCorasick::builder()
                        .match_kind(MatchKind::LeftmostLongest)
                        .build(short_needles.iter().map(|n| n.needle.as_str()))
                    {
                        Ok(ac) => {
                            needles = short_needles;
                            overflow_needles = long_needles;
                            Some(ac)
                        }
                        Err(fallback_err) => {
                            tracing::error!(
                                error = %fallback_err,
                                needle_count = needles.len(),
                                "Aho-Corasick fallback build for secret needles failed; using linear scan fallback with all needles"
                            );
                            None
                        }
                    }
                }
            }
        };
        let min_needle_len = needles
            .iter()
            .chain(overflow_needles.iter())
            .map(|n| n.needle.len())
            .min()
            .unwrap_or(0);
        let max_needle_len = needles
            .iter()
            .chain(overflow_needles.iter())
            .map(|n| n.needle.len())
            .max()
            .unwrap_or(0);
        Self {
            needles,
            overflow_needles,
            automaton,
            min_needle_len,
            max_needle_len,
        }
    }

    /// Builds a masker from [`PROVIDER_SECRET_ENV_VARS`], `extra_env_vars` read from the current
    /// process environment, and any `direct_keys` (such as an active endpoint's API key).
    pub fn from_provider_env(extra_env_vars: &[String], direct_keys: &[(&str, &str)]) -> Self {
        let mut entries: Vec<(String, String)> = Vec::new();
        let mut seen_vars = BTreeSet::new();

        for &var in PROVIDER_SECRET_ENV_VARS {
            if seen_vars.insert(var.to_string())
                && let Ok(mut val) = std::env::var(var)
            {
                if is_maskable_secret(&val) {
                    entries.push((var.to_string(), val));
                } else {
                    val.zeroize();
                }
            }
        }
        for var in extra_env_vars {
            let trimmed = var.trim();
            if !trimmed.is_empty()
                && seen_vars.insert(trimmed.to_string())
                && let Ok(mut val) = std::env::var(trimmed)
            {
                if is_maskable_secret(&val) {
                    entries.push((trimmed.to_string(), val));
                } else {
                    val.zeroize();
                }
            }
        }
        for &(name, val) in direct_keys {
            if is_maskable_secret(val) {
                entries.push((name.to_string(), val.to_string()));
            }
        }
        Self::new(entries)
    }

    /// Returns `true` when no maskable secrets are registered (zero-overhead fast path).
    pub fn is_empty(&self) -> bool {
        self.needles.is_empty() && self.overflow_needles.is_empty()
    }

    /// Maximum byte length among all registered needles (0 when empty).
    pub fn max_needle_len(&self) -> usize {
        self.max_needle_len
    }

    /// Masks any registered secret needles in `text`, returning `Cow::Borrowed` with zero
    /// allocations when nothing matches.
    pub fn mask<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if self.is_empty() || text.len() < self.min_needle_len {
            return Cow::Borrowed(text);
        }
        let Some(ac) = self.automaton.as_ref() else {
            return Self::mask_linear_with(&self.needles, text);
        };
        // Apply overflow (> 512 B) linear needles first so longer needles still win over shorter
        // substrings in the automaton.
        let stage1: Cow<'a, str> = if self.overflow_needles.is_empty() {
            Cow::Borrowed(text)
        } else {
            Self::mask_linear_with(&self.overflow_needles, text)
        };
        let mut matches = ac.find_iter(stage1.as_ref());
        let Some(first) = matches.next() else {
            return stage1;
        };
        let src = stage1.as_ref();
        let mut out = String::with_capacity(src.len() + 32);
        let mut cursor = 0usize;
        for m in std::iter::once(first).chain(matches) {
            out.push_str(&src[cursor..m.start()]);
            out.push_str(&self.needles[m.pattern().as_usize()].marker);
            cursor = m.end();
        }
        out.push_str(&src[cursor..]);
        Cow::Owned(out)
    }

    /// Fail-closed linear fallback used when Aho-Corasick automaton compilation failed or for
    /// overflow (> 512 B) needles. Needles are sorted longest-first, preserving leftmost-longest
    /// matching semantics.
    fn mask_linear_with<'a>(needles: &[SecretNeedle], text: &'a str) -> Cow<'a, str> {
        let mut out: Option<String> = None;
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            let mut best: Option<(usize, usize, &str)> = None;
            for entry in needles {
                if let Some(rel) = rest.find(entry.needle.as_str()) {
                    let abs = cursor + rel;
                    let len = entry.needle.len();
                    let replace = match best {
                        None => true,
                        Some((b_pos, b_len, _)) => abs < b_pos || (abs == b_pos && len > b_len),
                    };
                    if replace {
                        best = Some((abs, len, entry.marker.as_str()));
                        if rel == 0 {
                            break;
                        }
                    }
                }
            }
            let Some((pos, len, marker)) = best else {
                break;
            };
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len() + 32));
            buf.push_str(&text[cursor..pos]);
            buf.push_str(marker);
            cursor = pos + len;
        }
        match out {
            Some(mut buf) => {
                buf.push_str(&text[cursor..]);
                Cow::Owned(buf)
            }
            None => Cow::Borrowed(text),
        }
    }

    /// Creates a stateful streaming wrapper that masks secrets even when split across chunks.
    pub fn streaming(self: &std::sync::Arc<Self>) -> StreamingSecretMasker {
        StreamingSecretMasker::new(std::sync::Arc::clone(self))
    }

    /// Masks text fields of a `role: "tool"` message (`content` string, text content parts, and
    /// `entropy_display`) while leaving multimodal `image_url` data untouched.
    pub fn mask_tool_message(&self, msg: &mut Value) {
        if self.is_empty() || msg["role"].as_str() != Some("tool") {
            return;
        }
        if let Some(content) = msg.get("content").and_then(Value::as_str)
            && let Cow::Owned(masked) = self.mask(content)
        {
            msg["content"] = Value::String(masked);
        } else if let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts {
                if part.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(text) = part.get("text").and_then(Value::as_str)
                    && let Cow::Owned(masked) = self.mask(text)
                {
                    part["text"] = Value::String(masked);
                }
            }
        }
        if let Some(display) = msg.get("entropy_display").and_then(Value::as_str)
            && let Cow::Owned(masked) = self.mask(display)
        {
            msg["entropy_display"] = Value::String(masked);
        }
    }
}

/// Stateful streaming secret masker that buffers up to `max_needle_len - 1` trailing bytes
/// across chunk boundaries so secrets split across pipe reads are never emitted unmasked.
#[derive(Clone)]
pub struct StreamingSecretMasker {
    masker: std::sync::Arc<SecretMasker>,
    pending: String,
}

impl std::fmt::Debug for StreamingSecretMasker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingSecretMasker")
            .field("masker", &self.masker)
            .field("pending_len", &self.pending.len())
            .finish()
    }
}

impl Drop for StreamingSecretMasker {
    fn drop(&mut self) {
        self.pending.zeroize();
    }
}

impl StreamingSecretMasker {
    pub fn new(masker: std::sync::Arc<SecretMasker>) -> Self {
        Self {
            masker,
            pending: String::new(),
        }
    }

    /// Feeds one decoded chunk and returns the prefix that is guaranteed safe to emit immediately.
    pub fn push(&mut self, chunk: &str) -> String {
        if self.masker.is_empty() {
            return chunk.to_string();
        }
        let max_len = self.masker.max_needle_len();
        if max_len == 0 {
            return chunk.to_string();
        }
        if chunk.is_empty() {
            return String::new();
        }
        self.pending.push_str(chunk);
        if self.pending.len() < max_len {
            return String::new();
        }
        // Any match starting strictly before `cutoff` ends at or before `self.pending.len()`, so no
        // future bytes can extend or supersede it with a longer needle.
        let cutoff = self.pending.len() - max_len + 1;
        let ac_opt = if self.masker.overflow_needles.is_empty() {
            self.masker.automaton.as_ref()
        } else {
            None
        };
        let Some(ac) = ac_opt else {
            let mut safe_end = cutoff;
            while safe_end > 0 && !self.pending.is_char_boundary(safe_end) {
                safe_end -= 1;
            }
            if safe_end == 0 {
                return String::new();
            }
            let mut out = String::new();
            let mut cursor = 0usize;
            while cursor < cutoff {
                let rest = &self.pending[cursor..];
                let mut best: Option<(usize, usize, &str)> = None;
                for entry in self
                    .masker
                    .overflow_needles
                    .iter()
                    .chain(&self.masker.needles)
                {
                    if let Some(rel) = rest.find(entry.needle.as_str()) {
                        let abs = cursor + rel;
                        if abs >= cutoff {
                            continue;
                        }
                        let len = entry.needle.len();
                        let replace = match best {
                            None => true,
                            Some((b_pos, b_len, _)) => abs < b_pos || (abs == b_pos && len > b_len),
                        };
                        if replace {
                            best = Some((abs, len, entry.marker.as_str()));
                            if rel == 0 {
                                break;
                            }
                        }
                    }
                }
                let Some((pos, len, marker)) = best else {
                    break;
                };
                out.push_str(&self.pending[cursor..pos]);
                out.push_str(marker);
                cursor = pos + len;
            }
            let emit_end = cursor.max(safe_end);
            if emit_end > cursor {
                out.push_str(&self.pending[cursor..emit_end]);
            }
            let remainder = self.pending[emit_end..].to_string();
            self.pending.zeroize();
            self.pending = remainder;
            return out;
        };
        let mut out = String::new();
        let mut cursor = 0usize;
        for m in ac.find_iter(&self.pending) {
            if m.start() >= cutoff {
                break;
            }
            out.push_str(&self.pending[cursor..m.start()]);
            out.push_str(&self.masker.needles[m.pattern().as_usize()].marker);
            cursor = m.end();
        }
        if cursor < cutoff {
            // No needle can match starting in `cursor..cutoff`. Emit up to the largest
            // UTF-8 char boundary <= `cutoff`.
            let mut emit_end = cutoff;
            while emit_end > cursor && !self.pending.is_char_boundary(emit_end) {
                emit_end -= 1;
            }
            out.push_str(&self.pending[cursor..emit_end]);
            cursor = emit_end;
        }
        if cursor > 0 {
            let remainder = self.pending[cursor..].to_string();
            self.pending.zeroize();
            self.pending = remainder;
        }
        out
    }

    /// Flushes and masks any remaining buffered tail when the stream finishes.
    pub fn finish(&mut self) -> String {
        let mut tail = std::mem::take(&mut self.pending);
        let out = if tail.is_empty() {
            String::new()
        } else {
            self.masker.mask(&tail).into_owned()
        };
        tail.zeroize();
        out
    }
}

fn is_maskable_secret(val: &str) -> bool {
    val.len() >= MIN_MASKABLE_SECRET_LEN && val.chars().count() >= MIN_MASKABLE_SECRET_LEN
}

fn format_secret_marker(var_name: &str, val: &str) -> String {
    let digest = crate::config::config_sha256_hex(val.as_bytes());
    let fingerprint = &digest[..8];
    let label = var_name.trim();
    if label.is_empty() {
        format!("[REDACTED:{fingerprint}]")
    } else {
        format!("⟦{label}: REDACTED:{fingerprint}⟧")
    }
}

fn build_needles(val: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |mut s: String| {
        if s.len() >= MIN_MASKABLE_SECRET_LEN && !out.contains(&s) {
            out.push(s);
        } else {
            s.zeroize();
        }
    };

    const MAX_FULL_BLOB_ENCODED_SECRET_BYTES: usize = 512;

    // For very large multi-line secrets (e.g. >512-byte PEM private keys), extract per-line
    // needles (and their JSON-escaped variants) first and skip whole-blob raw/JSON/URL/base64
    // needles so `max_needle_len` stays bounded and live streaming output doesn't stall waiting
    // for multi-KB tails.
    if val.len() > MAX_FULL_BLOB_ENCODED_SECRET_BYTES && val.contains('\n') {
        let mut added_line = false;
        for line in val.lines() {
            let trimmed = line.trim();
            if trimmed.len() >= 12
                && !trimmed.starts_with("-----BEGIN ")
                && !trimmed.starts_with("-----END ")
            {
                push_unique(trimmed.to_string());
                added_line = true;
                if let Ok(mut serialized) = serde_json::to_string(trimmed) {
                    let inner = &serialized[1..serialized.len().saturating_sub(1)];
                    if inner != trimmed {
                        push_unique(inner.to_string());
                    }
                    serialized.zeroize();
                }
            }
        }
        if added_line {
            return out;
        }
    }

    push_unique(val.to_string());

    // Multiline secrets (e.g. PEM keys read via `cat -n` / `grep` / `diff`).
    if val.contains('\n') {
        for line in val.lines() {
            let trimmed = line.trim();
            if trimmed.len() >= 12
                && !trimmed.starts_with("-----BEGIN ")
                && !trimmed.starts_with("-----END ")
            {
                push_unique(trimmed.to_string());
            }
        }
    }

    // JSON-escaped form (without outer quotes).
    if let Ok(mut serialized) = serde_json::to_string(val) {
        let inner = &serialized[1..serialized.len().saturating_sub(1)];
        if inner != val {
            push_unique(inner.to_string());
        }
        serialized.zeroize();
    }

    if val.len() > MAX_FULL_BLOB_ENCODED_SECRET_BYTES {
        return out;
    }

    // URL percent-encoded forms (uppercase and lowercase hex).
    let (pct_upper, pct_lower) = percent_encode_variants(val);
    push_unique(pct_upper);
    push_unique(pct_lower);

    // Base64 needles (Standard + URL-safe unpadded):
    // 1. Standalone full encodings so isolated base64 secrets do not leave trailing chars.
    let bytes = val.as_bytes();
    let mut std_full = base64::engine::general_purpose::STANDARD.encode(bytes);
    if std_full.len() >= 10 {
        push_unique(std_full);
    } else {
        std_full.zeroize();
    }
    let mut url_full = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes);
    if url_full.len() >= 10 {
        push_unique(url_full);
    } else {
        url_full.zeroize();
    }

    // 2. Embedded 3-phase byte alignments (mod 3), trimming boundary characters whose bits
    //    depend on adjacent prefix/suffix bytes.
    for pad in 0..3usize {
        let mut buf = Vec::with_capacity(pad + bytes.len());
        buf.resize(pad, 0u8);
        buf.extend_from_slice(bytes);
        // Leading chars mixed with synthetic zero prefix bytes:
        // pad=0 -> 0 mixed chars; pad=1 -> first 2 chars; pad=2 -> first 3 chars.
        let trim_start = match pad {
            0 => 0,
            1 => 2,
            _ => 3,
        };
        let rem = (pad + bytes.len()) % 3;

        // Standard Base64 (padded with `=`):
        // rem == 0 -> exact boundary (0 mixed);
        // rem == 1 -> 1 mixed data char + "==" (trim 3);
        // rem == 2 -> 1 mixed data char + "=" (trim 2).
        let mut encoded_std = base64::engine::general_purpose::STANDARD.encode(&buf);
        let trim_end_std = match rem {
            0 => 0,
            1 => 3,
            _ => 2,
        };
        if encoded_std.len() > trim_start + trim_end_std {
            let core = &encoded_std[trim_start..encoded_std.len() - trim_end_std];
            if core.len() >= 10 {
                push_unique(core.to_string());
            }
        }
        encoded_std.zeroize();

        // URL-safe Base64 without `=` padding:
        // rem == 0 -> exact boundary (0 mixed);
        // rem == 1 or 2 -> 1 trailing mixed data char (no `=` chars to trim).
        let mut encoded_url = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&buf);
        let trim_end_url = usize::from(rem != 0);
        if encoded_url.len() > trim_start + trim_end_url {
            let core = &encoded_url[trim_start..encoded_url.len() - trim_end_url];
            if core.len() >= 10 {
                push_unique(core.to_string());
            }
        }
        encoded_url.zeroize();

        buf.zeroize();
    }

    // Lowercase and uppercase hex encodings (for `xxd -p`, `od`, or hex-dumped credentials).
    if bytes.len() >= MIN_MASKABLE_SECRET_LEN {
        push_unique(hex::encode(bytes));
        push_unique(hex::encode_upper(bytes));
    }

    out
}

fn percent_encode_variants(input: &str) -> (String, String) {
    let mut upper = String::with_capacity(input.len());
    let mut lower = String::with_capacity(input.len());
    for b in input.bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~');
        if unreserved {
            upper.push(b as char);
            lower.push(b as char);
        } else {
            upper.push_str(&format!("%{b:02X}"));
            lower.push_str(&format!("%{b:02x}"));
        }
    }
    (upper, lower)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn masks_raw_nested_and_encoded_secret_variants() {
        let secret = "sk-ant-api03-SuperSecret+Key/99==";
        let short_nested = "SuperSecret";
        let expected_marker = format_secret_marker("ANTHROPIC_API_KEY", secret);
        let masker = SecretMasker::new([
            ("ANTHROPIC_API_KEY", secret),
            ("NESTED_KEY", short_nested),
            ("TOO_SHORT", "dev1234"),
        ]);

        // Raw longest match wins over nested shorter needle and does not double-match inside marker.
        let raw_in = format!("Authorization: Bearer {secret} and dev1234");
        let raw_out = masker.mask(&raw_in);
        assert_eq!(
            raw_out,
            format!("Authorization: Bearer {expected_marker} and dev1234")
        );
        assert!(!raw_out.contains("SuperSecret"));
        assert!(!raw_out.contains("sk-a"));

        // URL-encoded form is masked.
        let url_out = masker
            .mask("url=https://api.example.com?k=sk-ant-api03-SuperSecret%2BKey%2F99%3D%3D");
        assert!(url_out.contains(&expected_marker), "{url_out}");
        assert!(!url_out.contains("SuperSecret"));

        // Base64 embedded at all 3 byte offsets is masked.
        for prefix in ["", "x", "xy"] {
            let blob = base64::engine::general_purpose::STANDARD
                .encode(format!("{prefix}{secret}tail").as_bytes());
            let masked = masker.mask(&blob);
            assert!(
                masked.contains(&expected_marker),
                "phase prefix={prefix:?} not masked: {masked}"
            );
        }
    }

    #[test]
    fn masks_url_safe_base64_and_hex_variants() {
        // Contains `>` (0x3E) and `?` (0x3F) so URL-safe base64 diverges (`-`/`_`) from standard (`+`/`/`).
        let secret = "sk-url>>>???secret99";
        let expected_marker = format_secret_marker("API_KEY", secret);
        let masker = SecretMasker::new([("API_KEY", secret)]);

        // Standalone URL-safe base64 (no padding) is masked completely with no trailing chars leaked.
        let standalone_url_b64 =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(secret.as_bytes());
        assert!(
            standalone_url_b64.contains('-') || standalone_url_b64.contains('_'),
            "test secret should exercise URL-safe alphabet: {standalone_url_b64}"
        );
        assert_eq!(masker.mask(&standalone_url_b64), expected_marker);

        // Embedded URL-safe base64 at all 3 byte-alignment phases is masked.
        for prefix in ["", "a", "ab"] {
            let blob = base64::engine::general_purpose::URL_SAFE_NO_PAD
                .encode(format!("{prefix}{secret}suffix").as_bytes());
            let masked = masker.mask(&blob);
            assert!(
                masked.contains(&expected_marker),
                "url-safe base64 phase prefix={prefix:?} not masked: {masked}"
            );
        }

        // Lowercase and uppercase hex encodings are masked.
        let lower_hex = hex::encode(secret.as_bytes());
        let upper_hex = hex::encode_upper(secret.as_bytes());
        let hex_in = format!("dump lower={lower_hex} upper={upper_hex}");
        let hex_out = masker.mask(&hex_in);
        assert_eq!(
            hex_out,
            format!("dump lower={expected_marker} upper={expected_marker}")
        );
        assert!(!hex_out.contains(&lower_hex));
        assert!(!hex_out.contains(&upper_hex));
    }

    #[test]
    fn format_secret_marker_leaks_no_prefix_or_length_class() {
        let short_secret = "AbCd1234"; // 8 chars (< 16)
        let long_secret = "AbCd1234_very_long_production_secret_token_9999999999"; // 53 chars (>= 16)

        let short_marker = format_secret_marker("API_KEY", short_secret);
        let long_marker = format_secret_marker("API_KEY", long_secret);

        // Fixed-length deterministic markers reveal neither secret prefix nor length class.
        assert_eq!(short_marker.len(), long_marker.len());
        assert_ne!(short_marker, long_marker);
        assert_eq!(short_marker, format_secret_marker("API_KEY", short_secret));
        assert!(!short_marker.contains("Ab"));
        assert!(!long_marker.contains("Ab"));
        assert!(!long_marker.contains("AbCd"));
        assert!(short_marker.starts_with("⟦API_KEY: REDACTED:"));
        assert!(short_marker.ends_with('⟧'));

        // Empty label falls back cleanly to `[REDACTED:<8-hex>]`.
        let unlabeled = format_secret_marker("", short_secret);
        assert!(unlabeled.starts_with("[REDACTED:"));
        assert!(unlabeled.ends_with(']'));
        assert_eq!(unlabeled.len(), "[REDACTED:01234567]".len());
    }

    #[test]
    fn aho_corasick_leftmost_longest_prefers_longest_at_same_start() {
        let prefix_secret = "sk-shared-prefix";
        let full_secret = "sk-shared-prefix-extended-9999";
        let suffix_secret = "prefix-extended-9999";
        let full_marker = format_secret_marker("FULL_KEY", full_secret);
        let prefix_marker = format_secret_marker("PREFIX_KEY", prefix_secret);
        let masker = SecretMasker::new([
            ("PREFIX_KEY", prefix_secret),
            ("FULL_KEY", full_secret),
            ("SUFFIX_KEY", suffix_secret),
        ]);

        let input = format!("a={full_secret} b={prefix_secret}");
        let out = masker.mask(&input);
        assert_eq!(out, format!("a={full_marker} b={prefix_marker}"));
        assert!(!out.contains("extended-9999"));
        assert!(!out.contains("sk-shared"));
    }

    #[test]
    fn masks_multiline_pem_and_json_escaped_secrets() {
        let pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC\n-----END PRIVATE KEY-----";
        let quoted = "tok\"with\\slash1234";
        let pem_marker = format_secret_marker("SIGNING_KEY", pem);
        let quoted_marker = format_secret_marker("QUOTED_KEY", quoted);
        let masker = SecretMasker::new([("SIGNING_KEY", pem), ("QUOTED_KEY", quoted)]);

        let cat_n = "  1\t-----BEGIN PRIVATE KEY-----\n  2\tMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC\n";
        let masked_pem = masker.mask(cat_n);
        assert!(masked_pem.contains(&pem_marker), "{masked_pem}");
        assert!(!masked_pem.contains("MIIEvQIBADAN"));

        let json_body = format!("{{\"key\":{}}}", serde_json::to_string(quoted).unwrap());
        let masked_json = masker.mask(&json_body);
        assert!(masked_json.contains(&quoted_marker), "{masked_json}");
        assert!(!masked_json.contains("slash1234"));
    }

    #[test]
    fn fast_path_borrows_unchanged_text_without_allocating() {
        let masker = SecretMasker::new([("OPENAI_API_KEY", "sk-proj-1234567890abcdef")]);
        let res = masker.mask("normal compiler output with no keys");
        assert!(matches!(res, Cow::Borrowed(_)));
    }

    #[test]
    fn mask_tool_message_preserves_image_data_and_masks_display() {
        let secret = "sk-test-secret-99887766";
        let marker = format_secret_marker("OPENAI_API_KEY", secret);
        let masker = SecretMasker::new([("OPENAI_API_KEY", secret)]);

        let mut text_msg = json!({
            "role": "tool",
            "tool_call_id": "c1",
            "content": format!("leaked {secret}"),
            "entropy_display": format!("diff {secret}")
        });
        masker.mask_tool_message(&mut text_msg);
        assert_eq!(text_msg["content"], format!("leaked {marker}"));
        assert_eq!(text_msg["entropy_display"], format!("diff {marker}"));

        let mut img_msg = json!({
            "role": "tool",
            "tool_call_id": "c2",
            "content": [
                { "type": "text", "text": format!("[Image: {secret}.png]") },
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{secret}") } }
            ]
        });
        masker.mask_tool_message(&mut img_msg);
        assert_eq!(
            img_msg["content"][0]["text"],
            format!("[Image: {marker}.png]")
        );
        // Image data URL must remain untouched.
        assert_eq!(
            img_msg["content"][1]["image_url"]["url"],
            format!("data:image/png;base64,{secret}")
        );
    }

    #[test]
    fn strip_provider_env_removes_builtin_and_extra_keys() {
        let mut cmd = std::process::Command::new("echo");
        strip_provider_env(&mut cmd, &["CUSTOM_LLM_KEY".to_string()]);
        let removed: Vec<_> = cmd
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        assert!(removed.iter().any(|k| k == "ANTHROPIC_API_KEY"));
        assert!(removed.iter().any(|k| k == "OPENAI_API_KEY"));
        assert!(removed.iter().any(|k| k == "OPENROUTER_API_KEY"));
        assert!(removed.iter().any(|k| k == "GEMINI_API_KEY"));
        assert!(removed.iter().any(|k| k == "CUSTOM_LLM_KEY"));
    }

    #[test]
    fn collect_config_secret_env_vars_includes_top_level_subagent_and_oauth() {
        let mut cfg = crate::config::EntropyConfig {
            api_key_env: Some("TOP_LEVEL_KEY".into()),
            ..Default::default()
        };
        cfg.subagent.api_key_env = Some("SUBAGENT_CUSTOM_KEY".into());
        cfg.web_search.api_key_env = Some("SEARCH_CUSTOM_KEY".into());
        cfg.profiles.insert(
            "work".into(),
            crate::config::ProfileConfig {
                api_key_env: Some("PROFILE_CUSTOM_KEY".into()),
                ..Default::default()
            },
        );
        cfg.mcp.insert(
            "docs".into(),
            crate::config::McpServerConfig {
                bearer_token_env: Some("MCP_BEARER_KEY".into()),
                oauth: Some(crate::config::McpOAuthConfig {
                    client_secret_env: Some("MCP_OAUTH_SECRET".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        let vars = collect_config_secret_env_vars(&cfg);
        for expected in [
            "TOP_LEVEL_KEY",
            "SUBAGENT_CUSTOM_KEY",
            "SEARCH_CUSTOM_KEY",
            "PROFILE_CUSTOM_KEY",
            "MCP_BEARER_KEY",
            "MCP_OAUTH_SECRET",
        ] {
            assert!(
                vars.iter().any(|v| v == expected),
                "missing `{expected}` in {vars:?}"
            );
        }
    }

    #[test]
    fn collect_config_direct_secrets_gathers_literals_and_skips_non_secret_fields() {
        let mut cfg = crate::config::EntropyConfig {
            api_key: Some("sk-top-level-direct-12345".into()),
            ..Default::default()
        };
        cfg.subagent.api_key = Some("sk-subagent-direct-67890".into());
        cfg.web_search.api_key = Some("sk-search-direct-abcdef".into());
        cfg.profiles.insert(
            "cloud".into(),
            crate::config::ProfileConfig {
                api_key: Some("sk-profile-direct-99999".into()),
                ..Default::default()
            },
        );
        cfg.profiles.insert(
            "local".into(),
            crate::config::ProfileConfig {
                api_key: Some("ollama".into()), // < MIN_MASKABLE_SECRET_LEN, ignored
                ..Default::default()
            },
        );

        let mut headers = std::collections::BTreeMap::new();
        headers.insert(
            "Authorization".into(),
            "Bearer mcp-header-bearer-token-111".into(),
        );
        headers.insert("X-Api-Key".into(), "mcp-x-api-key-222222".into());
        headers.insert("Api-Key".into(), "mcp-api-key-333333".into());
        headers.insert("X-Custom-Token".into(), "mcp-custom-token-4444".into());
        headers.insert("X-Client-Secret".into(), "mcp-header-secret-5555".into());
        headers.insert("User-Agent".into(), "entropy-test-client/1.0".into());
        headers.insert("Accept".into(), "application/json".into());

        let mut env = std::collections::BTreeMap::new();
        env.insert("OPENAI_API_KEY".into(), "sk-mcp-env-openai-6666".into());
        env.insert("CUSTOM_SERVICE_KEY".into(), "mcp-env-key-777777".into());
        env.insert("GITHUB_TOKEN".into(), "ghp_mcp_env_token_8888".into());
        env.insert("SIGNING_SECRET".into(), "mcp-env-secret-999999".into());
        env.insert("NODE_ENV".into(), "production_environment".into());
        env.insert("SSH_PUBLIC_KEY".into(), "ssh-ed25519-public-key-value".into());
        env.insert("API_KEY_PATH".into(), "/etc/secrets/provider.key".into());

        cfg.mcp.insert(
            "remote".into(),
            crate::config::McpServerConfig {
                bearer_token: Some("mcp-direct-bearer-0000".into()),
                oauth: Some(crate::config::McpOAuthConfig {
                    client_secret: Some("mcp-oauth-direct-secret-0001".into()),
                    ..Default::default()
                }),
                headers,
                env,
                ..Default::default()
            },
        );

        let secrets = collect_config_direct_secrets(&cfg);
        for expected in [
            "sk-top-level-direct-12345",
            "sk-subagent-direct-67890",
            "sk-search-direct-abcdef",
            "sk-profile-direct-99999",
            "mcp-direct-bearer-0000",
            "mcp-oauth-direct-secret-0001",
            "Bearer mcp-header-bearer-token-111",
            "mcp-header-bearer-token-111",
            "mcp-x-api-key-222222",
            "mcp-api-key-333333",
            "mcp-custom-token-4444",
            "mcp-header-secret-5555",
            "sk-mcp-env-openai-6666",
            "mcp-env-key-777777",
            "ghp_mcp_env_token_8888",
            "mcp-env-secret-999999",
        ] {
            assert!(
                secrets.iter().any(|s| s == expected),
                "missing `{expected}` in {secrets:?}"
            );
        }
        for unexpected in [
            "ollama",
            "entropy-test-client/1.0",
            "application/json",
            "production_environment",
            "ssh-ed25519-public-key-value",
            "/etc/secrets/provider.key",
        ] {
            assert!(
                !secrets.iter().any(|s| s == unexpected),
                "unexpected non-secret `{unexpected}` collected in {secrets:?}"
            );
        }
    }

    #[test]
    fn streaming_masker_masks_secrets_split_across_arbitrary_boundaries_and_utf8() {
        let long_secret = "sk-ant-api03-SuperSecretKey99";
        let prefix_secret = "sk-ant-api03";
        let short_secret = "SuperSecret";
        let short_marker = format_secret_marker("SHORT_KEY", short_secret);
        let long_marker = format_secret_marker("ANTHROPIC_API_KEY", long_secret);
        let masker = std::sync::Arc::new(SecretMasker::new([
            ("ANTHROPIC_API_KEY", long_secret),
            ("PREFIX_KEY", prefix_secret),
            ("SHORT_KEY", short_secret),
        ]));
        let input = format!(
            "prefix café {long_secret} middle {short_secret} next {prefix_secret} tail 🚀 {long_secret}"
        );
        let expected = masker.mask(&input).into_owned();
        assert!(!expected.contains(long_secret));
        assert!(!expected.contains(short_secret));
        assert!(!expected.contains(prefix_secret));
        assert!(expected.contains(&short_marker), "{expected}");
        assert!(expected.contains(&long_marker), "{expected}");

        // Feed 1 char at a time and also fixed small chunks to exercise every possible split.
        for chunk_chars in [1usize, 2, 3, 7, 15] {
            let mut stream = masker.streaming();
            let mut rebuilt = String::new();
            let chars: Vec<char> = input.chars().collect();
            for chunk in chars.chunks(chunk_chars) {
                let piece: String = chunk.iter().collect();
                rebuilt.push_str(&stream.push(&piece));
            }
            rebuilt.push_str(&stream.finish());
            assert_eq!(rebuilt, expected, "chunk_chars={chunk_chars}");
        }
    }

    #[test]
    fn secret_masker_debug_redacts_secrets_and_collects_lsp_env() {
        let raw_secret = "sk-top-secret-debug-leak-test-987654";
        let masker = std::sync::Arc::new(SecretMasker::new([("API_KEY", raw_secret)]));
        let debug_masker = format!("{masker:?}");
        assert!(!debug_masker.contains(raw_secret), "{debug_masker}");
        let mut streaming = masker.streaming();
        let _ = streaming.push(&raw_secret[..12]);
        let debug_stream = format!("{streaming:?}");
        assert!(!debug_stream.contains(&raw_secret[..12]), "{debug_stream}");

        let mut cfg = crate::config::EntropyConfig::default();
        let mut lsp_env = std::collections::BTreeMap::new();
        lsp_env.insert("LSP_AUTH_TOKEN".into(), "lsp-secret-token-abcdef".into());
        cfg.lsp.insert(
            "custom".into(),
            crate::LspServerConfig {
                command: "custom-lsp".into(),
                args: vec![],
                extensions: vec!["rs".into()],
                env: lsp_env,
                disabled: false,
            },
        );
        let collected = collect_config_direct_secrets(&cfg);
        assert!(collected.iter().any(|s| s == "lsp-secret-token-abcdef"));
    }

    #[test]
    fn collects_auth_headers_from_config_and_profiles_and_preserves_github_token_policy() {
        let mut cfg = crate::EntropyConfig::default();
        cfg.headers
            .insert("cf-aig-authorization".into(), "Bearer cf-top-secret-9999".into());
        cfg.headers.insert("X-Title".into(), "Entropy-Public-Title".into());
        let mut prof = crate::ProfileConfig::default();
        prof.headers
            .insert("x-portkey-api-key".into(), "pk-prof-secret-8888".into());
        cfg.profiles.insert("gw".into(), prof);

        let collected = collect_config_direct_secrets(&cfg);
        assert!(collected.iter().any(|s| s == "cf-top-secret-9999"), "{collected:?}");
        assert!(collected.iter().any(|s| s == "pk-prof-secret-8888"), "{collected:?}");
        assert!(
            !collected.iter().any(|s| s == "Entropy-Public-Title"),
            "{collected:?}"
        );

        // New dedicated LLM provider env vars are stripped; general dev GitHub tokens are not.
        for var in ["CEREBRAS_API_KEY", "MOONSHOT_API_KEY", "ZAI_API_KEY", "HF_TOKEN"] {
            assert!(PROVIDER_SECRET_ENV_VARS.contains(&var), "missing {var}");
        }
        assert!(!PROVIDER_SECRET_ENV_VARS.contains(&"GITHUB_TOKEN"));
        assert!(!PROVIDER_SECRET_ENV_VARS.contains(&"GH_TOKEN"));
    }

    #[test]
    fn streaming_masker_masks_overflow_needles_when_automaton_is_present() {
        let long_secret = "OVF_".to_string() + &"X".repeat(600) + "_END";
        let short_secret = "sk-short-secret-9999";
        let mut masker = SecretMasker::new([("SHORT_KEY", short_secret)]);
        let long_marker = format_secret_marker("LONG_KEY", &long_secret);
        masker.overflow_needles.push(SecretNeedle {
            needle: long_secret.clone(),
            marker: long_marker.clone(),
        });
        masker.max_needle_len = masker.max_needle_len.max(long_secret.len());
        masker.min_needle_len = masker.min_needle_len.min(long_secret.len());
        assert!(masker.automaton.is_some());
        let masker = std::sync::Arc::new(masker);

        let input = format!(
            "before {long_secret} middle {short_secret} padding {} after {long_secret} tail",
            "a".repeat(700)
        );
        let expected = masker.mask(&input).into_owned();
        assert!(!expected.contains(&long_secret));
        assert!(!expected.contains(short_secret));
        assert!(expected.contains(&long_marker));

        for chunk_size in [17usize, 128, 513] {
            let mut stream = masker.streaming();
            let mut rebuilt = String::new();
            for chunk in input.as_bytes().chunks(chunk_size) {
                rebuilt.push_str(&stream.push(std::str::from_utf8(chunk).unwrap()));
            }
            rebuilt.push_str(&stream.finish());
            assert_eq!(rebuilt, expected, "chunk_size={chunk_size}");
        }
    }

    #[test]
    fn collect_endpoint_direct_secrets_extracts_api_key_and_auth_headers_only() {
        let mut ep = crate::engine::ModelEndpoint::new(
            "https://gateway.example/v1/chat/completions",
            "sk-endpoint-secret-1234",
            "m",
            8192,
        );
        ep.request_overrides.headers.insert(
            "cf-aig-authorization".into(),
            "Bearer cf-gateway-token-9876".into(),
        );
        ep.request_overrides
            .headers
            .insert("X-Title".into(), "Entropy CLI App".into());

        let secrets = collect_endpoint_direct_secrets(&ep);
        assert!(secrets.contains(&"sk-endpoint-secret-1234".to_string()));
        assert!(secrets.contains(&"Bearer cf-gateway-token-9876".to_string()));
        assert!(secrets.contains(&"cf-gateway-token-9876".to_string()));
        assert!(!secrets.iter().any(|s| s.contains("Entropy CLI App")));
    }

    #[test]
    fn collect_config_direct_secrets_includes_profile_env_secrets() {
        let mut cfg = crate::config::EntropyConfig::default();
        let mut prof = crate::config::ProfileConfig::default();
        prof.env
            .insert("ANTHROPIC_API_KEY".into(), "sk-ant-profile-env-9999".into());
        prof.env
            .insert("CLAUDE_CODE_OAUTH_TOKEN".into(), "oauth-tok-567890".into());
        prof.env.insert("RUST_LOG".into(), "info".into());
        cfg.profiles.insert("claude-harness".into(), prof);

        let secrets = collect_config_direct_secrets(&cfg);
        assert!(secrets.contains(&"sk-ant-profile-env-9999".to_string()));
        assert!(secrets.contains(&"oauth-tok-567890".to_string()));
        assert!(!secrets.iter().any(|s| s == "info"));
    }
}
