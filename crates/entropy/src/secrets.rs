//! Harness/provider API-key environment stripping and upstream secret masking.
//!
//! Two complementary defenses against accidental credential disclosure:
//! 1. **Env stripping at spawn** ([`strip_provider_env`]): removes Entropy's own LLM/search/MCP
//!    provider credential variables from agent-spawned shell processes even when `--sandbox off`,
//!    without stripping general project dev variables (such as `GH_TOKEN` or `AWS_*`).
//! 2. **Upstream secret masking** ([`SecretMasker`]): scrubs known provider secret values from
//!    tool outputs before they enter `Chat.messages`, JSONL transcripts, TUI output, or outgoing
//!    model requests, using deterministic fixed-prefix markers (`⟦VAR: abcd… elided⟧`) so models
//!    can still verify presence/equality without leaking secret bytes or length.

use std::borrow::Cow;
use std::collections::BTreeSet;

use base64::Engine as _;
use serde_json::Value;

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

/// Removes [`PROVIDER_SECRET_ENV_VARS`] plus `extra_vars` from `cmd`'s child environment.
pub fn strip_provider_env(cmd: &mut std::process::Command, extra_vars: &[String]) {
    for &var in PROVIDER_SECRET_ENV_VARS {
        cmd.env_remove(var);
    }
    for var in extra_vars {
        let trimmed = var.trim();
        if !trimmed.is_empty() {
            cmd.env_remove(trimmed);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SecretNeedle {
    needle: String,
    marker: String,
}

/// Deterministic, single-pass secret masker for tool output text.
///
/// Generates needles for raw values, multiline body lines, JSON-escaped strings, URL
/// percent-encoded strings, and 3-phase base64 alignments. Needles are ordered longest-first
/// and applied in one left-to-right pass advancing past each emitted marker so shorter needles
/// never match inside an emitted marker.
#[derive(Debug, Clone, Default)]
pub struct SecretMasker {
    needles: Vec<SecretNeedle>,
    min_needle_len: usize,
    max_needle_len: usize,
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
            let val = raw_val.into();
            if !is_maskable_secret(&val) {
                continue;
            }
            let marker = format_secret_marker(&name, &val);
            for needle in build_needles(&val) {
                needles.push(SecretNeedle {
                    needle,
                    marker: marker.clone(),
                });
            }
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
        let min_needle_len = needles.iter().map(|n| n.needle.len()).min().unwrap_or(0);
        let max_needle_len = needles.first().map_or(0, |n| n.needle.len());
        Self {
            needles,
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
                && let Ok(val) = std::env::var(var)
                && is_maskable_secret(&val)
            {
                entries.push((var.to_string(), val));
            }
        }
        for var in extra_env_vars {
            let trimmed = var.trim();
            if !trimmed.is_empty()
                && seen_vars.insert(trimmed.to_string())
                && let Ok(val) = std::env::var(trimmed)
                && is_maskable_secret(&val)
            {
                entries.push((trimmed.to_string(), val));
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
        self.needles.is_empty()
    }

    /// Maximum byte length among all registered needles (0 when empty).
    pub fn max_needle_len(&self) -> usize {
        self.max_needle_len
    }

    /// Masks any registered secret needles in `text`, returning `Cow::Borrowed` with zero
    /// allocations when nothing matches.
    pub fn mask<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if self.needles.is_empty() || text.len() < self.min_needle_len {
            return Cow::Borrowed(text);
        }
        // Fast probe: in the 99.99% case where no secret appears in tool output, check via
        // optimized `str::find` without allocating an output buffer or match-position table.
        let mut first_hit: Option<(usize, usize)> = None;
        for (idx, entry) in self.needles.iter().enumerate() {
            if let Some(pos) = text.find(&entry.needle) {
                first_hit = Some((idx, pos));
                break;
            }
        }
        let Some((hit_idx, hit_pos)) = first_hit else {
            return Cow::Borrowed(text);
        };

        // Cache each needle's next match offset so every needle scans `text` at most once (O(M*N)
        // instead of O(K*M*N) on outputs with many matches). Needles before `hit_idx` are already
        // known not to occur anywhere in `text`.
        let mut next_match: Vec<Option<usize>> = vec![None; self.needles.len()];
        next_match[hit_idx] = Some(hit_pos);
        for (idx, entry) in self.needles.iter().enumerate().skip(hit_idx + 1) {
            next_match[idx] = text.find(&entry.needle);
        }

        let mut out = String::with_capacity(text.len() + 32);
        let mut cursor = 0usize;
        while cursor < text.len() {
            // Pick the earliest match; on ties, `self.needles` is sorted longest-first so the
            // first index achieving the minimum offset wins.
            let mut best: Option<(usize, usize)> = None;
            for (idx, &pos_opt) in next_match.iter().enumerate() {
                if let Some(pos) = pos_opt {
                    match best {
                        Some((best_pos, _)) if pos >= best_pos => {}
                        _ => best = Some((pos, idx)),
                    }
                }
            }
            let Some((pos, best_idx)) = best else {
                out.push_str(&text[cursor..]);
                break;
            };
            let entry = &self.needles[best_idx];
            out.push_str(&text[cursor..pos]);
            out.push_str(&entry.marker);
            cursor = pos + entry.needle.len();
            let rem = &text[cursor..];
            for (idx, slot) in next_match.iter_mut().enumerate() {
                if let Some(prev) = *slot
                    && prev < cursor
                {
                    let needle = &self.needles[idx].needle;
                    *slot = if rem.len() >= needle.len() {
                        rem.find(needle).map(|rel| cursor + rel)
                    } else {
                        None
                    };
                }
            }
        }
        Cow::Owned(out)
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
#[derive(Debug, Clone)]
pub struct StreamingSecretMasker {
    masker: std::sync::Arc<SecretMasker>,
    pending: String,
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
        let max_len = self.masker.max_needle_len();
        if self.masker.is_empty() || max_len == 0 {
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
        let mut out = String::new();
        let mut cursor = 0usize;
        while cursor < cutoff {
            let rem = &self.pending[cursor..];
            let mut best: Option<(usize, &SecretNeedle)> = None;
            for entry in &self.masker.needles {
                if rem.len() < entry.needle.len() {
                    continue;
                }
                if let Some(rel) = rem.find(&entry.needle) {
                    match best {
                        Some((best_rel, _)) if rel >= best_rel => {}
                        _ => {
                            best = Some((rel, entry));
                            if rel == 0 {
                                break;
                            }
                        }
                    }
                }
            }
            match best {
                Some((rel, entry)) if cursor + rel < cutoff => {
                    out.push_str(&rem[..rel]);
                    out.push_str(&entry.marker);
                    cursor += rel + entry.needle.len();
                }
                _ => {
                    // No needle can match starting in `cursor..cutoff`. Emit up to the largest
                    // UTF-8 char boundary <= `cutoff`.
                    let mut emit_end = cutoff;
                    while emit_end > cursor && !self.pending.is_char_boundary(emit_end) {
                        emit_end -= 1;
                    }
                    out.push_str(&self.pending[cursor..emit_end]);
                    cursor = emit_end;
                    break;
                }
            }
        }
        if cursor > 0 {
            self.pending.drain(..cursor);
        }
        out
    }

    /// Flushes and masks any remaining buffered tail when the stream finishes.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let tail = std::mem::take(&mut self.pending);
        self.masker.mask(&tail).into_owned()
    }
}

fn is_maskable_secret(val: &str) -> bool {
    val.len() >= MIN_MASKABLE_SECRET_LEN && val.chars().count() >= MIN_MASKABLE_SECRET_LEN
}

fn format_secret_marker(var_name: &str, val: &str) -> String {
    let prefix_chars = if val.chars().count() >= 16 { 4 } else { 2 };
    let prefix: String = val
        .chars()
        .take(prefix_chars)
        .map(|c| if c.is_control() { '?' } else { c })
        .collect();
    format!("⟦{var_name}: {prefix}… elided⟧")
}

fn build_needles(val: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |s: String| {
        if s.len() >= MIN_MASKABLE_SECRET_LEN && !out.contains(&s) {
            out.push(s);
        }
    };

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
    if let Ok(serialized) = serde_json::to_string(val) {
        let inner = &serialized[1..serialized.len().saturating_sub(1)];
        if inner != val {
            push_unique(inner.to_string());
        }
    }

    // URL percent-encoded forms (uppercase and lowercase hex).
    let (pct_upper, pct_lower) = percent_encode_variants(val);
    if pct_upper != val {
        push_unique(pct_upper);
    }
    if pct_lower != val {
        push_unique(pct_lower);
    }

    // Base64 needles at all 3 byte-alignment phases (mod 3), trimming boundary characters whose
    // bits depend on adjacent prefix/suffix bytes.
    let bytes = val.as_bytes();
    for pad in 0..3usize {
        let mut buf = Vec::with_capacity(pad + bytes.len());
        buf.resize(pad, 0u8);
        buf.extend_from_slice(bytes);
        let encoded = base64::engine::general_purpose::STANDARD.encode(&buf);
        // Leading chars mixed with synthetic zero prefix bytes:
        // pad=0 -> 0 mixed chars; pad=1 -> first 2 chars; pad=2 -> first 3 chars.
        let trim_start = match pad {
            0 => 0,
            1 => 2,
            _ => 3,
        };
        // Trailing chars mixed with trailing zero padding (or `=`):
        // (pad + len) % 3 == 0 -> exact boundary (0 mixed); else trim last 2..=3 chars.
        let rem = (pad + bytes.len()) % 3;
        let trim_end = match rem {
            0 => 0,
            1 => 3, // 1 byte -> 2 data chars + "==" (last data char depends on next byte)
            _ => 2, // 2 bytes -> 3 data chars + "=" (3rd data char depends on next byte)
        };
        if encoded.len() > trim_start + trim_end {
            let core = &encoded[trim_start..encoded.len() - trim_end];
            if core.len() >= 10 {
                push_unique(core.to_string());
            }
        }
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
            "Authorization: Bearer ⟦ANTHROPIC_API_KEY: sk-a… elided⟧ and dev1234"
        );
        assert!(!raw_out.contains("SuperSecret"));

        // URL-encoded form is masked.
        let url_out = masker.mask("url=https://api.example.com?k=sk-ant-api03-SuperSecret%2BKey%2F99%3D%3D");
        assert!(url_out.contains("⟦ANTHROPIC_API_KEY: sk-a… elided⟧"), "{url_out}");
        assert!(!url_out.contains("SuperSecret"));

        // Base64 embedded at all 3 byte offsets is masked.
        for prefix in ["", "x", "xy"] {
            let blob = base64::engine::general_purpose::STANDARD
                .encode(format!("{prefix}{secret}tail").as_bytes());
            let masked = masker.mask(&blob);
            assert!(
                masked.contains("⟦ANTHROPIC_API_KEY: sk-a… elided⟧"),
                "phase prefix={prefix:?} not masked: {masked}"
            );
        }
    }

    #[test]
    fn masks_multiline_pem_and_json_escaped_secrets() {
        let pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC\n-----END PRIVATE KEY-----";
        let quoted = "tok\"with\\slash1234";
        let masker = SecretMasker::new([("SIGNING_KEY", pem), ("QUOTED_KEY", quoted)]);

        let cat_n = "  1\t-----BEGIN PRIVATE KEY-----\n  2\tMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC\n";
        let masked_pem = masker.mask(cat_n);
        assert!(masked_pem.contains("⟦SIGNING_KEY: ----… elided⟧"), "{masked_pem}");
        assert!(!masked_pem.contains("MIIEvQIBADAN"));

        let json_body = format!("{{\"key\":{}}}", serde_json::to_string(quoted).unwrap());
        let masked_json = masker.mask(&json_body);
        assert!(masked_json.contains("⟦QUOTED_KEY: tok\"… elided⟧"), "{masked_json}");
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
        let masker = SecretMasker::new([("OPENAI_API_KEY", secret)]);

        let mut text_msg = json!({
            "role": "tool",
            "tool_call_id": "c1",
            "content": format!("leaked {secret}"),
            "entropy_display": format!("diff {secret}")
        });
        masker.mask_tool_message(&mut text_msg);
        assert_eq!(text_msg["content"], "leaked ⟦OPENAI_API_KEY: sk-t… elided⟧");
        assert_eq!(text_msg["entropy_display"], "diff ⟦OPENAI_API_KEY: sk-t… elided⟧");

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
            "[Image: ⟦OPENAI_API_KEY: sk-t… elided⟧.png]"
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
    fn streaming_masker_masks_secrets_split_across_arbitrary_boundaries_and_utf8() {
        let long_secret = "sk-ant-api03-SuperSecretKey99";
        let short_secret = "SuperSecret";
        let masker = std::sync::Arc::new(SecretMasker::new([
            ("ANTHROPIC_API_KEY", long_secret),
            ("SHORT_KEY", short_secret),
        ]));
        let input = format!("prefix café {long_secret} middle {short_secret} tail 🚀 {long_secret}");
        let expected = masker.mask(&input).into_owned();
        assert!(!expected.contains(long_secret));
        assert!(!expected.contains(short_secret));
        assert!(expected.contains("⟦SHORT_KEY: Su… elided⟧"), "{expected}");

        // Feed 1 char at a time and also fixed small chunks to exercise every possible split.
        for chunk_chars in [1usize, 3, 7, 15] {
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
}
