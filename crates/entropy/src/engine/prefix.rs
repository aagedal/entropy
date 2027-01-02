//! Detects in-session changes that force the model to reprocess the whole conversation.
//!
//! Prompt caches (local KV caches and cloud prompt caching) only help while the request prefix
//! — model, system prompt, tools array, then the earlier messages — stays byte-identical. Plan ↔
//! Build toggles and most prompt edits keep it that way: the system prompt is frozen and changes
//! travel as append-only `<runtime_update>` deltas, and the tools array never changes. Switching
//! model or provider, changing the toolset or MCP servers, or a wholesale system prompt rewrite
//! cannot be delivered that way. [`reprocess_notice`] compares the would-be prefix against the
//! one recorded on the [`Chat`] at the previous turn, so hosts can warn (or ask) before sending.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{ModelEndpoint, TurnConfig};
use crate::chat::Chat;

/// Conversations smaller than this (estimated prompt tokens) reprocess quickly; no warning.
pub const REPROCESS_WARN_MIN_TOKENS: u64 = 8_000;

/// Stable hashes of the parts of a request that prefix a conversation in the prompt cache.
///
/// Persisted on [`Chat::prefix_fingerprint`], so hashes use FNV-1a (stable across Rust versions
/// and processes) rather than `DefaultHasher`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrefixFingerprint {
    /// Endpoint URL + model id.
    pub model: u64,
    /// Serialized tools array.
    pub tools: u64,
    /// System prompt actually sent (the frozen one while deltas suffice).
    pub system: u64,
}

/// Which part of the cached prefix changed (most significant first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixChange {
    Model,
    Tools,
    SystemPrompt,
}

impl PrefixChange {
    /// Short user-facing description of the change, e.g. "Switching model".
    pub fn label(self) -> &'static str {
        match self {
            Self::Model => "Switching model",
            Self::Tools => "Changing the tool list",
            Self::SystemPrompt => "Rewriting the system prompt",
        }
    }
}

/// A pending prefix change large enough to be worth warning about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReprocessNotice {
    pub change: PrefixChange,
    /// Estimated prompt tokens the next request will reprocess.
    pub tokens: u64,
    /// Fingerprint of the would-be prefix (hosts key confirmations on it).
    pub fingerprint: PrefixFingerprint,
}

/// Marker shared by every reprocess notice so hosts can route it (see [`is_reprocess_notice`]).
const NOTICE_MARKER: &str = " tokens of context (slow on local models).";

impl ReprocessNotice {
    /// One-line notice, e.g. "Switching model will reprocess ~42k tokens of context (slow on
    /// local models)."
    pub fn message(&self) -> String {
        let tokens = if self.tokens >= 1_000 {
            format!("{}k", (self.tokens + 500) / 1_000)
        } else {
            self.tokens.to_string()
        };
        format!(
            "{} will reprocess ~{tokens}{NOTICE_MARKER}",
            self.change.label()
        )
    }
}

/// Returns `true` for notice text produced by [`ReprocessNotice::message`].
pub fn is_reprocess_notice(text: &str) -> bool {
    text.contains(" will reprocess ~") && text.ends_with(NOTICE_MARKER)
}

fn fnv1a(parts: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in *part {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        // Separator so ("ab", "c") and ("a", "bc") differ.
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

impl PrefixFingerprint {
    /// Fingerprints a request prefix: endpoint + model, tools array, and wire system prompt.
    pub fn compute(endpoint: &ModelEndpoint, tools: &[Value], wire_system: &str) -> Self {
        let tools_json = serde_json::to_string(tools).unwrap_or_default();
        Self {
            model: fnv1a(&[
                endpoint.completions_url.as_bytes(),
                endpoint.model.as_bytes(),
            ]),
            tools: fnv1a(&[tools_json.as_bytes()]),
            system: fnv1a(&[wire_system.as_bytes()]),
        }
    }

    /// The most significant difference from `prev`, or `None` when the prefix is unchanged.
    pub fn change_from(&self, prev: &Self) -> Option<PrefixChange> {
        if self.model != prev.model {
            Some(PrefixChange::Model)
        } else if self.tools != prev.tools {
            Some(PrefixChange::Tools)
        } else if self.system != prev.system {
            Some(PrefixChange::SystemPrompt)
        } else {
            None
        }
    }
}

/// System prompt the engine offers for this turn: the host prompt plus, in Build mode, a one-line
/// handoff naming plans written under `.entropy/plans/` (so a Plan → Build switch carries the
/// plan path in the append-only `<runtime_update>` delta).
pub(crate) fn turn_system_prompt(cfg: &TurnConfig, chat: &Chat) -> String {
    let mut prompt = cfg.system_prompt.clone();
    if !cfg.minimal_context
        && !cfg.workspace.is_plan_mode()
        && let Some(line) = crate::plans::handoff_line(&chat.messages, cfg.workspace.main())
    {
        if !prompt.ends_with('\n') {
            prompt.push('\n');
        }
        prompt.push_str(&line);
        prompt.push('\n');
    }
    prompt
}

/// Fingerprint of the upcoming request plus a notice when it would reprocess a non-trivial
/// conversation (≥ [`REPROCESS_WARN_MIN_TOKENS`]) because the prefix changed since the last turn.
pub(crate) fn check_prefix(
    cfg: &TurnConfig,
    chat: &Chat,
    tools: &[Value],
    latest_system_prompt: &str,
) -> (PrefixFingerprint, Option<ReprocessNotice>) {
    let wire_system = chat.wire_system_prompt_preview(latest_system_prompt);
    let fingerprint = PrefixFingerprint::compute(&cfg.endpoint, tools, wire_system);
    let notice = chat
        .prefix_fingerprint
        .as_ref()
        .and_then(|prev| fingerprint.change_from(prev))
        .and_then(|change| {
            let active = &chat.messages[chat.active_start_index()..];
            let tokens = crate::context::estimate_request_tokens(
                &json!({ "role": "system", "content": wire_system }),
                active,
                tools,
            );
            (tokens >= REPROCESS_WARN_MIN_TOKENS).then_some(ReprocessNotice {
                change,
                tokens,
                fingerprint,
            })
        });
    (fingerprint, notice)
}

/// Returns a [`ReprocessNotice`] when running `cfg` on `chat` now would force the model to
/// reprocess a non-trivial conversation (model/provider switch, changed tools array, or a system
/// prompt change too large for a `<runtime_update>` delta). Call it before sending, with the
/// user's message already appended; hosts that confirm can then set
/// [`Chat::prefix_fingerprint`] to [`ReprocessNotice::fingerprint`] so the engine does not emit
/// the same notice again. Otherwise [`crate::run_turn`] emits it as a `Notice` event.
pub fn reprocess_notice(cfg: &TurnConfig, chat: &Chat) -> Option<ReprocessNotice> {
    let tools = cfg.tool_definitions();
    let system = turn_system_prompt(cfg, chat);
    check_prefix(cfg, chat, &tools, &system).1
}
