//! Explicit and automatic conversation compaction into structured summary checkpoints.

use anyhow::Context;
use serde_json::{Value, json};

use crate::chat::{Chat, ChatStore};
use crate::context::{self, CompactionPlan, ContextBudget};
use super::ModelEndpoint;

/// Optional warm-turn context enabling KV/prompt-cache-reusing compaction calls.
pub(super) struct CompactionCacheContext<'a> {
    pub system_prompt: &'a str,
    pub tools: &'a [Value],
    pub chat_id: &'a str,
    pub budget: ContextBudget,
    /// Optional override for `last_user_pos` (relative to compaction `start`) when `chat` was
    /// pre-sliced for background compaction, preserving exact KV-cache prefix parity.
    pub last_user_pos_override: Option<Option<usize>>,
}

/// Runs an explicit manual compaction (e.g. from `/compact`) on an idle chat.
pub async fn compact_chat(
    store: &ChatStore,
    endpoint: &ModelEndpoint,
    chat: &mut Chat,
    keep_recent_messages: usize,
) -> anyhow::Result<Option<String>> {
    compact_chat_with_focus(store, endpoint, chat, keep_recent_messages, None).await
}

/// Runs an explicit manual compaction with optional user focus instructions (`/compact <focus>`),
/// using token-budgeted split-turn planning and cumulative read/modified file tracking.
pub async fn compact_chat_with_focus(
    store: &ChatStore,
    endpoint: &ModelEndpoint,
    chat: &mut Chat,
    keep_recent_messages: usize,
    focus_instructions: Option<&str>,
) -> anyhow::Result<Option<String>> {
    let budget = ContextBudget::for_window_and_wire(endpoint.context_window, endpoint.wire_protocol());
    let calibrator = context::load_cached_calibrator(&endpoint.completions_url, &endpoint.model);
    let tail_budget = budget.compact_tail_budget(1_000, Some(&calibrator));
    let Some(plan) = context::plan_compaction(
        chat,
        tail_budget,
        keep_recent_messages.max(2),
    ) else {
        return Ok(None);
    };
    let client = crate::wire::http_client();
    let summary = run_compaction_summary_with_plan(
        &client,
        endpoint,
        chat,
        &plan,
        focus_instructions,
        None,
    )
    .await?;
    chat.set_compaction_with_files(
        plan.split_index,
        summary.clone(),
        plan.read_files,
        plan.modified_files,
    );
    store.save_async(chat).await?;
    Ok(Some(summary))
}

/// Computes the actual `max_tokens` budget that [`crate::wire::build_cached_prefix_text_request`]
/// will send for cached-prefix compaction, including the `+ 1_024` thinking-headroom bump on
/// Anthropic, OpenAI reasoning, local thinking, and Gemini 2.5+/3 models.
fn effective_cached_compaction_max_tokens(
    endpoint: &ModelEndpoint,
    wire: crate::WireProtocol,
    max_tokens: u32,
) -> u32 {
    use crate::WireProtocol;
    use crate::models::ReasoningEffort;
    let bumped = max_tokens.saturating_add(1_024);
    match wire {
        WireProtocol::AnthropicMessages => {
            if endpoint.reasoning_effort != ReasoningEffort::Off {
                bumped.max(1_536)
            } else {
                max_tokens
            }
        }
        WireProtocol::OpenAiCompletions => {
            if crate::wire::is_openai_reasoning_model(&endpoint.model)
                || (crate::models::is_local_url(&endpoint.completions_url)
                    && endpoint.reasoning_effort != ReasoningEffort::Off)
            {
                bumped
            } else {
                max_tokens
            }
        }
        WireProtocol::OpenAiResponses => {
            if crate::wire::is_openai_reasoning_model(&endpoint.model) {
                bumped
            } else {
                max_tokens
            }
        }
        WireProtocol::GoogleGenAi => {
            let lower = endpoint.model.to_ascii_lowercase();
            if lower.contains("2.5") || lower.contains("gemini-3") {
                bumped
            } else {
                max_tokens
            }
        }
    }
}

pub(super) async fn run_compaction_summary_with_plan(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    chat: &Chat,
    plan: &CompactionPlan,
    focus_instructions: Option<&str>,
    cache_ctx: Option<&CompactionCacheContext<'_>>,
) -> anyhow::Result<String> {
    let max_tokens = context::compaction_summary_max_tokens(endpoint.context_window);

    // 1. Prefer a KV/prompt-cache-reusing compaction call when warm turn context is available and
    //    fits comfortably inside the context window. Any error or empty reply falls through cleanly.
    if let Some(ctx) = cache_ctx {
        let wire = endpoint.wire_protocol();
        let cached_msgs = context::build_cached_compaction_messages_with_last_user_pos(
            chat,
            plan,
            wire,
            &ctx.budget,
            focus_instructions,
            ctx.last_user_pos_override,
        );
        let sys_val = json!({ "role": "system", "content": ctx.system_prompt });
        let calibrator =
            context::load_cached_calibrator(&endpoint.completions_url, &endpoint.model);
        let raw_est = context::estimate_request_tokens(&sys_val, &cached_msgs, ctx.tools);
        let effective_max_tokens =
            effective_cached_compaction_max_tokens(endpoint, wire, max_tokens);
        let est_tokens = calibrator
            .adjust(raw_est)
            .saturating_add(u64::from(effective_max_tokens));
        let safe_ceiling = ((endpoint.context_window as f64) * 0.95) as u64;
        if cached_msgs.len() > 1 && est_tokens < safe_ceiling {
            let hint = crate::wire::CacheHint::main(ctx.chat_id);
            match crate::wire::complete_cached_prefix_text(
                client,
                endpoint,
                ctx.system_prompt,
                &cached_msgs,
                ctx.tools,
                max_tokens,
                Some(&hint),
            )
            .await
            {
                Ok(summary) if !summary.trim().is_empty() => return Ok(summary),
                Ok(_) => {
                    tracing::debug!(
                        chat = %ctx.chat_id,
                        "cache-reusing compaction returned empty text; falling back to flattened prompt"
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        chat = %ctx.chat_id,
                        error = %err,
                        "cache-reusing compaction failed; falling back to flattened prompt"
                    );
                }
            }
        }
    }

    // 2. Flattened transcript compaction with progressive shrink-retry (`100% → 70% → 45%`) if the
    //    server rejects the prompt for exceeding its real context window.
    const SHRINK_SCALES: &[usize] = &[100, 70, 45];
    let mut last_err: Option<anyhow::Error> = None;
    for (idx, &scale) in SHRINK_SCALES.iter().enumerate() {
        let prompt_msgs = context::build_compaction_prompt_with_scale(
            chat,
            plan,
            endpoint.context_window,
            focus_instructions,
            scale,
        );
        let system_prompt = prompt_msgs
            .first()
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        let user_prompt = prompt_msgs
            .get(1)
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        match crate::wire::complete_text(
            client,
            endpoint,
            system_prompt,
            user_prompt,
            max_tokens,
            None,
        )
        .await
        {
            Ok(summary) if !summary.trim().is_empty() => return Ok(summary),
            Ok(_) => {
                last_err = Some(anyhow::anyhow!("empty compaction summary"));
                break;
            }
            Err(err) => {
                let is_overflow = crate::wire::is_context_overflow_error(&err);
                let has_more = idx + 1 < SHRINK_SCALES.len();
                if is_overflow && has_more {
                    tracing::warn!(
                        scale,
                        next_scale = SHRINK_SCALES[idx + 1],
                        error = %err,
                        "compaction prompt overflowed context window; retrying with shrunk transcript"
                    );
                    last_err = Some(err);
                    continue;
                }
                return Err(err).context("compaction summary request failed");
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("empty compaction summary")))
        .context("compaction summary request failed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WireProtocol;
    use crate::models::ReasoningEffort;

    fn endpoint_for(url: &str, model: &str, effort: ReasoningEffort) -> ModelEndpoint {
        ModelEndpoint::new(url, "", model, 128_000).with_reasoning_effort(effort)
    }

    #[test]
    fn effective_cached_compaction_max_tokens_accounts_for_thinking_headroom() {
        let anthropic_auto = endpoint_for(
            "https://api.anthropic.com/v1/messages",
            "claude-sonnet-4-5",
            ReasoningEffort::Auto,
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(
                &anthropic_auto,
                WireProtocol::AnthropicMessages,
                1_024
            ),
            2_048
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(
                &anthropic_auto,
                WireProtocol::AnthropicMessages,
                256
            ),
            1_536
        );

        let anthropic_off = endpoint_for(
            "https://api.anthropic.com/v1/messages",
            "claude-sonnet-4-5",
            ReasoningEffort::Off,
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(
                &anthropic_off,
                WireProtocol::AnthropicMessages,
                1_024
            ),
            1_024
        );

        let o3 = endpoint_for(
            "https://api.openai.com/v1/responses",
            "o3-mini",
            ReasoningEffort::Auto,
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(&o3, WireProtocol::OpenAiResponses, 1_024),
            2_048
        );

        let gpt4o = endpoint_for(
            "https://api.openai.com/v1/responses",
            "gpt-4o",
            ReasoningEffort::Auto,
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(&gpt4o, WireProtocol::OpenAiResponses, 1_024),
            1_024
        );

        let gemini25 = endpoint_for(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
            "gemini-2.5-pro",
            ReasoningEffort::Auto,
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(
                &gemini25,
                WireProtocol::GoogleGenAi,
                1_024
            ),
            2_048
        );
    }
}

