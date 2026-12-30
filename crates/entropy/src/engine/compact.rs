//! Explicit and automatic conversation compaction into structured summary checkpoints.

use anyhow::Context;
use serde_json::{Value, json};

use crate::chat::{Chat, ChatStore};
use crate::context::{self, CompactionPlan, ContextBudget};
use super::ModelEndpoint;

/// Normalizes side-chat history into strictly alternating `("user", ...)` / `("assistant", ...)`
/// pairs ending on `"assistant"` (up to `max_messages` messages, rounded down to an even pair
/// count), so appending the next `"user"` question never violates strict Jinja chat templates.
pub fn normalize_side_chat_history<'a>(
    history: &'a [(String, String)],
    max_messages: usize,
) -> Vec<(&'static str, &'a str)> {
    let mut pairs: Vec<(&'a str, &'a str)> = Vec::new();
    let mut pending_user: Option<&'a str> = None;
    for (role, text) in history {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        match role.as_str() {
            "user" => pending_user = Some(trimmed),
            "assistant" => {
                if let Some(u) = pending_user.take() {
                    pairs.push((u, trimmed));
                }
            }
            _ => {}
        }
    }
    let max_pairs = max_messages / 2;
    let start = pairs.len().saturating_sub(max_pairs);
    let mut out = Vec::with_capacity((pairs.len() - start) * 2);
    for (u, a) in &pairs[start..] {
        out.push(("user", *u));
        out.push(("assistant", *a));
    }
    out
}

/// Answers a quick, tool-free `/btw` side-chat question seeded with a bounded excerpt of `chat`
/// across any of Entropy's 4 wire adapters without mutating `chat.messages` or invalidating the
/// main session's KV-cache prefix.
pub async fn side_chat_reply(
    endpoint: &ModelEndpoint,
    chat: &Chat,
    history: &[(String, String)],
    question: &str,
) -> anyhow::Result<String> {
    side_chat_reply_with_masker(endpoint, chat, history, question, None).await
}

/// Like [`side_chat_reply`], using an optional caller-provided [`crate::secrets::SecretMasker`]
/// (falling back to provider env vars + endpoint API key / custom auth headers when `None`).
pub async fn side_chat_reply_with_masker(
    endpoint: &ModelEndpoint,
    chat: &Chat,
    history: &[(String, String)],
    question: &str,
    masker: Option<&crate::secrets::SecretMasker>,
) -> anyhow::Result<String> {
    side_chat_reply_with_usage(endpoint, chat, history, question, masker)
        .await
        .map(|(reply, _)| reply)
}

/// Like [`side_chat_reply_with_masker`], also returning the request's estimated token usage
/// for spending-cap accounting.
pub async fn side_chat_reply_with_usage(
    endpoint: &ModelEndpoint,
    chat: &Chat,
    history: &[(String, String)],
    question: &str,
    masker: Option<&crate::secrets::SecretMasker>,
) -> anyhow::Result<(String, super::TokenUsage)> {
    let q = question.trim();
    anyhow::ensure!(!q.is_empty(), "Enter a question after `/btw`.");

    let clear_start = chat
        .clear_before_index
        .unwrap_or(0)
        .min(chat.messages.len());
    let mut excerpt = String::new();
    if let Some(comp) = &chat.compaction
        && (chat.clear_before_index.is_none() || comp.before_index > clear_start)
    {
        excerpt.push_str("[Earlier summary]\n");
        excerpt.push_str(&crate::tools::clip(&comp.summary, 1_200));
        excerpt.push_str("\n\n");
    }
    let active_start = chat.active_start_index();
    let mut recent_turns: Vec<(&str, String)> = Vec::new();
    for msg in chat.messages[active_start..].iter().rev() {
        let role = msg["role"].as_str().unwrap_or("");
        if !matches!(role, "user" | "assistant") {
            continue;
        }
        let text = match &msg["content"] {
            Value::String(s) => s.trim().to_string(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if text.is_empty() {
            continue;
        }
        recent_turns.push((role, text));
        if recent_turns.len() >= 14 {
            break;
        }
    }
    recent_turns.reverse();
    for (role, text) in recent_turns {
        excerpt.push_str(&format!("[{role}]\n{}\n\n", crate::tools::clip(&text, 600)));
    }
    let default_masker;
    let effective_masker = match masker {
        Some(m) => m,
        None => {
            let endpoint_secrets = crate::secrets::collect_endpoint_direct_secrets(endpoint);
            let direct_keys: Vec<(&str, &str)> = endpoint_secrets
                .iter()
                .map(|s| ("API_KEY", s.as_str()))
                .collect();
            default_masker = crate::secrets::SecretMasker::from_provider_env(&[], &direct_keys);
            &default_masker
        }
    };
    let masked_excerpt = effective_masker.mask(excerpt.trim());
    let excerpt = crate::tools::clip(masked_excerpt.as_ref(), 5_500);

    let system = if excerpt.is_empty() {
        "You are a concise side-chat assistant (/btw). Answer quick tangential questions directly without running tools or modifying files.".to_string()
    } else {
        format!(
            "You are a concise side-chat assistant (/btw) helping the user with a quick tangential question about their main thread without polluting it. Answer directly and briefly without running tools or modifying files.\n\nMain thread context:\n{excerpt}"
        )
    };

    let mut user_prompt = String::new();
    let norm = normalize_side_chat_history(history, 10);
    if !norm.is_empty() {
        user_prompt.push_str("Prior side-chat exchange:\n");
        for (role, text) in norm {
            let masked = effective_masker.mask(text);
            user_prompt.push_str(&format!("[{role}] {masked}\n"));
        }
        user_prompt.push('\n');
    }
    let masked_q = effective_masker.mask(q);
    user_prompt.push_str(masked_q.as_ref());

    let client = crate::wire::short_http_client_for_endpoint(endpoint);
    let reply =
        crate::wire::complete_text(&client, endpoint, &system, &user_prompt, 1_024, Some(0.3))
            .await?;
    let usage = super::TokenUsage::estimate_text(&system, &user_prompt, &reply);
    let trimmed = reply.trim().to_string();
    anyhow::ensure!(!trimmed.is_empty(), "Model returned an empty `/btw` reply.");
    Ok((trimmed, usage))
}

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

/// Result of a goal-directed [`handoff_chat`] session transition.
#[derive(Debug, Clone)]
pub struct HandoffResult {
    /// Newly created, persisted child session linked via `parent_id`.
    pub chat: Chat,
    /// Curated handoff brief distilled for `next_goal`.
    pub brief: String,
    /// Normalized next-goal text (useful for prefilling the composer or launching the next turn).
    pub next_goal: String,
    /// `true` when the LLM synthesis call failed and the deterministic extractive fallback was used.
    pub used_fallback: bool,
    /// Estimated token usage of the brief synthesis request, for spending-cap accounting
    /// (`None` when the request failed).
    pub usage: Option<super::TokenUsage>,
}

/// Distills an existing session into a clean, goal-directed handoff brief and creates a fresh
/// linked child session (`parent_id = source.id`) with a clean context window and KV cache.
///
/// Unlike in-place compaction (which retains noisy recent turns and dead-end tool outputs),
/// handoff discards accumulated error traces and seeds the new session with:
/// - a curated `Compaction` checkpoint (`before_index = 0`) containing the handoff brief plus
///   cumulative `<read_files>` / `<modified_files>` and active `<tasks>`, and
/// - a concise opening assistant acknowledgement so all providers observe strict
///   `user -> assistant -> user` role alternation on the very next prompt.
pub async fn handoff_chat(
    store: &ChatStore,
    endpoint: &ModelEndpoint,
    source: &Chat,
    next_goal: &str,
) -> anyhow::Result<HandoffResult> {
    let has_active_compaction = source
        .compaction
        .as_ref()
        .is_some_and(|c| source.clear_before_index.is_none_or(|clr| c.before_index > clr));
    if source.active_start_index() >= source.messages.len() && !has_active_compaction {
        anyhow::bail!("Nothing to hand off yet — start a conversation first.");
    }
    let trimmed_goal = next_goal.trim();
    let effective_goal = if trimmed_goal.is_empty() {
        "Continue the current work cleanly from the verified state below."
    } else {
        trimmed_goal
    };

    let split_index = source.messages.len();
    let (read_files, modified_files) = context::collect_compacted_files(source, split_index);
    let plan = CompactionPlan {
        split_index,
        is_split_turn: false,
        turn_user_index: None,
        read_files: read_files.clone(),
        modified_files: modified_files.clone(),
    };
    let focus = format!(
        "Create a crisp, goal-directed HANDOFF BRIEF for a brand-new coding session whose next goal is:\n\
         {effective_goal}\n\n\
         Include ONLY what the new session needs: verified facts, relevant file paths/symbols, \
         decisions made, current state of changes/tests, known pitfalls to avoid, and concrete first steps. \
         Omit dead-end attempts, verbose logs, and unrelated chatter."
    );

    let client = crate::wire::http_client();
    let mut usage = None;
    let (brief, used_fallback) = match run_compaction_summary_with_plan(
        &client,
        endpoint,
        source,
        &plan,
        Some(&focus),
        None,
    )
    .await
    {
        Ok(summary) if !summary.trim().is_empty() => {
            usage = Some(estimate_pending_compaction_usage(source, split_index, &summary));
            (summary.trim().to_string(), false)
        }
        Ok(summary) => {
            // An empty reply was still a billed request.
            usage = Some(estimate_pending_compaction_usage(source, split_index, &summary));
            let fallback = context::fallback_extractive_summary(source, split_index);
            let combined = format!(
                "## Next Goal\n{effective_goal}\n\n## Carry-Over Context\n{fallback}"
            );
            (combined, true)
        }
        Err(_) => {
            let fallback = context::fallback_extractive_summary(source, split_index);
            let combined = format!(
                "## Next Goal\n{effective_goal}\n\n## Carry-Over Context\n{fallback}"
            );
            (combined, true)
        }
    };

    let mut child = Chat::new(&source.project);
    child.parent_id = Some(source.id.clone());
    child.forked_at = Some(split_index);
    child.tasks = source.tasks.clone();
    child.title = {
        let base = if !trimmed_goal.is_empty() {
            trimmed_goal
        } else if source.title != "New chat" {
            source.title.as_str()
        } else {
            "Session handoff"
        };
        let short: String = base.chars().take(48).collect();
        let suffix = if base.chars().count() > 48 { "…" } else { "" };
        format!("Handoff: {short}{suffix}")
    };

    let ack = if trimmed_goal.is_empty() {
        "Handoff context loaded in a clean session. What should we tackle next?".to_string()
    } else {
        format!("Handoff context loaded in a clean session. Ready to work on: {trimmed_goal}")
    };
    child.messages.push(json!({
        "role": "assistant",
        "content": ack
    }));
    child.set_compaction_with_files(0, brief.clone(), read_files, modified_files);
    store.save_async(&mut child).await?;

    Ok(HandoffResult {
        chat: child,
        brief,
        next_goal: trimmed_goal.to_string(),
        used_fallback,
        usage,
    })
}

/// Estimates the token usage of one compaction summary request (the wire text APIs it uses
/// don't report usage), for spending-cap accounting: the newly summarized messages
/// `chat.messages[from..to]` plus the previous summary and prompt overhead in, `summary` out.
///
/// Call it *before* applying the new checkpoint so `chat.compaction` is still the previous one
/// (or pass the previous checkpoint's `before_index` as `from`).
pub fn estimate_compaction_usage(
    chat: &Chat,
    from: usize,
    to: usize,
    previous_summary_chars: usize,
    summary: &str,
) -> super::TokenUsage {
    let end = to.min(chat.messages.len());
    let start = from.min(end);
    let prompt = chat.messages[start..end]
        .iter()
        .map(context::estimate_value_tokens)
        .sum::<u64>()
        .saturating_add((previous_summary_chars as u64).div_ceil(4))
        .saturating_add(1_500);
    let completion = (summary.len() as u64).div_ceil(4);
    super::TokenUsage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt.saturating_add(completion),
        ..Default::default()
    }
}

/// [`estimate_compaction_usage`] for a chat whose `chat.compaction` is still the checkpoint
/// that precedes `split_index`.
pub(super) fn estimate_pending_compaction_usage(
    chat: &Chat,
    split_index: usize,
    summary: &str,
) -> super::TokenUsage {
    let (from, prev_chars) = chat
        .compaction
        .as_ref()
        .map_or((0, 0), |c| (c.before_index, c.summary.len()));
    estimate_compaction_usage(chat, from, split_index, prev_chars, summary)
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
    compact_chat_with_config(
        store,
        endpoint,
        chat,
        keep_recent_messages,
        focus_instructions,
        &crate::config::CompactionConfig::default(),
    )
    .await
}

/// Variant of [`compact_chat_with_focus`] that applies user `[compaction]` settings (`max_tokens`
/// and `buffer`) when computing the manual compaction tail budget.
pub async fn compact_chat_with_config(
    store: &ChatStore,
    endpoint: &ModelEndpoint,
    chat: &mut Chat,
    keep_recent_messages: usize,
    focus_instructions: Option<&str>,
    compaction_cfg: &crate::config::CompactionConfig,
) -> anyhow::Result<Option<String>> {
    let budget =
        ContextBudget::for_window_and_wire(endpoint.context_window, endpoint.wire_protocol())
            .with_compaction_config(compaction_cfg);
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

/// Partial manual compaction ("summarize up to here" from the rewind picker or
/// `/compact before <N>`): summarizes every active message before the user turn at
/// `before_index` into the standard summary checkpoint and keeps that turn and all later turns
/// verbatim. Files are never touched. Returns `Ok(None)` when there is nothing new to compact
/// before `before_index` (see [`context::plan_compaction_before`]).
pub async fn compact_chat_before(
    store: &ChatStore,
    endpoint: &ModelEndpoint,
    chat: &mut Chat,
    before_index: usize,
    focus_instructions: Option<&str>,
) -> anyhow::Result<Option<String>> {
    let Some(plan) = context::plan_compaction_before(chat, before_index) else {
        return Ok(None);
    };
    let client = crate::wire::http_client();
    let summary =
        run_compaction_summary_with_plan(&client, endpoint, chat, &plan, focus_instructions, None)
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
            if !matches!(
                endpoint.reasoning_effort,
                ReasoningEffort::Auto | ReasoningEffort::Off
            ) {
                bumped.max(1_536)
            } else {
                max_tokens
            }
        }
        WireProtocol::OpenAiCompletions => {
            if crate::wire::is_openai_reasoning_model(&endpoint.model)
                || ((crate::models::is_local_url(&endpoint.completions_url)
                    || crate::wire::is_reasoning_content_required_model(&endpoint.model))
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
            if crate::wire::is_gemini_thinking_model(&endpoint.model)
                && (endpoint.reasoning_effort != ReasoningEffort::Off
                    || crate::wire::gemini::is_always_thinking_gemini_model(&endpoint.model))
            {
                bumped
            } else {
                max_tokens
            }
        }
    }
}

/// Computes a reasoning-aware `max_tokens` argument for compaction and handoff summary calls so
/// models whose thinking tokens share the output limit (local thinking models on cached-prefix
/// compaction, OpenAI reasoning models, and Gemini thinking models) don't exhaust a tight fixed
/// cutoff inside `<think>` and emit empty summaries.
///
/// When `remaining_safe_budget` is provided (cached-prefix path), the returned cap is clamped so
/// that `effective_cached_compaction_max_tokens(endpoint, wire, cap)` stays strictly within the
/// remaining context headroom, preserving KV-cache hits on tight windows.
fn compaction_output_max_tokens(
    endpoint: &ModelEndpoint,
    wire: crate::WireProtocol,
    base_max_tokens: u32,
    is_cached_prefix: bool,
    remaining_safe_budget: Option<u64>,
) -> u32 {
    use crate::WireProtocol;
    use crate::models::ReasoningEffort;

    let shares_reasoning_budget = match wire {
        WireProtocol::OpenAiCompletions => {
            crate::wire::is_openai_reasoning_model(&endpoint.model)
                || (crate::wire::is_reasoning_content_required_model(&endpoint.model)
                    && endpoint.reasoning_effort != ReasoningEffort::Off)
                || (is_cached_prefix
                    && crate::models::is_local_url(&endpoint.completions_url)
                    && endpoint.reasoning_effort != ReasoningEffort::Off)
        }
        WireProtocol::OpenAiResponses => crate::wire::is_openai_reasoning_model(&endpoint.model),
        WireProtocol::GoogleGenAi => {
            crate::wire::is_gemini_thinking_model(&endpoint.model)
                && (endpoint.reasoning_effort != ReasoningEffort::Off
                    || crate::wire::gemini::is_always_thinking_gemini_model(&endpoint.model))
        }
        // Anthropic's cached-prefix path caps `thinking.budget_tokens` at 1,024 explicitly, and
        // its flattened `complete_text` path omits `thinking`.
        WireProtocol::AnthropicMessages => false,
    };

    if !shares_reasoning_budget {
        return base_max_tokens;
    }

    // Scale reasoning headroom with the model's context window (4k–12k) rather than a fixed +1k.
    let target = ((endpoint.context_window / 16).clamp(4_096, 12_288) as u32).max(base_max_tokens);
    // `build_cached_prefix_text_request` / `build_text_request` also add `+ 1_024` for reasoning
    // models, so subtract that bump when computing the argument to pass in.
    let desired_arg = target.saturating_sub(1_024).max(base_max_tokens);

    if let Some(remaining) = remaining_safe_budget {
        // Reserve room for the `+ 1_024` wire bump so `calibrator.adjust(raw_est) + effective`
        // remains below `safe_ceiling` (keeping cached-prefix compaction viable on tight windows).
        let max_fitting_arg = remaining
            .saturating_sub(1_025)
            .min(u64::from(u32::MAX)) as u32;
        if max_fitting_arg <= base_max_tokens {
            base_max_tokens
        } else {
            desired_arg.min(max_fitting_arg)
        }
    } else {
        desired_arg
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
    let base_max_tokens = context::compaction_summary_max_tokens(endpoint.context_window);
    let wire = endpoint.wire_protocol();

    // 1. Prefer a KV/prompt-cache-reusing compaction call when warm turn context is available and
    //    fits comfortably inside the context window. Any error or empty reply falls through cleanly.
    if let Some(ctx) = cache_ctx {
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
        let adjusted_est = calibrator.adjust(raw_est);
        let safe_ceiling = ((endpoint.context_window as f64) * 0.95) as u64;
        let remaining_safe = safe_ceiling.saturating_sub(adjusted_est);
        let cached_max_tokens = compaction_output_max_tokens(
            endpoint,
            wire,
            base_max_tokens,
            true,
            Some(remaining_safe),
        );
        let effective_max_tokens =
            effective_cached_compaction_max_tokens(endpoint, wire, cached_max_tokens);
        let est_tokens = adjusted_est.saturating_add(u64::from(effective_max_tokens));
        if cached_msgs.len() > 1 && est_tokens < safe_ceiling {
            let hint = crate::wire::CacheHint::main(ctx.chat_id);
            match crate::wire::complete_cached_prefix_text(
                client,
                endpoint,
                ctx.system_prompt,
                &cached_msgs,
                ctx.tools,
                cached_max_tokens,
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
    let flattened_max_tokens =
        compaction_output_max_tokens(endpoint, wire, base_max_tokens, false, None);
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
            flattened_max_tokens,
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
        // Explicit Anthropic thinking levels (`Low`/`Medium`/`High`/`XHigh`) attach `thinking`
        // and bump `max_tokens` by +1024 (min 1536); `Auto` and `Off` leave `thinking` omitted.
        let anthropic_med = endpoint_for(
            "https://api.anthropic.com/v1/messages",
            "claude-sonnet-4-5",
            ReasoningEffort::Medium,
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(
                &anthropic_med,
                WireProtocol::AnthropicMessages,
                1_024
            ),
            2_048
        );
        assert_eq!(
            effective_cached_compaction_max_tokens(
                &anthropic_med,
                WireProtocol::AnthropicMessages,
                256
            ),
            1_536
        );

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
            1_024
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

    #[test]
    fn compaction_output_max_tokens_scales_for_reasoning_and_clamps_to_remaining() {
        let local_think = ModelEndpoint::new(
            "http://127.0.0.1:8080/v1/chat/completions",
            "",
            "qwen4-35b",
            128_000,
        )
        .with_reasoning_effort(ReasoningEffort::Auto);
        // With generous remaining headroom, cached-prefix local thinking gets dynamic headroom
        // (`128_000 / 16 = 8000` target -> `6976` arg + `1024` wire bump = `8000`).
        let cap = compaction_output_max_tokens(
            &local_think,
            WireProtocol::OpenAiCompletions,
            2_048,
            true,
            Some(20_000),
        );
        assert_eq!(cap, 6_976);
        assert_eq!(
            effective_cached_compaction_max_tokens(
                &local_think,
                WireProtocol::OpenAiCompletions,
                cap
            ),
            8_000
        );

        // On a tight remaining window, it clamps cleanly so `adjusted + effective < safe_ceiling`.
        let tight = compaction_output_max_tokens(
            &local_think,
            WireProtocol::OpenAiCompletions,
            1_024,
            true,
            Some(3_500),
        );
        assert_eq!(tight, 2_475);
        assert!(
            effective_cached_compaction_max_tokens(
                &local_think,
                WireProtocol::OpenAiCompletions,
                tight
            ) < 3_500
        );

        // Flattened local OpenAI disables thinking (`enable_thinking: false`), so it stays at base.
        assert_eq!(
            compaction_output_max_tokens(
                &local_think,
                WireProtocol::OpenAiCompletions,
                2_048,
                false,
                None
            ),
            2_048
        );

        // Cloud reasoning models (OpenAI Responses & Gemini) get dynamic headroom on both paths.
        let o3 = endpoint_for(
            "https://api.openai.com/v1/responses",
            "o3-mini",
            ReasoningEffort::Auto,
        );
        assert_eq!(
            compaction_output_max_tokens(&o3, WireProtocol::OpenAiResponses, 2_048, false, None),
            6_976
        );

        // Non-reasoning models stay at base.
        let gpt4o = endpoint_for(
            "https://api.openai.com/v1/responses",
            "gpt-4o",
            ReasoningEffort::Auto,
        );
        assert_eq!(
            compaction_output_max_tokens(&gpt4o, WireProtocol::OpenAiResponses, 2_048, false, None),
            2_048
        );
    }

    #[tokio::test]
    async fn handoff_chat_creates_linked_child_with_strict_role_alternation() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-handoff-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChatStore::at(&dir);
        let mut source = Chat::new("proj");
        source.title = "Debug auth middleware".into();
        source.messages.push(json!({
            "role": "user",
            "content": "Investigate token expiry bug in src/auth.rs"
        }));
        source.messages.push(json!({
            "role": "assistant",
            "content": "Found clock-skew bug in verify_jwt() in src/auth.rs."
        }));
        store.save(&mut source).unwrap();

        // Point to an unreachable local port so `handoff_chat` exercises deterministic fallback cleanly.
        let endpoint = ModelEndpoint::new("http://127.0.0.1:1/v1/chat/completions", "", "local", 32_768);
        let res = handoff_chat(&store, &endpoint, &source, "Implement clock-skew leeway & tests")
            .await
            .unwrap();
        assert!(res.used_fallback);
        assert!(res.usage.is_none(), "a failed synthesis request is not charged");
        assert_eq!(res.chat.parent_id.as_deref(), Some(source.id.as_str()));
        assert_eq!(res.chat.forked_at, Some(2));
        assert!(res.chat.title.starts_with("Handoff: Implement clock-skew"));
        assert!(res.chat.compaction.is_some());

        // Active wire messages must start with [user(brief), assistant(ack)] so the next user prompt
        // maintains strict user -> assistant -> user alternation.
        let wire_msgs = context::active_messages_for_wire(
            &res.chat,
            crate::WireProtocol::OpenAiCompletions,
        );
        assert_eq!(wire_msgs.len(), 2);
        assert_eq!(wire_msgs[0]["role"].as_str(), Some("user"));
        assert_eq!(wire_msgs[1]["role"].as_str(), Some("assistant"));

        let loaded = store.load("proj", &res.chat.id).unwrap();
        assert_eq!(loaded.parent_id.as_deref(), Some(source.id.as_str()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

