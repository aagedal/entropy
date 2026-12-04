//! Explicit and automatic conversation compaction into structured summary checkpoints.

use anyhow::Context;

use crate::chat::{Chat, ChatStore};
use crate::context::{self, CompactionPlan, ContextBudget};
use super::ModelEndpoint;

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
    let tail_budget = budget.compact_tail_budget(1_000, None);
    let Some(plan) = context::plan_compaction(
        chat,
        tail_budget,
        keep_recent_messages.max(2),
    ) else {
        return Ok(None);
    };
    let client = crate::wire::http_client();
    let summary =
        run_compaction_summary_with_plan(&client, endpoint, chat, &plan, focus_instructions).await?;
    chat.set_compaction_with_files(
        plan.split_index,
        summary.clone(),
        plan.read_files,
        plan.modified_files,
    );
    store.save(chat)?;
    Ok(Some(summary))
}

pub(super) async fn run_compaction_summary_with_plan(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    chat: &Chat,
    plan: &CompactionPlan,
    focus_instructions: Option<&str>,
) -> anyhow::Result<String> {
    let prompt_msgs = context::build_compaction_prompt_with_options(
        chat,
        plan,
        endpoint.context_window,
        focus_instructions,
    );
    let system_prompt = prompt_msgs
        .first()
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let user_prompt = prompt_msgs
        .get(1)
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let summary = crate::wire::complete_text(client, endpoint, system_prompt, user_prompt, 1024, None)
        .await
        .context("compaction summary request failed")?;
    anyhow::ensure!(!summary.is_empty(), "empty compaction summary");
    Ok(summary)
}

