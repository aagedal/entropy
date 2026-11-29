//! Pi-inspired context budget management for local models:
//!
//! 1. **Token estimation** (used alongside real `usage.prompt_tokens` reported by `llama-server`).
//! 2. **Stage 1 — Stale tool-output pruning (zero LLM calls):** Once context crosses ~65% of the
//!    model's window, older large `role: "tool"` outputs (leaving the most recent tool results
//!    intact) are replaced in the outgoing request with compact stubs noting what was pruned.
//!    The saved `Chat.messages` on disk remain untouched for the UI.
//! 3. **Stage 2 — Structured conversation compaction:** When context crosses ~80% (or on manual
//!    `/compact`), older turns are summarized into a [`Compaction`] checkpoint preserving goals,
//!    modified files, decisions, and open tasks.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chat::{Chat, Compaction};
use crate::models::WireProtocol;

/// Thresholds controlling pruning and automatic compaction.
#[derive(Debug, Clone, Copy)]
pub struct ContextBudget {
    /// Model context window in tokens.
    pub context_window: u64,
    /// Fraction of `context_window` at which a Stage 1 pruning epoch triggers (e.g. 0.65).
    pub prune_ratio: f32,
    /// Target fraction of `context_window` to prune down to within a single epoch (e.g. 0.45),
    /// creating hysteresis so subsequent steps keep an identical KV-cache prefix until `prune_ratio`
    /// is crossed again.
    pub prune_target_ratio: f32,
    /// Fraction of `context_window` at which automatic compaction triggers (e.g. 0.80).
    pub compact_ratio: f32,
    /// Minimum number of most-recent `role: "tool"` messages left verbatim during pruning.
    pub keep_recent_tools: usize,
    /// Minimum number of trailing messages kept un-compacted during auto-compaction.
    pub keep_recent_messages: usize,
}

impl ContextBudget {
    pub fn for_window(context_window: u64) -> Self {
        Self {
            context_window: context_window.max(4_096),
            prune_ratio: 0.65,
            prune_target_ratio: 0.45,
            compact_ratio: 0.80,
            keep_recent_tools: 4,
            keep_recent_messages: 6,
        }
    }

    pub fn prune_threshold(&self) -> u64 {
        ((self.context_window as f64) * (self.prune_ratio as f64)) as u64
    }

    pub fn prune_target(&self) -> u64 {
        ((self.context_window as f64) * (self.prune_target_ratio.min(self.prune_ratio) as f64)) as u64
    }

    pub fn compact_threshold(&self) -> u64 {
        ((self.context_window as f64) * (self.compact_ratio as f64)) as u64
    }
}

/// Persistent pruning epoch state keeping pruned prefixes byte-for-byte stable
/// across consecutive steps and user turns so `llama-server` / MLX retain their KV cache prefix.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PruneState {
    /// `tool_call_id`s already stubbed in previous epochs.
    #[serde(default)]
    pruned_call_ids: BTreeSet<String>,
    /// Number of discrete pruning epochs triggered so far.
    #[serde(default)]
    pub epoch: usize,
}

impl PruneState {
    pub fn reset(&mut self) {
        self.pruned_call_ids.clear();
        self.epoch = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.pruned_call_ids.is_empty() && self.epoch == 0
    }

    pub fn pruned_count(&self) -> usize {
        self.pruned_call_ids.len()
    }

    /// Retains only `tool_call_id`s still present in `messages` (used when branching/forking a chat).
    pub fn retain_existing_calls(&mut self, messages: &[Value]) {
        if self.pruned_call_ids.is_empty() {
            return;
        }
        let present: BTreeSet<&str> = messages
            .iter()
            .filter(|m| m["role"].as_str() == Some("tool"))
            .filter_map(|m| m["tool_call_id"].as_str())
            .collect();
        self.pruned_call_ids.retain(|id| present.contains(id.as_str()));
        if self.pruned_call_ids.is_empty() {
            self.epoch = 0;
        }
    }
}

/// Result of calling [`apply_pruning_epoch`] on an outgoing request's active messages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PruneReport {
    /// Whether a brand-new pruning epoch fired on this step (meaning the prefix changed).
    pub epoch_triggered: bool,
    /// Number of newly pruned tool messages in this epoch (0 when reusing prior stubs only).
    pub newly_pruned: usize,
    /// Total number of tool messages stubbed in the outgoing request.
    pub total_stubbed: usize,
    /// Current epoch number.
    pub epoch: usize,
}

/// Fast local token estimate (~4 chars/token + light structural overhead, aligned with typical BPE/SentencePiece tokenizers).
pub fn estimate_value_tokens(value: &Value) -> u64 {
    match value {
        Value::Null => 1,
        Value::Bool(_) => 1,
        Value::Number(_) => 1,
        Value::String(s) => {
            // Base64 image data URLs consume vision tokens, not raw base64 chars.
            if s.starts_with("data:image/") {
                1_024
            } else {
                (s.len() as u64).div_ceil(4).max(1)
            }
        }
        Value::Array(arr) => arr.iter().map(estimate_value_tokens).sum::<u64>() + 1,
        Value::Object(map) => {
            map.iter()
                .map(|(k, v)| (k.len() as u64).div_ceil(4) + estimate_value_tokens(v))
                .sum::<u64>()
                + 2
        }
    }
}

/// Estimates total prompt tokens for a system message, active chat messages, and tool schemas.
pub fn estimate_request_tokens(system: &Value, messages: &[Value], tools: &[Value]) -> u64 {
    let sys = estimate_value_tokens(system);
    let msgs: u64 = messages.iter().map(estimate_value_tokens).sum();
    // Tool schemas are serialized by the server's chat template (compact prose/JSON), typically ~4 chars/token.
    let tls: u64 = tools
        .iter()
        .map(|t| (t.to_string().len() as u64).div_ceil(4))
        .sum();
    sys + msgs + tls
}

/// Strips internal harness/UI metadata from a message before sending it to the model.
pub fn for_model(message: &Value) -> Value {
    for_model_with_wire(message, WireProtocol::OpenAiCompletions)
}

pub fn for_model_with_wire(message: &Value, wire: WireProtocol) -> Value {
    let mut message = message.clone();
    if let Some(object) = message.as_object_mut() {
        let keep_signed_thinking = wire == WireProtocol::AnthropicMessages
            && object
                .get("reasoning_signature")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
        if !keep_signed_thinking {
            object.remove("reasoning");
            object.remove("reasoning_signature");
        }
        if let Some(parts) = object.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts {
                if let Some(part_obj) = part.as_object_mut() {
                    part_obj.remove("entropy_meta");
                    part_obj.remove("superviser_meta");
                }
            }
        }
    }
    message
}

/// Builds the active message list sent to the model (after the system prompt), honoring any
/// saved [`Compaction`] checkpoint on `chat`.
pub fn active_messages(chat: &Chat) -> Vec<Value> {
    active_messages_for_wire(chat, WireProtocol::OpenAiCompletions)
}

/// Wire-aware variant of [`active_messages`] that preserves Anthropic signed `thinking` blocks
/// (`reasoning` + `reasoning_signature`) for [`WireProtocol::AnthropicMessages`] while keeping
/// OpenAI-compatible and Responses payloads stripped.
pub fn active_messages_for_wire(chat: &Chat, wire: WireProtocol) -> Vec<Value> {
    match &chat.compaction {
        Some(Compaction { before_index, summary, .. }) => {
            let start = (*before_index).min(chat.messages.len());
            let mut out = Vec::with_capacity(1 + chat.messages.len().saturating_sub(start));
            out.push(json!({
                "role": "user",
                "content": format!(
                    "[Conversation summary of earlier turns — continue from here]\n\n{summary}"
                )
            }));
            out.extend(chat.messages[start..].iter().map(|m| for_model_with_wire(m, wire)));
            out
        }
        None => chat.messages.iter().map(|m| for_model_with_wire(m, wire)).collect(),
    }
}

const MIN_PRUNABLE_CHARS: usize = 800;
const STUB_PREVIEW_CHARS: usize = 160;

fn format_pruned_stub(content: &str) -> String {
    let preview: String = content
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(STUB_PREVIEW_CHARS)
        .collect();
    format!(
        "[Earlier tool output pruned to save context ({} chars). First line: {:?}. Re-run tool if needed.]",
        content.len(),
        preview
    )
}

/// Stage 1 (KV-cache-friendly discrete epochs with hysteresis):
///
/// 1. Deterministically re-applies stubs for every `tool_call_id` already pruned in earlier
///    epochs so the prompt prefix stays byte-for-byte identical between epochs.
/// 2. Only triggers a new pruning epoch when estimated tokens cross `budget.prune_threshold()`
///    (e.g. 65%), batch-pruning eligible older tool outputs down to `budget.prune_target()`
///    (e.g. 45%) in one shot so subsequent steps enjoy uninterrupted KV-cache prefix hits.
pub fn apply_pruning_epoch(
    system: &Value,
    messages: &mut [Value],
    tools: &[Value],
    budget: &ContextBudget,
    state: &mut PruneState,
) -> PruneReport {
    let mut total_stubbed = 0usize;

    // 1. Deterministically re-apply already-pruned tool outputs so the prefix never drifts.
    if !state.pruned_call_ids.is_empty() {
        for msg in messages.iter_mut() {
            if msg["role"].as_str() != Some("tool") {
                continue;
            }
            let Some(call_id) = msg["tool_call_id"].as_str() else {
                continue;
            };
            if !state.pruned_call_ids.contains(call_id) {
                continue;
            }
            if let Some(content) = msg["content"].as_str()
                && !content.starts_with("[Earlier tool output pruned")
            {
                msg["content"] = Value::String(format_pruned_stub(content));
                total_stubbed += 1;
            }
        }
    }

    // 2. Hysteresis check: only open a new epoch if we crossed the high-water threshold.
    if estimate_request_tokens(system, messages, tools) < budget.prune_threshold() {
        return PruneReport {
            epoch_triggered: false,
            newly_pruned: 0,
            total_stubbed,
            epoch: state.epoch,
        };
    }

    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m["role"].as_str() == Some("tool")).then_some(i))
        .collect();
    let cutoff = tool_indices.len().saturating_sub(budget.keep_recent_tools);
    let target = budget.prune_target();
    let mut newly_pruned = 0usize;

    for &idx in &tool_indices[..cutoff] {
        let Some(content) = messages[idx]["content"].as_str() else {
            continue;
        };
        if content.len() < MIN_PRUNABLE_CHARS || content.starts_with("[Earlier tool output pruned") {
            continue;
        }
        let stub = format_pruned_stub(content);
        if let Some(call_id) = messages[idx]["tool_call_id"].as_str() {
            state.pruned_call_ids.insert(call_id.to_string());
        }
        messages[idx]["content"] = Value::String(stub);
        newly_pruned += 1;
        total_stubbed += 1;

        if estimate_request_tokens(system, messages, tools) <= target {
            break;
        }
    }

    if newly_pruned > 0 {
        state.epoch += 1;
    }

    PruneReport {
        epoch_triggered: newly_pruned > 0,
        newly_pruned,
        total_stubbed,
        epoch: state.epoch,
    }
}

/// Stage 1 (stateless single-shot helper): Replaces large stale `role: "tool"` outputs
/// (older than `budget.keep_recent_tools`) with compact stubs when the estimated prompt exceeds
/// `budget.prune_threshold()`. Returns the number of tool messages pruned.
pub fn prune_stale_tool_outputs(
    system: &Value,
    messages: &mut [Value],
    tools: &[Value],
    budget: &ContextBudget,
) -> usize {
    let mut state = PruneState::default();
    apply_pruning_epoch(system, messages, tools, budget, &mut state).newly_pruned
}

/// Aggressive emergency Stage 1 pruning used when the model server rejects a prompt for exceeding
/// its real context window. Stubs every large tool output except the single most recent tool reply.
pub fn emergency_prune_tool_outputs(messages: &mut [Value], state: &mut PruneState) -> usize {
    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m["role"].as_str() == Some("tool")).then_some(i))
        .collect();
    let cutoff = tool_indices.len().saturating_sub(1);
    let mut newly_pruned = 0usize;

    for &idx in &tool_indices[..cutoff] {
        let Some(content) = messages[idx]["content"].as_str() else {
            continue;
        };
        if content.len() < 240 || content.starts_with("[Earlier tool output pruned") {
            continue;
        }
        let stub = format_pruned_stub(content);
        if let Some(call_id) = messages[idx]["tool_call_id"].as_str() {
            state.pruned_call_ids.insert(call_id.to_string());
        }
        messages[idx]["content"] = Value::String(stub);
        newly_pruned += 1;
    }

    if newly_pruned > 0 {
        state.epoch += 1;
    }
    newly_pruned
}

/// Deterministic zero-LLM-call fallback summary used if an emergency compaction summary request
/// itself fails or overflows the model's context window.
pub fn fallback_extractive_summary(chat: &Chat, split_index: usize) -> String {
    let start = chat.compaction.as_ref().map_or(0, |c| c.before_index);
    let end = split_index.min(chat.messages.len());
    let mut out = String::new();
    if let Some(prev) = &chat.compaction {
        out.push_str(crate::tools::clip(prev.summary.trim(), 1_500).as_str());
        out.push_str("\n\n");
    }
    out.push_str("## Compacted earlier turns (automatic fallback)\n");
    for msg in &chat.messages[start..end] {
        let role = msg["role"].as_str().unwrap_or("");
        match role {
            "user" => {
                if let Some(text) = crate::chat::user_message_title_source(&msg["content"]) {
                    out.push_str(&format!("- User: {}\n", crate::tools::clip(&text, 240)));
                }
            }
            "assistant" => {
                if let Some(text) = msg["content"].as_str()
                    && !text.trim().is_empty()
                {
                    out.push_str(&format!("- Assistant: {}\n", crate::tools::clip(text.trim(), 240)));
                }
                if let Some(calls) = msg["tool_calls"].as_array() {
                    let names: Vec<&str> = calls
                        .iter()
                        .filter_map(|c| c["function"]["name"].as_str())
                        .collect();
                    if !names.is_empty() {
                        out.push_str(&format!("- Tools called: {}\n", names.join(", ")));
                    }
                }
            }
            _ => {}
        }
        if out.len() >= 4_000 {
            out.push_str("- … (earlier details omitted to fit context window)\n");
            break;
        }
    }
    out
}

/// Chooses a clean compaction cut index in `chat.messages` that keeps at least
/// `keep_recent_messages` trailing messages and never splits an assistant `tool_calls`
/// message from its corresponding `role: "tool"` replies.
pub fn compaction_split_index(chat: &Chat, keep_recent_messages: usize) -> Option<usize> {
    let start = chat.compaction.as_ref().map_or(0, |c| c.before_index);
    let active_len = chat.messages.len().saturating_sub(start);
    if active_len <= keep_recent_messages + 2 {
        return None;
    }
    let mut split = chat.messages.len().saturating_sub(keep_recent_messages);
    // Never start the retained tail on a `tool` message (which would orphan its `tool_call_id`).
    while split > start && chat.messages[split]["role"].as_str() == Some("tool") {
        split -= 1;
    }
    // Also don't split right onto an assistant message with tool calls without pulling back if needed,
    // or ensure we actually compact at least 2 messages.
    if split <= start + 1 {
        return None;
    }
    Some(split)
}

/// Builds the OpenAI chat-completions messages for summarizing `chat.messages[..split_index]`.
pub fn build_compaction_prompt(chat: &Chat, split_index: usize) -> Vec<Value> {
    let start = chat.compaction.as_ref().map_or(0, |c| c.before_index);
    let mut transcript = String::new();
    if let Some(prev) = &chat.compaction {
        transcript.push_str("## Previous summary\n");
        transcript.push_str(&prev.summary);
        transcript.push_str("\n\n## Subsequent turns to fold in\n");
    }
    for msg in &chat.messages[start..split_index.min(chat.messages.len())] {
        let role = msg["role"].as_str().unwrap_or("unknown");
        let content = match &msg["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        let snippet = crate::tools::clip(content.trim(), 1_200);
        if !snippet.is_empty() {
            transcript.push_str(&format!("[{role}]: {snippet}\n"));
        }
        if let Some(calls) = msg["tool_calls"].as_array() {
            for call in calls {
                let name = call["function"]["name"].as_str().unwrap_or("tool");
                let args = call["function"]["arguments"].as_str().unwrap_or("");
                transcript.push_str(&format!("[tool_call {name}]: {}\n", crate::tools::clip(args, 240)));
            }
        }
    }

    vec![
        json!({
            "role": "system",
            "content": "Summarize this coding session tightly so the coding agent can continue seamlessly. \
                        Keep ONLY high-signal facts in short bullet points:\n\
                        - Goal & user constraints\n\
                        - Key findings (exact file paths, symbols, errors)\n\
                        - Changes already made\n\
                        - Remaining work / next steps\n\
                        Be concise (under 400 words). Do not invent facts."
        }),
        json!({
            "role": "user",
            "content": crate::tools::clip(&transcript, 24_000)
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prunes_only_older_large_tool_outputs() {
        let system = json!({"role": "system", "content": "sys"});
        let big = "line\n".repeat(4_000); // ~20k chars
        let mut msgs = vec![
            json!({"role": "user", "content": "inspect"}),
            json!({"role": "tool", "tool_call_id": "1", "content": big}),
            json!({"role": "tool", "tool_call_id": "2", "content": big}),
            json!({"role": "tool", "tool_call_id": "3", "content": "recent output"}),
        ];
        let budget = ContextBudget {
            context_window: 8_000,
            prune_ratio: 0.50,
            prune_target_ratio: 0.30,
            compact_ratio: 0.80,
            keep_recent_tools: 1,
            keep_recent_messages: 4,
        };
        let pruned = prune_stale_tool_outputs(&system, &mut msgs, &[], &budget);
        assert!(pruned >= 1);
        assert!(msgs[1]["content"].as_str().unwrap().contains("pruned to save context"));
        assert_eq!(msgs[3]["content"].as_str().unwrap(), "recent output");
    }

    #[test]
    fn pruning_epochs_preserve_prefix_stability_with_hysteresis() {
        let system = json!({"role": "system", "content": "sys"});
        let chunk = "abcd\n".repeat(1_200); // 6,000 chars ≈ 1,500 tokens each
        let base_msgs = vec![
            json!({"role": "user", "content": "inspect"}),
            json!({"role": "tool", "tool_call_id": "t1", "content": chunk}),
            json!({"role": "tool", "tool_call_id": "t2", "content": chunk}),
            json!({"role": "tool", "tool_call_id": "t3", "content": chunk}),
            json!({"role": "tool", "tool_call_id": "t4", "content": "small recent"}),
        ];
        // Window = 6,000 -> threshold 65% = 3,900, target 45% = 2,700.
        // Initial tokens ≈ 4,500 (> 3,900). Epoch 1 should prune t1 + t2 to get <= 2,700.
        let budget = ContextBudget {
            context_window: 6_000,
            prune_ratio: 0.65,
            prune_target_ratio: 0.45,
            compact_ratio: 0.85,
            keep_recent_tools: 1,
            keep_recent_messages: 4,
        };
        let mut state = PruneState::default();

        let mut step1 = base_msgs.clone();
        let r1 = apply_pruning_epoch(&system, &mut step1, &[], &budget, &mut state);
        assert!(r1.epoch_triggered);
        assert_eq!(r1.epoch, 1);
        assert_eq!(r1.newly_pruned, 2);

        // Step 2 adds ~800 tokens (still below 65% threshold): NO new epoch should fire,
        // and messages[..base_msgs.len()] must be byte-for-byte identical to step1!
        let mut step2 = base_msgs.clone();
        step2.push(json!({"role": "assistant", "content": "x".repeat(3_000)}));
        let r2 = apply_pruning_epoch(&system, &mut step2, &[], &budget, &mut state);
        assert!(!r2.epoch_triggered);
        assert_eq!(r2.epoch, 1);
        assert_eq!(r2.newly_pruned, 0);
        assert_eq!(r2.total_stubbed, 2);
        assert_eq!(step2[..base_msgs.len()], step1[..]);

        // Step 3 pushes usage back over 65% threshold -> Epoch 2 fires and prunes t3.
        let mut step3 = step2.clone();
        step3[1] = base_msgs[1].clone();
        step3[2] = base_msgs[2].clone();
        step3.push(json!({"role": "tool", "tool_call_id": "t5", "content": "y".repeat(8_000)}));
        let r3 = apply_pruning_epoch(&system, &mut step3, &[], &budget, &mut state);
        assert!(r3.epoch_triggered);
        assert_eq!(r3.epoch, 2);
        assert_eq!(r3.newly_pruned, 1);
    }

    #[test]
    fn compaction_split_never_orphans_tool_messages() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "1"}),
            json!({"role": "assistant", "content": "a1"}),
            json!({"role": "user", "content": "2"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "assistant", "content": "done"}),
            json!({"role": "user", "content": "3"}),
            json!({"role": "assistant", "content": "a3"}),
        ];
        let split = compaction_split_index(&chat, 4).unwrap();
        assert_ne!(chat.messages[split]["role"].as_str(), Some("tool"));
    }

    #[test]
    fn active_messages_starts_from_compaction_summary() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "old"}),
            json!({"role": "assistant", "content": "old reply"}),
            json!({"role": "user", "content": "new question"}),
        ];
        chat.set_compaction(2, "Fixed bug in src/main.rs".into());
        let active = active_messages(&chat);
        assert_eq!(active.len(), 2);
        assert!(active[0]["content"].as_str().unwrap().contains("Fixed bug in src/main.rs"));
        assert_eq!(active[1]["content"].as_str().unwrap(), "new question");
    }

    #[test]
    fn base_prompt_and_all_tools_stay_under_1000_tokens() {
        use std::sync::Arc;
        let root = std::env::temp_dir().join(format!("entropy-budget-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        let runner = Arc::new(crate::tools::LocalShellRunner::new(&root));
        let ws = crate::tools::Workspace::new(
            &[crate::tools::WorkspaceFolder { path: root.clone(), writable: true }],
            Some(runner),
            true,
        )
        .unwrap();
        let mut tools = ws.definitions();
        let sub = crate::subagent::DefaultSubagentHandler {
            project_name: "demo".into(),
            folders: vec![],
            endpoint: crate::engine::ModelEndpoint::new("", "", "", 65_536),
            observer: None,
            persistence: None,
            sessions: None,
            max_steps: None,
        };
        tools.push(crate::engine::SubagentHandler::tool_definition(&sub));

        let prompt_cfg = crate::prompt::PromptConfig::local("demo", root.clone(), "zsh");
        let system = json!({ "role": "system", "content": crate::prompt::build(&prompt_cfg) });
        let msgs = vec![json!({ "role": "user", "content": "Hi" })];
        let est = estimate_request_tokens(&system, &msgs, &tools);
        assert!(est < 1_000, "base prompt + 7 tools + 'Hi' estimated {est} tokens (expected < 1000)");
        let _ = std::fs::remove_dir_all(&root);
    }
}
