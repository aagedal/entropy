//! Background event ingestion (`apply_event`), interactive approval replies, and turn steering.

use std::time::Instant;

use entropy::{HarnessEvent, SubagentEvent};
use serde_json::json;

use super::{
    ActiveSubagent, AppState, ApplyEventOutcome, BashCommandStatus, MAX_PERSISTED_CHECKPOINTS,
    MAX_SUBAGENT_STEP_OUTPUT_BYTES, Overlay, PendingApproval, QueuedTurnItem, SubagentStep,
    TrackedBashCommand, TuiEvent, compute_approval_diff_preview_with_rules, filtered_models,
    truncate_inline,
};

/// Maximum rolling live/retained output retained per tracked foreground bash command (64 KiB).
pub(super) const MAX_TRACKED_BASH_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum number of foreground bash commands retained in TUI session history.
pub(super) const MAX_TRACKED_BASH_COMMANDS: usize = 64;

pub(super) fn push_capped_utf8_tail(buf: &mut String, chunk: &str, cap_bytes: usize) {
    buf.push_str(chunk);
    if buf.len() > cap_bytes {
        let mut cut = buf.len() - cap_bytes;
        while cut < buf.len() && !buf.is_char_boundary(cut) {
            cut += 1;
        }
        buf.drain(..cut);
    }
}

/// Most recent bytes of streaming output kept per live tool call.
pub(super) const MAX_LIVE_TOOL_OUTPUT_BYTES: usize = 16_384;

/// Appends raw streaming tool output, keeping roughly the last
/// [`MAX_LIVE_TOOL_OUTPUT_BYTES`]. When trimming, the cut moves forward to the next line (or
/// progress-frame) boundary so the kept tail never starts inside an ANSI escape sequence, which
/// would otherwise render as stray `[32m`-style fragments.
pub(super) fn push_live_tool_output(buf: &mut String, chunk: &str) {
    buf.push_str(chunk);
    if buf.len() <= MAX_LIVE_TOOL_OUTPUT_BYTES {
        return;
    }
    let mut cut = buf.len() - MAX_LIVE_TOOL_OUTPUT_BYTES;
    let bytes = buf.as_bytes();
    let rest = &bytes[cut..];
    if matches!(bytes[cut - 1], b'\n' | b'\r') {
        // Already at a line start.
    } else if let Some(pos) = rest
        .iter()
        .position(|&b| b == b'\n')
        .or_else(|| rest.iter().position(|&b| b == b'\r'))
    {
        // `\n` and `\r` are ASCII, so the byte after them is always a char boundary.
        cut += pos + 1;
    } else {
        while cut < buf.len() && !buf.is_char_boundary(cut) {
            cut += 1;
        }
    }
    buf.drain(..cut);
}

pub(super) fn classify_bash_tool_result(text: &str) -> (BashCommandStatus, Option<String>) {
    let trimmed = text.trim();
    if trimmed.starts_with("Started background process ")
        || trimmed.contains("moved to background as `")
        || trimmed.contains("to the background as `")
        || trimmed.contains("promoted to background")
        || trimmed.contains("running in background as `")
    {
        return (BashCommandStatus::Backgrounded, Some("backgrounded".into()));
    }
    if trimmed.starts_with("Not run:")
        || trimmed.starts_with("The user declined")
        || trimmed.starts_with("Skipped:")
    {
        let label = if trimmed.starts_with("The user declined") {
            "declined"
        } else if trimmed.starts_with("Skipped:") {
            "skipped"
        } else {
            "cancelled"
        };
        return (BashCommandStatus::Cancelled, Some(label.into()));
    }
    // Check trailing parenthesized exit status line emitted by `CommandOutput::format`
    // (skipping any trailing `[ctx: ...]` resource meter or `[sandbox] ...` footer lines).
    let mut exit_summary: Option<String> = None;
    for line in trimmed
        .lines()
        .rev()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("[ctx:") && !l.starts_with("[sandbox]"))
        .take(3)
    {
        if let Some(inner) = line.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
            let inner_t = inner.trim();
            let status_part = inner_t
                .strip_prefix("no output,")
                .map(str::trim_start)
                .unwrap_or(inner_t);
            let lower = status_part.to_ascii_lowercase();
            if lower == "exit code 0" {
                return (BashCommandStatus::Done, Some(status_part.to_string()));
            }
            if lower.starts_with("exit code ")
                || lower == "killed by a signal"
                || lower.starts_with("timed out")
                || lower.ends_with("timed out")
            {
                return (BashCommandStatus::Failed, Some(status_part.to_string()));
            }
            exit_summary = Some(status_part.to_string());
        }
    }
    if trimmed.starts_with("Error:") || trimmed.starts_with("Blocked") {
        return (BashCommandStatus::Failed, exit_summary.or_else(|| Some("error".into())));
    }
    (BashCommandStatus::Done, exit_summary)
}

impl AppState {
    /// Applies a `TuiEvent` from background tasks.
    pub fn apply_event(&mut self, event: TuiEvent) {
        let _ = self.apply_event_with_outcome(event);
    }

    /// Applies a `TuiEvent` from background tasks and returns structured outcome flags
    /// (such as whether an accepted `TurnFinished` may have mutated workspace files).
    pub fn apply_event_with_outcome(&mut self, event: TuiEvent) -> ApplyEventOutcome {
        let mut outcome = ApplyEventOutcome::default();
        self.apply_event_inner(event, &mut outcome);
        outcome
    }

    fn apply_event_inner(&mut self, event: TuiEvent, outcome: &mut ApplyEventOutcome) {
        match event {
            TuiEvent::Harness { turn_id, event: he } => {
                let event_chat = match &he {
                    HarnessEvent::Message { chat, .. }
                    | HarnessEvent::Delta { chat, .. }
                    | HarnessEvent::ToolOutput { chat, .. }
                    | HarnessEvent::Approval { chat, .. }
                    | HarnessEvent::UserQuestion { chat, .. }
                    | HarnessEvent::UserQuestionResolved { chat, .. }
                    | HarnessEvent::Usage { chat, .. }
                    | HarnessEvent::Metrics { chat, .. }
                    | HarnessEvent::Notice { chat, .. }
                    | HarnessEvent::Tasks { chat, .. }
                    | HarnessEvent::State { chat, .. } => chat.as_str(),
                };
                if event_chat != self.chat.id {
                    self.apply_background_harness_event(turn_id, he);
                    return;
                }
                // Drop dying events emitted by a stopped prior turn after switching away and back
                // to the same chat (`turn_id == 0` is reserved for synthetic/test events).
                if turn_id != 0 && turn_id != self.active_turn_id {
                    return;
                }
                match he {
                HarnessEvent::Message { chat, message } if chat == self.chat.id => {
                    self.clear_streaming();
                    self.step_started_at = None;
                    let role = message["role"].as_str().unwrap_or("");
                    if role == "assistant"
                        && let Some(calls) = message["tool_calls"].as_array()
                    {
                        let now = Instant::now();
                        for c in calls {
                            let id_opt = c["id"].as_str();
                            if let Some(id) = id_opt {
                                self.tool_started_at.entry(id.to_string()).or_insert(now);
                            }
                            if let Some(name) = c["function"]["name"].as_str() {
                                if name == "subagent" {
                                    self.turn_used_subagent = true;
                                }
                                if entropy::kind(name) != entropy::Kind::Reads || name == "subagent" {
                                    self.turn_may_have_mutated_files = true;
                                }
                                if name == "bash"
                                    && let Some(id) = id_opt
                                    && !self.bash_commands.contains_key(id)
                                {
                                    let raw_args = c["function"]["arguments"].as_str().unwrap_or("");
                                    let command = entropy::extract_bash_command(raw_args);
                                    if !command.trim().is_empty() {
                                        let parsed = serde_json::from_str::<serde_json::Value>(raw_args).ok();
                                        let cwd = parsed.as_ref().and_then(|v| {
                                            v["cwd"]
                                                .as_str()
                                                .or_else(|| v["workdir"].as_str())
                                                .map(str::trim)
                                                .filter(|s| !s.is_empty())
                                                .map(str::to_string)
                                        });
                                        let description = parsed.as_ref().and_then(|v| {
                                            v["description"]
                                                .as_str()
                                                .map(str::trim)
                                                .filter(|s| !s.is_empty())
                                                .map(str::to_string)
                                        });
                                        self.bash_command_seq = self.bash_command_seq.wrapping_add(1);
                                        let seq = self.bash_command_seq;
                                        let id_owned = id.to_string();
                                        self.bash_commands.insert(
                                            id_owned.clone(),
                                            TrackedBashCommand {
                                                id: id_owned.clone(),
                                                command,
                                                cwd,
                                                description,
                                                status: BashCommandStatus::Running,
                                                started_at: now,
                                                elapsed_ms: 0,
                                                output: String::new(),
                                                exit_summary: None,
                                                seq,
                                            },
                                        );
                                        self.bash_command_order.push(id_owned);
                                        // Evict oldest completed entries beyond the session cap.
                                        while self.bash_command_order.len() > MAX_TRACKED_BASH_COMMANDS {
                                            let Some(pos) = self.bash_command_order.iter().position(|cid| {
                                                self.bash_commands
                                                    .get(cid)
                                                    .is_none_or(|b| b.status != BashCommandStatus::Running)
                                            }) else {
                                                break;
                                            };
                                            let evicted = self.bash_command_order.remove(pos);
                                            self.bash_commands.remove(&evicted);
                                        }
                                    }
                                }
                            }
                        }
                    } else if role == "tool"
                        && let Some(id) = message["tool_call_id"].as_str()
                    {
                        if self.live_tool_outputs.remove(id).is_some() {
                            self.live_tool_output_gen = self.live_tool_output_gen.wrapping_add(1);
                        }
                        let dur_ms = self
                            .tool_started_at
                            .remove(id)
                            .map(|started| started.elapsed().as_millis() as u64);
                        if let Some(ms) = dur_ms {
                            const MAX_TRACKED_TOOL_DURATIONS: usize = 2_000;
                            if self.tool_durations_ms.len() >= MAX_TRACKED_TOOL_DURATIONS
                                && !self.tool_durations_ms.contains_key(id)
                            {
                                let cache = self.transcript_cache.borrow();
                                self.tool_durations_ms
                                    .retain(|k, _| cache.call_owner.contains_key(k));
                                if self.tool_durations_ms.len() >= MAX_TRACKED_TOOL_DURATIONS {
                                    self.tool_durations_ms.clear();
                                }
                            }
                            self.tool_durations_ms.insert(id.to_string(), ms);
                        }
                        if let Some(cmd) = self.bash_commands.get_mut(id) {
                            cmd.elapsed_ms = cmd.started_at.elapsed().as_millis() as u64;
                            let result_text = message["content"].as_str().unwrap_or("");
                            let (status, exit_summary) = classify_bash_tool_result(result_text);
                            cmd.status = status;
                            cmd.exit_summary = exit_summary;
                            if cmd.output.trim().is_empty() && !result_text.trim().is_empty() {
                                let cleaned = entropy::clean_ansi_and_cr(result_text);
                                push_capped_utf8_tail(
                                    &mut cmd.output,
                                    &cleaned,
                                    MAX_TRACKED_BASH_OUTPUT_BYTES,
                                );
                            } else if let Some(ref summary) = cmd.exit_summary {
                                let tail_line = format!("({summary})");
                                if !cmd.output.trim_end().ends_with(&tail_line) {
                                    push_capped_utf8_tail(
                                        &mut cmd.output,
                                        &format!("\n{tail_line}"),
                                        MAX_TRACKED_BASH_OUTPUT_BYTES,
                                    );
                                }
                            }
                        }
                    } else if role == "user" && !self.queued_turn_items.is_empty() {
                        // A queued steer/follow-up has been injected into the transcript.
                        super::pop_consumed_queued_item(&mut self.queued_turn_items, &message);
                    }
                    self.chat.messages.push(message);
                    if self.auto_follow {
                        self.scroll_from_bottom = 0;
                        self.scroll_top_anchor.set(None);
                    }
                }
                HarnessEvent::Delta { chat, content, reasoning } if chat == self.chat.id => {
                    if self.step_started_at.is_none()
                        && (!content.is_empty() || !reasoning.is_empty())
                    {
                        self.step_started_at = Some(Instant::now());
                    }
                    self.set_streaming_delta(content, reasoning);
                    if self.auto_follow {
                        self.scroll_from_bottom = 0;
                        self.scroll_top_anchor.set(None);
                    }
                }
                HarnessEvent::ToolOutput { chat, call, chunk } if chat == self.chat.id => {
                    if let Some(cmd) = self.bash_commands.get_mut(&call) {
                        let cleaned = entropy::clean_ansi_and_cr(&chunk);
                        push_capped_utf8_tail(
                            &mut cmd.output,
                            &cleaned,
                            MAX_TRACKED_BASH_OUTPUT_BYTES,
                        );
                    }
                    let entry = self.live_tool_outputs.entry(call).or_default();
                    push_live_tool_output(entry, &chunk);
                    self.live_tool_output_gen = self.live_tool_output_gen.wrapping_add(1);
                    if self.auto_follow {
                        self.scroll_from_bottom = 0;
                    }
                }
                HarnessEvent::Approval { chat, call, name, arguments } if chat == self.chat.id => {
                    self.exit_transcript_copy_mode();
                    let path_rules = self.config.permissions.path_boundary_rules();
                    let diff_preview = compute_approval_diff_preview_with_rules(
                        &self.workspace_root,
                        &name,
                        &arguments,
                        Some(&path_rules),
                    );
                    self.pending_approval = Some(PendingApproval::new(
                        chat,
                        call,
                        name,
                        arguments,
                        diff_preview,
                    ));
                }
                HarnessEvent::UserQuestion {
                    chat,
                    request_id,
                    questions,
                } if chat == self.chat.id => {
                    self.exit_transcript_copy_mode();
                    self.pending_question =
                        Some(super::PendingQuestionState::new(chat, request_id, questions));
                }
                HarnessEvent::UserQuestionResolved { chat, request_id } if chat == self.chat.id => {
                    if self
                        .pending_question
                        .as_ref()
                        .is_some_and(|q| q.chat == chat && q.request_id == request_id)
                    {
                        self.pending_question = None;
                    }
                }
                HarnessEvent::Usage { chat, used, size, cached, cache_write, estimated, .. }
                    if chat == self.chat.id =>
                {
                    self.usage_used = used;
                    self.usage_size = size;
                    if !estimated || cached > 0 || cache_write > 0 {
                        self.usage_cached = cached;
                        self.usage_cache_write = cache_write;
                    }
                }
                HarnessEvent::Metrics { chat, metrics } if chat == self.chat.id => {
                    self.session_metrics.accumulate(&metrics);
                    self.session_turns = self.session_turns.saturating_add(1);
                    self.last_turn_metrics = Some(metrics);
                    self.last_llm_activity = Some(Instant::now());
                    self.idle_warm_count = 0;
                    // Update in-memory totals only; `TuiEvent::TurnFinished` persists them onto
                    // the freshly reloaded `Chat` so we never overwrite `compaction`/`prune_state`
                    // written by `run_turn` with TUI's stale in-memory snapshot.
                    self.chat.session_prompt_tokens = self.session_metrics.prompt_tokens;
                    self.chat.session_completion_tokens = self.session_metrics.completion_tokens;
                    if let Some(usd) = self.total_session_cost_usd() {
                        self.chat.session_cost_usd = usd;
                    }
                }
                HarnessEvent::Notice { chat, text } if chat == self.chat.id => {
                    self.push_notice(text, false);
                }
                HarnessEvent::Tasks { chat, tasks } if chat == self.chat.id => {
                    self.chat.tasks = tasks;
                }
                HarnessEvent::State { chat, busy, .. } if chat == self.chat.id => {
                    // Only observe `busy: true` here; `TuiEvent::TurnFinished` is the authoritative
                    // turn-completion signal after `sessions.end_turn()` and `checkpoint.take_finish()`
                    // finish, preventing premature `flush_queued_work()` races and duplicate errors.
                    if busy {
                        self.busy = true;
                    }
                }
                _ => {}
                }
            }
            TuiEvent::Subagent(se) => {
                let is_foreground = match &se {
                    SubagentEvent::Started { parent_chat, .. } => parent_chat == &self.chat.id,
                    SubagentEvent::StepStarted { id, .. }
                    | SubagentEvent::StepFinished { id, .. }
                    | SubagentEvent::Usage { id, .. }
                    | SubagentEvent::Context { id, .. }
                    | SubagentEvent::LiveText { id, .. }
                    | SubagentEvent::LiveThinking { id, .. }
                    | SubagentEvent::Completed { id, .. }
                    | SubagentEvent::Cancelled { id, .. }
                    | SubagentEvent::Failed { id, .. } => self.active_subagents.contains_key(id),
                };
                if !is_foreground && !self.background_threads.is_empty() {
                    self.apply_background_subagent_event(se);
                    return;
                }
                match se {
                SubagentEvent::Started {
                    id,
                    parent_chat,
                    child_chat,
                    role,
                    title,
                    prompt,
                    model_label,
                    ..
                } => {
                    if parent_chat != self.chat.id {
                        return;
                    }
                    self.turn_used_subagent = true;
                    self.turn_may_have_mutated_files = true;
                    if !self.subagent_order.contains(&id) {
                        if self.subagent_order.is_empty() {
                            // Wide-terminal Sub-agents sidebar may appear and narrow the transcript.
                            self.transcript_selection = None;
                        }
                        self.subagent_order.push(id.clone());
                    }
                    self.active_subagents.insert(
                        id.clone(),
                        ActiveSubagent {
                            id,
                            child_chat_id: child_chat,
                            role,
                            title,
                            prompt,
                            model: model_label,
                            status: "running".into(),
                            started_at: Some(Instant::now()),
                            ..ActiveSubagent::default()
                        },
                    );
                    self.evict_excess_completed_subagents();
                }
                SubagentEvent::StepStarted { id, step_id, verb, subject } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.live_thinking = None;
                        sub.live_thinking_preview = None;
                        sub.live_thinking_gen = sub.live_thinking_gen.wrapping_add(1);
                        sub.live_text = None;
                        sub.live_text_preview = None;
                        sub.live_text_gen = sub.live_text_gen.wrapping_add(1);
                        sub.live_stream_started_at = None;
                        sub.live_stream_chars = 0;
                        sub.steps.push(SubagentStep {
                            step_id,
                            verb,
                            subject,
                            status: "running".into(),
                            output: String::new(),
                        });
                    }
                }
                SubagentEvent::StepFinished {
                    id,
                    step_id,
                    failed,
                    full_output,
                    ..
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id)
                        && let Some(idx) = sub
                            .steps
                            .iter()
                            .rposition(|s| s.step_id == step_id && s.status == "running")
                            .or_else(|| sub.steps.iter().rposition(|s| s.step_id == step_id))
                    {
                        let step = &mut sub.steps[idx];
                        step.status = if failed { "failed" } else { "done" }.into();
                        step.output = entropy::clip(&full_output, MAX_SUBAGENT_STEP_OUTPUT_BYTES);
                    }
                }
                SubagentEvent::Usage { id, usage } => {
                    self.record_subagent_usage(&id, usage);
                }
                SubagentEvent::Context {
                    id,
                    context_tokens,
                    context_window,
                    estimated,
                    max_tokens,
                    max_steps,
                    turn,
                    pruned_epochs,
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id)
                        && sub.is_running()
                    {
                        sub.context_tokens = context_tokens;
                        sub.context_window = context_window;
                        sub.context_estimated = estimated;
                        sub.max_tokens = max_tokens;
                        sub.max_steps = max_steps;
                        sub.turn = turn;
                        sub.pruned_epochs = pruned_epochs;
                        // Every pre-flight estimated context event marks the start of a fresh LLM
                        // request (new turn, overflow retry, or synthesis attempt), so clear any
                        // previous attempt's live output/thinking buffers.
                        if estimated {
                            sub.live_thinking = None;
                            sub.live_thinking_preview = None;
                            sub.live_thinking_gen = sub.live_thinking_gen.wrapping_add(1);
                            sub.live_text = None;
                            sub.live_text_preview = None;
                            sub.live_text_gen = sub.live_text_gen.wrapping_add(1);
                            sub.live_stream_started_at = None;
                            sub.live_stream_chars = 0;
                        }
                    }
                }
                SubagentEvent::LiveText { id, text } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id)
                        && sub.is_running()
                    {
                        const MAX_SUBAGENT_LIVE_TEXT_BYTES: usize = 64 * 1024;
                        if text.is_empty() {
                            sub.live_text = None;
                            sub.live_text_preview = None;
                        } else {
                            let capped = if text.len() > MAX_SUBAGENT_LIVE_TEXT_BYTES {
                                let mut start = text.len() - MAX_SUBAGENT_LIVE_TEXT_BYTES;
                                while start < text.len() && !text.is_char_boundary(start) {
                                    start += 1;
                                }
                                text[start..].to_string()
                            } else {
                                text
                            };
                            sub.live_text_preview = capped
                                .lines()
                                .rev()
                                .find(|l| !l.trim().is_empty())
                                .map(|l| crate::ui::format::sanitize_terminal_text(l.trim()));
                            sub.live_text = Some(capped);
                            sub.live_stream_started_at.get_or_insert_with(Instant::now);
                        }
                        // Use O(1) UTF-8 byte lengths (avoids O(N^2) char recounting across up to
                        // 128 KiB on every streaming tick; `live_stream_chars` is only used for
                        // `~bytes / 4` live token/throughput estimates).
                        let content_len = sub.live_text.as_deref().map_or(0, str::len);
                        let thinking_len = sub.live_thinking.as_deref().map_or(0, str::len);
                        sub.live_stream_chars = content_len.saturating_add(thinking_len);
                        if sub.live_stream_chars == 0 {
                            sub.live_stream_started_at = None;
                        }
                        sub.live_text_gen = sub.live_text_gen.wrapping_add(1);
                    }
                }
                SubagentEvent::LiveThinking { id, text } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id)
                        && sub.is_running()
                    {
                        const MAX_SUBAGENT_LIVE_THINKING_BYTES: usize = 64 * 1024;
                        if text.is_empty() {
                            sub.live_thinking = None;
                            sub.live_thinking_preview = None;
                        } else {
                            let capped = if text.len() > MAX_SUBAGENT_LIVE_THINKING_BYTES {
                                let mut start = text.len() - MAX_SUBAGENT_LIVE_THINKING_BYTES;
                                while start < text.len() && !text.is_char_boundary(start) {
                                    start += 1;
                                }
                                text[start..].to_string()
                            } else {
                                text
                            };
                            sub.live_thinking_preview = capped
                                .lines()
                                .rev()
                                .find(|l| !l.trim().is_empty())
                                .map(|l| crate::ui::format::sanitize_terminal_text(l.trim()));
                            sub.live_thinking = Some(capped);
                            sub.live_stream_started_at.get_or_insert_with(Instant::now);
                        }
                        let thinking_len = sub.live_thinking.as_deref().map_or(0, str::len);
                        let content_len = sub.live_text.as_deref().map_or(0, str::len);
                        sub.live_stream_chars = content_len.saturating_add(thinking_len);
                        if sub.live_stream_chars == 0 {
                            sub.live_stream_started_at = None;
                        }
                        sub.live_thinking_gen = sub.live_thinking_gen.wrapping_add(1);
                    }
                }
                SubagentEvent::Completed {
                    id,
                    result,
                    usage,
                    child_chat,
                    patch_path,
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = "done".into();
                        sub.live_text = None;
                        sub.live_text_preview = None;
                        sub.live_text_gen = sub.live_text_gen.wrapping_add(1);
                        sub.live_thinking = None;
                        sub.live_thinking_preview = None;
                        sub.live_thinking_gen = sub.live_thinking_gen.wrapping_add(1);
                        sub.live_stream_started_at = None;
                        sub.live_stream_chars = 0;
                        sub.patch_path = patch_path
                            .filter(|p| entropy::is_worktree_patch_file(p));
                        sub.refresh_patch_exists();
                        sub.result = Some(result);
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                    }
                    if let Some(u) = usage {
                        self.record_subagent_usage(&id, u);
                    }
                }
                SubagentEvent::Cancelled {
                    id,
                    reason,
                    usage,
                    child_chat,
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = "cancelled".into();
                        sub.live_text = None;
                        sub.live_text_preview = None;
                        sub.live_text_gen = sub.live_text_gen.wrapping_add(1);
                        sub.live_thinking = None;
                        sub.live_thinking_preview = None;
                        sub.live_thinking_gen = sub.live_thinking_gen.wrapping_add(1);
                        sub.live_stream_started_at = None;
                        sub.live_stream_chars = 0;
                        sub.result = Some(reason);
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                    }
                    if let Some(u) = usage {
                        self.record_subagent_usage(&id, u);
                    }
                }
                SubagentEvent::Failed {
                    id,
                    error,
                    usage,
                    child_chat,
                } => {
                    if let Some(sub) = self.active_subagents.get_mut(&id) {
                        sub.elapsed_ms = sub.elapsed_ms_now();
                        sub.started_at = None;
                        sub.status = format!("failed: {error}");
                        sub.live_text = None;
                        sub.live_text_preview = None;
                        sub.live_text_gen = sub.live_text_gen.wrapping_add(1);
                        sub.live_thinking = None;
                        sub.live_thinking_preview = None;
                        sub.live_thinking_gen = sub.live_thinking_gen.wrapping_add(1);
                        sub.live_stream_started_at = None;
                        sub.live_stream_chars = 0;
                        sub.result = Some(error);
                        if child_chat.is_some() {
                            sub.child_chat_id = child_chat;
                        }
                    }
                    if let Some(u) = usage {
                        self.record_subagent_usage(&id, u);
                    }
                }
                }
            }
            TuiEvent::SkillsLoaded { seq, skills } => {
                if seq == self.workspace_seq {
                    self.skills = skills;
                }
            }
            TuiEvent::GitUpdated {
                seq,
                summary,
                changed_files,
            } => {
                if seq == self.workspace_seq {
                    self.git = summary;
                    self.git_changed_files = changed_files;
                }
            }
            TuiEvent::CommitDraftReady {
                seq,
                chat_id,
                message,
                stage_all,
            } => {
                if seq != self.workspace_seq {
                    return;
                }
                let scope_flag = if stage_all { "--all" } else { "--staged" };
                let scope_label = if stage_all {
                    "all changes (`git add -A`)"
                } else {
                    "staged changes only"
                };
                let draft_cmd = format!("/commit {scope_flag} {message}");
                if chat_id != self.chat.id {
                    if let Some(bg) = self.background_threads.get_mut(&chat_id) {
                        if bg.composer_draft.trim().is_empty() {
                            bg.composer_draft = draft_cmd;
                            bg.push_notice(
                                format!(
                                    "Drafted commit for {scope_label} — review or edit in composer, then press Enter to commit."
                                ),
                                false,
                            );
                        } else {
                            bg.push_notice(
                                format!(
                                    "Drafted commit for {scope_label} (kept your composer draft): `{draft_cmd}`"
                                ),
                                false,
                            );
                        }
                        bg.unread = true;
                    }
                    return;
                }
                if self.composer.text.trim().is_empty() {
                    self.composer.clear();
                    self.composer.insert_str(&draft_cmd);
                    self.on_composer_edited();
                    self.slash_dismissed = true;
                    self.push_notice(
                        format!(
                            "Drafted commit for {scope_label} — review or edit in composer, then press Enter to commit."
                        ),
                        false,
                    );
                } else {
                    self.push_notice(
                        format!(
                            "Drafted commit for {scope_label} (kept your composer draft): `{draft_cmd}`"
                        ),
                        false,
                    );
                }
            }
            TuiEvent::ChatTitleSuggested { chat_id, result } => {
                self.apply_chat_title_suggestion(&chat_id, result);
            }
            TuiEvent::GitActionFinished {
                seq,
                message,
                is_error,
            } => {
                if seq != self.workspace_seq {
                    return;
                }
                self.push_notice(message, is_error);
            }
            TuiEvent::CommitSplitSnapshotted {
                seq,
                chat_id,
                root,
                focus,
                result,
            } => {
                if self.commit_split_starting.as_deref() == Some(chat_id.as_str()) {
                    self.commit_split_starting = None;
                }
                match result {
                    Err(e) => {
                        self.push_notice_to_chat(&chat_id, format!("`/commit split`: {e}"), true);
                    }
                    Ok(_) if seq != self.workspace_seq || chat_id != self.chat.id => {
                        self.push_notice_to_chat(
                            &chat_id,
                            "`/commit split` was not started because you switched thread or workspace while the snapshot was taken; nothing was changed. Run it again.",
                            true,
                        );
                    }
                    Ok(snapshot) => {
                        self.commit_split_launch = Some(super::CommitSplitLaunch {
                            chat_id,
                            root,
                            focus,
                            snapshot: *snapshot,
                        });
                    }
                }
            }
            TuiEvent::CommitSplitVerified {
                chat_id,
                message,
                is_error,
            } => {
                if self.commit_split_verifying.as_deref() == Some(chat_id.as_str()) {
                    self.commit_split_verifying = None;
                }
                self.push_notice_to_chat(&chat_id, message, is_error);
            }
            TuiEvent::PatchApplied {
                workspace_seq,
                chat_id,
                subagent_id,
                result,
            } => {
                if workspace_seq != self.workspace_seq {
                    return;
                }
                if chat_id != self.chat.id {
                    if let Some(bg) = self.background_threads.get_mut(&chat_id) {
                        let title = bg.chat.title.clone();
                        match result {
                            Ok(summary) => {
                                if let Some(sub) = bg.active_subagents.get_mut(&subagent_id) {
                                    sub.patch_status = Some("applied".into());
                                    sub.refresh_patch_exists();
                                }
                                bg.push_notice(summary, false);
                                bg.unread = true;
                                self.set_info_toast(format!("Patch applied in `{title}`."));
                            }
                            Err(err) => {
                                if let Some(sub) = bg.active_subagents.get_mut(&subagent_id)
                                    && sub.patch_status.as_deref() == Some("applying…")
                                {
                                    sub.patch_status = None;
                                }
                                bg.push_notice(format!("Apply patch failed: {err}"), true);
                                bg.unread = true;
                                self.set_warn_toast(format!("Patch apply failed in `{title}`."));
                            }
                        }
                    }
                    return;
                }
                match result {
                    Ok(summary) => {
                        if let Some(sub) = self.active_subagents.get_mut(&subagent_id) {
                            sub.patch_status = Some("applied".into());
                            sub.refresh_patch_exists();
                        }
                        self.push_notice(summary, false);
                    }
                    Err(err) => {
                        if let Some(sub) = self.active_subagents.get_mut(&subagent_id)
                            && sub.patch_status.as_deref() == Some("applying…")
                        {
                            sub.patch_status = None;
                        }
                        self.push_notice(format!("Apply patch failed: {err}"), true);
                    }
                }
            }
            TuiEvent::DiffLoaded { seq, title, result } => {
                if seq != self.workspace_seq {
                    return;
                }
                match result {
                    Ok(diff) => {
                        if diff.trim().is_empty() {
                            self.push_notice("Working tree has no diff.", false);
                        } else {
                            let lines = diff.lines().map(str::to_string).collect();
                            self.open_diff_overlay(title, lines, true, None);
                        }
                    }
                    Err(e) => self.push_notice(format!("Diff failed: {e}"), true),
                }
            }
            TuiEvent::ShellFinished {
                seq,
                command,
                output,
                is_error,
            } => {
                if seq != self.workspace_seq {
                    return;
                }
                let text = format!("$ {command}\n{output}");
                self.push_notice(text, is_error);
            }
            TuiEvent::FilesIndexed { seq, files } => {
                if seq == self.workspace_seq {
                    self.set_workspace_files(files);
                }
            }
            TuiEvent::SearchResults { seq, query, hits } => {
                if seq == self.search_seq
                    && let Some(Overlay::Search {
                        query: active_query,
                        hits: active_hits,
                        selected,
                        searching,
                    }) = &mut self.overlay
                    && active_query == &query
                {
                    *active_hits = hits;
                    *selected = 0;
                    *searching = false;
                }
            }
            TuiEvent::Notice { message, is_error } => {
                self.push_notice(message, is_error);
            }
            TuiEvent::ExternalToolsLoaded {
                spec,
                tools,
                notify,
            } => {
                let live_count = tools
                    .iter()
                    .filter(|t| t.source == crate::harness::ExternalToolSource::Live)
                    .count();
                self.external_harness.record_tools(&spec, tools);
                if notify {
                    if live_count > 0 {
                        self.set_toast(format!(
                            "Discovered {live_count} live tool/capability entries from `{}`.",
                            spec.command
                        ));
                    } else if self.external_harness.has_live_tools(&spec) {
                        self.set_info_toast(format!(
                            "Kept existing live tool entries for `{}`.",
                            spec.command
                        ));
                    } else {
                        self.set_info_toast(format!(
                            "Updated tool reference for `{}` (send a prompt to capture live session tools).",
                            spec.command
                        ));
                    }
                }
            }
            TuiEvent::CacheWarmed {
                seq,
                chat_id,
                model,
                completions_url,
                result,
            } => {
                if seq != self.warm_seq || chat_id != self.chat.id {
                    return;
                }
                self.cache_warm_in_flight = false;
                self.last_llm_activity = Some(Instant::now());
                if let Ok(Some(u)) = result {
                    self.spend.record_usage(&model, &completions_url, Some(u));
                    let cost = entropy::estimate_cost_usd(
                        &model,
                        &completions_url,
                        u.prompt_tokens,
                        u.completion_tokens,
                        u.cached_tokens,
                        u.cache_write_tokens,
                    );
                    let metrics = entropy::TurnMetrics {
                        prompt_tokens: u.prompt_tokens,
                        completion_tokens: u.completion_tokens,
                        cached_tokens: u.cached_tokens,
                        cache_write_tokens: u.cache_write_tokens,
                        estimated_cost_usd: cost,
                        ..Default::default()
                    };
                    self.session_metrics.accumulate(&metrics);
                }
            }
            TuiEvent::SkillImportFinished { seq, result } => {
                if seq != self.workspace_seq {
                    return;
                }
                if result.changed {
                    self.refresh_skills();
                }
                self.push_notice(result.message, result.is_error);
            }
            TuiEvent::UpdateCheckFinished { result, silent } => {
                if !silent {
                    self.update_in_progress = false;
                    self.update_progress = None;
                }
                match result {
                    Ok(info) => {
                        if info.update_available {
                            let hint = match info.install_method {
                                entropy::InstallMethod::Homebrew => {
                                    "run `brew upgrade entropy` or `/update --force`".to_string()
                                }
                                entropy::InstallMethod::DevBuild => {
                                    "rebuild from git or run `/update --force`".to_string()
                                }
                                _ => "run `/update` to upgrade".to_string(),
                            };
                            let msg = format!(
                                "Update available: v{} → {} ({hint}). {}",
                                info.current_version, info.latest_tag, info.release_url
                            );
                            self.update_available = Some(info);
                            self.push_notice(msg, false);
                        } else {
                            self.update_available = None;
                            if !silent {
                                self.push_notice(
                                    format!(
                                        "Entropy v{} is up to date (latest: {}).",
                                        info.current_version, info.latest_tag
                                    ),
                                    false,
                                );
                            }
                        }
                    }
                    Err(err) => {
                        if !silent {
                            self.push_notice(format!("Update check failed: {err}"), true);
                        }
                    }
                }
            }
            TuiEvent::UpdateProgress(progress) => {
                if self.update_in_progress {
                    match &mut self.update_progress {
                        Some(state) => state.update(progress),
                        None => {
                            self.update_progress =
                                Some(crate::state::UpdateProgressState::new(progress));
                        }
                    }
                }
            }
            TuiEvent::UpdateInstallFinished { result } => {
                self.update_in_progress = false;
                self.update_progress = None;
                match result {
                    Ok(entropy::UpdateOutcome::AlreadyUpToDate {
                        current_version,
                        latest_tag,
                        ..
                    }) => {
                        self.update_available = None;
                        self.push_notice(
                            format!(
                                "Entropy v{current_version} is already up to date (latest: {latest_tag}). Use `/update --force` to reinstall."
                            ),
                            false,
                        );
                    }
                    Ok(entropy::UpdateOutcome::Updated {
                        from_version,
                        to_tag,
                        exe_path,
                        sha256,
                        ..
                    }) => {
                        self.update_available = None;
                        let short_sha: String = sha256.chars().take(12).collect();
                        self.push_notice(
                            format!(
                                "Updated Entropy v{from_version} → {to_tag} at {} (SHA-256 {short_sha}…). Restart `entropy` to run the new binary.",
                                exe_path.display()
                            ),
                            false,
                        );
                    }
                    Ok(entropy::UpdateOutcome::ManagedExternally {
                        install_method,
                        current_version,
                        latest_tag,
                        hint,
                        ..
                    }) => {
                        self.push_notice(
                            format!(
                                "Entropy v{current_version} → {latest_tag} is managed via {}. Run `{hint}` (or `/update --force` to replace the binary directly).",
                                install_method.label()
                            ),
                            false,
                        );
                    }
                    Err(err) => {
                        self.push_notice(format!("Update failed: {err}"), true);
                    }
                }
            }
            TuiEvent::LearnMemoryFinished { seq, result } => {
                if seq != self.workspace_seq {
                    return;
                }
                match result {
                    Ok(res) => {
                        let queued = res.superseding.len();
                        for (note, replaces) in res.superseding.iter().cloned() {
                            self.pending_reviews.push_memory_update(
                                note,
                                "/learn".into(),
                                replaces,
                            );
                        }
                        if res.added.is_empty() && queued > 0 {
                            self.push_notice(
                                format!(
                                    "Memory update queued — /memory review ({queued} learned note(s) would replace existing lines in {}).",
                                    entropy::PROJECT_MEMORY_FILE
                                ),
                                false,
                            );
                        } else if res.added.is_empty() {
                            let note = if res.skipped_over_cap > 0 {
                                format!(
                                    "No new notes added — {} is at its {}-char cap (run `/memory edit` to trim).",
                                    entropy::PROJECT_MEMORY_FILE,
                                    entropy::MAX_MEMORY_CHARS
                                )
                            } else if res.skipped_duplicates > 0 {
                                format!(
                                    "Everything learned is already captured in {}.",
                                    entropy::PROJECT_MEMORY_FILE
                                )
                            } else {
                                "No new durable project lessons found in this session.".to_string()
                            };
                            self.push_notice(note, false);
                        } else {
                            let bullets = res
                                .added
                                .iter()
                                .map(|b| format!("  - {b}"))
                                .collect::<Vec<_>>()
                                .join("\n");
                            let cap_note = if res.skipped_over_cap > 0 {
                                format!(" ({} skipped due to {}-char cap)", res.skipped_over_cap, entropy::MAX_MEMORY_CHARS)
                            } else {
                                String::new()
                            };
                            let queued_note = if queued > 0 {
                                format!(
                                    "\nMemory update queued — /memory review ({queued} note(s) would replace existing lines)."
                                )
                            } else {
                                String::new()
                            };
                            self.push_notice(
                                format!(
                                    "Learned {} note(s) into {}{cap_note}:\n{bullets}{queued_note}",
                                    res.added.len(),
                                    res.path.display()
                                ),
                                false,
                            );
                        }
                    }
                    Err(e) => {
                        self.push_notice(format!("`/learn` failed: {e}"), true);
                    }
                }
            }
            TuiEvent::McpAuthSucceeded { .. } => {}
            TuiEvent::McpReady {
                seq,
                manager: mgr,
                timed_out_statuses,
            } => {
                if seq != self.mcp_seq {
                    return;
                }
                let timed_out = timed_out_statuses.is_some();
                self.mcp_statuses = timed_out_statuses.unwrap_or_else(|| mgr.live_statuses());
                let connected = self.mcp_statuses.iter().filter(|s| s.connected).count();
                let tool_count = mgr.tool_count();
                let prompt_count = mgr.prompt_count();
                self.mcp_manager = Some(mgr);
                self.mcp_pending = None;
                self.slash_suggest_cache.borrow_mut().valid = false;
                if timed_out {
                    self.push_notice(
                        "MCP connection timed out after 20s; continuing without MCP tools. Run `/mcp reconnect` to retry.",
                        true,
                    );
                } else if connected > 0 {
                    let prompt_note = if prompt_count > 0 {
                        format!(", {prompt_count} prompt(s)")
                    } else {
                        String::new()
                    };
                    self.push_notice(
                        format!(
                            "MCP ready: {connected} server(s), {tool_count} tool(s){prompt_note}. Run `/mcp` to inspect."
                        ),
                        false,
                    );
                } else if self
                    .mcp_statuses
                    .iter()
                    .any(|s| !s.connected && s.error.as_deref() != Some("disabled"))
                {
                    self.push_notice(
                        "Some configured MCP servers failed to connect. Run `/mcp` for details.",
                        true,
                    );
                }
            }
            TuiEvent::McpPromptResolved {
                seq,
                chat_id,
                label,
                result,
            } => {
                if seq != self.mcp_seq {
                    return;
                }
                if chat_id != self.chat.id {
                    if let Some(bg) = self.background_threads.get_mut(&chat_id) {
                        match result {
                            Ok(prompt) => {
                                let trimmed = prompt.trim();
                                if trimmed.is_empty() {
                                    bg.push_notice(
                                        format!("MCP prompt `/{label}` returned empty content."),
                                        true,
                                    );
                                } else if let Some(existing) = bg.queued_prompt.as_mut() {
                                    if !existing.text.is_empty() {
                                        existing.text.push_str("\n\n");
                                    }
                                    existing.text.push_str(trimmed);
                                    // The send path keeps images past the per-message limit in the composer.
                                    existing.images.extend(std::mem::take(&mut bg.pending_images));
                                } else {
                                    let images = std::mem::take(&mut bg.pending_images);
                                    bg.queued_prompt = Some(super::QueuedPrompt {
                                        text: trimmed.to_string(),
                                        images,
                                    });
                                }
                                bg.unread = true;
                            }
                            Err(err) => {
                                bg.push_notice(
                                    format!("MCP prompt `/{label}` failed: {err}"),
                                    true,
                                );
                                bg.unread = true;
                            }
                        }
                    }
                    return;
                }
                match result {
                    Ok(prompt) => {
                        let trimmed = prompt.trim();
                        if trimmed.is_empty() {
                            self.push_notice(
                                format!("MCP prompt `/{label}` returned empty content."),
                                true,
                            );
                        } else if let Some(existing) = self.queued_prompt.as_mut() {
                            if !existing.text.is_empty() {
                                existing.text.push_str("\n\n");
                            }
                            existing.text.push_str(trimmed);
                            // The send path keeps images past the per-message limit in the composer.
                            existing.images.extend(std::mem::take(&mut self.pending_images));
                            self.set_toast(format!("Queued MCP prompt /{label}"));
                        } else {
                            let images = std::mem::take(&mut self.pending_images);
                            self.queued_prompt = Some(super::QueuedPrompt {
                                text: trimmed.to_string(),
                                images,
                            });
                            self.set_toast(format!("Running MCP prompt /{label}"));
                        }
                    }
                    Err(err) => {
                        self.push_notice(
                            format!("MCP prompt `/{label}` failed: {err}"),
                            true,
                        );
                    }
                }
            }
            TuiEvent::SideChatFinished {
                chat_id,
                workspace_seq,
                question,
                result,
            } => {
                if workspace_seq != self.workspace_seq {
                    return;
                }
                if chat_id != self.chat.id {
                    if let Some(bg) = self.background_threads.get_mut(&chat_id) {
                        let title = bg.chat.title.clone();
                        match result {
                            Ok(answer) => {
                                bg.push_notice(format!("[btw] {question}\n\n{answer}"), false);
                                bg.unread = true;
                                self.set_info_toast(format!("[btw] reply ready in `{title}`."));
                            }
                            Err(err) => {
                                bg.push_notice(format!("[btw] Failed: {err}"), true);
                                bg.unread = true;
                                self.set_warn_toast(format!("[btw] failed in `{title}`."));
                            }
                        }
                    }
                    return;
                }
                match result {
                    Ok(answer) => {
                        self.push_notice(format!("[btw] {question}\n\n{answer}"), false);
                    }
                    Err(err) => {
                        self.push_notice(format!("[btw] Failed: {err}"), true);
                    }
                }
            }
            TuiEvent::Connected {
                seq,
                chat_id,
                connection: conn,
            } => {
                let conn = *conn;
                let is_broadcast = chat_id.is_none();
                if let Some(ref target_chat_id) = chat_id {
                    let expected = self
                        .thread_connect_seq
                        .get(target_chat_id)
                        .copied()
                        .unwrap_or(self.connect_seq);
                    if seq != expected {
                        return;
                    }
                    if target_chat_id != &self.chat.id {
                        let seq_intent = self.pending_connect_persist.remove(&seq);
                        let Some(bg) = self.background_threads.get_mut(target_chat_id) else {
                            return;
                        };
                        self.models_seq = self.models_seq.wrapping_add(1);
                        self.thread_models_seq
                            .insert(target_chat_id.clone(), self.models_seq);
                        let was_warning = conn.startup_warning.clone();
                        let reachable = conn.reachable;
                        let had_prior = !bg.connection.base_url.is_empty()
                            || bg.connection.is_external_harness()
                            || !bg.chat.messages.is_empty();
                        let summary = if let Some(ext) = &conn.external_harness {
                            if reachable {
                                Some(format!(
                                    "Switched to external CLI harness: {} ({} · `{}`). Tools, context, and compaction are managed by the external CLI; some Entropy features are unavailable.",
                                    conn.source_label,
                                    ext.kind.protocol_label(),
                                    ext.command_display(),
                                ))
                            } else {
                                was_warning.or_else(|| {
                                    Some(format!(
                                        "External harness `{}` is not installed or not on PATH.",
                                        ext.command
                                    ))
                                })
                            }
                        } else if reachable && !conn.model.is_empty() {
                            let connected = format!(
                                "Connected to {} ({}) · model `{}`.",
                                conn.source_label, conn.base_url, conn.model
                            );
                            Some(match was_warning {
                                Some(w) => format!("{connected} {w}"),
                                None => connected,
                            })
                        } else {
                            was_warning
                                .or_else(|| Some(format!("Updated endpoint to {}.", conn.base_url)))
                        };
                        let switched_ext = bg.connection.external_harness != conn.external_harness;
                        bg.usage_size = conn.context_window;
                        bg.connection = conn.clone();
                        if let Some(msg) = summary
                            && (!reachable || had_prior || bg.connection.startup_warning.is_some())
                        {
                            bg.push_notice(msg, !reachable);
                        }
                        if switched_ext {
                            self.invalidate_external_harness_for_chat(target_chat_id);
                        }
                        if let Some(intent) = seq_intent {
                            if intent.pin && conn.reachable && !conn.model.is_empty() {
                                let trust_path = entropy::WorkspaceTrustStore::default_path();
                                self.save_project_config_for(&conn, trust_path.as_deref());
                            }
                            if intent.persist_provider
                                && (conn.auto_detected
                                    || conn.reachable
                                    || conn.profile.is_some()
                                    || conn.provider.is_some())
                            {
                                self.persist_provider_settings_for(&conn);
                            }
                            if intent.persist_api_key && conn.reachable {
                                self.persist_global_api_key_for(&conn);
                            }
                        }
                        return;
                    }
                } else if seq != self.broadcast_connect_seq.unwrap_or(self.connect_seq) {
                    return;
                }
                if is_broadcast && self.thread_connect_seq.contains_key(&self.chat.id) {
                    // The foreground thread already issued its own thread-scoped connect; only
                    // propagate this startup/workspace broadcast to parked threads still waiting
                    // for initial discovery.
                    for (bg_id, bg) in self.background_threads.iter_mut() {
                        if bg.connection.connecting
                            && !self.thread_connect_seq.contains_key(bg_id)
                        {
                            bg.connection = conn.clone();
                            bg.usage_size = conn.context_window;
                        }
                    }
                    return;
                }
                // Invalidate any in-flight `/v1/models` refresh or cache warm started against a prior endpoint.
                self.models_seq = self.models_seq.wrapping_add(1);
                if let Some(ref target_chat_id) = chat_id {
                    self.thread_models_seq
                        .insert(target_chat_id.clone(), self.models_seq);
                }
                self.warm_seq = self.warm_seq.wrapping_add(1);
                self.cache_warm_in_flight = false;
                self.last_llm_activity = None;
                self.idle_warm_count = 0;
                let was_warning = conn.startup_warning.clone();
                let reachable = conn.reachable;
                let had_prior = !self.connection.base_url.is_empty()
                    || self.connection.is_external_harness()
                    || !self.chat.messages.is_empty();
                let summary = if let Some(ext) = &conn.external_harness {
                    if reachable {
                        Some(format!(
                            "Switched to external CLI harness: {} ({} · `{}`). Tools, context, and compaction are managed by the external CLI; some Entropy features are unavailable.",
                            conn.source_label,
                            ext.kind.protocol_label(),
                            ext.command_display(),
                        ))
                    } else {
                        was_warning.or_else(|| {
                            Some(format!(
                                "External harness `{}` is not installed or not on PATH.",
                                ext.command
                            ))
                        })
                    }
                } else if reachable && !conn.model.is_empty() {
                    let connected = format!(
                        "Connected to {} ({}) · model `{}`.",
                        conn.source_label, conn.base_url, conn.model
                    );
                    Some(match was_warning {
                        Some(w) => format!("{connected} {w}"),
                        None => connected,
                    })
                } else {
                    was_warning.or_else(|| Some(format!("Updated endpoint to {}.", conn.base_url)))
                };
                self.usage_size = conn.context_window;
                let switched_ext = self.connection.external_harness != conn.external_harness;
                self.connection = conn.clone();
                // Only initial/workspace-wide broadcast connections propagate to parked threads
                // still awaiting initial startup discovery; thread-initiated reconnects stay scoped
                // to their originating thread.
                if is_broadcast {
                    for (bg_id, bg) in self.background_threads.iter_mut() {
                        if bg.connection.connecting
                            && !self.thread_connect_seq.contains_key(bg_id)
                        {
                            bg.connection = conn.clone();
                            bg.usage_size = conn.context_window;
                        }
                    }
                }
                if switched_ext {
                    // Only tear down warm subprocesses for the active chat so other running
                    // external-harness threads continue uninterrupted.
                    self.invalidate_external_harness_for_chat(&self.chat.id);
                    if let Some(Overlay::Tools {
                        selected,
                        inspect,
                        read_only,
                        ..
                    }) = &mut self.overlay
                    {
                        *read_only = self.connection.is_external_harness();
                        *selected = 0;
                        *inspect = None;
                    }
                }
                if !self.busy && self.welcome_anim_remaining == 0 && self.chat.messages.is_empty() {
                    self.tick = 0;
                }
                if let Some(Overlay::Models {
                    items,
                    filter,
                    selected,
                    loading,
                    error,
                }) = &mut self.overlay
                {
                    *items = self.connection.available_models.clone();
                    let filtered = filtered_models(items, filter);
                    *selected = filtered
                        .iter()
                        .position(|m| m.id == self.connection.model)
                        .unwrap_or(0);
                    *loading = false;
                    *error = if self.connection.reachable {
                        None
                    } else {
                        Some(
                            self.connection
                                .startup_warning
                                .clone()
                                .unwrap_or_else(|| "Endpoint unreachable.".into()),
                        )
                    };
                }
                // Keep initial empty-chat startup ultra-clean when background discovery succeeds quietly;
                // always surface warnings, offline status, or explicit reconnect notices.
                if let Some(msg) = summary
                    && (!reachable || had_prior || self.connection.startup_warning.is_some())
                {
                    self.push_notice(msg, !reachable);
                }
                let intent = self
                    .pending_connect_persist
                    .remove(&seq)
                    .unwrap_or_else(|| super::ConnectPersistIntent {
                        pin: std::mem::take(&mut self.pin_after_connect),
                        persist_provider: std::mem::take(&mut self.persist_after_connect),
                        persist_api_key: std::mem::take(&mut self.persist_api_key_after_connect),
                    });
                if intent.pin && self.connection.reachable && !self.connection.model.is_empty() {
                    self.save_project_config();
                }
                if intent.persist_provider
                    && (self.connection.auto_detected
                        || self.connection.reachable
                        || self.connection.profile.is_some()
                        || self.connection.provider.is_some())
                {
                    self.persist_provider_settings();
                }
                self.sync_minimal_context_for_active_profile();
                if switched_ext && !self.connection.is_external_harness() {
                    let effective = self.effective_toolset();
                    if let Some(Overlay::Tools { draft, .. }) = &mut self.overlay {
                        *draft = effective;
                    }
                }
                if intent.persist_api_key && self.connection.reachable {
                    self.persist_global_api_key();
                }
            }
            TuiEvent::EndpointProbed { seq, result } => {
                if seq != self.endpoint_probe_seq {
                    return;
                }
                if let Some(Overlay::Providers {
                    endpoint_editor: Some(editor),
                    ..
                }) = &mut self.overlay
                {
                    editor.apply_probe_result(seq, result);
                }
            }
            TuiEvent::ModelsLoaded {
                seq,
                chat_id,
                result: res,
            } => {
                if let Some(ref target_chat_id) = chat_id {
                    let expected = self
                        .thread_models_seq
                        .get(target_chat_id)
                        .copied()
                        .unwrap_or(self.models_seq);
                    if seq != expected {
                        return;
                    }
                    if target_chat_id != &self.chat.id {
                        let Some(bg) = self.background_threads.get_mut(target_chat_id) else {
                            return;
                        };
                        match res {
                            Ok(models) => {
                                bg.connection.reachable = true;
                                bg.connection.available_models = models.clone();
                                if bg.connection.model.is_empty()
                                    && let Some(first) = models
                                        .iter()
                                        .find(|m| {
                                            m.load_status == Some(entropy::ModelLoadStatus::Loaded)
                                        })
                                        .or_else(|| models.first())
                                {
                                    bg.connection.model = first.id.clone();
                                    if let Some(ctx) = first.context_window {
                                        bg.connection.context_window = ctx;
                                        bg.usage_size = ctx;
                                    }
                                }
                            }
                            Err(err) => {
                                bg.connection.reachable = false;
                                bg.push_notice(format!("Model refresh failed: {err}"), true);
                            }
                        }
                        return;
                    }
                } else if seq != self.models_seq {
                    return;
                }
                match res {
                    Ok(models) => {
                        self.connection.reachable = true;
                        self.connection.available_models = models.clone();
                        if self.connection.model.is_empty()
                            && let Some(first) = models
                                .iter()
                                .find(|m| m.load_status == Some(entropy::ModelLoadStatus::Loaded))
                                .or_else(|| models.first())
                        {
                            self.connection.model = first.id.clone();
                            if let Some(ctx) = first.context_window {
                                self.connection.context_window = ctx;
                                self.usage_size = ctx;
                            }
                        }
                        if let Some(Overlay::Models { items, filter, selected, loading, error }) = &mut self.overlay {
                            *items = models;
                            let filtered = filtered_models(items, filter);
                            *selected = filtered
                                .iter()
                                .position(|m| m.id == self.connection.model)
                                .unwrap_or(0);
                            *loading = false;
                            *error = None;
                        }
                    }
                    Err(err) => {
                        self.connection.reachable = false;
                        if let Some(Overlay::Models { loading, error, .. }) = &mut self.overlay {
                            *loading = false;
                            *error = Some(err);
                        } else {
                            self.push_notice(format!("Model refresh failed: {err}"), true);
                        }
                    }
                }
            }
            TuiEvent::CompactFinished {
                seq,
                chat_id,
                result,
            } => {
                if chat_id != self.chat.id {
                    self.apply_background_compact_finished(seq, &chat_id, result);
                    return;
                }
                if seq != self.compact_seq {
                    return;
                }
                self.busy = false;
                self.busy_label = None;
                self.turn_started_at = None;
                self.step_started_at = None;
                // Send-now pressed during compaction/handoff only stops that operation; never
                // let the flag fire on a later turn's `TurnFinished`.
                self.send_now_armed = false;
                match result {
                    Ok(Some(_)) => {
                        if let Ok(reloaded) = self.store.load(&self.project_id, &chat_id) {
                            self.chat = reloaded;
                            self.exit_transcript_copy_mode();
                            self.invalidate_transcript_cache();
                        }
                        self.sessions.clear_file_tracker_caches_for_chat(&chat_id);
                        self.usage_used = 0;
                        self.usage_cached = 0;
                        self.usage_cache_write = 0;
                        self.push_notice("Compacted earlier turns into a summary checkpoint.", false);
                    }
                    Ok(None) => {
                        self.push_notice("Conversation is already compact enough.", false);
                    }
                    Err(e) => {
                        self.push_notice(format!("Compaction failed: {e}"), true);
                    }
                }
            }
            TuiEvent::ExternalCompactFinished {
                seq,
                chat_id,
                result,
            } => {
                if chat_id != self.chat.id {
                    self.apply_background_external_compact_finished(seq, &chat_id, result);
                    return;
                }
                if seq != self.compact_seq {
                    return;
                }
                self.busy = false;
                self.busy_label = None;
                self.turn_started_at = None;
                self.step_started_at = None;
                // Send-now pressed during compaction/handoff only stops that operation; never
                // let the flag fire on a later turn's `TurnFinished`.
                self.send_now_armed = false;
                match result {
                    Ok(msg) => self.push_notice(msg, false),
                    Err(e) => self.push_notice(e, true),
                }
            }
            TuiEvent::HandoffFinished {
                seq,
                source_chat_id,
                result,
            } => {
                if source_chat_id != self.chat.id {
                    self.apply_background_handoff_finished(seq, &source_chat_id, result);
                    return;
                }
                if seq != self.compact_seq {
                    return;
                }
                self.busy = false;
                self.busy_label = None;
                self.turn_started_at = None;
                self.step_started_at = None;
                // Send-now pressed during compaction/handoff only stops that operation; never
                // let the flag fire on a later turn's `TurnFinished`.
                self.send_now_armed = false;
                match result {
                    Ok(handoff) => {
                        self.clear_chat_runtime_state(&source_chat_id);
                        self.thread_connect_seq.remove(&source_chat_id);
                        self.thread_models_seq.remove(&source_chat_id);
                        self.chat = handoff.chat;
                        self.sync_active_thread_registration();
                        self.reset_transient_session_state(true, true);
                        self.emitted_message_count = 0;
                        if !handoff.next_goal.is_empty() && self.composer.text.trim().is_empty() {
                            self.composer.insert_str(&handoff.next_goal);
                        }
                        let mode_note = if handoff.used_fallback {
                            " (extractive fallback)"
                        } else {
                            ""
                        };
                        self.push_notice(
                            format!(
                                "Handed off to a clean linked session{mode_note}. Press Enter to start the next goal."
                            ),
                            false,
                        );
                    }
                    Err(e) => {
                        self.push_notice(format!("Handoff failed: {e}"), true);
                    }
                }
            }
            TuiEvent::ReviewFinished {
                chat_id,
                label,
                result,
            } => {
                if chat_id != self.chat.id {
                    if let Some(bg) = self.background_threads.get_mut(&chat_id) {
                        let title = bg.chat.title.clone();
                        match result {
                            Ok(report) => {
                                if !bg.busy {
                                    bg.chat.messages.push(json!({
                                        "role": "user",
                                        "content": format!("/review ({label})")
                                    }));
                                    bg.chat.messages.push(json!({
                                        "role": "assistant",
                                        "content": report
                                    }));
                                    if bg.chat.title.is_empty() || bg.chat.title == "New chat" {
                                        bg.chat.title = format!("Review {label}");
                                    }
                                    let _ = self.store.save(&mut bg.chat);
                                } else {
                                    bg.push_notice(format!("Review ({label}):\n{report}"), false);
                                }
                                bg.unread = true;
                                self.set_info_toast(format!("Review finished in `{title}`."));
                            }
                            Err(e) => {
                                bg.push_notice(format!("Review failed: {e}"), true);
                                bg.unread = true;
                                self.set_warn_toast(format!("Review failed in `{title}`."));
                            }
                        }
                    }
                    return;
                }
                self.load_persisted_subagents();
                match result {
                    Ok(report) => {
                        if !self.busy {
                            self.chat.messages.push(json!({
                                "role": "user",
                                "content": format!("/review ({label})")
                            }));
                            self.chat.messages.push(json!({
                                "role": "assistant",
                                "content": report
                            }));
                            if self.chat.title.is_empty() || self.chat.title == "New chat" {
                                self.chat.title = format!("Review {label}");
                            }
                            let _ = self.store.save(&mut self.chat);
                            self.scroll_to_bottom();
                        } else {
                            self.push_notice(format!("Review ({label}):\n{report}"), false);
                        }
                    }
                    Err(e) => {
                        self.push_notice(format!("Review failed: {e}"), true);
                    }
                }
            }
            TuiEvent::OracleFinished {
                chat_id,
                question,
                model_label,
                result,
            } => {
                if chat_id != self.chat.id {
                    if let Some(bg) = self.background_threads.get_mut(&chat_id) {
                        let title = bg.chat.title.clone();
                        match result {
                            Ok(advice) => {
                                if !bg.busy {
                                    bg.chat.messages.push(json!({
                                        "role": "user",
                                        "content": format!("/oracle ({model_label}): {question}")
                                    }));
                                    bg.chat.messages.push(json!({
                                        "role": "assistant",
                                        "content": advice
                                    }));
                                    let _ = self.store.save(&mut bg.chat);
                                } else {
                                    bg.push_notice(
                                        format!("Oracle ({model_label}):\n{advice}"),
                                        false,
                                    );
                                }
                                bg.unread = true;
                                self.set_info_toast(format!("Oracle reply ready in `{title}`."));
                            }
                            Err(e) => {
                                bg.push_notice(format!("Oracle consultation failed: {e}"), true);
                                bg.unread = true;
                                self.set_warn_toast(format!("Oracle failed in `{title}`."));
                            }
                        }
                    }
                    return;
                }
                self.load_persisted_subagents();
                match result {
                    Ok(advice) => {
                        if !self.busy {
                            self.chat.messages.push(json!({
                                "role": "user",
                                "content": format!("/oracle ({model_label}): {question}")
                            }));
                            self.chat.messages.push(json!({
                                "role": "assistant",
                                "content": advice
                            }));
                            let _ = self.store.save(&mut self.chat);
                            self.scroll_to_bottom();
                        } else {
                            self.push_notice(
                                format!("Oracle ({model_label}):\n{advice}"),
                                false,
                            );
                        }
                    }
                    Err(e) => {
                        self.push_notice(format!("Oracle consultation failed: {e}"), true);
                    }
                }
            }
            TuiEvent::CustomAgentFinished {
                chat_id,
                agent_name,
                task,
                result,
            } => {
                if chat_id != self.chat.id {
                    if let Some(bg) = self.background_threads.get_mut(&chat_id) {
                        let title = bg.chat.title.clone();
                        match result {
                            Ok(report) => {
                                if !bg.busy {
                                    bg.chat.messages.push(json!({
                                        "role": "user",
                                        "content": format!("/agent {agent_name}: {task}")
                                    }));
                                    bg.chat.messages.push(json!({
                                        "role": "assistant",
                                        "content": report
                                    }));
                                    let _ = self.store.save(&mut bg.chat);
                                } else {
                                    bg.push_notice(
                                        format!("Agent `{agent_name}`:\n{report}"),
                                        false,
                                    );
                                }
                                bg.unread = true;
                                self.set_info_toast(format!(
                                    "Agent `{agent_name}` finished in `{title}`."
                                ));
                            }
                            Err(e) => {
                                bg.push_notice(format!("Agent `{agent_name}` failed: {e}"), true);
                                bg.unread = true;
                                self.set_warn_toast(format!(
                                    "Agent `{agent_name}` failed in `{title}`."
                                ));
                            }
                        }
                    }
                    return;
                }
                self.load_persisted_subagents();
                match result {
                    Ok(report) => {
                        if !self.busy {
                            self.chat.messages.push(json!({
                                "role": "user",
                                "content": format!("/agent {agent_name}: {task}")
                            }));
                            self.chat.messages.push(json!({
                                "role": "assistant",
                                "content": report
                            }));
                            let _ = self.store.save(&mut self.chat);
                            self.scroll_to_bottom();
                        } else {
                            self.push_notice(format!("Agent `{agent_name}`:\n{report}"), false);
                        }
                    }
                    Err(e) => {
                        self.push_notice(format!("Agent `{agent_name}` failed: {e}"), true);
                    }
                }
            }
            TuiEvent::ClipboardImageLoaded { result } => match result {
                Ok(img) => {
                    if self.pending_images.len() >= entropy::MAX_IMAGES_PER_MESSAGE {
                        self.set_warn_toast(format!(
                            "Maximum {} image attachments per message reached.",
                            entropy::MAX_IMAGES_PER_MESSAGE
                        ));
                    } else {
                        let label = img.name.clone();
                        let detail = img.summary_detail();
                        self.pending_images.push(img);
                        self.set_toast(format!("Attached clipboard image `{label}` ({detail})."));
                    }
                }
                Err(msg) => {
                    self.set_error_toast(msg);
                }
            },
            TuiEvent::DroppedImageLoaded { pasted, image } => match image {
                Some(img) => {
                    if self.pending_images.len() >= entropy::MAX_IMAGES_PER_MESSAGE {
                        self.set_warn_toast(format!(
                            "Maximum {} image attachments per message reached.",
                            entropy::MAX_IMAGES_PER_MESSAGE
                        ));
                    } else {
                        let label = img.name.clone();
                        let detail = img.summary_detail();
                        self.pending_images.push(img);
                        self.push_notice(
                            format!("Attached dropped image `{label}` ({detail})."),
                            false,
                        );
                    }
                }
                None => {
                    self.composer.insert_paste(&pasted);
                    self.on_composer_edited();
                }
            },
            TuiEvent::DeltaAvailable {
                coalescer,
                barrier_gen,
            } => {
                if let Some((turn_id, chat, content, reasoning)) = coalescer.take(barrier_gen) {
                    self.apply_event(TuiEvent::Harness {
                        turn_id,
                        event: HarnessEvent::Delta {
                            chat,
                            content,
                            reasoning,
                        },
                    });
                }
            }
            TuiEvent::ApprovalPending {
                turn_id,
                chat,
                call,
                name,
                arguments,
            } => {
                if chat != self.chat.id {
                    self.apply_background_approval_pending(turn_id, chat, call, name, arguments);
                } else if turn_id == 0 || turn_id == self.active_turn_id {
                    self.exit_transcript_copy_mode();
                    self.pending_approval = Some(PendingApproval::new(
                        chat,
                        call,
                        name,
                        arguments,
                        Vec::new(),
                    ));
                }
            }
            TuiEvent::WorktreesLoaded { seq, worktrees } => {
                if seq == self.workspace_seq
                    && let Some(Overlay::Sessions {
                        worktrees: slot, ..
                    }) = &mut self.overlay
                {
                    *slot = worktrees;
                }
            }
            TuiEvent::StatsLoaded { summary } => {
                if let Some(Overlay::Stats {
                    summary: slot,
                    selected,
                    ..
                }) = &mut self.overlay
                {
                    *slot = summary;
                    *selected = (*selected).min(slot.models.len().saturating_sub(1));
                }
            }
            TuiEvent::ApprovalDiffReady {
                turn_id,
                chat,
                call,
                diff_preview,
            } => {
                if chat != self.chat.id {
                    self.apply_background_approval_diff(turn_id, chat, call, diff_preview);
                } else if (turn_id == 0 || turn_id == self.active_turn_id)
                    && let Some(pending) = self.pending_approval.as_mut()
                    && pending.call == call
                {
                    pending.diff_preview = diff_preview;
                }
            }
            TuiEvent::TurnFinished {
                project_id: turn_project_id,
                chat_id,
                turn_id,
                error,
                checkpoint,
                chat: finished_chat,
            } => {
                if self
                    .commit_split_pending
                    .as_ref()
                    .is_some_and(|p| p.chat_id == chat_id && p.turn_id == turn_id)
                {
                    self.commit_split_verify = self.commit_split_pending.take();
                }
                if turn_project_id == self.project_id
                    && chat_id == self.chat.id
                    && (turn_id == 0 || turn_id == self.active_turn_id)
                {
                    self.busy = false;
                    self.busy_label = None;
                    self.turn_started_at = None;
                    self.step_started_at = None;
                    self.clear_streaming();
                    self.live_tool_outputs.clear();
                    self.live_tool_output_gen = self.live_tool_output_gen.wrapping_add(1);
                    self.tool_started_at.clear();
                    for cmd in self.bash_commands.values_mut() {
                        if cmd.status == BashCommandStatus::Running {
                            cmd.elapsed_ms = cmd.started_at.elapsed().as_millis() as u64;
                            cmd.status = BashCommandStatus::Cancelled;
                            if cmd.exit_summary.is_none() {
                                cmd.exit_summary = Some("stopped".into());
                            }
                        }
                    }
                    if std::mem::take(&mut self.send_now_armed) {
                        let items = std::mem::take(&mut self.queued_turn_items);
                        if let Some(restored) =
                            super::absorb_withdrawn_follow_ups(&mut self.queued_prompt, items)
                        {
                            self.restore_queued_prompt_to_composer(restored);
                            self.push_notice(
                                "Restored withdrawn follow-ups to the composer.",
                                false,
                            );
                        }
                    }
                    self.queued_turn_items.clear();
                    self.pending_approval = None;
                    self.approval_feedback = None;
                    self.pending_question = None;
                    let used_subagent = std::mem::take(&mut self.turn_used_subagent);
                    let mutated = std::mem::take(&mut self.turn_may_have_mutated_files);
                    self.last_turn_may_have_mutated_files = mutated;
                    outcome.accepted_turn_mutated_files = mutated;
                    if let Some(ckpt) = checkpoint {
                        self.checkpoints.push(ckpt);
                        if self.checkpoints.len() > MAX_PERSISTED_CHECKPOINTS {
                            let excess = self.checkpoints.len() - MAX_PERSISTED_CHECKPOINTS;
                            self.checkpoints.drain(..excess);
                        }
                        self.redo_checkpoints.clear();
                        if let Ok(handle) = tokio::runtime::Handle::try_current() {
                            let store = self.store.clone();
                            let project_id = self.project_id.clone();
                            let cid = self.chat.id.clone();
                            let ckpts = self.checkpoints.clone();
                            handle.spawn_blocking(move || {
                                let _ = store.save_checkpoints(&project_id, &cid, &ckpts);
                            });
                        } else {
                            let _ = self.store.save_checkpoints(
                                &self.project_id,
                                &self.chat.id,
                                &self.checkpoints,
                            );
                        }
                    }
                    let reloaded_opt = finished_chat
                        .map(|boxed| *boxed)
                        .or_else(|| self.store.load(&self.project_id, &chat_id).ok());
                    if let Some(mut reloaded) = reloaded_opt {
                        let cost = self
                            .total_session_cost_usd()
                            .unwrap_or(reloaded.session_cost_usd);
                        let need_save = reloaded.session_prompt_tokens
                            != self.session_metrics.prompt_tokens
                            || reloaded.session_completion_tokens
                                != self.session_metrics.completion_tokens
                            || (reloaded.session_cost_usd - cost).abs() > f64::EPSILON;
                        reloaded.session_prompt_tokens = self.session_metrics.prompt_tokens;
                        reloaded.session_completion_tokens = self.session_metrics.completion_tokens;
                        reloaded.session_cost_usd = cost;
                        if need_save {
                            let project_id = reloaded.project.clone();
                            let chat_id_for_save = reloaded.id.clone();
                            let prompt_tokens = reloaded.session_prompt_tokens;
                            let completion_tokens = reloaded.session_completion_tokens;
                            let cost_usd = reloaded.session_cost_usd;
                            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                                let store = self.store.clone();
                                handle.spawn_blocking(move || {
                                    let _ = store.update_session_metrics(
                                        &project_id,
                                        &chat_id_for_save,
                                        prompt_tokens,
                                        completion_tokens,
                                        cost_usd,
                                    );
                                });
                            } else {
                                let _ = self.store.update_session_metrics(
                                    &project_id,
                                    &chat_id_for_save,
                                    prompt_tokens,
                                    completion_tokens,
                                    cost_usd,
                                );
                            }
                        }
                        let prev = std::mem::replace(&mut self.chat, reloaded);
                        self.transcript_cache
                            .borrow_mut()
                            .sync_after_reload(&prev.messages, &self.chat.messages);
                    }
                    if used_subagent {
                        self.load_persisted_subagents();
                    }
                    self.last_turn_failed = error.is_some();
                    if let Some(err) = error {
                        self.push_notice(err, true);
                    }
                } else {
                    if let Some(mutated) = self.apply_background_turn_finished(
                        &turn_project_id,
                        &chat_id,
                        turn_id,
                        error,
                        checkpoint.clone(),
                        finished_chat,
                    ) {
                        outcome.accepted_turn_mutated_files = mutated;
                        return;
                    }
                    let deleted = self.sessions.is_deleted(&chat_id);
                    if let Some(ckpt) = checkpoint
                        && !deleted
                    {
                        // User switched away from `chat_id` (or switched workspaces via `/cd`)
                        // while its turn was finishing; persist its checkpoint against the
                        // originating project + chat off the UI thread so disk I/O never stalls drawing.
                        let persist_ckpts = |store: &entropy::ChatStore, proj: &str, cid: &str, ckpt: entropy::TurnCheckpoint| {
                            let mut existing = store.load_checkpoints(proj, cid);
                            existing.push(ckpt);
                            if existing.len() > MAX_PERSISTED_CHECKPOINTS {
                                let excess = existing.len() - MAX_PERSISTED_CHECKPOINTS;
                                existing.drain(..excess);
                            }
                            let _ = store.save_checkpoints(proj, cid, &existing);
                        };
                        let same_chat_idle = turn_project_id == self.project_id
                            && chat_id == self.chat.id
                            && !self.busy;
                        if !same_chat_idle
                            && let Ok(handle) = tokio::runtime::Handle::try_current()
                        {
                            let store = self.store.clone();
                            let proj = turn_project_id.clone();
                            let cid = chat_id.clone();
                            handle.spawn_blocking(move || {
                                persist_ckpts(&store, &proj, &cid, ckpt);
                            });
                        } else {
                            persist_ckpts(&self.store, &turn_project_id, &chat_id, ckpt);
                        }
                    }
                    // If the user switched away and immediately back to this same chat before the
                    // stopping turn finished, reload persisted chat + checkpoints once idle so the
                    // next turn doesn't overwrite disk with a stale in-memory snapshot.
                    if turn_project_id == self.project_id
                        && chat_id == self.chat.id
                        && !self.busy
                        && !deleted
                    {
                        if let Ok(reloaded) = self.store.load(&turn_project_id, &chat_id) {
                            self.chat = reloaded;
                            self.transcript_selection = None;
                            self.invalidate_transcript_cache();
                        }
                        self.checkpoints =
                            self.store.load_checkpoints(&turn_project_id, &chat_id);
                        self.load_persisted_subagents();
                    }
                }
            }
        }
    }

    pub fn answer_approval(&mut self, allow: bool, auto_allow_rest: bool) {
        if let Some(pending) = self.pending_approval.take() {
            let is_retry = pending.is_sandbox_retry();
            let effective_auto = auto_allow_rest && !is_retry;
            let tracked_id = pending
                .call
                .strip_suffix(":unsandboxed")
                .unwrap_or(&pending.call);
            if allow && let Some(cmd) = self.bash_commands.get_mut(tracked_id) {
                cmd.started_at = Instant::now();
                if is_retry {
                    cmd.output.clear();
                    cmd.exit_summary = None;
                    cmd.status = BashCommandStatus::Running;
                }
            }
            let applied = self.sessions.answer_checked_with_overrides(
                &pending.chat,
                &pending.call,
                allow,
                None,
                None,
                allow && effective_auto,
            );
            if applied && allow && effective_auto {
                self.push_notice(
                    "Auto-allowing remaining tool calls for this session (destructive safety rules remain active; `/approvals reset` to restore).",
                    false,
                );
            }
        }
    }

    /// Approves the pending call AND grants a session-scoped prefix/tool override (`[p]`).
    /// No-ops (preserving the pending prompt) when no safe prefix/tool scope is available.
    pub fn answer_approval_allow_prefix(&mut self) {
        let Some(target) = self.pending_approval.as_ref().and_then(PendingApproval::suggested_prefix) else {
            return;
        };
        if let Some(pending) = self.pending_approval.take() {
            if let Some(cmd) = self.bash_commands.get_mut(&pending.call) {
                cmd.started_at = Instant::now();
            }
            let (allow_prefix, allow_tool, notice) = if pending.name == "bash" {
                (
                    Some(target.clone()),
                    None,
                    format!("Allowed `{target} …` for this session (`/approvals reset` to clear)."),
                )
            } else {
                (
                    None,
                    Some(target.clone()),
                    format!("Allowed tool `{target}` for this session (`/approvals reset` to clear)."),
                )
            };
            if self.sessions.answer_checked_with_overrides(
                &pending.chat,
                &pending.call,
                true,
                allow_prefix,
                allow_tool,
                false,
            ) {
                self.push_notice(notice, false);
            }
        }
    }

    /// Approves the pending call, grants a session-scoped prefix override, AND persists the bash
    /// command prefix to `[permissions].allow_commands` in `~/.config/entropy/config.toml` (`[P]`).
    pub fn answer_approval_allow_prefix_persist(&mut self) {
        let Some(target) = self.pending_approval.as_ref().and_then(PendingApproval::suggested_prefix) else {
            return;
        };
        if self.pending_approval.as_ref().is_some_and(|p| p.name != "bash") {
            self.answer_approval_allow_prefix();
            return;
        }
        let Some(pending) = self.pending_approval.take() else {
            return;
        };
        if let Some(cmd) = self.bash_commands.get_mut(&pending.call) {
            cmd.started_at = Instant::now();
        }
        if !self
            .config
            .permissions
            .allow_commands
            .iter()
            .any(|p| p == &target)
        {
            self.config.permissions.allow_commands.push(target.clone());
        }
        let persist_note = if cfg!(test) {
            "active for session".into()
        } else {
            match entropy::EntropyConfig::global_path() {
                Some(path) => {
                    let target_for_save = target.clone();
                    match super::mutate_global_config_file(&path, |to_save| {
                        if !to_save
                            .permissions
                            .allow_commands
                            .iter()
                            .any(|p| p == &target_for_save)
                        {
                            to_save.permissions.allow_commands.push(target_for_save);
                        }
                    }) {
                        Ok(()) => format!("saved to {}", path.display()),
                        Err(e) => format!("active for session, but couldn't save config: {e}"),
                    }
                }
                None => "active for session (couldn't resolve config path)".into(),
            }
        };
        if self.sessions.answer_checked_with_overrides(
            &pending.chat,
            &pending.call,
            true,
            Some(target.clone()),
            None,
            false,
        ) {
            self.push_notice(
                format!("Always allowing `{target} …` ({persist_note})."),
                false,
            );
        }
    }

    /// Opens the full untruncated command/diff viewer (`Overlay::Diff`) for the active pending approval (`[v]`).
    pub fn open_approval_full_view(&mut self) {
        let Some(pending) = self.pending_approval.as_ref() else {
            return;
        };
        let path_rules = self.config.permissions.path_boundary_rules();
        let (title, lines) = super::compute_approval_full_preview_with_rules(
            &self.workspace_root,
            &pending.name,
            &pending.arguments,
            Some(&path_rules),
        );
        self.open_diff_overlay(title, lines, false, None);
    }

    /// Enters inline denial-feedback mode (`[f]`) without denying the tool call yet so the
    /// model does not race ahead before the user finishes typing their reason.
    pub fn start_approval_feedback(&mut self) {
        if self.pending_approval.is_some() {
            self.approval_feedback = Some(String::new());
        }
    }

    /// Submits inline denial feedback: denies the pending tool call and immediately queues the
    /// user's guidance as a mid-turn steer so the model sees why it was declined.
    pub fn submit_approval_feedback(&mut self) {
        let Some(reason) = self.approval_feedback.take() else {
            return;
        };
        let trimmed = reason.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        // Queue the steering message BEFORE sending the denial so `steer_rx` already holds the
        // user's guidance the instant the engine resumes from the declined tool call.
        let msg = entropy::build_user_message(&trimmed, &[], None);
        if self.sessions.steer(&self.chat.id, msg) {
            let preview = truncate_inline(&trimmed, 70);
            let insert_at = self
                .queued_turn_items
                .iter()
                .position(|item| !item.is_steer)
                .unwrap_or(self.queued_turn_items.len());
            self.queued_turn_items
                .insert(insert_at, QueuedTurnItem::steer(preview));
        }
        self.answer_approval(false, false);
        self.set_toast("Denied tool call with guidance.");
    }

    /// Cancels inline denial-feedback entry and returns to the pending approval bar.
    pub fn cancel_approval_feedback(&mut self) {
        self.approval_feedback = None;
    }

    /// Rolls incremental sub-agent token usage and cloud USD cost into the main session totals.
    pub fn record_subagent_usage(&mut self, id: &str, usage: entropy::TokenUsage) {
        let Some(sub) = self.active_subagents.get_mut(id) else {
            return;
        };
        let prev = sub.last_usage;
        let dp = usage.prompt_tokens.saturating_sub(prev.prompt_tokens);
        let dc = usage.completion_tokens.saturating_sub(prev.completion_tokens);
        let dt = usage.total_tokens.saturating_sub(prev.total_tokens);
        let dcached = usage.cached_tokens.saturating_sub(prev.cached_tokens);
        let dcw = usage
            .cache_write_tokens
            .saturating_sub(prev.cache_write_tokens);
        sub.last_usage = usage;
        sub.tokens = usage.total_tokens;

        if dp == 0 && dc == 0 && dt == 0 {
            return;
        }
        self.subagent_usage.prompt_tokens = self.subagent_usage.prompt_tokens.saturating_add(dp);
        self.subagent_usage.completion_tokens =
            self.subagent_usage.completion_tokens.saturating_add(dc);
        self.subagent_usage.total_tokens = self.subagent_usage.total_tokens.saturating_add(dt);
        self.subagent_usage.cached_tokens =
            self.subagent_usage.cached_tokens.saturating_add(dcached);
        self.subagent_usage.cache_write_tokens = self
            .subagent_usage
            .cache_write_tokens
            .saturating_add(dcw);

        let parent_ep = self.connection.endpoint();
        // `/review` sub-agents run on the parent endpoint even when `[subagent]` routes elsewhere.
        let sub_ep = if !sub.model.is_empty() && sub.model == parent_ep.model {
            parent_ep
        } else {
            self.config
                .resolve_subagent_endpoint(&parent_ep)
                .unwrap_or(parent_ep)
        };
        if let Some(delta_usd) = entropy::estimate_cost_usd(
            &sub_ep.model,
            &sub_ep.completions_url,
            dp,
            dc,
            dcached,
            dcw,
        ) {
            self.subagent_cost_usd = Some(self.subagent_cost_usd.unwrap_or(0.0) + delta_usd);
        }
    }

    pub fn steer_running_turn_with_images(
        &mut self,
        text: &str,
        images: &[entropy::ImageAttachment],
    ) -> bool {
        if text.trim().is_empty() && images.is_empty() {
            return false;
        }
        let msg = entropy::build_user_message(text, images, None);
        if self.sessions.steer(&self.chat.id, msg) {
            let preview = if text.trim().is_empty() {
                format!("[{} image(s)]", images.len())
            } else if images.is_empty() {
                truncate_inline(text, 70)
            } else {
                format!("{} (+{} image(s))", truncate_inline(text, 56), images.len())
            };
            // Insert steers ahead of pending follow-ups to match engine dispatch priority.
            let insert_at = self
                .queued_turn_items
                .iter()
                .position(|item| !item.is_steer)
                .unwrap_or(self.queued_turn_items.len());
            self.queued_turn_items.insert(insert_at, QueuedTurnItem::steer(preview.clone()));
            self.set_info_toast(format!("Steer queued: {preview}"));
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub fn queue_follow_up(&mut self, text: &str) -> bool {
        self.queue_follow_up_with_images(text, &[])
    }

    pub fn queue_follow_up_with_images(
        &mut self,
        text: &str,
        images: &[entropy::ImageAttachment],
    ) -> bool {
        if text.trim().is_empty() && images.is_empty() {
            return false;
        }
        // External CLI harness drivers (Claude Code / Codex / ACP) do not chain in-turn
        // `follow_up_rx` messages; queue them in `self.queued_prompt` instead so `flush_queued_work`
        // automatically launches the follow-up turn as soon as the current turn completes.
        if self.connection.is_external_harness() {
            if !self.busy {
                return false;
            }
            if let Some(existing) = self.queued_prompt.as_mut() {
                if !text.trim().is_empty() {
                    if !existing.text.trim().is_empty() {
                        existing.text.push('\n');
                    }
                    existing.text.push_str(text);
                }
                existing.images.extend(images.iter().cloned());
            } else {
                self.queued_prompt = Some(super::QueuedPrompt {
                    text: text.to_string(),
                    images: images.to_vec(),
                });
            }
            let preview = if text.trim().is_empty() {
                format!("[{} image(s)]", images.len())
            } else if images.is_empty() {
                truncate_inline(text, 64)
            } else {
                format!("{} (+{} image(s))", truncate_inline(text, 50), images.len())
            };
            self.set_info_toast(format!("Follow-up queued (after turn): {preview}"));
            return true;
        }
        let msg = entropy::build_user_message(text, images, None);
        if self.sessions.follow_up(&self.chat.id, msg) {
            let preview = if text.trim().is_empty() {
                format!("[{} image(s)]", images.len())
            } else if images.is_empty() {
                truncate_inline(text, 64)
            } else {
                format!("{} (+{} image(s))", truncate_inline(text, 50), images.len())
            };
            self.queued_turn_items.push(QueuedTurnItem::follow_up(
                preview.clone(),
                super::QueuedPrompt {
                    text: text.to_string(),
                    images: images.to_vec(),
                },
            ));
            self.set_info_toast(format!("Follow-up queued: {preview}"));
            true
        } else {
            false
        }
    }

    /// "Send now" (`Ctrl+Enter` / `Ctrl+X`): stops the running turn through the same path as `Esc`
    /// (checkpoint/undo semantics unchanged) and queues every pending follow-up plus the current
    /// composer draft as ONE message that `flush_queued_work` sends once the turn has ended.
    /// Returns `false` when idle so the caller can fall back to a normal submit.
    pub fn send_now(&mut self) -> bool {
        if !self.busy {
            return false;
        }
        let draft_text = self.composer.expanded_text().trim().to_string();
        let follow_ups = self
            .queued_turn_items
            .iter()
            .filter(|item| item.follow_up.is_some())
            .count();
        if draft_text.is_empty()
            && self.pending_images.is_empty()
            && self.queued_prompt.is_none()
            && follow_ups == 0
        {
            self.set_info_toast("Nothing to send — type a message first (Esc stops the turn).");
            return true;
        }
        if !draft_text.is_empty() {
            let _ = self.composer.take_and_record();
            self.on_composer_edited();
        }
        let draft = super::QueuedPrompt {
            text: draft_text,
            images: std::mem::take(&mut self.pending_images),
        };
        // Kept even when empty (only follow-ups to send): `Some` marks the send-now as pending so
        // `absorb_withdrawn_follow_ups` merges the withdrawn follow-ups instead of restoring them.
        // An empty result is dropped there and in `flush_queued_prompt`.
        self.queued_prompt = Some(
            super::merge_queued_prompts(
                self.queued_prompt
                    .take()
                    .into_iter()
                    .chain(std::iter::once(draft)),
            )
            .unwrap_or(super::QueuedPrompt {
                text: String::new(),
                images: Vec::new(),
            }),
        );
        // Withdraw queued follow-ups from the engine so they are not appended on stop; they are
        // merged back into `queued_prompt` when `TurnFinished` arrives (events are FIFO, so any
        // follow-up the engine consumed first has already left `queued_turn_items`).
        self.sessions.discard_queued_follow_ups(&self.chat.id);
        self.send_now_armed = true;
        let dropped_compact = self.queued_compact.take().is_some();
        self.sessions.stop(&self.chat.id);
        let mut extra = match follow_ups {
            0 => String::new(),
            1 => " (merged with 1 queued follow-up)".into(),
            n => format!(" (merged with {n} queued follow-ups)"),
        };
        if dropped_compact {
            extra.push_str("; the queued /compact was cancelled");
        }
        self.push_notice(
            format!("Stopping current turn — sending your message{extra} as soon as it ends…"),
            false,
        );
        true
    }

    /// Prepends `queued` to the composer draft (and its images to the pending attachments).
    pub(crate) fn restore_queued_prompt_to_composer(&mut self, queued: super::QueuedPrompt) {
        if !queued.text.is_empty() {
            if self.composer.text.is_empty() {
                self.composer.insert_str(&queued.text);
            } else {
                let existing = self.composer.expanded_text();
                self.composer.clear();
                self.composer
                    .insert_str(&format!("{}\n\n{existing}", queued.text));
            }
            self.on_composer_edited();
        }
        if !queued.images.is_empty() {
            let mut merged = queued.images;
            merged.append(&mut self.pending_images);
            self.pending_images = merged;
        }
    }
}
