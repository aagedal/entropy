//! ACP slash command handlers, available command announcements, and prompt block parsing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::Context;
use base64::Engine as _;
use entropy::{
    ContextBudget, ImageAttachment, Skill, SubagentBudget, SubagentPersistence, WorkspaceFolder,
    compact_chat_with_config, context,
    discard_worktree_patch, git, list_worktree_patches,
};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

use crate::stdio_writer::AsyncFrameWriter;

use super::{
    AcpConfig, AcpSession, ActivePrompt, InternalEvent, JSONRPC_INTERNAL_ERROR,
    JSONRPC_INVALID_PARAMS, PendingClientRequests, apply_session_mode, emit_config_options_update,
    emit_session_update, emit_text_chunk, next_acp_prompt_seq, spawn_acp_turn, write_rpc_error,
    write_rpc_result,
};

pub(super) async fn emit_available_commands(
    writer: &AsyncFrameWriter,
    session_id: &str,
    skills: &[Skill],
) {
    let mut commands = vec![
        json!({ "name": "review", "description": "Run isolated read-only code review on git diff ([staged|base] [focus])" }),
        json!({ "name": "doctor", "description": "Audit prompt, memory, secrets, path boundaries, and verification setup" }),
        json!({ "name": "btw", "description": "Ask a quick tool-free side question without polluting chat history (<question>)" }),
        json!({ "name": "clear", "description": "Reset model context in-thread while keeping scrollback history" }),
        json!({ "name": "compact", "description": "Compact earlier turns into a summary checkpoint ([focus])" }),
        json!({ "name": "init", "description": "Generate or improve AGENTS.md for this workspace ([focus])" }),
        json!({ "name": "context", "description": "Inspect estimated context window usage and budget breakdown" }),
        json!({ "name": "undo", "description": "Restore file edits from the latest turn checkpoint" }),
        json!({ "name": "redo", "description": "Re-apply the most recently undone turn checkpoint" }),
        json!({ "name": "continue", "description": "Resume an interrupted turn with crash-safe tool reconciliation" }),
        json!({ "name": "patches", "description": "List saved worktree sub-agent patches for this session" }),
        json!({ "name": "apply-patch", "description": "Apply a saved worktree patch ([id|path] [--3way])" }),
        json!({ "name": "discard-patch", "description": "Delete a saved worktree patch ([id|path])" }),
        json!({ "name": "plan", "description": "Switch to read-only Plan mode" }),
        json!({ "name": "build", "description": "Switch to full Build mode" }),
    ];
    for skill in skills {
        let already_exists = commands
            .iter()
            .any(|c| c["name"].as_str() == Some(skill.name.as_str()));
        if !already_exists {
            let desc = if skill.description.trim().is_empty() {
                format!("Run skill `{}`", skill.name)
            } else {
                skill.description.clone()
            };
            commands.push(json!({
                "name": skill.name,
                "description": desc
            }));
        }
    }
    emit_session_update(
        writer,
        session_id,
        json!({
            "sessionUpdate": "available_commands_update",
            "availableCommands": commands
        }),
    )
    .await;
}

/// Error returned when `/init` is used while file edits are off.
pub(super) const ACP_INIT_EDITS_DISABLED: &str =
    "`/init` writes AGENTS.md and is disabled when file edits are off (`--no-edits` or `plan` mode)";

/// Expands `/init [focus]` into the focused `AGENTS.md` generation prompt (a normal agent turn).
///
/// Returns `None` when `trimmed` is not `/init`, and `Some(Err(_))` when it is but file edits are
/// off (`edits_allowed == false`: plan mode or `--no-edits`). The refusal lives here as well as in
/// [`try_handle_acp_slash_command`] because that handler is skipped for prompts with images.
pub(super) fn expand_acp_init_prompt(
    trimmed: &str,
    cwd: &std::path::Path,
    edits_allowed: bool,
) -> Option<Result<String, &'static str>> {
    let without = trimmed.strip_prefix('/')?;
    let (cmd, rest) = match without.split_once(char::is_whitespace) {
        Some((c, r)) => (c.trim(), r.trim()),
        None => (without.trim(), ""),
    };
    if !cmd.eq_ignore_ascii_case("init") {
        return None;
    }
    if !edits_allowed {
        return Some(Err(ACP_INIT_EDITS_DISABLED));
    }
    let existing = entropy::workflows::existing_instruction_files(cwd);
    Some(Ok(entropy::workflows::init_agents_md_prompt(
        &existing,
        (!rest.is_empty()).then_some(rest),
    )))
}

/// Expands a `/skill_name [args]` invocation into its full prompt if `trimmed` matches a
/// discovered `SKILL.md` skill.
pub(super) fn expand_acp_skill_prompt(trimmed: &str, skills: &[Skill]) -> Option<String> {
    let without = trimmed.strip_prefix('/')?;
    let (cmd, rest) = match without.split_once(char::is_whitespace) {
        Some((c, r)) => (c.trim(), r.trim()),
        None => (without.trim(), ""),
    };
    let slug = entropy::skills::slugify(cmd);
    let skill = skills
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(cmd) || s.name == slug)?;
    let mut expanded = format!(
        "<skill name=\"{}\" path=\"{}\">\n{}\n</skill>",
        skill.name,
        skill.path.display(),
        skill.instructions.trim()
    );
    if !rest.is_empty() {
        expanded.push_str("\n\n");
        expanded.push_str(rest);
    }
    Some(expanded)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn try_handle_acp_slash_command(
    sess: &mut AcpSession,
    session_id: &str,
    req_id: Value,
    trimmed: &str,
    cfg: &AcpConfig,
    writer: &AsyncFrameWriter,
    pending_client_reqs: &PendingClientRequests,
    next_client_req_id: &Arc<AtomicU64>,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) -> bool {
    let Some(without) = trimmed.strip_prefix('/') else {
        return false;
    };
    let (cmd, rest) = match without.split_once(char::is_whitespace) {
        Some((c, r)) => (c.trim(), r.trim()),
        None => (without.trim(), ""),
    };
    let cmd_lower = cmd.to_ascii_lowercase();
    match cmd_lower.as_str() {
        "doctor" | "audit" => {
            let project_name = sess
                .cwd
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("workspace")
                .to_string();
            let cwd_for_audit = sess.cwd.clone();
            let ws_trusted = sess.workspace_trusted;
            let ctx_window = sess.connection.context_window;
            let cfg_clone = sess.config.clone();
            let writer_clone = writer.clone();
            let sid = session_id.to_string();
            let prompt_seq = next_acp_prompt_seq();
            let cancelled = Arc::new(AtomicBool::new(false));
            let (cancel_tx, mut cancel_rx) = watch::channel(false);
            sess.active_prompt = Some(ActivePrompt {
                seq: prompt_seq,
                cancelled: cancelled.clone(),
                cancel_tx,
            });
            let internal_tx = internal_tx.clone();
            // Spawn with an ActivePrompt guard so `/doctor` never stalls stdin for other sessions
            // while remaining cancellable and keeping `run_acp_io` alive until completion.
            tokio::spawn(async move {
                struct DoctorPanicGuard {
                    internal_tx: mpsc::UnboundedSender<InternalEvent>,
                    sid: String,
                    prompt_seq: u64,
                    req_id: Option<Value>,
                }
                impl Drop for DoctorPanicGuard {
                    fn drop(&mut self) {
                        if let Some(req_id) = self.req_id.take() {
                            let _ = self.internal_tx.send(InternalEvent::PromptFinished {
                                session_id: self.sid.clone(),
                                prompt_seq: self.prompt_seq,
                                request_id: req_id,
                                stop_reason: "end_turn",
                                error: Some(
                                    "internal error: `/doctor` task terminated unexpectedly".into(),
                                ),
                                updated_chat: None,
                            });
                        }
                    }
                }
                let mut panic_guard = DoctorPanicGuard {
                    internal_tx: internal_tx.clone(),
                    sid: sid.clone(),
                    prompt_seq,
                    req_id: Some(req_id.clone()),
                };
                let audit_task = tokio::task::spawn_blocking(move || {
                    let trust = if ws_trusted {
                        entropy::WorkspaceTrustStatus::Trusted {
                            config_path: entropy::EntropyConfig::project_path(&cwd_for_audit),
                            config_sha256: entropy::WORKSPACE_GENERAL_TRUST_DIGEST.to_string(),
                        }
                    } else {
                        entropy::EntropyConfig::load_with_trust(
                            Some(&cwd_for_audit),
                            entropy::WorkspaceTrustStore::default_path().as_deref(),
                            false,
                        )
                        .trust
                    };
                    entropy::audit_workspace(
                        project_name,
                        &cwd_for_audit,
                        ctx_window,
                        &cfg_clone,
                        &trust,
                    )
                    .to_markdown()
                });
                let res = tokio::select! {
                    r = audit_task => Some(r),
                    _ = async {
                        while !*cancel_rx.borrow() {
                            if cancel_rx.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                    } => None,
                };
                let stop_reason = match res {
                    None => "cancelled",
                    Some(_) if cancelled.load(Ordering::SeqCst) => "cancelled",
                    Some(Ok(markdown)) => {
                        emit_text_chunk(&writer_clone, &sid, "agent_message_chunk", &markdown)
                            .await;
                        "end_turn"
                    }
                    Some(Err(e)) => {
                        emit_text_chunk(
                            &writer_clone,
                            &sid,
                            "agent_message_chunk",
                            &format!("`/doctor` failed: {e}"),
                        )
                        .await;
                        "end_turn"
                    }
                };
                panic_guard.req_id = None;
                let _ = internal_tx.send(InternalEvent::PromptFinished {
                    session_id: sid,
                    prompt_seq,
                    request_id: req_id,
                    stop_reason,
                    error: None,
                    updated_chat: None,
                });
            });
            true
        }
        "btw" | "side" => {
            let question = rest.trim();
            if question.is_empty() {
                emit_text_chunk(
                    writer,
                    session_id,
                    "agent_message_chunk",
                    "Usage: `/btw <question>` — ask a quick tool-free side question without mutating chat history.",
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            }
            if !sess.connection.has_native_endpoint() || sess.connection.missing_required_key() {
                emit_text_chunk(
                    writer,
                    session_id,
                    "agent_message_chunk",
                    "No model connection is ready yet for `/btw`.",
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            }
            if sess.spend.is_exhausted() {
                let text = sess.spend.halt_message();
                emit_text_chunk(writer, session_id, "agent_message_chunk", &text).await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            }
            let prompt_seq = next_acp_prompt_seq();
            let cancelled = Arc::new(AtomicBool::new(false));
            let (cancel_tx, mut cancel_rx) = watch::channel(false);
            sess.active_prompt = Some(ActivePrompt {
                seq: prompt_seq,
                cancelled: cancelled.clone(),
                cancel_tx,
            });
            let endpoint = sess.connection.endpoint_for_config(&sess.config);
            let masker = crate::build_secret_masker(&sess.config, &endpoint);
            let spend = sess.spend.clone();
            let chat_snapshot = sess.chat.clone();
            let writer_side = writer.clone();
            let sid = session_id.to_string();
            let q = question.to_string();
            let internal_tx = internal_tx.clone();
            tokio::spawn(async move {
                struct SideChatPanicGuard {
                    internal_tx: mpsc::UnboundedSender<InternalEvent>,
                    sid: String,
                    prompt_seq: u64,
                    req_id: Option<Value>,
                }
                impl Drop for SideChatPanicGuard {
                    fn drop(&mut self) {
                        if let Some(req_id) = self.req_id.take() {
                            let _ = self.internal_tx.send(InternalEvent::PromptFinished {
                                session_id: self.sid.clone(),
                                prompt_seq: self.prompt_seq,
                                request_id: req_id,
                                stop_reason: "end_turn",
                                error: Some(
                                    "internal error: `/btw` task terminated unexpectedly".into(),
                                ),
                                updated_chat: None,
                            });
                        }
                    }
                }
                let mut panic_guard = SideChatPanicGuard {
                    internal_tx: internal_tx.clone(),
                    sid: sid.clone(),
                    prompt_seq,
                    req_id: Some(req_id.clone()),
                };
                let res = tokio::select! {
                    r = entropy::side_chat_reply_with_usage(&endpoint, &chat_snapshot, &[], &q, Some(&masker)) => Some(r.map(|(answer, usage)| {
                        spend.record_usage(&endpoint.model, &endpoint.completions_url, Some(usage));
                        answer
                    })),
                    _ = async {
                        while !*cancel_rx.borrow() {
                            if cancel_rx.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                    } => None,
                };
                let (stop_reason, error) = match res {
                    None => ("cancelled", None),
                    Some(_) if cancelled.load(Ordering::SeqCst) => ("cancelled", None),
                    Some(Ok(answer)) => {
                        emit_text_chunk(&writer_side, &sid, "agent_message_chunk", &answer).await;
                        ("end_turn", None)
                    }
                    Some(Err(e)) => ("end_turn", Some(format!("/btw failed: {e:#}"))),
                };
                let req_id = panic_guard.req_id.take().unwrap_or(req_id);
                let _ = internal_tx.send(InternalEvent::PromptFinished {
                    session_id: sid,
                    prompt_seq,
                    request_id: req_id,
                    stop_reason,
                    error,
                    updated_chat: None,
                });
            });
            true
        }
        "clear" => {
            sess.chat.clear_context();
            sess.sessions.clear_file_tracker_for_chat(&sess.chat.id);
            let _ = cfg.store.save(&mut sess.chat);
            emit_text_chunk(
                writer,
                session_id,
                "agent_message_chunk",
                "Model context cleared in-thread (scrollback history preserved).",
            )
            .await;
            write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
            true
        }
        "plan" | "build" => {
            if !apply_session_mode(sess, &cmd_lower) {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    &format!("mode `{cmd_lower}` is disabled by CLI restrictions"),
                )
                .await;
                return true;
            }
            super::refresh_acp_mcp(sess, internal_tx);
            emit_session_update(
                writer,
                session_id,
                json!({
                    "sessionUpdate": "current_mode_update",
                    "currentModeId": sess.mode
                }),
            )
            .await;
            emit_config_options_update(writer, session_id, sess).await;
            emit_text_chunk(
                writer,
                session_id,
                "agent_message_chunk",
                &format!("Switched mode to `{}`.", sess.mode),
            )
            .await;
            write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
            true
        }
        "init" => {
            if sess.mode == "plan" || !sess.capabilities.edits {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    ACP_INIT_EDITS_DISABLED,
                )
                .await;
                return true;
            }
            // Expanded into a normal agent turn by `expand_acp_init_prompt`.
            false
        }
        "context" | "ctx" => {
            let report = format_acp_context_breakdown(sess);
            emit_text_chunk(writer, session_id, "agent_message_chunk", &report).await;
            write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
            true
        }
        "undo" => {
            if !sess.capabilities.edits {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "`/undo` is disabled when file edits are off (`--no-edits` or `plan` mode)",
                )
                .await;
                return true;
            }
            let mut checkpoints = cfg.store.load_checkpoints(&sess.project_id, &sess.chat.id);
            let Some(ckpt) = checkpoints.pop() else {
                emit_text_chunk(
                    writer,
                    session_id,
                    "agent_message_chunk",
                    "No turn checkpoints available to undo in this session.",
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            };
            match ckpt.restore_with_redo_in(std::slice::from_ref(&sess.cwd)) {
                Ok((report, redo)) => {
                    sess.redo_checkpoints.push(redo);
                    let _ = cfg
                        .store
                        .save_checkpoints(&sess.project_id, &sess.chat.id, &checkpoints);
                    let msg = format!(
                        "Undid turn checkpoint `{}`: restored {} file(s), removed {} new file(s) ({} checkpoint(s) remaining; run `/redo` to re-apply).",
                        ckpt.label,
                        report.restored.len(),
                        report.removed.len(),
                        checkpoints.len()
                    );
                    emit_text_chunk(writer, session_id, "agent_message_chunk", &msg).await;
                    write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                }
                Err(e) => {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INTERNAL_ERROR,
                        &format!("undo failed: {e:#}"),
                    )
                    .await;
                }
            }
            true
        }
        "redo" => {
            if !sess.capabilities.edits {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "`/redo` is disabled when file edits are off (`--no-edits` or `plan` mode)",
                )
                .await;
                return true;
            }
            let Some(redo) = sess.redo_checkpoints.pop() else {
                emit_text_chunk(
                    writer,
                    session_id,
                    "agent_message_chunk",
                    "No undone turn checkpoints available to redo in this session.",
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            };
            match redo.restore_with_redo_in(std::slice::from_ref(&sess.cwd)) {
                Ok((report, undo)) => {
                    let mut checkpoints = cfg.store.load_checkpoints(&sess.project_id, &sess.chat.id);
                    checkpoints.push(undo);
                    if checkpoints.len() > crate::state::MAX_PERSISTED_CHECKPOINTS {
                        let excess = checkpoints.len() - crate::state::MAX_PERSISTED_CHECKPOINTS;
                        checkpoints.drain(..excess);
                    }
                    let _ = cfg
                        .store
                        .save_checkpoints(&sess.project_id, &sess.chat.id, &checkpoints);
                    let msg = format!(
                        "Redid turn checkpoint `{}`: restored {} file(s), removed {} file(s) ({} checkpoint(s) saved).",
                        redo.label,
                        report.restored.len(),
                        report.removed.len(),
                        checkpoints.len()
                    );
                    emit_text_chunk(writer, session_id, "agent_message_chunk", &msg).await;
                    write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                }
                Err(e) => {
                    sess.redo_checkpoints.push(redo);
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INTERNAL_ERROR,
                        &format!("redo failed: {e:#}"),
                    )
                    .await;
                }
            }
            true
        }
        "continue" => {
            if sess.chat.messages.is_empty() {
                emit_text_chunk(
                    writer,
                    session_id,
                    "agent_message_chunk",
                    "Nothing to continue yet in this session.",
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            }
            if !sess.connection.is_ready() {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INTERNAL_ERROR,
                    "No model configured.",
                )
                .await;
                return true;
            }
            let turn_index = sess.chat.messages.len();
            let _ = spawn_acp_turn(
                sess,
                session_id,
                req_id,
                turn_index,
                "Resumed turn",
                cfg,
                writer,
                pending_client_reqs,
                next_client_req_id,
                internal_tx,
            )
            .await;
            true
        }
        "compact" => {
            if !sess.connection.has_native_endpoint() {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INTERNAL_ERROR,
                    "No model configured.",
                )
                .await;
                return true;
            }
            let prompt_seq = next_acp_prompt_seq();
            let cancelled = Arc::new(AtomicBool::new(false));
            let (cancel_tx, mut cancel_rx) = watch::channel(false);
            sess.active_prompt = Some(ActivePrompt {
                seq: prompt_seq,
                cancelled: cancelled.clone(),
                cancel_tx,
            });
            let mut chat_clone = sess.chat.clone();
            let endpoint = sess.connection.endpoint();
            let compaction_cfg = sess.connection.effective_compaction(&sess.config);
            let store = cfg.store.clone();
            let focus = (!rest.is_empty()).then(|| rest.to_string());
            let sid = session_id.to_string();
            let writer = writer.clone();
            let internal_tx = internal_tx.clone();
            let file_tracker = sess.sessions.file_tracker_for_chat(&sess.chat.id);
            tokio::spawn(async move {
                struct CompactPanicGuard {
                    internal_tx: mpsc::UnboundedSender<InternalEvent>,
                    sid: String,
                    prompt_seq: u64,
                    req_id: Option<Value>,
                }
                impl Drop for CompactPanicGuard {
                    fn drop(&mut self) {
                        if let Some(req_id) = self.req_id.take() {
                            let _ = self.internal_tx.send(InternalEvent::PromptFinished {
                                session_id: self.sid.clone(),
                                prompt_seq: self.prompt_seq,
                                request_id: req_id,
                                stop_reason: "end_turn",
                                error: Some("internal error: compaction task terminated unexpectedly".into()),
                                updated_chat: None,
                            });
                        }
                    }
                }
                let mut panic_guard = CompactPanicGuard {
                    internal_tx: internal_tx.clone(),
                    sid: sid.clone(),
                    prompt_seq,
                    req_id: Some(req_id.clone()),
                };
                let compaction_cfg = compaction_cfg.clone();
                let res = tokio::select! {
                    r = compact_chat_with_config(&store, &endpoint, &mut chat_clone, 4, focus.as_deref(), &compaction_cfg) => Some(r),
                    _ = async {
                        while !*cancel_rx.borrow() {
                            if cancel_rx.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                    } => None,
                };
                let (stop_reason, error, updated) = match res {
                    None => ("cancelled", None, None),
                    Some(_) if cancelled.load(Ordering::SeqCst) => ("cancelled", None, None),
                    Some(Ok(Some(_))) => {
                        file_tracker.clear_read_ranges();
                        file_tracker.clear_loaded_instructions();
                        emit_text_chunk(
                            &writer,
                            &sid,
                            "agent_message_chunk",
                            "Compacted earlier turns into a summary checkpoint.",
                        )
                        .await;
                        ("end_turn", None, Some(Box::new(chat_clone)))
                    }
                    Some(Ok(None)) => {
                        emit_text_chunk(
                            &writer,
                            &sid,
                            "agent_message_chunk",
                            "Conversation is already compact enough.",
                        )
                        .await;
                        ("end_turn", None, Some(Box::new(chat_clone)))
                    }
                    Some(Err(e)) => ("end_turn", Some(format!("Compaction failed: {e:#}")), None),
                };
                let req_id = panic_guard.req_id.take().unwrap_or(req_id);
                let _ = internal_tx.send(InternalEvent::PromptFinished {
                    session_id: sid,
                    prompt_seq,
                    request_id: req_id,
                    stop_reason,
                    error,
                    updated_chat: updated,
                });
            });
            true
        }
        "review" => {
            if !sess.connection.has_native_endpoint() {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INTERNAL_ERROR,
                    "No model configured.",
                )
                .await;
                return true;
            }
            let prompt_seq = next_acp_prompt_seq();
            let cancelled = Arc::new(AtomicBool::new(false));
            let (cancel_tx, parent_cancel) = watch::channel(false);
            sess.active_prompt = Some(ActivePrompt {
                seq: prompt_seq,
                cancelled: cancelled.clone(),
                cancel_tx,
            });
            let root = sess.cwd.clone();
            let project_name = sess.project_name.clone();
            let project_id = sess.project_id.clone();
            let mut chat_clone = sess.chat.clone();
            let (review_target_args, effort_override, summary_override, verbosity_override) =
                crate::input::parse_review_overrides(rest);
            let mut endpoint = sess.connection.endpoint_for_config(&sess.config);
            if let Some(eff) = effort_override {
                endpoint.reasoning_effort = eff;
            }
            if let Some(sum) = summary_override {
                endpoint.reasoning_summary = sum;
            }
            if let Some(verb) = verbosity_override {
                endpoint.text_verbosity = verb;
            }
            let store = cfg.store.clone();
            let eff_ts = super::acp_effective_toolset(
                &sess.config,
                &sess.connection,
                sess.capabilities,
                sess.mode == "plan",
            );
            let lsp = if eff_ts.lsp && sess.capabilities.bash && !sess.sandbox.is_enabled() {
                sess.lsp_manager.clone()
            } else {
                None
            };
            let profile = entropy::RuntimeProfile::detect(&endpoint);
            let sub_budget =
                SubagentBudget::for_profile(&profile, entropy::SubagentMode::ReadOnly)
                    .with_overrides(
                        sess.config.subagent.max_steps,
                        sess.config.subagent.max_tokens,
                        sess.config.subagent.max_duration_secs,
                    );
            let args = review_target_args;
            let path_rules = sess.config.permissions.path_boundary_rules();
            // Redaction and `subagent-stop` hooks cover the review sub-agent like `/agent`.
            let review_hooks = entropy::standalone_subagent_hooks(
                &sess.config.hooks,
                Arc::new(
                    entropy::LocalShellRunner::new(&root).with_stripped_env(
                        entropy::collect_config_secret_env_vars(&sess.config),
                    ),
                ),
            );
            let sub_caps = entropy::SubagentCapabilities {
                rules: sess.config.permissions.clone(),
                secret_env_vars: entropy::collect_config_secret_env_vars(&sess.config),
                direct_secrets: entropy::collect_config_direct_secrets(&sess.config),
                spend: Some(sess.spend.clone()),
                hooks: review_hooks,
                ..Default::default()
            };
            let sid = session_id.to_string();
            let writer = writer.clone();
            let sessions_mgr = sess.sessions.clone();
            let internal_tx = internal_tx.clone();
            tokio::spawn(async move {
                static REVIEW_SEQ: AtomicU64 = AtomicU64::new(1);
                struct ReviewPanicGuard {
                    internal_tx: mpsc::UnboundedSender<InternalEvent>,
                    sessions_mgr: Arc<entropy::SessionManager>,
                    sid: String,
                    prompt_seq: u64,
                    req_id: Option<Value>,
                    registered_sub_id: Option<String>,
                }
                impl Drop for ReviewPanicGuard {
                    fn drop(&mut self) {
                        if let Some(sub_id) = self.registered_sub_id.take() {
                            self.sessions_mgr.unregister_subagent_cancel(&sub_id);
                        }
                        if let Some(req_id) = self.req_id.take() {
                            let _ = self.internal_tx.send(InternalEvent::PromptFinished {
                                session_id: self.sid.clone(),
                                prompt_seq: self.prompt_seq,
                                request_id: req_id,
                                stop_reason: "end_turn",
                                error: Some("internal error: review task terminated unexpectedly".into()),
                                updated_chat: None,
                            });
                        }
                    }
                }
                let mut panic_guard = ReviewPanicGuard {
                    internal_tx: internal_tx.clone(),
                    sessions_mgr: sessions_mgr.clone(),
                    sid: sid.clone(),
                    prompt_seq,
                    req_id: Some(req_id.clone()),
                    registered_sub_id: None,
                };
                let mut diff_cancel = parent_cancel.clone();
                let diff_res = tokio::select! {
                    r = git::collect_review_diff_with_rules(&root, &args, &path_rules) => Some(r),
                    _ = async {
                        while !*diff_cancel.borrow() {
                            if diff_cancel.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                    } => None,
                };
                let (review_diff, focus) = match diff_res {
                    None => {
                        let req_id = panic_guard.req_id.take().unwrap_or(req_id);
                        let _ = internal_tx.send(InternalEvent::PromptFinished {
                            session_id: sid,
                            prompt_seq,
                            request_id: req_id,
                            stop_reason: "cancelled",
                            error: None,
                            updated_chat: None,
                        });
                        return;
                    }
                    Some(_) if cancelled.load(Ordering::SeqCst) => {
                        let req_id = panic_guard.req_id.take().unwrap_or(req_id);
                        let _ = internal_tx.send(InternalEvent::PromptFinished {
                            session_id: sid,
                            prompt_seq,
                            request_id: req_id,
                            stop_reason: "cancelled",
                            error: None,
                            updated_chat: None,
                        });
                        return;
                    }
                    Some(Ok(pair)) => pair,
                    Some(Err(e)) => {
                        let req_id = panic_guard.req_id.take().unwrap_or(req_id);
                        let _ = internal_tx.send(InternalEvent::PromptFinished {
                            session_id: sid,
                            prompt_seq,
                            request_id: req_id,
                            stop_reason: "end_turn",
                            error: Some(format!("{e:#}")),
                            updated_chat: None,
                        });
                        return;
                    }
                };
                let label = review_diff.label.clone();
                let seq = REVIEW_SEQ.fetch_add(1, Ordering::Relaxed);
                let call_id = format!("acp_review_{}_{seq}", std::process::id());
                let max_diff = (endpoint.context_window.saturating_mul(2)).clamp(12_000, 32_000) as usize;
                let user_intent = entropy::extract_user_only_intent(&chat_clone);
                let req = entropy::build_review_request_with_intent(
                    &call_id,
                    &review_diff,
                    focus.as_deref(),
                    user_intent.as_deref(),
                    max_diff,
                );
                let sub_cancel = sessions_mgr.register_subagent_cancel(&req.id);
                panic_guard.registered_sub_id = Some(req.id.clone());
                let persistence = SubagentPersistence {
                    store: store.clone(),
                    project_id,
                };
                let folders = vec![WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let out = entropy::run_subagent_loop_with_capabilities(
                    &project_name,
                    &sid,
                    &folders,
                    &endpoint,
                    &endpoint.model,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    None,
                    Some(&persistence),
                    sub_budget,
                    lsp,
                    sub_caps,
                )
                .await;
                if let Some(sub_id) = panic_guard.registered_sub_id.take() {
                    sessions_mgr.unregister_subagent_cancel(&sub_id);
                }

                let (stop_reason, error, updated) = if cancelled.load(Ordering::SeqCst) {
                    ("cancelled", None, None)
                } else if let Some(err) = out.strip_prefix("Sub-agent error:") {
                    ("end_turn", Some(err.trim().to_string()), None)
                } else {
                    chat_clone
                        .messages
                        .push(json!({ "role": "user", "content": format!("/review ({label})") }));
                    chat_clone
                        .messages
                        .push(json!({ "role": "assistant", "content": out }));
                    let _ = store.save(&mut chat_clone);
                    emit_text_chunk(&writer, &sid, "agent_message_chunk", &out).await;
                    ("end_turn", None, Some(Box::new(chat_clone)))
                };
                let req_id = panic_guard.req_id.take().unwrap_or(req_id);
                let _ = internal_tx.send(InternalEvent::PromptFinished {
                    session_id: sid,
                    prompt_seq,
                    request_id: req_id,
                    stop_reason,
                    error,
                    updated_chat: updated,
                });
            });
            true
        }
        "patches" => {
            let patches = list_worktree_patches(&cfg.store, &sess.project_id, &sess.chat.id);
            let msg = if patches.is_empty() {
                "No saved worktree patches in this session.".to_string()
            } else {
                let mut lines = vec![format!("Worktree patches ({}):", patches.len())];
                for p in &patches {
                    let state = if p.exists { "available" } else { "missing/discarded" };
                    lines.push(format!(
                        "- `{}` ({}) [{}] → `{}`",
                        p.subagent_id,
                        p.title,
                        state,
                        p.patch_path.display()
                    ));
                }
                lines.push("Use `/apply-patch [id] [--3way]` or `/discard-patch [id]`.".into());
                lines.join("\n")
            };
            emit_text_chunk(writer, session_id, "agent_message_chunk", &msg).await;
            write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
            true
        }
        "apply-patch" => {
            if !sess.capabilities.edits {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "`/apply-patch` is disabled when file edits are off (`--no-edits` or `plan` mode)",
                )
                .await;
                return true;
            }
            let mut three_way = false;
            let mut target_parts = Vec::new();
            for tok in rest.split_whitespace() {
                if tok == "--3way" || tok == "-3" {
                    three_way = true;
                } else {
                    target_parts.push(tok);
                }
            }
            let target_str = target_parts.join(" ");
            let patches = list_worktree_patches(&cfg.store, &sess.project_id, &sess.chat.id);
            let Some(chosen) = entropy::resolve_worktree_patch(&patches, target_str.trim()) else {
                emit_text_chunk(
                    writer,
                    session_id,
                    "agent_message_chunk",
                    "No matching worktree patch found in this session. Run `/patches` to list available patches.",
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            };
            let path_rules = sess.config.permissions.path_boundary_rules();
            match git::apply_patch_file_with_rules(
                &sess.cwd,
                &chosen.patch_path,
                three_way,
                Some(&path_rules),
            )
            .await
            {
                Ok(summary) => {
                    emit_text_chunk(writer, session_id, "agent_message_chunk", &summary).await;
                    write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                }
                Err(e) => {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INTERNAL_ERROR,
                        &format!("{e:#}"),
                    )
                    .await;
                }
            }
            true
        }
        "discard-patch" => {
            let patches = list_worktree_patches(&cfg.store, &sess.project_id, &sess.chat.id);
            let Some(chosen) = entropy::resolve_worktree_patch(&patches, rest.trim()) else {
                emit_text_chunk(
                    writer,
                    session_id,
                    "agent_message_chunk",
                    "No matching worktree patch found in this session.",
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                return true;
            };
            match discard_worktree_patch(&chosen.patch_path) {
                Ok(removed) => {
                    let msg = if removed {
                        format!("Discarded worktree patch `{}`.", chosen.subagent_id)
                    } else {
                        format!(
                            "Worktree patch `{}` was already removed.",
                            chosen.subagent_id
                        )
                    };
                    emit_text_chunk(writer, session_id, "agent_message_chunk", &msg).await;
                    write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" })).await;
                }
                Err(e) => {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INTERNAL_ERROR,
                        &format!("{e:#}"),
                    )
                    .await;
                }
            }
            true
        }
        _ => false,
    }
}

fn format_acp_context_breakdown(sess: &AcpSession) -> String {
    let eff_comp = sess.connection.effective_compaction(&sess.config);
    let budget = ContextBudget::for_window_and_wire(
        sess.connection.context_window,
        sess.connection.wire,
    )
    .with_compaction_config(&eff_comp);
    let mut active = context::active_messages(&sess.chat);
    context::reapply_existing_pruning_stubs(&mut active, &budget, &sess.chat.prune_state);
    let eff_toolset = super::acp_effective_toolset(
        &sess.config,
        &sess.connection,
        sess.capabilities,
        sess.mode == "plan",
    );
    let minimal_context =
        eff_toolset.is_bash_only() && sess.capabilities.bash && sess.capabilities.edits;
    let mut prompt_cfg = entropy::PromptConfig::local(
        &sess.project_name,
        sess.cwd.clone(),
        "shell",
    );
    prompt_cfg.edits = sess.capabilities.edits;
    prompt_cfg.path_rules = sess.config.permissions.path_boundary_rules();
    prompt_cfg.commands = sess.capabilities.bash;
    prompt_cfg.subagents = if minimal_context {
        false
    } else {
        sess.capabilities.subagents && eff_toolset.subagent
    };
    prompt_cfg.skills = if minimal_context || !sess.config.auto_load_skills_enabled() {
        Vec::new()
    } else {
        sess.skills.clone()
    };
    prompt_cfg.minimal_context = minimal_context;
    prompt_cfg.toolset = Some(eff_toolset);
    if minimal_context && !sess.sandbox.is_enabled() {
        prompt_cfg.environment_note = None;
    }
    prompt_cfg.idle_background_secs = sess
        .config
        .effective_idle_background_timeout_for_mode(minimal_context)
        .map(|d| d.as_secs());
    prompt_cfg.foreground_background_secs = sess
        .config
        .effective_foreground_background_timeout_for_mode(minimal_context)
        .map(|d| d.as_secs());
    prompt_cfg.resource_meter = sess.config.resource_meter_enabled();
    prompt_cfg.goal = sess.chat.goal.clone();
    prompt_cfg.trust_project_prompts = sess.workspace_trusted;
    prompt_cfg.model = (!sess.connection.model.is_empty()).then(|| sess.connection.model.clone());
    let system_val = json!({
        "role": "system",
        "content": entropy::prompt::build(&prompt_cfg)
    });
    let system_tokens = context::estimate_value_tokens(&system_val);
    let message_tokens: u64 = active.iter().map(context::estimate_value_tokens).sum();
    let mcp_tokens: u64 = if minimal_context || !eff_toolset.mcp {
        0
    } else {
        sess.mcp_manager.as_ref().map_or(0, |m| {
            let n = m.tool_count();
            if n > entropy::LAZY_MCP_THRESHOLD {
                120
            } else {
                (n as u64) * 90
            }
        })
    };
    let tool_tokens: u64 = eff_toolset.estimated_schema_tokens(
        sess.config.edit_mode.unwrap_or_default(),
        sess.lsp_manager.is_some(),
    ) as u64
        + mcp_tokens;
    let mode_label = if minimal_context {
        "minimal"
    } else {
        sess.mode.as_str()
    };
    let total = system_tokens + message_tokens + tool_tokens;
    let pct = total
        .saturating_mul(100)
        .checked_div(budget.context_window)
        .unwrap_or(0);
    format!(
        "Context breakdown (`{}` · {} · mode `{}`):\n\
         - Window: {} tokens (~{}% used, ~{} est. total)\n\
         - System prompt: ~{} tok · Tools: ~{} tok · Active history ({} msgs): ~{} tok\n\
         - Thinking: `{}` · Approvals: `{}` · Sandbox: `{}`",
        sess.connection.model,
        sess.connection.wire.label(),
        mode_label,
        budget.context_window,
        pct,
        total,
        system_tokens,
        tool_tokens,
        active.len(),
        message_tokens,
        sess.connection.reasoning_effort.config_value(),
        super::approval_policy_value(sess.approvals),
        sess.sandbox.config_value(),
    )
}

/// Parses ACP `prompt` content blocks (`text`, `resource`, `resource_link`, `image`) into
/// Entropy's `(text, images)` turn input.
#[cfg(test)]
pub(super) fn parse_acp_prompt_blocks(blocks: &[Value]) -> anyhow::Result<(String, Vec<ImageAttachment>)> {
    parse_acp_prompt_blocks_with_max_dim(blocks, Some(entropy::DEFAULT_IMAGE_MAX_DIMENSION))
}

pub(super) fn parse_acp_prompt_blocks_with_max_dim(
    blocks: &[Value],
    max_dim: Option<u32>,
) -> anyhow::Result<(String, Vec<ImageAttachment>)> {
    let mut text_parts: Vec<String> = Vec::new();
    let mut images: Vec<ImageAttachment> = Vec::new();

    for (idx, block) in blocks.iter().enumerate() {
        match block.get("type").and_then(Value::as_str).unwrap_or("text") {
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    text_parts.push(t.to_string());
                }
            }
            "resource_link" => {
                let uri = block.get("uri").and_then(Value::as_str).unwrap_or("");
                let name = block
                    .get("name")
                    .or_else(|| block.get("title"))
                    .and_then(Value::as_str)
                    .unwrap_or(uri);
                if !uri.is_empty() {
                    text_parts.push(format!("[Referenced resource: {name} ({uri})]"));
                }
            }
            "resource" => {
                if let Some(res) = block.get("resource") {
                    let uri = res.get("uri").and_then(Value::as_str).unwrap_or("resource");
                    if let Some(body) = res.get("text").and_then(Value::as_str) {
                        text_parts.push(format!("<resource uri=\"{uri}\">\n{body}\n</resource>"));
                    }
                }
            }
            "image" => {
                if let Some(data) = block.get("data").and_then(Value::as_str) {
                    if images.len() >= entropy::attachments::MAX_IMAGES_PER_MESSAGE {
                        anyhow::bail!(
                            "too many images in ACP prompt (max {} per message)",
                            entropy::attachments::MAX_IMAGES_PER_MESSAGE
                        );
                    }
                    let trimmed_b64 = data.trim();
                    let raw_cap = if max_dim.is_some() {
                        entropy::attachments::MAX_RAW_IMAGE_INPUT_BYTES
                    } else {
                        entropy::attachments::MAX_IMAGE_BYTES
                    };
                    // Base64 expands 3 bytes -> 4 chars; fast-reject grossly oversized strings before decoding.
                    let max_b64_len = (raw_cap / 3 + 2) * 4;
                    if trimmed_b64.len() > max_b64_len {
                        anyhow::bail!(
                            "ACP prompt image exceeds max size ({} MiB)",
                            raw_cap / (1024 * 1024)
                        );
                    }
                    let decoded = base64::engine::general_purpose::STANDARD
                        .decode(trimmed_b64)
                        .context("invalid base64 image in ACP prompt")?;
                    let att = ImageAttachment::from_bytes_with_max_dim(
                        format!("acp-image-{}", idx + 1),
                        &decoded,
                        max_dim,
                    )
                    .context("ACP prompt image")?;
                    images.push(att);
                }
            }
            _ => {}
        }
    }

    Ok((text_parts.join("\n\n"), images))
}
