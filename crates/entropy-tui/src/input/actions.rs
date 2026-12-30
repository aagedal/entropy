//! Slash-command action dispatch and async background task helpers.

use std::sync::atomic::Ordering;
use std::time::Duration;

use entropy::{compact_chat_before, compact_chat_with_config, git, handoff_chat};
use tokio::sync::mpsc;

use crate::connect::resolve_connection_spec_with_tools;
use crate::state::{AppState, CommandAction, TuiEvent};
use crate::{
    resume_interrupted_turn, spawn_git_probe, spawn_model_refresh, submit_user_message,
};

use super::LoopEffect;

pub(crate) fn dispatch_action(
    state: &mut AppState,
    action: CommandAction,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    match action {
        CommandAction::None => {}
        CommandAction::Quit => state.should_quit = true,
        CommandAction::CopyLastResponse => return LoopEffect::CopyLastResponse,
        CommandAction::CopyText { label, text } => return LoopEffect::CopyText { label, text },
        CommandAction::EditMemory => return LoopEffect::EditMemory,
        CommandAction::EditConfig => return LoopEffect::EditConfig,
        CommandAction::RefreshGit => {
            spawn_git_probe(&state.workspace_root, state.workspace_seq, tx);
        }
        CommandAction::SendPrompt(prompt) => submit_user_message(state, prompt, tx),
        CommandAction::ContinueTurn => resume_interrupted_turn(state, tx),
        CommandAction::RefreshModels => spawn_model_refresh(state, tx),
        CommandAction::RefreshExternalTools => {
            if let Some(ext_spec) = state.connection.external_harness.as_deref().cloned() {
                let ws = state.workspace_root.clone();
                let tx = tx.clone();
                tokio::spawn(async move {
                    let probe = crate::harness::probe_external_harness(&ext_spec, Some(&ws)).await;
                    let _ = tx.send(TuiEvent::ExternalToolsLoaded {
                        spec: ext_spec,
                        tools: probe.tools,
                        notify: true,
                    });
                });
            }
        }
        CommandAction::ProbeEndpoint { seq, request } => {
            let tx = tx.clone();
            tokio::spawn(async move {
                let timeout = if entropy::is_local_url(&request.base_url) {
                    std::time::Duration::from_secs(3)
                } else {
                    std::time::Duration::from_secs(6)
                };
                let result = entropy::models::fetch_models_for_wire_with_headers_and_timeout(
                    &request.base_url,
                    &request.api_key,
                    Some(request.wire),
                    &request.headers,
                    timeout,
                )
                .await
                .map(|models| {
                    let detected_ctx = models.iter().find_map(|m| m.context_window);
                    let ids: Vec<String> = models.into_iter().map(|m| m.id).collect();
                    (ids, detected_ctx)
                })
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::EndpointProbed { seq, result });
            });
        }
        CommandAction::Connect(mut spec) => {
            if spec.workspace_root.is_none() {
                spec.workspace_root = Some(state.workspace_root.clone());
            }
            state.connect_seq = state.connect_seq.wrapping_add(1);
            state.models_seq = state.models_seq.wrapping_add(1);
            let seq = state.connect_seq;
            let chat_id = state.chat.id.clone();
            if let Some(prev_seq) = state.thread_connect_seq.insert(chat_id.clone(), seq) {
                state.pending_connect_persist.remove(&prev_seq);
            }
            let intent = crate::state::ConnectPersistIntent {
                pin: std::mem::take(&mut state.pin_after_connect),
                persist_provider: std::mem::take(&mut state.persist_after_connect),
                persist_api_key: std::mem::take(&mut state.persist_api_key_after_connect),
            };
            if intent.any() {
                state.pending_connect_persist.insert(seq, intent);
            }
            state
                .thread_models_seq
                .insert(chat_id.clone(), state.models_seq);
            let tx = tx.clone();
            let ext_rt = state.external_harness.clone();
            tokio::spawn(async move {
                let (conn, tools) = resolve_connection_spec_with_tools(spec).await;
                if let Some(ext) = conn.external_harness.as_deref()
                    && !tools.is_empty()
                {
                    ext_rt.record_tools(ext, tools);
                }
                let _ = tx.send(TuiEvent::Connected {
                    seq,
                    chat_id: Some(chat_id),
                    connection: Box::new(conn),
                });
            });
        }
        CommandAction::ConnectAndMcpReconnect(mut spec) => {
            if spec.workspace_root.is_none() {
                spec.workspace_root = Some(state.workspace_root.clone());
            }
            crate::spawn_mcp_connect_with_pending(state, tx);
            state.connect_seq = state.connect_seq.wrapping_add(1);
            state.models_seq = state.models_seq.wrapping_add(1);
            let seq = state.connect_seq;
            let chat_id = state.chat.id.clone();
            if let Some(prev_seq) = state.thread_connect_seq.insert(chat_id.clone(), seq) {
                state.pending_connect_persist.remove(&prev_seq);
            }
            let intent = crate::state::ConnectPersistIntent {
                pin: std::mem::take(&mut state.pin_after_connect),
                persist_provider: std::mem::take(&mut state.persist_after_connect),
                persist_api_key: std::mem::take(&mut state.persist_api_key_after_connect),
            };
            if intent.any() {
                state.pending_connect_persist.insert(seq, intent);
            }
            state
                .thread_models_seq
                .insert(chat_id.clone(), state.models_seq);
            let tx = tx.clone();
            let ext_rt = state.external_harness.clone();
            tokio::spawn(async move {
                let (conn, tools) = resolve_connection_spec_with_tools(spec).await;
                if let Some(ext) = conn.external_harness.as_deref()
                    && !tools.is_empty()
                {
                    ext_rt.record_tools(ext, tools);
                }
                let _ = tx.send(TuiEvent::Connected {
                    seq,
                    chat_id: Some(chat_id),
                    connection: Box::new(conn),
                });
            });
        }
        CommandAction::GitDiff { args } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let title = if args.is_empty() {
                "git diff HEAD".to_string()
            } else {
                format!("git diff {}", args.join(" "))
            };
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = git::working_diff(&root, &args)
                    .await
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::DiffLoaded {
                    seq: ws_seq,
                    title,
                    result: res,
                });
            });
        }
        CommandAction::TurnDiff { index } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let checkpoints = state.checkpoints.clone();
            let path_rules = state.config.permissions.path_boundary_rules();
            let label = checkpoints
                .get(index)
                .map(|c| c.label.clone())
                .unwrap_or_else(|| format!("turn {}", index + 1));
            let title = format!("turn {} diff ({label})", index + 1);
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = tokio::task::spawn_blocking(move || {
                    entropy::diff_turn_at(&checkpoints, index, &root, &path_rules)
                        .map(|td| {
                            if td.is_empty() {
                                String::new()
                            } else {
                                td.diff
                            }
                        })
                        .map_err(|e| format!("{e:#}"))
                })
                .await
                .unwrap_or_else(|e| Err(format!("turn diff task failed: {e}")));
                let _ = tx.send(TuiEvent::DiffLoaded {
                    seq: ws_seq,
                    title,
                    result: res,
                });
            });
        }
        CommandAction::LoadWorktrees => {
            spawn_worktrees_refresh(state, tx);
        }
        CommandAction::LoadStats => {
            spawn_stats_refresh(state, tx);
        }
        CommandAction::Review { args } => {
            let root = state.workspace_root.clone();
            let project_name = state.project_name.clone();
            let project_id = state.project_id.clone();
            let chat_id = state.chat.id.clone();
            let store = state.store.clone();
            let mut endpoint = state.connection.endpoint_for_config(&state.config);
            let (review_args, eff_ov, sum_ov, verb_ov) = parse_review_overrides(&args);
            if let Some(eff) = eff_ov {
                endpoint.reasoning_effort = eff;
            }
            if let Some(sum) = sum_ov {
                endpoint.reasoning_summary = sum;
            }
            if let Some(verb) = verb_ov {
                endpoint.text_verbosity = verb;
            }
            let args = review_args;
            let sessions = state.sessions.clone();
            let user_intent = entropy::extract_user_only_intent(&state.chat);
            let lsp = if state.capabilities.bash && !state.sandbox.is_enabled() {
                state.lsp_manager.clone()
            } else {
                None
            };
            let profile = entropy::RuntimeProfile::detect(&endpoint);
            let sub_budget =
                entropy::SubagentBudget::for_profile(&profile, entropy::SubagentMode::ReadOnly)
                    .with_overrides(
                        state.config.subagent.max_steps,
                        state.config.subagent.max_tokens,
                        state.config.subagent.max_duration_secs,
                    );
            let path_rules = state.config.permissions.path_boundary_rules();
            // Redaction and `subagent-stop` hooks cover the review sub-agent like `/agent`.
            let review_hooks = entropy::standalone_subagent_hooks(
                &state.config.hooks,
                std::sync::Arc::new(
                    entropy::LocalShellRunner::new(&root).with_stripped_env(
                        entropy::collect_config_secret_env_vars(&state.config),
                    ),
                ),
            );
            let sub_caps = entropy::SubagentCapabilities {
                rules: state.config.permissions.clone(),
                secret_env_vars: entropy::collect_config_secret_env_vars(&state.config),
                direct_secrets: entropy::collect_config_direct_secrets(&state.config),
                spend: Some(state.spend.clone()),
                hooks: review_hooks,
                ..Default::default()
            };
            let tx = tx.clone();
            tokio::spawn(async move {
                let (review_diff, focus) =
                    match git::collect_review_diff_with_rules(&root, &args, &path_rules).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = tx.send(TuiEvent::ReviewFinished {
                            chat_id,
                            label: "diff".into(),
                            result: Err(format!("{e:#}")),
                        });
                        return;
                    }
                };
                let label = review_diff.label.clone();
                static REVIEW_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let call_id = format!(
                    "review_{}",
                    REVIEW_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                let max_diff_chars = (endpoint.context_window.saturating_mul(2)).clamp(12_000, 32_000) as usize;
                let req = entropy::build_review_request_with_intent(
                    &call_id,
                    &review_diff,
                    focus.as_deref(),
                    user_intent.as_deref(),
                    max_diff_chars,
                );
                let (_parent_tx, parent_cancel) = tokio::sync::watch::channel(false);
                let sub_cancel = sessions.register_subagent_cancel_for_chat(&chat_id, &req.id);
                struct ReviewTaskGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    req_id: String,
                    chat_id: String,
                    label: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for ReviewTaskGuard {
                    fn drop(&mut self) {
                        self.sessions
                            .unregister_subagent_cancel_for_chat(&self.chat_id, &self.req_id);
                        if let Some(tx) = self.tx.take() {
                            let _ = tx.send(TuiEvent::ReviewFinished {
                                chat_id: self.chat_id.clone(),
                                label: self.label.clone(),
                                result: Err("internal error: review task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = ReviewTaskGuard {
                    sessions: sessions.clone(),
                    req_id: req.id.clone(),
                    chat_id: chat_id.clone(),
                    label: label.clone(),
                    tx: Some(tx.clone()),
                };
                let observer = crate::state::TuiSubagentObserver { tx: tx.clone() };
                let persistence = entropy::SubagentPersistence { store, project_id };
                let folders = vec![entropy::WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let output = entropy::run_subagent_loop_with_capabilities(
                    &project_name,
                    &chat_id,
                    &folders,
                    &endpoint,
                    &endpoint.model,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    Some(&observer),
                    Some(&persistence),
                    sub_budget,
                    lsp,
                    sub_caps,
                )
                .await;
                guard.tx = None;
                drop(guard);
                let result = if let Some(err) = output.strip_prefix("Sub-agent error:") {
                    Err(err.trim().to_string())
                } else {
                    Ok(output)
                };
                let _ = tx.send(TuiEvent::ReviewFinished {
                    chat_id,
                    label,
                    result,
                });
            });
        }
        CommandAction::SideChat { question } => {
            if refuse_when_budget_exhausted(state, "/btw") {
                return LoopEffect::None;
            }
            let endpoint = state.connection.endpoint_for_config(&state.config);
            let masker = crate::build_secret_masker(&state.config, &endpoint);
            let chat_snapshot = state.chat.clone();
            let chat_id = state.chat.id.clone();
            let workspace_seq = state.workspace_seq;
            let spend = state.spend.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = entropy::side_chat_reply_with_usage(
                    &endpoint,
                    &chat_snapshot,
                    &[],
                    &question,
                    Some(&masker),
                )
                .await
                .map(|(reply, usage)| {
                    spend.record_usage(&endpoint.model, &endpoint.completions_url, Some(usage));
                    reply
                })
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::SideChatFinished {
                    chat_id,
                    workspace_seq,
                    question,
                    result: res,
                });
            });
        }
        CommandAction::RunMcpPrompt {
            server,
            name,
            raw_args,
        } => {
            let Some(mcp) = state.mcp_manager.clone() else {
                state.push_notice(
                    format!("MCP server `{server}` is not connected."),
                    true,
                );
                return LoopEffect::None;
            };
            let prompt_info = mcp
                .live_prompts()
                .into_iter()
                .find(|p| p.server == server && p.name == name);
            let parsed_args = parse_mcp_prompt_cli_args(&raw_args, prompt_info.as_ref());
            let label = format!("{server}:{name}");
            let mcp_seq = state.mcp_seq;
            let chat_id = state.chat.id.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = mcp
                    .get_prompt(Some(&server), &name, parsed_args)
                    .await
                    .map(|msgs| {
                        msgs.into_iter()
                            .filter(|m| !m.content.trim().is_empty())
                            .map(|m| {
                                if m.role.eq_ignore_ascii_case("user") {
                                    m.content
                                } else {
                                    format!("[{}]\n{}", m.role, m.content)
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("\n\n")
                    })
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::McpPromptResolved {
                    seq: mcp_seq,
                    chat_id,
                    label,
                    result: res,
                });
            });
        }
        CommandAction::Oracle { question } => {
            let root = state.workspace_root.clone();
            let project_name = state.project_name.clone();
            let project_id = state.project_id.clone();
            let chat_id = state.chat.id.clone();
            let store = state.store.clone();
            let parent_endpoint = state.connection.endpoint_for_config(&state.config);
            let endpoint = state
                .config
                .resolve_oracle_endpoint(&parent_endpoint)
                .unwrap_or_else(|| {
                    let mut ep = parent_endpoint.clone();
                    ep.reasoning_effort = entropy::ReasoningEffort::High;
                    ep
                });
            let model_label = endpoint.model.clone();
            let sessions = state.sessions.clone();
            let lsp = if state.capabilities.bash && !state.sandbox.is_enabled() {
                state.lsp_manager.clone()
            } else {
                None
            };
            let context_summary = if !state.chat.messages.is_empty() || state.chat.compaction.is_some() {
                let s = entropy::context::fallback_extractive_summary(
                    &state.chat,
                    state.chat.messages.len(),
                );
                (!s.trim().is_empty()).then(|| entropy::clip(&s, 4_000))
            } else {
                None
            };
            let profile = entropy::RuntimeProfile::detect(&endpoint);
            let sub_budget =
                entropy::SubagentBudget::for_profile(&profile, entropy::SubagentMode::ReadOnly)
                    .with_overrides(
                        state.config.oracle.max_steps.or(Some(8)),
                        state.config.subagent.max_tokens,
                        state.config.subagent.max_duration_secs,
                    );
            let max_steps = state.config.oracle.max_steps;
            let sub_caps = entropy::SubagentCapabilities {
                rules: state.config.permissions.clone(),
                secret_env_vars: entropy::collect_config_secret_env_vars(&state.config),
                direct_secrets: entropy::collect_config_direct_secrets(&state.config),
                spend: Some(state.spend.clone()),
                ..Default::default()
            };
            let tx = tx.clone();
            tokio::spawn(async move {
                static ORACLE_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let call_id = format!(
                    "oracle_{}",
                    ORACLE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                let req = entropy::build_oracle_request(
                    &call_id,
                    &question,
                    context_summary.as_deref(),
                    max_steps,
                );
                let (_parent_tx, parent_cancel) = tokio::sync::watch::channel(false);
                let sub_cancel = sessions.register_subagent_cancel_for_chat(&chat_id, &req.id);
                struct OracleTaskGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    req_id: String,
                    chat_id: String,
                    question: String,
                    model_label: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for OracleTaskGuard {
                    fn drop(&mut self) {
                        self.sessions
                            .unregister_subagent_cancel_for_chat(&self.chat_id, &self.req_id);
                        if let Some(tx) = self.tx.take() {
                            let _ = tx.send(TuiEvent::OracleFinished {
                                chat_id: self.chat_id.clone(),
                                question: self.question.clone(),
                                model_label: self.model_label.clone(),
                                result: Err("internal error: oracle task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = OracleTaskGuard {
                    sessions: sessions.clone(),
                    req_id: req.id.clone(),
                    chat_id: chat_id.clone(),
                    question: question.clone(),
                    model_label: model_label.clone(),
                    tx: Some(tx.clone()),
                };
                let observer = crate::state::TuiSubagentObserver { tx: tx.clone() };
                let persistence = entropy::SubagentPersistence { store, project_id };
                let folders = vec![entropy::WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let output = entropy::run_subagent_loop_with_capabilities(
                    &project_name,
                    &chat_id,
                    &folders,
                    &endpoint,
                    &model_label,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    Some(&observer),
                    Some(&persistence),
                    sub_budget,
                    lsp,
                    sub_caps,
                )
                .await;
                guard.tx = None;
                drop(guard);
                let result = if let Some(err) = output.strip_prefix("Sub-agent error:") {
                    Err(err.trim().to_string())
                } else {
                    Ok(output)
                };
                let _ = tx.send(TuiEvent::OracleFinished {
                    chat_id,
                    question,
                    model_label,
                    result,
                });
            });
        }
        CommandAction::RunCustomAgent { agent, task } => {
            let root = state.workspace_root.clone();
            let project_name = state.project_name.clone();
            let project_id = state.project_id.clone();
            let chat_id = state.chat.id.clone();
            let store = state.store.clone();
            let parent_endpoint = state.connection.endpoint_for_config(&state.config);
            let endpoint = state
                .config
                .resolve_profile_endpoint(
                    agent.profile.as_deref(),
                    agent.model.as_deref(),
                    None,
                    &parent_endpoint,
                )
                .unwrap_or_else(|| parent_endpoint.clone());
            let model_label = endpoint.model.clone();
            let sessions = state.sessions.clone();
            let lsp = if state.capabilities.bash && !state.sandbox.is_enabled() {
                state.lsp_manager.clone()
            } else {
                None
            };
            let runner: Option<std::sync::Arc<dyn entropy::CommandRunner>> =
                if state.capabilities.bash {
                    let extra_paths: Vec<std::path::PathBuf> = state
                        .config
                        .sandbox_writable_paths
                        .iter()
                        .filter_map(|raw| entropy::expand_sandbox_path(raw, &root))
                        .collect();
                    let secret_vars = entropy::collect_config_secret_env_vars(&state.config);
                    if state.sandbox.is_enabled() {
                        Some(std::sync::Arc::new(
                            entropy::SandboxedShellRunner::new(&root, state.sandbox)
                                .with_extra_writable_paths(extra_paths)
                                .with_stripped_env(secret_vars)
                                .with_path_rules(state.config.permissions.path_boundary_rules()),
                        ))
                    } else {
                        Some(std::sync::Arc::new(
                            entropy::LocalShellRunner::new(&root).with_stripped_env(secret_vars),
                        ))
                    }
                } else {
                    None
                };
            let extra_sandbox_paths: Vec<std::path::PathBuf> = state
                .config
                .sandbox_writable_paths
                .iter()
                .filter_map(|raw| entropy::expand_sandbox_path(raw, &root))
                .collect();
            let secret_env_vars = entropy::collect_config_secret_env_vars(&state.config);
            let direct_secrets = entropy::collect_config_direct_secrets(&state.config);
            let mut sub_rules = state.config.permissions.clone();
            sub_rules.allow_trusted_verify =
                state.is_workspace_trusted() || state.sandbox.is_enabled();
            sub_rules.sandbox_enforces_path_rules = state.sandbox.is_enabled();
            // Redaction (`post-tool` + `rewrite = true`) and `subagent-stop` hooks also cover
            // custom agents.
            let rewrite_hooks = {
                let hook_runner: std::sync::Arc<dyn entropy::CommandRunner> = match &runner {
                    Some(r) => r.clone(),
                    None => std::sync::Arc::new(
                        entropy::LocalShellRunner::new(&root).with_stripped_env(
                            entropy::collect_config_secret_env_vars(&state.config),
                        ),
                    ),
                };
                entropy::standalone_subagent_hooks(&state.config.hooks, hook_runner)
            };
            let sub_caps = entropy::SubagentCapabilities {
                runner,
                sandbox: state.sandbox,
                sandbox_writable_paths: extra_sandbox_paths,
                allow_worktree: state.capabilities.edits && agent.mode == entropy::SubagentMode::Worktree,
                rules: sub_rules,
                secret_env_vars,
                direct_secrets,
                max_depth: state.config.subagent.max_depth.unwrap_or(1),
                spend: Some(state.spend.clone()),
                hooks: rewrite_hooks,
            };
            let profile = entropy::RuntimeProfile::detect(&endpoint);
            let sub_budget = entropy::SubagentBudget::for_profile(&profile, agent.mode)
                .with_overrides(
                    agent.max_steps.or(state.config.subagent.max_steps),
                    state.config.subagent.max_tokens,
                    state.config.subagent.max_duration_secs,
                );
            let tx = tx.clone();
            tokio::spawn(async move {
                static AGENT_SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let call_id = format!(
                    "agent_{}_{}",
                    agent.name,
                    AGENT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                let req = entropy::build_custom_agent_request(&call_id, &agent, &task);
                let (_parent_tx, parent_cancel) = tokio::sync::watch::channel(false);
                let sub_cancel = sessions.register_subagent_cancel_for_chat(&chat_id, &req.id);
                struct CustomAgentGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    req_id: String,
                    chat_id: String,
                    agent_name: String,
                    task: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for CustomAgentGuard {
                    fn drop(&mut self) {
                        self.sessions
                            .unregister_subagent_cancel_for_chat(&self.chat_id, &self.req_id);
                        if let Some(tx) = self.tx.take() {
                            let _ = tx.send(TuiEvent::CustomAgentFinished {
                                chat_id: self.chat_id.clone(),
                                agent_name: self.agent_name.clone(),
                                task: self.task.clone(),
                                result: Err("internal error: custom agent task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = CustomAgentGuard {
                    sessions: sessions.clone(),
                    req_id: req.id.clone(),
                    chat_id: chat_id.clone(),
                    agent_name: agent.name.clone(),
                    task: task.clone(),
                    tx: Some(tx.clone()),
                };
                let observer = crate::state::TuiSubagentObserver { tx: tx.clone() };
                let persistence = entropy::SubagentPersistence { store, project_id };
                let folders = vec![entropy::WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let output = entropy::run_subagent_loop_with_capabilities(
                    &project_name,
                    &chat_id,
                    &folders,
                    &endpoint,
                    &model_label,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    Some(&observer),
                    Some(&persistence),
                    sub_budget,
                    lsp,
                    sub_caps,
                )
                .await;
                guard.tx = None;
                drop(guard);
                let result = if let Some(err) = output.strip_prefix("Sub-agent error:") {
                    Err(err.trim().to_string())
                } else {
                    Ok(output)
                };
                let _ = tx.send(TuiEvent::CustomAgentFinished {
                    chat_id,
                    agent_name: agent.name,
                    task,
                    result,
                });
            });
        }
        CommandAction::GitStatus => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let (summary, changed_files) = match git::status_summary_with_files(&root).await {
                    Some((s, files)) => (Some(s), files),
                    None => (None, Vec::new()),
                };
                let _ = tx.send(TuiEvent::GitUpdated {
                    seq: ws_seq,
                    summary: summary.clone(),
                    changed_files,
                });
                let Some(st) = summary else {
                    let _ = tx.send(TuiEvent::GitActionFinished {
                        seq: ws_seq,
                        message: "This workspace is not a Git repository.".into(),
                        is_error: true,
                    });
                    return;
                };
                let files = git::status_short(&root).await.unwrap_or_default();
                let pr = git::current_pr(&root).await;
                let mut lines = vec![format!("Branch: {}", st.badge())];
                if let Some(pr) = pr {
                    lines.push(format!("PR #{}: {} ({}) — {}", pr.number, pr.title, pr.state, pr.url));
                }
                if files.is_empty() {
                    lines.push("Working tree clean.".into());
                } else {
                    lines.push(format!("Changes ({}):", files.len()));
                    for f in files.iter().take(15) {
                        lines.push(format!("  {f}"));
                    }
                    if files.len() > 15 {
                        lines.push(format!("  … and {} more", files.len() - 15));
                    }
                }
                let _ = tx.send(TuiEvent::GitActionFinished {
                    seq: ws_seq,
                    message: lines.join("\n"),
                    is_error: false,
                });
            });
        }
        CommandAction::GitCommit { message, stage_all } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let endpoint = state
                .connection
                .has_native_endpoint()
                .then(|| state.connection.endpoint());
            let commit_path_rules = state.config.permissions.path_boundary_rules();
            let commit_masker = endpoint
                .as_ref()
                .map(|ep| crate::build_secret_masker(&state.config, ep));
            let chat_id = state.chat.id.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let effective_stage_all = match stage_all {
                    Some(flag) => flag,
                    None => !git::has_staged_changes(&root).await,
                };
                match message {
                    None => {
                        let Some(ep) = endpoint else {
                            let _ = tx.send(TuiEvent::GitActionFinished {
                                seq: ws_seq,
                                message: "No model connected to draft a commit message. Pass one explicitly: `/commit <message>`.".into(),
                                is_error: true,
                            });
                            return;
                        };
                        match git::generate_commit_message_for_scope_with_rules(
                            &ep,
                            &root,
                            !effective_stage_all,
                            &commit_path_rules,
                            commit_masker.as_ref(),
                        )
                        .await
                        {
                            Ok(drafted) => {
                                let _ = tx.send(TuiEvent::CommitDraftReady {
                                    seq: ws_seq,
                                    chat_id,
                                    message: drafted,
                                    stage_all: effective_stage_all,
                                });
                            }
                            Err(e) => {
                                let _ = tx.send(TuiEvent::GitActionFinished {
                                    seq: ws_seq,
                                    message: format!("{e:#}"),
                                    is_error: true,
                                });
                            }
                        }
                    }
                    Some(msg) => match git::commit(&root, &msg, effective_stage_all).await {
                        Ok(res) => {
                            let (summary, changed_files) =
                                match git::status_summary_with_files(&root).await {
                                    Some((s, files)) => (Some(s), files),
                                    None => (None, Vec::new()),
                                };
                            let _ = tx.send(TuiEvent::GitUpdated {
                                seq: ws_seq,
                                summary,
                                changed_files,
                            });
                            let _ = tx.send(TuiEvent::GitActionFinished {
                                seq: ws_seq,
                                message: format!("Committed {}: {}", res.hash, res.summary),
                                is_error: false,
                            });
                        }
                        Err(e) => {
                            let _ = tx.send(TuiEvent::GitActionFinished {
                                seq: ws_seq,
                                message: format!("{e:#}"),
                                is_error: true,
                            });
                        }
                    },
                }
            });
        }
        CommandAction::GitPush => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                match git::push(&root).await {
                    Ok(res) => {
                        let (summary, changed_files) =
                            match git::status_summary_with_files(&root).await {
                                Some((s, files)) => (Some(s), files),
                                None => (None, Vec::new()),
                            };
                        let _ = tx.send(TuiEvent::GitUpdated {
                            seq: ws_seq,
                            summary,
                            changed_files,
                        });
                        let upstream_note = if res.set_upstream {
                            format!(" (set upstream to {}/{})", res.remote, res.branch)
                        } else {
                            String::new()
                        };
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!("Pushed `{}` to `{}`{upstream_note}.", res.branch, res.remote),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!("{e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::GitPr { title, draft } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let endpoint = state
                .connection
                .has_native_endpoint()
                .then(|| state.connection.endpoint());
            let pr_path_rules = state.config.permissions.path_boundary_rules();
            let pr_masker = endpoint
                .as_ref()
                .map(|ep| crate::build_secret_masker(&state.config, ep));
            let tx = tx.clone();
            tokio::spawn(async move {
                if let Some(existing) = git::current_pr(&root).await {
                    let _ = tx.send(TuiEvent::GitActionFinished {
                        seq: ws_seq,
                        message: format!(
                            "PR #{} already open ({}): {} — {}",
                            existing.number, existing.state, existing.title, existing.url
                        ),
                        is_error: false,
                    });
                    return;
                }
                let pr_draft = git::generate_pr_draft_with_rules(
                    endpoint.as_ref(),
                    &root,
                    &pr_path_rules,
                    pr_masker.as_ref(),
                )
                .await;
                let final_title = title.unwrap_or(pr_draft.title);
                match git::create_pr(&root, &final_title, &pr_draft.body, draft).await {
                    Ok(pr) => {
                        let (summary, changed_files) =
                            match git::status_summary_with_files(&root).await {
                                Some((s, files)) => (Some(s), files),
                                None => (None, Vec::new()),
                            };
                        let _ = tx.send(TuiEvent::GitUpdated {
                            seq: ws_seq,
                            summary,
                            changed_files,
                        });
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!(
                                "Opened PR #{} ({}): {} — {}",
                                pr.number, pr.state, pr.title, pr.url
                            ),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            seq: ws_seq,
                            message: format!("{e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::Compact {
            focus,
            before_index,
        } => {
            start_compact_task_with(state, focus, before_index, tx);
        }
        CommandAction::Handoff { goal } => {
            if refuse_when_budget_exhausted(state, "/handoff") {
                return LoopEffect::None;
            }
            let store = state.store.clone();
            let endpoint = state.connection.endpoint();
            let source_chat = state.chat.clone();
            let source_chat_id = source_chat.id.clone();
            let sessions = state.sessions.clone();
            let spend = state.spend.clone();
            let (mut stopped, _steer_rx, _follow_up_rx) =
                match sessions.begin_turn(&source_chat_id, &state.project_id) {
                    Ok(t) => t,
                    Err(e) => {
                        state.push_notice(format!("Cannot hand off right now: {e:#}"), true);
                        return LoopEffect::None;
                    }
                };
            state.busy = true;
            state.busy_label = Some("handing off…".into());
            state.turn_started_at = Some(std::time::Instant::now());
            let seq = state.allocate_compact_seq();
            let tx = tx.clone();
            tokio::spawn(async move {
                struct HandoffTaskGuard {
                    sessions: std::sync::Arc<entropy::SessionManager>,
                    seq: u64,
                    chat_id: String,
                    tx: Option<mpsc::UnboundedSender<TuiEvent>>,
                }
                impl Drop for HandoffTaskGuard {
                    fn drop(&mut self) {
                        if let Some(tx) = self.tx.take() {
                            self.sessions.end_turn(&self.chat_id);
                            let _ = tx.send(TuiEvent::HandoffFinished {
                                seq: self.seq,
                                source_chat_id: self.chat_id.clone(),
                                result: Err("internal error: handoff task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = HandoffTaskGuard {
                    sessions: sessions.clone(),
                    seq,
                    chat_id: source_chat_id.clone(),
                    tx: Some(tx.clone()),
                };
                let res = tokio::select! {
                    r = handoff_chat(&store, &endpoint, &source_chat, &goal) => {
                        if let Ok(h) = &r
                            && h.usage.is_some()
                        {
                            spend.record_usage(&endpoint.model, &endpoint.completions_url, h.usage);
                        }
                        r.map(Box::new).map_err(|e| format!("{e:#}"))
                    }
                    _ = stopped.wait_for(|s| *s) => Err("Handoff cancelled.".into()),
                };
                sessions.end_turn(&source_chat_id);
                guard.tx = None;
                let _ = tx.send(TuiEvent::HandoffFinished {
                    seq,
                    source_chat_id,
                    result: res,
                });
            });
        }
        CommandAction::LearnMemory { focus } => {
            if refuse_when_budget_exhausted(state, "/learn") {
                return LoopEffect::None;
            }
            let endpoint = state.connection.endpoint();
            let masker = crate::build_secret_masker(&state.config, &endpoint);
            let chat = state.chat.clone();
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let spend = state.spend.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = entropy::distill_project_memory_with_masker(
                    &endpoint,
                    &chat,
                    &root,
                    focus.as_deref(),
                    Some(&masker),
                )
                .await
                .inspect(|r| {
                    if r.usage.is_some() {
                        spend.record_usage(&endpoint.model, &endpoint.completions_url, r.usage);
                    }
                })
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::LearnMemoryFinished {
                    seq: ws_seq,
                    result: res,
                });
            });
        }
        CommandAction::CommitSplit { focus } => start_commit_split(state, focus, tx),
        CommandAction::SuggestChatTitle => {
            if refuse_when_budget_exhausted(state, "/title") {
                return LoopEffect::None;
            }
            let endpoint = state.connection.endpoint();
            let title_ep = state
                .config
                .resolve_classifier_endpoint(&endpoint)
                .unwrap_or(endpoint);
            let masker = crate::build_secret_masker(&state.config, &title_ep);
            let digest = masker
                .mask(&entropy::workflows::chat_title_digest(&state.chat, 2_000))
                .into_owned();
            let chat_id = state.chat.id.clone();
            let spend = state.spend.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let result = entropy::workflows::suggest_chat_title(&title_ep, &digest)
                    .await
                    .map(|(title, usage)| {
                        spend.record_usage(&title_ep.model, &title_ep.completions_url, Some(usage));
                        title
                    })
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::ChatTitleSuggested { chat_id, result });
            });
        }
        CommandAction::ImportSkills { options } => {
            let root = state.workspace_root.clone();
            let ws_seq = state.workspace_seq;
            let home_dir = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf());
            let endpoint = state
                .connection
                .is_ready()
                .then(|| state.connection.endpoint());
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = entropy::execute_skill_import(options, root, home_dir, None, endpoint).await;
                let _ = tx.send(TuiEvent::SkillImportFinished {
                    seq: ws_seq,
                    result: res,
                });
            });
        }
        CommandAction::McpAuth { server } => {
            let Some(srv_cfg) = state.config.mcp.get(&server).cloned() else {
                state.push_notice(format!("Unknown MCP server `{server}`."), true);
                return LoopEffect::None;
            };
            let ws_seq = state.workspace_seq;
            let tx = tx.clone();
            tokio::spawn(async move {
                let tx_url = tx.clone();
                let srv_for_url = server.clone();
                let on_url = move |url: &str| {
                    let _ = tx_url.send(TuiEvent::Notice {
                        message: format!(
                            "Open this URL in your browser to authorize MCP `{srv_for_url}`:\n  {url}"
                        ),
                        is_error: false,
                    });
                };
                match entropy::authorize_mcp_oauth(&server, &srv_cfg, None, true, Some(&on_url)).await {
                    Ok(outcome) => {
                        let _ = tx.send(TuiEvent::Notice {
                            message: format!(
                                "Authorized MCP `{}` (saved to {}). Reconnecting MCP servers…",
                                outcome.server_name,
                                outcome.store_path.display()
                            ),
                            is_error: false,
                        });
                        // Defer `mcp_seq` bump + reconnect to the main TUI loop so `minimal_context`,
                        // `mcp_pending`, and workspace changes stay consistent (and a failed OAuth
                        // attempt never drops an in-flight startup `McpReady`).
                        let _ = tx.send(TuiEvent::McpAuthSucceeded { seq: ws_seq });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::Notice {
                            message: format!("MCP OAuth failed for `{server}`: {e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::McpReconnect => {
            crate::spawn_mcp_connect_with_pending(state, tx);
        }
        CommandAction::ApplyWorkspaceTrust {
            reconnect_mcp,
            connect,
        } => {
            if reconnect_mcp {
                crate::spawn_mcp_connect_with_pending(state, tx);
            }
            if let Some(mut spec) = connect {
                if spec.workspace_root.is_none() {
                    spec.workspace_root = Some(state.workspace_root.clone());
                }
                state.connection.connecting = true;
                state.pin_after_connect = false;
                state.persist_after_connect = false;
                state.persist_api_key_after_connect = false;
                state.connect_seq = state.connect_seq.wrapping_add(1);
                state.broadcast_connect_seq = Some(state.connect_seq);
                state.models_seq = state.models_seq.wrapping_add(1);
                let connect_seq = state.connect_seq;
                let tx = tx.clone();
                let ext_rt = state.external_harness.clone();
                tokio::spawn(async move {
                    let (conn, tools) = resolve_connection_spec_with_tools(spec).await;
                    if let Some(ext) = conn.external_harness.as_deref()
                        && !tools.is_empty()
                    {
                        ext_rt.record_tools(ext, tools);
                    }
                    let _ = tx.send(TuiEvent::Connected {
                        seq: connect_seq,
                        chat_id: None,
                        connection: Box::new(conn),
                    });
                });
            }
        }
        CommandAction::WorkspaceChanged {
            reconnect_mcp,
            connect,
        } => {
            let ws_seq = state.workspace_seq;
            let root = state.workspace_root.clone();
            let trusted = state.is_workspace_trusted();
            {
                let root_sk = root.clone();
                let tx_sk = tx.clone();
                tokio::task::spawn_blocking(move || {
                    let global_dirs = entropy::skills::default_global_dirs();
                    let discovered =
                        entropy::skills::discover_in_with_trust(Some(&root_sk), &global_dirs, trusted);
                    let _ = tx_sk.send(TuiEvent::SkillsLoaded {
                        seq: ws_seq,
                        skills: discovered,
                    });
                });
            }
            {
                let root_idx = root.clone();
                let path_rules = state.config.permissions.path_boundary_rules();
                let tx_idx = tx.clone();
                tokio::task::spawn_blocking(move || {
                    let indexed =
                        entropy::files::index_workspace_files_with_rules(&root_idx, &path_rules);
                    let _ = tx_idx.send(TuiEvent::FilesIndexed {
                        seq: ws_seq,
                        files: indexed,
                    });
                });
            }
            spawn_git_probe(&root, ws_seq, tx);
            if reconnect_mcp {
                crate::spawn_mcp_connect_with_pending(state, tx);
            }
            if let Some(mut spec) = connect {
                if spec.workspace_root.is_none() {
                    spec.workspace_root = Some(state.workspace_root.clone());
                }
                state.connection.connecting = true;
                state.pin_after_connect = false;
                state.persist_after_connect = false;
                state.persist_api_key_after_connect = false;
                state.connect_seq = state.connect_seq.wrapping_add(1);
                state.broadcast_connect_seq = Some(state.connect_seq);
                state.models_seq = state.models_seq.wrapping_add(1);
                let connect_seq = state.connect_seq;
                let tx = tx.clone();
                let ext_rt = state.external_harness.clone();
                tokio::spawn(async move {
                    let (conn, tools) = resolve_connection_spec_with_tools(spec).await;
                    if let Some(ext) = conn.external_harness.as_deref()
                        && !tools.is_empty()
                    {
                        ext_rt.record_tools(ext, tools);
                    }
                    let _ = tx.send(TuiEvent::Connected {
                        seq: connect_seq,
                        chat_id: None,
                        connection: Box::new(conn),
                    });
                });
            }
        }
        CommandAction::SearchSessions { query } => {
            spawn_session_search(state, query, tx, false);
        }
        CommandAction::CheckUpdate => {
            let tx = tx.clone();
            tokio::spawn(async move {
                struct CheckUpdateDropGuard {
                    tx: mpsc::UnboundedSender<TuiEvent>,
                    done: bool,
                }
                impl Drop for CheckUpdateDropGuard {
                    fn drop(&mut self) {
                        if !self.done {
                            let _ = self.tx.send(TuiEvent::UpdateCheckFinished {
                                result: Err("internal error: update check task panicked".into()),
                                silent: false,
                            });
                        }
                    }
                }
                let mut guard = CheckUpdateDropGuard {
                    tx: tx.clone(),
                    done: false,
                };
                let result = entropy::check_for_update(true)
                    .await
                    .map_err(|e| format!("{e:#}"));
                guard.done = true;
                let _ = tx.send(TuiEvent::UpdateCheckFinished {
                    result,
                    silent: false,
                });
            });
        }
        CommandAction::PerformUpdate(options) => {
            let tx = tx.clone();
            let tx_prog = tx.clone();
            tokio::spawn(async move {
                struct PerformUpdateDropGuard {
                    tx: mpsc::UnboundedSender<TuiEvent>,
                    done: bool,
                }
                impl Drop for PerformUpdateDropGuard {
                    fn drop(&mut self) {
                        if !self.done {
                            let _ = self.tx.send(TuiEvent::UpdateInstallFinished {
                                result: Err("internal error: update install task panicked".into()),
                            });
                        }
                    }
                }
                let mut guard = PerformUpdateDropGuard {
                    tx: tx.clone(),
                    done: false,
                };
                let result = entropy::perform_update_with_progress(&options, move |progress| {
                    let _ = tx_prog.send(TuiEvent::UpdateProgress(progress));
                })
                .await
                .map_err(|e| format!("{e:#}"));
                guard.done = true;
                let _ = tx.send(TuiEvent::UpdateInstallFinished { result });
            });
        }
    }
    LoopEffect::None
}

/// Offloads full-text chat search onto Tokio's blocking thread pool with debouncing (~120ms for
/// interactive typing) and generation-based cancellation so superseded keystrokes never saturate
/// Tokio's blocking pool or deliver stale results.
pub(super) fn spawn_session_search(
    state: &mut AppState,
    query: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
    debounce: bool,
) {
    state.search_seq = state.search_seq.wrapping_add(1);
    let seq = state.search_seq;
    let cancel_gen = state.search_cancel_gen.clone();
    cancel_gen.store(seq, Ordering::Release);
    let store = state.store.clone();
    let project_id = state.project_id.clone();
    let tx = tx.clone();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            if debounce {
                tokio::time::sleep(Duration::from_millis(120)).await;
                if cancel_gen.load(Ordering::Acquire) != seq {
                    return;
                }
            }
            let cancel_for_blocking = cancel_gen.clone();
            let q_for_blocking = query.clone();
            let res = tokio::task::spawn_blocking(move || {
                if cancel_for_blocking.load(Ordering::Acquire) != seq {
                    return None;
                }
                let hits = store.search(&project_id, &q_for_blocking, 30);
                if cancel_for_blocking.load(Ordering::Acquire) != seq {
                    return None;
                }
                Some(hits)
            })
            .await;
            if let Ok(Some(hits)) = res
                && cancel_gen.load(Ordering::Acquire) == seq
            {
                let _ = tx.send(TuiEvent::SearchResults { seq, query, hits });
            }
        });
    }
}

/// Extracts the most recent non-empty user message text from `chat` for `Esc`-to-edit recovery
/// when interrupting a turn that has not yet mutated files.
pub(super) fn extract_last_user_prompt_text(chat: &entropy::Chat) -> Option<String> {
    for msg in chat.messages.iter().rev() {
        if msg["role"].as_str() != Some("user") {
            continue;
        }
        let text = match &msg["content"] {
            serde_json::Value::String(s) => s.trim().to_string(),
            serde_json::Value::Array(parts) => parts
                .iter()
                .filter(|p| {
                    !p.get("entropy_meta")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false)
                        && !p
                            .get("superviser_meta")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                })
                .filter_map(|p| {
                    (p["type"].as_str() == Some("text"))
                        .then(|| p["text"].as_str())
                        .flatten()
                })
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string(),
            _ => String::new(),
        };
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

/// Parses CLI arguments passed to `/<server>:<prompt> [args]` into a JSON object matching the
/// prompt's declared arguments (`key=value` pairs, JSON object, or positional mapping to the first
/// declared argument).
pub(crate) fn parse_mcp_prompt_cli_args(
    raw: &str,
    info: Option<&entropy::McpPromptInfo>,
) -> serde_json::Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return serde_json::json!({});
    }
    if trimmed.starts_with('{')
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
        && v.is_object()
    {
        return v;
    }
    let mut map = serde_json::Map::new();
    let mut positional: Vec<String> = Vec::new();
    let mut all_kv = true;
    for tok in split_mcp_prompt_tokens(trimmed) {
        if let Some((k, v)) = tok.split_once('=')
            && !k.is_empty()
            && k.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            let cleaned = v
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                .unwrap_or(v);
            map.insert(k.to_string(), serde_json::Value::String(cleaned.to_string()));
        } else {
            all_kv = false;
            positional.push(tok);
        }
    }
    if all_kv && !map.is_empty() {
        return serde_json::Value::Object(map);
    }
    if let Some(info) = info
        && !info.arguments.is_empty()
    {
        if map.is_empty() {
            // Single positional string goes to the first declared argument (or first required).
            let target = info
                .arguments
                .iter()
                .find(|a| a.required)
                .unwrap_or(&info.arguments[0]);
            map.insert(
                target.name.clone(),
                serde_json::Value::String(trimmed.to_string()),
            );
        } else if !positional.is_empty()
            && let Some(target) = info.arguments.iter().find(|a| !map.contains_key(&a.name))
        {
            map.insert(
                target.name.clone(),
                serde_json::Value::String(positional.join(" ")),
            );
        }
    }
    serde_json::Value::Object(map)
}

/// Splits CLI-style MCP prompt arguments on whitespace while preserving single- and double-quoted
/// substrings (e.g. `query="hello world" limit=5` -> `["query=\"hello world\"", "limit=5"]`).
fn split_mcp_prompt_tokens(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for ch in input.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quote != Some('\'') {
            escaped = true;
            continue;
        }
        if let Some(q) = in_quote {
            cur.push(ch);
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_quote = Some(ch);
                cur.push(ch);
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if escaped {
        cur.push('\\');
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Spawns an asynchronous `/compact` task for the active foreground chat, guarded by
/// `SessionManager` and `compact_seq` cancellation/staleness protection.
pub(crate) fn start_compact_task(
    state: &mut AppState,
    focus: Option<String>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    start_compact_task_with(state, focus, None, tx);
}

/// [`start_compact_task`] with an optional partial-compaction cut: when `before_index` is set,
/// only the turns before that user message are summarized and later turns stay verbatim.
/// Refuses a model-calling command once the session spending cap is exhausted (free local
/// endpoints are never capped). Returns `true` when the command must not run.
fn refuse_when_budget_exhausted(state: &mut AppState, what: &str) -> bool {
    if !state.spend.is_exhausted() {
        return false;
    }
    state.push_notice(
        format!(
            "Session spending cap reached ({}). `{what}` not run. {}",
            state.spend.snapshot().short_label(),
            entropy::budget::RAISE_HINT
        ),
        true,
    );
    true
}

pub(crate) fn start_compact_task_with(
    state: &mut AppState,
    focus: Option<String>,
    before_index: Option<usize>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    if refuse_when_budget_exhausted(state, "/compact") {
        return;
    }
    let chat = state.chat.clone();
    let chat_id = chat.id.clone();
    let sessions = state.sessions.clone();
    let (stopped, _steer_rx, _follow_up_rx) =
        match sessions.begin_turn(&chat_id, &state.project_id) {
            Ok(t) => t,
            Err(e) => {
                state.push_notice(format!("Cannot compact right now: {e:#}"), true);
                return;
            }
        };
    state.busy = true;
    state.busy_label = Some("compacting…".into());
    state.turn_started_at = Some(std::time::Instant::now());
    let seq = state.allocate_compact_seq();
    spawn_compact_task_for_chat(
        state.store.clone(),
        sessions,
        state.external_harness.clone(),
        state.workspace_root.clone(),
        state.connection.clone(),
        state.connection.effective_compaction(&state.config),
        chat,
        focus,
        before_index,
        seq,
        stopped,
        tx.clone(),
        state.spend.clone(),
    );
}

/// Spawns an asynchronous `/compact` task for a parked background thread without disturbing
/// foreground `active_turn_id` / `compact_seq`. Returns `true` if the task was started.
pub(crate) fn start_background_compact_task(
    state: &mut AppState,
    chat_id: &str,
    focus: Option<String>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> bool {
    let Some((chat, conn)) = state
        .background_threads
        .get(chat_id)
        .map(|bg| (bg.chat.clone(), bg.connection.clone()))
    else {
        return false;
    };
    let sessions = state.sessions.clone();
    let (stopped, _steer_rx, _follow_up_rx) =
        match sessions.begin_turn(chat_id, &state.project_id) {
            Ok(t) => t,
            Err(e) => {
                if let Some(bg) = state.background_threads.get_mut(chat_id) {
                    bg.push_notice(format!("Cannot compact right now: {e:#}"), true);
                    bg.unread = true;
                }
                return false;
            }
        };
    let seq = state.next_unique_compact_seq();
    if let Some(bg) = state.background_threads.get_mut(chat_id) {
        bg.busy = true;
        bg.busy_label = Some("compacting…".into());
        bg.turn_started_at = Some(std::time::Instant::now());
        bg.compact_seq = seq;
        if bg.last_error.is_none() {
            bg.unread = false;
        }
    }
    spawn_compact_task_for_chat(
        state.store.clone(),
        sessions,
        state.external_harness.clone(),
        state.workspace_root.clone(),
        conn.clone(),
        conn.effective_compaction(&state.config),
        chat,
        focus,
        None,
        seq,
        stopped,
        tx.clone(),
        state.spend.clone(),
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn spawn_compact_task_for_chat(
    store: entropy::ChatStore,
    sessions: std::sync::Arc<entropy::SessionManager>,
    external_harness: std::sync::Arc<crate::harness::ExternalHarnessRuntime>,
    workspace_root: std::path::PathBuf,
    connection: crate::connect::Connection,
    compaction_cfg: entropy::CompactionConfig,
    mut chat: entropy::Chat,
    focus: Option<String>,
    before_index: Option<usize>,
    seq: u64,
    mut stopped: tokio::sync::watch::Receiver<bool>,
    tx: mpsc::UnboundedSender<TuiEvent>,
    spend: std::sync::Arc<entropy::budget::SpendTracker>,
) {
    let chat_id = chat.id.clone();
    if let Some(ext_spec) = connection.external_harness.as_deref().cloned() {
        tokio::spawn(async move {
            struct ExtCompactGuard {
                sessions: std::sync::Arc<entropy::SessionManager>,
                seq: u64,
                chat_id: String,
                tx: Option<mpsc::UnboundedSender<TuiEvent>>,
            }
            impl Drop for ExtCompactGuard {
                fn drop(&mut self) {
                    if let Some(tx) = self.tx.take() {
                        self.sessions.end_turn(&self.chat_id);
                        let _ = tx.send(TuiEvent::ExternalCompactFinished {
                            seq: self.seq,
                            chat_id: self.chat_id.clone(),
                            result: Err("internal error: compaction task panicked".into()),
                        });
                    }
                }
            }
            let mut guard = ExtCompactGuard {
                sessions: sessions.clone(),
                seq,
                chat_id: chat_id.clone(),
                tx: Some(tx.clone()),
            };
            let res = match external_harness
                .compact_session(&ext_spec, &workspace_root, &chat, Some(&mut stopped))
                .await
            {
                Ok(msg) => Ok(msg),
                Err(_) if *stopped.borrow() => Err("Compaction cancelled.".into()),
                Err(e) => Err(format!("{e:#}")),
            };
            sessions.end_turn(&chat_id);
            guard.tx = None;
            let _ = tx.send(TuiEvent::ExternalCompactFinished {
                seq,
                chat_id,
                result: res,
            });
        });
        return;
    }

    let endpoint = connection.endpoint();
    tokio::spawn(async move {
        struct CompactTaskGuard {
            sessions: std::sync::Arc<entropy::SessionManager>,
            seq: u64,
            chat_id: String,
            tx: Option<mpsc::UnboundedSender<TuiEvent>>,
        }
        impl Drop for CompactTaskGuard {
            fn drop(&mut self) {
                if let Some(tx) = self.tx.take() {
                    self.sessions.end_turn(&self.chat_id);
                    let _ = tx.send(TuiEvent::CompactFinished {
                        seq: self.seq,
                        chat_id: self.chat_id.clone(),
                        result: Err("internal error: compaction task panicked".into()),
                    });
                }
            }
        }
        let mut guard = CompactTaskGuard {
            sessions: sessions.clone(),
            seq,
            chat_id: chat_id.clone(),
            tx: Some(tx.clone()),
        };
        // Compaction summary requests don't report usage; record an estimate so the
        // spending cap sees this (often large) request.
        let prev_checkpoint = chat
            .compaction
            .as_ref()
            .map(|c| (c.before_index, c.summary.len()));
        let compaction = async {
            match before_index {
                Some(idx) => {
                    compact_chat_before(&store, &endpoint, &mut chat, idx, focus.as_deref()).await
                }
                None => {
                    compact_chat_with_config(
                        &store,
                        &endpoint,
                        &mut chat,
                        4,
                        focus.as_deref(),
                        &compaction_cfg,
                    )
                    .await
                }
            }
        };
        let res = tokio::select! {
            r = compaction => {
                r.map_err(|e| format!("{e:#}"))
            }
            _ = stopped.wait_for(|s| *s) => Err("Compaction cancelled.".into()),
        };
        if let Ok(Some(summary)) = &res
            && let Some(new_split) = chat.compaction.as_ref().map(|c| c.before_index)
        {
            let (from, prev_chars) = prev_checkpoint.unwrap_or((0, 0));
            let usage =
                entropy::estimate_compaction_usage(&chat, from, new_split, prev_chars, summary);
            spend.record_usage(&endpoint.model, &endpoint.completions_url, Some(usage));
        }
        sessions.end_turn(&chat_id);
        guard.tx = None;
        let _ = tx.send(TuiEvent::CompactFinished {
            seq,
            chat_id,
            result: res,
        });
    });
}

/// Cancels all running sub-agents belonging to the active chat (falling back to any unscoped
/// active sub-agent IDs tracked in `state.subagent_order`) without stopping the parent turn.
pub(super) fn cancel_all_active_subagents(state: &mut AppState) {
    let mut cancelled = state.sessions.cancel_all_subagents_for_chat(&state.chat.id);
    for sub_id in &state.subagent_order {
        if state
            .active_subagents
            .get(sub_id)
            .is_some_and(|s| s.is_running())
            && state.sessions.cancel_subagent_for_chat(&state.chat.id, sub_id)
        {
            // Already signalled by `cancel_all_subagents_for_chat` above if chat-scoped; only
            // fall back for legacy unscoped keys below.
            continue;
        }
        if state
            .active_subagents
            .get(sub_id)
            .is_some_and(|s| s.is_running())
            && state.sessions.cancel_subagent(sub_id)
        {
            cancelled += 1;
        }
    }
    if cancelled > 0 {
        let noun = if cancelled == 1 {
            "sub-agent"
        } else {
            "sub-agents"
        };
        state.push_notice(format!("Cancelling {cancelled} running {noun}…"), false);
    } else {
        state.push_notice("No running sub-agents to cancel.", false);
    }
}

/// Parses optional inline reasoning/verbosity override flags from `/review` arguments:
/// `--effort=<val>` / `--think=<val>`, `--summary=<val>` / `--reasoning-summary=<val>`,
/// and `--verbosity=<val>`. Unrecognized tokens remain in the returned review target/focus string.
pub(crate) fn parse_review_overrides(
    raw: &str,
) -> (
    String,
    Option<entropy::ReasoningEffort>,
    Option<entropy::ReasoningSummary>,
    Option<entropy::TextVerbosity>,
) {
    let mut effort = None;
    let mut summary = None;
    let mut verbosity = None;
    let mut kept: Vec<&str> = Vec::new();
    let mut iter = raw.split_whitespace().peekable();
    while let Some(tok) = iter.next() {
        if let Some(val) = tok
            .strip_prefix("--effort=")
            .or_else(|| tok.strip_prefix("--think="))
            && let Some(parsed) = entropy::ReasoningEffort::parse(val)
        {
            effort = Some(parsed);
            continue;
        }
        if matches!(tok, "--effort" | "--think")
            && let Some(&next) = iter.peek()
            && let Some(parsed) = entropy::ReasoningEffort::parse(next)
        {
            iter.next();
            effort = Some(parsed);
            continue;
        }
        if let Some(val) = tok
            .strip_prefix("--summary=")
            .or_else(|| tok.strip_prefix("--reasoning-summary="))
            && let Some(parsed) = entropy::ReasoningSummary::parse(val)
        {
            summary = Some(parsed);
            continue;
        }
        if matches!(tok, "--summary" | "--reasoning-summary")
            && let Some(&next) = iter.peek()
            && let Some(parsed) = entropy::ReasoningSummary::parse(next)
        {
            iter.next();
            summary = Some(parsed);
            continue;
        }
        if let Some(val) = tok.strip_prefix("--verbosity=")
            && let Some(parsed) = entropy::TextVerbosity::parse(val)
        {
            verbosity = Some(parsed);
            continue;
        }
        if tok == "--verbosity"
            && let Some(&next) = iter.peek()
            && let Some(parsed) = entropy::TextVerbosity::parse(next)
        {
            iter.next();
            verbosity = Some(parsed);
            continue;
        }
        kept.push(tok);
    }
    (kept.join(" "), effort, summary, verbosity)
}

pub(super) fn spawn_worktrees_refresh(state: &AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let root = state.workspace_root.clone();
    let store = state.store.clone();
    let seq = state.workspace_seq;
    let tx = tx.clone();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let worktrees = tokio::task::spawn_blocking(move || {
                entropy::list_git_worktrees(&root)
                    .into_iter()
                    .map(|wt| {
                        let wt_pid = entropy::project_id_for_path(&wt.path);
                        let wt_sessions = store.list(&wt_pid);
                        let session_count = wt_sessions.len();
                        let latest_session = wt_sessions.into_iter().next();
                        crate::state::WorktreeSessionEntry {
                            path: wt.path,
                            branch: wt.branch,
                            head_short: wt.head_short,
                            is_current: wt.is_current,
                            session_count,
                            latest_session,
                        }
                    })
                    .collect()
            })
            .await
            .unwrap_or_default();
            let _ = tx.send(TuiEvent::WorktreesLoaded { seq, worktrees });
        });
    }
}

pub(super) fn spawn_stats_refresh(state: &AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let store = state.store.clone();
    let pricing = state.config.model_pricing.clone();
    let tx = tx.clone();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let summary = tokio::task::spawn_blocking(move || {
                let usage_store = entropy::UsageStore::for_chat_store(&store);
                let ledger = usage_store.load_or_backfill(&store);
                entropy::UsageStatsSummary::build(&ledger, &pricing)
            })
            .await
            .unwrap_or_default();
            let _ = tx.send(TuiEvent::StatsLoaded {
                summary: Box::new(summary),
            });
        });
    }
}

/// Starts `/commit split`: takes the working-tree snapshot on a blocking task (it runs several
/// git commands and hashes untracked files) and reports back via
/// [`TuiEvent::CommitSplitSnapshotted`]; [`launch_commit_split`] then starts the agent turn.
fn start_commit_split(
    state: &mut AppState,
    focus: Option<String>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    if state.busy {
        state.push_notice(
            "Wait for the current turn to finish before running `/commit split`.",
            true,
        );
        return;
    }
    if let Some(other) = state.commit_split_in_progress() {
        let where_ = if other == state.chat.id {
            "in this thread".to_string()
        } else {
            let title = state
                .background_threads
                .get(&other)
                .map(|bg| crate::state::truncate_inline(&bg.chat.title, 28))
                .unwrap_or_else(|| "another thread".into());
            format!("in thread \"{title}\"")
        };
        state.push_notice(
            format!(
                "Another `/commit split` is still in progress {where_}. Wait for it to finish and be verified before starting a new one."
            ),
            true,
        );
        return;
    }
    let root = state.workspace_root.clone();
    let chat_id = state.chat.id.clone();
    let seq = state.workspace_seq;
    state.commit_split_starting = Some(chat_id.clone());
    state.push_notice("`/commit split`: saving a snapshot of the working tree…", false);
    let tx = tx.clone();
    tokio::spawn(async move {
        let snap_root = root.clone();
        let result = tokio::task::spawn_blocking(move || git::snapshot_working_tree(&snap_root))
            .await
            .map_err(|e| anyhow::anyhow!("snapshot task failed: {e}"))
            .and_then(|r| r)
            .map(Box::new)
            .map_err(|e| format!("{e:#}"));
        let _ = tx.send(TuiEvent::CommitSplitSnapshotted {
            seq,
            chat_id,
            root,
            focus,
            result,
        });
    });
}

/// Launches the `/commit split` agent turn once its snapshot is ready (called from the main loop),
/// arming post-turn verification against the snapshot.
pub(crate) fn launch_commit_split(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let Some(launch) = state.commit_split_launch.take() else {
        return;
    };
    if launch.chat_id != state.chat.id || state.busy {
        state.push_notice_to_chat(
            &launch.chat_id,
            "`/commit split` was not started because another turn began while the snapshot was taken; nothing was changed. Run it again.",
            true,
        );
        return;
    }
    let snapshot = launch.snapshot;
    let mut notice = format!(
        "Saved working-tree snapshot `{}` (`{}`); the agent will split changes into commits and the result is verified against it.",
        &snapshot.commit[..snapshot.commit.len().min(10)],
        git::COMMIT_SPLIT_BACKUP_REF
    );
    if !snapshot.left_untracked.is_empty() {
        notice.push_str(&format!(
            " {} untracked file{} (likely secrets, junk, large files, or `git rm --cached`) will be left untracked.",
            snapshot.left_untracked.len(),
            if snapshot.left_untracked.len() == 1 { "" } else { "s" }
        ));
    }
    state.push_notice(notice, false);
    let prompt = entropy::workflows::commit_split_prompt(&snapshot, launch.focus.as_deref());
    let chat_id = launch.chat_id;
    submit_user_message(state, prompt, tx);
    if state.busy && state.chat.id == chat_id {
        state.commit_split_pending = Some(crate::state::CommitSplitPending {
            chat_id,
            turn_id: state.active_turn_id,
            workspace_seq: state.workspace_seq,
            root: launch.root,
            snapshot,
        });
    } else {
        state.push_notice("`/commit split` did not start; nothing was changed.", true);
    }
}

/// Spawns verification for a finished `/commit split` turn (if any) and reports the outcome.
pub(crate) fn spawn_commit_split_verification(
    state: &mut AppState,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let Some(pending) = state.commit_split_verify.take() else {
        return;
    };
    // Hold this thread's queued work until the check has run (see `flush_queued_work`).
    state.commit_split_verifying = Some(pending.chat_id.clone());
    let tx = tx.clone();
    tokio::spawn(async move {
        let root = pending.root.clone();
        let snapshot = pending.snapshot.clone();
        let res = tokio::task::spawn_blocking(move || git::verify_commit_split(&root, &snapshot))
            .await
            .map_err(|e| anyhow::anyhow!("verification task failed: {e}"))
            .and_then(|r| r);
        let (message, is_error) = match res {
            Ok(report) => (report.to_markdown(), report.has_problems()),
            Err(e) => (
                format!(
                    "`/commit split` verification failed: {e:#}. Your original working tree is saved as commit `{}` (`{}`); inspect with `git diff {}`.",
                    &pending.snapshot.commit[..pending.snapshot.commit.len().min(10)],
                    git::COMMIT_SPLIT_BACKUP_REF,
                    &pending.snapshot.commit[..pending.snapshot.commit.len().min(10)],
                ),
                true,
            ),
        };
        let (summary, changed_files) = match git::status_summary_with_files(&pending.root).await {
            Some((s, files)) => (Some(s), files),
            None => (None, Vec::new()),
        };
        let _ = tx.send(TuiEvent::GitUpdated {
            seq: pending.workspace_seq,
            summary,
            changed_files,
        });
        let _ = tx.send(TuiEvent::CommitSplitVerified {
            chat_id: pending.chat_id,
            message,
            is_error,
        });
    });
}
