//! Headless CLI execution (`-p` / `--output text|jsonl`) for scripting and benchmarks.

use std::io::{self, IsTerminal as _, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::bail;
use entropy::{
    ApprovalPolicy, Chat, ChatStore, EntropyConfig, EventSink, HarnessEvent, ImageAttachment,
    LspManager, McpManager, SandboxMode, SessionManager, build_user_message, run_turn,
};

use crate::connect;
use crate::state::WorkspaceCapabilities;
use crate::{OutputFormat, TurnHostOverrides, build_turn_config_with_host, filter_allowed_mcp_servers};

pub(crate) fn format_headless_text(text: &str, is_tty: bool, multiline: bool) -> String {
    if !is_tty {
        text.to_string()
    } else if multiline {
        crate::ui::format::sanitize_terminal_multiline(text)
    } else {
        crate::ui::format::sanitize_terminal_text(text)
    }
}

struct StdoutSink {
    verbosity: entropy::TextVerbosity,
}

impl EventSink for StdoutSink {
    fn emit(&self, event: HarnessEvent) {
        match event {
            HarnessEvent::Message { message, .. } => {
                if message["role"].as_str() == Some("assistant") {
                    if self.verbosity == entropy::TextVerbosity::High
                        && let Some(reasoning) = message["reasoning_content"]
                            .as_str()
                            .or_else(|| message["reasoning"].as_str())
                        && !reasoning.trim().is_empty()
                    {
                        let err = io::stderr();
                        let rendered = format_headless_text(reasoning.trim(), err.is_terminal(), true);
                        let _ = writeln!(err.lock(), "[reasoning]\n{rendered}");
                    }
                    if let Some(text) = message["content"].as_str()
                        && !text.trim().is_empty()
                    {
                        let out = io::stdout();
                        let rendered = format_headless_text(text, out.is_terminal(), true);
                        let _ = writeln!(out.lock(), "{rendered}");
                    }
                    if self.verbosity != entropy::TextVerbosity::Low
                        && let Some(calls) = message["tool_calls"].as_array()
                    {
                        let err = io::stderr();
                        let is_tty = err.is_terminal();
                        let mut lock = err.lock();
                        for call in calls {
                            let name = call["function"]["name"].as_str().unwrap_or("tool");
                            let rendered = format_headless_text(name, is_tty, false);
                            let _ = writeln!(lock, "[tool] {rendered}");
                        }
                    }
                }
            }
            HarnessEvent::Notice { text, .. }
                if self.verbosity != entropy::TextVerbosity::Low =>
            {
                let err = io::stderr();
                let rendered = format_headless_text(&text, err.is_terminal(), false);
                let _ = writeln!(err.lock(), "[entropy] {rendered}");
            }
            _ => {}
        }
    }

    fn wants_deltas(&self) -> bool {
        false
    }
}

#[derive(Debug, Default)]
struct JsonlStats {
    steps: usize,
    tool_calls: usize,
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
    first_prompt_tokens: Option<u64>,
    peak_prompt_tokens: u64,
    llm_ms: u64,
    tool_ms: u64,
    estimated_cost_usd: Option<f64>,
}

enum JsonlWriter {
    Sync(std::sync::Mutex<Box<dyn Write + Send>>),
    Async {
        tx: std::sync::Mutex<Option<std::sync::mpsc::SyncSender<Vec<u8>>>>,
        handle: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    },
}

pub(crate) struct JsonlSink {
    stats: std::sync::Mutex<JsonlStats>,
    writer: JsonlWriter,
    /// Optional session spending tracker reported in the terminal summary (`budget`).
    spend: std::sync::Mutex<Option<Arc<entropy::SpendTracker>>>,
}

/// Error returned by headless runs stopped by the `[budget]` / `--max-cost` spending cap
/// (mapped to [`crate::EXIT_BUDGET_EXHAUSTED`] by `main`).
#[derive(Debug)]
pub(crate) struct BudgetExhausted(pub String);

impl std::fmt::Display for BudgetExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BudgetExhausted {}

/// Classifies a headless run outcome for the JSONL summary `finished_reason` field.
pub(crate) fn headless_finished_reason(error: Option<&str>, budget_halted: bool) -> &'static str {
    if budget_halted {
        "budget_exhausted"
    } else {
        match error {
            None => "completed",
            Some("interrupted") => "interrupted",
            Some(_) => "error",
        }
    }
}

impl JsonlSink {
    fn stdout() -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(1024);
        let handle = std::thread::Builder::new()
            .name("entropy-jsonl-stdout".into())
            .spawn(move || {
                let mut out = io::stdout();
                while let Ok(buf) = rx.recv() {
                    if out.write_all(&buf).is_err() || out.flush().is_err() {
                        break;
                    }
                }
            })
            .ok();
        if let Some(handle) = handle {
            Self {
                stats: std::sync::Mutex::new(JsonlStats::default()),
                writer: JsonlWriter::Async {
                    tx: std::sync::Mutex::new(Some(tx)),
                    handle: std::sync::Mutex::new(Some(handle)),
                },
                spend: std::sync::Mutex::new(None),
            }
        } else {
            Self::with_writer(Box::new(io::stdout()))
        }
    }

    pub(crate) fn with_writer(writer: Box<dyn Write + Send>) -> Self {
        Self {
            stats: std::sync::Mutex::new(JsonlStats::default()),
            writer: JsonlWriter::Sync(std::sync::Mutex::new(writer)),
            spend: std::sync::Mutex::new(None),
        }
    }

    /// Attaches the run's spending tracker so the summary reports `budget` and detects
    /// `finished_reason: "budget_exhausted"`.
    pub(crate) fn set_spend_tracker(&self, spend: Arc<entropy::SpendTracker>) {
        *self.spend.lock().unwrap_or_else(|e| e.into_inner()) = Some(spend);
    }

    fn write_json_line<T: serde::Serialize + ?Sized>(&self, value: &T) {
        let mut buf = Vec::with_capacity(256);
        if serde_json::to_writer(&mut buf, value).is_ok() {
            buf.push(b'\n');
            match &self.writer {
                JsonlWriter::Sync(w) => {
                    let mut guard = w.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = guard.write_all(&buf);
                    let _ = guard.flush();
                }
                JsonlWriter::Async { tx, .. } => {
                    let sender = tx.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    if let Some(sender) = sender {
                        let send_fn = || {
                            let _ = sender.send(buf);
                        };
                        if tokio::runtime::Handle::try_current()
                            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
                        {
                            tokio::task::block_in_place(send_fn);
                        } else {
                            send_fn();
                        }
                    }
                }
            }
        }
    }

    /// Drains and joins the background stdout writer thread so all emitted JSONL lines (including
    /// the final summary) are flushed before the headless command exits.
    pub(crate) fn finish(&self) {
        if let JsonlWriter::Async { tx, handle } = &self.writer {
            tx.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(h) = handle.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for JsonlSink {
    fn drop(&mut self) {
        self.finish();
    }
}

impl JsonlSink {

    pub(crate) fn emit_summary(
        &self,
        chat_id: &str,
        connection: &connect::Connection,
        verbosity: entropy::TextVerbosity,
        elapsed: Duration,
        error: Option<&str>,
    ) {
        let summary = {
            let stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
            let cache_hit_pct = if stats.prompt_tokens > 0 && stats.cached_tokens > 0 {
                Some(
                    ((stats.cached_tokens.min(stats.prompt_tokens) as f64 / stats.prompt_tokens as f64)
                        * 100.0)
                        .round() as u64,
                )
            } else {
                None
            };
            let tokens_per_sec = if stats.completion_tokens > 0 && stats.llm_ms > 0 {
                Some(((stats.completion_tokens as f64) / (stats.llm_ms as f64 / 1_000.0) * 10.0).round() / 10.0)
            } else {
                None
            };
            let spend = self
                .spend
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|t| t.snapshot());
            let budget_halted = spend.as_ref().is_some_and(|s| s.halts > 0);
            serde_json::json!({
                "type": "summary",
                "chat": chat_id,
                "model": connection.model,
                "wire": connection.wire.label(),
                "reasoning_effort": connection.reasoning_effort.config_value(),
                "reasoning_summary": connection.reasoning_summary.config_value(),
                "verbosity": verbosity.config_value(),
                "context_window": connection.context_window,
                "steps": stats.steps,
                "tool_calls": stats.tool_calls,
                "first_prompt_tokens": stats.first_prompt_tokens,
                "peak_prompt_tokens": stats.peak_prompt_tokens,
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.total_tokens,
                "cached_tokens": stats.cached_tokens,
                "cache_write_tokens": stats.cache_write_tokens,
                "cache_hit_pct": cache_hit_pct,
                "elapsed_ms": elapsed.as_millis() as u64,
                "llm_ms": stats.llm_ms,
                "tool_ms": stats.tool_ms,
                "tokens_per_sec": tokens_per_sec,
                "estimated_cost_usd": stats.estimated_cost_usd,
                "ok": error.is_none(),
                "error": error,
                "finished_reason": headless_finished_reason(error, budget_halted),
                "budget": spend.as_ref().map(entropy::SpendSnapshot::to_json),
            })
        };
        self.write_json_line(&summary);
    }
}

impl EventSink for JsonlSink {
    fn wants_deltas(&self) -> bool {
        false
    }

    fn emit(&self, event: HarnessEvent) {
        match &event {
            // Skip high-frequency partial text deltas so JSONL traces stay clean & compact.
            HarnessEvent::Delta { .. } => return,
            HarnessEvent::Message { message, .. } => {
                if message["role"].as_str() == Some("assistant") {
                    let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                    stats.steps += 1;
                    if let Some(calls) = message["tool_calls"].as_array() {
                        stats.tool_calls += calls.len();
                    }
                }
            }
            HarnessEvent::Usage {
                used,
                prompt,
                completion,
                cached,
                cache_write,
                estimated,
                ..
            } if !*estimated => {
                let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                let p = if *prompt > 0 { *prompt } else { *used };
                if stats.first_prompt_tokens.is_none() && p > 0 {
                    stats.first_prompt_tokens = Some(p);
                }
                stats.peak_prompt_tokens = stats.peak_prompt_tokens.max(p);
                stats.prompt_tokens = stats.prompt_tokens.saturating_add(p);
                stats.completion_tokens = stats.completion_tokens.saturating_add(*completion);
                stats.total_tokens = stats.total_tokens.saturating_add(*used);
                stats.cached_tokens = stats.cached_tokens.saturating_add(*cached);
                stats.cache_write_tokens = stats.cache_write_tokens.saturating_add(*cache_write);
            }
            HarnessEvent::Metrics { metrics, .. } => {
                let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                stats.llm_ms = stats.llm_ms.saturating_add(metrics.llm_ms);
                stats.tool_ms = stats.tool_ms.saturating_add(metrics.tool_ms);
                if let Some(cost) = metrics.estimated_cost_usd {
                    stats.estimated_cost_usd = Some(stats.estimated_cost_usd.unwrap_or(0.0) + cost);
                }
            }
            _ => {}
        }
        self.write_json_line(&event);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_headless(
    workspace_root: PathBuf,
    store: ChatStore,
    connection: connect::Connection,
    config: EntropyConfig,
    approvals: ApprovalPolicy,
    capabilities: WorkspaceCapabilities,
    plan_mode: bool,
    chat: Chat,
    prompt_text: String,
    images: Vec<ImageAttachment>,
    output: OutputFormat,
    max_steps: usize,
    workspace_trusted: bool,
    persistent: bool,
    ssh_target: Option<entropy::SshTarget>,
) -> anyhow::Result<()> {
    let jsonl_sink = (output == OutputFormat::Jsonl).then(|| Arc::new(JsonlSink::stdout()));
    run_headless_with_jsonl_sink(
        workspace_root,
        store,
        connection,
        config,
        approvals,
        capabilities,
        plan_mode,
        chat,
        prompt_text,
        images,
        jsonl_sink,
        max_steps,
        workspace_trusted,
        persistent,
        ssh_target,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_headless_with_jsonl_sink(
    workspace_root: PathBuf,
    store: ChatStore,
    connection: connect::Connection,
    config: EntropyConfig,
    approvals: ApprovalPolicy,
    capabilities: WorkspaceCapabilities,
    plan_mode: bool,
    mut chat: Chat,
    mut prompt_text: String,
    images: Vec<ImageAttachment>,
    jsonl_sink: Option<Arc<JsonlSink>>,
    max_steps: usize,
    workspace_trusted: bool,
    persistent: bool,
    ssh_target: Option<entropy::SshTarget>,
) -> anyhow::Result<()> {
    let started_at = Instant::now();
    let chat_id = chat.id.clone();
    let spend = Arc::new(entropy::SpendTracker::from_config(&config));
    if let Some(js) = &jsonl_sink {
        js.set_spend_tracker(spend.clone());
    }
    let verbosity = connection.endpoint_for_config(&config).text_verbosity;
    let emit_early_err = |err: anyhow::Error| -> anyhow::Error {
        if let Some(js) = &jsonl_sink {
            let msg = format!("{err:#}");
            js.emit_summary(
                &chat_id,
                &connection,
                verbosity,
                started_at.elapsed(),
                Some(&msg),
            );
            js.finish();
            io::stdout().flush().ok();
        }
        err
    };

    if connection.is_external_harness() {
        let msg = format!(
            "External CLI harness `{}` is not supported in headless `-p` mode; select a native API profile or pass `--url` and `--model`.",
            connection.source_label
        );
        return Err(emit_early_err(anyhow::anyhow!(msg)));
    }
    if !connection.is_ready() {
        let msg = connection
            .startup_warning
            .clone()
            .unwrap_or_else(|| "No model configured. Pass --url and --model.".into());
        if let Some(js) = &jsonl_sink {
            js.emit_summary(
                &chat_id,
                &connection,
                verbosity,
                started_at.elapsed(),
                Some(&msg),
            );
            js.finish();
            io::stdout().flush().ok();
        }
        bail!("{msg}");
    }
    let sandbox = config.sandbox_mode().unwrap_or(SandboxMode::Off);
    let active_model =
        (!connection.model.trim().is_empty()).then_some(connection.model.as_str());
    // `--plan` keeps the Build toolset (so a session's tool list matches across `--plan` and
    // Build runs and prompt caches survive) and refuses side effects at call time. Fixed
    // read-only runs (`--no-edits --no-bash`) and bash-only bases narrow to read-only tools.
    let read_only_caps = !capabilities.edits && !capabilities.bash;
    let plan_mode = plan_mode || read_only_caps;
    let base_toolset = config.effective_toolset(connection.profile.as_deref(), active_model);
    let mut effective_toolset =
        if plan_mode && (read_only_caps || base_toolset.is_bash_only()) {
            base_toolset.for_plan_mode()
        } else {
            base_toolset
        };
    if !capabilities.edits {
        effective_toolset.write = false;
        effective_toolset.edit = false;
        effective_toolset.apply_patch = false;
    }
    if !capabilities.bash {
        effective_toolset.bash = false;
    }
    if !capabilities.subagents {
        effective_toolset.subagent = false;
        effective_toolset.swarm = false;
    }
    let minimal_context =
        effective_toolset.is_bash_only() && capabilities.bash && capabilities.edits && !plan_mode;
    let sessions = Arc::new(SessionManager::new());
    let interrupted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (startup_cancel_tx, mut startup_cancel_rx) = tokio::sync::watch::channel(false);
    let ctrl_c_sessions = sessions.clone();
    let ctrl_c_chat_id = chat_id.clone();
    let interrupted_flag = Arc::clone(&interrupted);
    let ctrl_c_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            interrupted_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = startup_cancel_tx.send(true);
            ctrl_c_sessions.stop(&ctrl_c_chat_id);
        }
    });

    let mcp = if minimal_context || !effective_toolset.mcp {
        None
    } else {
        let stripped_env = entropy::collect_config_secret_env_vars(&config);
        entropy::register_process_stripped_env_vars(&stripped_env);
        let allowed_mcp = filter_allowed_mcp_servers(&config.mcp, capabilities, sandbox);
        if !allowed_mcp.is_empty() {
            tokio::select! {
                res = tokio::time::timeout(
                    std::time::Duration::from_secs(20),
                    McpManager::connect_all_with_stripped_env(
                        &allowed_mcp,
                        &workspace_root,
                        &stripped_env,
                    ),
                ) => match res {
                    Ok(mgr) => Some(Arc::new(mgr)),
                    Err(_) => {
                        eprintln!("entropy: MCP startup timed out after 20s; continuing without MCP tools.");
                        None
                    }
                },
                _ = startup_cancel_rx.wait_for(|v| *v) => {
                    ctrl_c_task.abort();
                    return Err(emit_early_err(anyhow::anyhow!("interrupted")));
                }
            }
        } else {
            None
        }
    };

    let lsp = if minimal_context || !effective_toolset.lsp || !workspace_trusted {
        None
    } else {
        let lsp_auto = entropy::is_lsp_post_edit_mode(config.post_edit_check.as_deref());
        if lsp_auto || !config.lsp.is_empty() {
            let mgr = LspManager::new(&workspace_root, config.lsp.clone(), lsp_auto)
                .with_stripped_env(entropy::collect_config_secret_env_vars(&config));
            mgr.is_active().then(|| Arc::new(mgr))
        } else {
            None
        }
    };

    if entropy::has_special_at_mentions(&prompt_text) {
        let raw = prompt_text.clone();
        let ws_root = workspace_root.clone();
        let lsp_opt = lsp.clone();
        let path_rules = config.permissions.path_boundary_rules();
        let ep_opt = connection.is_ready().then(|| connection.endpoint_for_config(&config));
        let masker = crate::build_config_secret_masker(&config, ep_opt.as_ref());
        tokio::select! {
            res = tokio::task::spawn_blocking(move || {
                entropy::expand_special_at_mentions_with_rules_and_masker(
                    &raw,
                    &ws_root,
                    lsp_opt.as_deref(),
                    &path_rules,
                    Some(&masker),
                )
            }) => {
                if let Ok(expanded) = res {
                    prompt_text = expanded;
                }
            }
            _ = startup_cancel_rx.wait_for(|v| *v) => {
                ctrl_c_task.abort();
                return Err(emit_early_err(anyhow::anyhow!("interrupted")));
            }
        }
    }

    let (stopped, steer_rx, follow_up_rx) = match sessions.begin_turn(&chat_id, &chat.project) {
        Ok(chans) => chans,
        Err(e) => {
            ctrl_c_task.abort();
            return Err(emit_early_err(e));
        }
    };
    if interrupted.load(std::sync::atomic::Ordering::SeqCst) {
        sessions.end_turn(&chat_id);
        ctrl_c_task.abort();
        return Err(emit_early_err(anyhow::anyhow!("interrupted")));
    }
    chat.messages
        .push(build_user_message(&prompt_text, &images, None));
    if let Err(e) = store.save(&mut chat) {
        chat.messages.pop();
        sessions.end_turn(&chat_id);
        ctrl_c_task.abort();
        return Err(emit_early_err(e));
    }

    let project_name = workspace_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace")
        .to_string();
    let project_id = chat.project.clone();
    let discovered_skills = if minimal_context {
        Vec::new()
    } else {
        entropy::skills::discover_in_with_trust(
            Some(&workspace_root),
            &entropy::skills::default_global_dirs(),
            workspace_trusted,
        )
    };
    let (ssh_runner, ssh_fs) = match ssh_target {
        Some(target) => (
            Some(Arc::new(entropy::SshCommandRunner::new(target.clone()))
                as Arc<dyn entropy::CommandRunner>),
            Some(Arc::new(entropy::SshHostFileSystem::new(
                target,
                workspace_root.clone(),
            )) as Arc<dyn entropy::HostFileSystem>),
        ),
        None => (None, None),
    };
    let mut cfg = match build_turn_config_with_host(
        &project_name,
        &project_id,
        &workspace_root,
        store.clone(),
        &connection,
        &config,
        config.post_edit_check.as_deref(),
        mcp,
        lsp,
        &discovered_skills,
        approvals,
        sandbox,
        capabilities,
        Some(sessions.clone()),
        None,
        None,
        true,
        TurnHostOverrides {
            host_fs: ssh_fs,
            runner: ssh_runner.clone(),
            external_runner: ssh_runner.is_some(),
            workspace_trusted,
            goal: chat.goal.clone(),
            pending_mcp: None,
            minimal_context,
            toolset: Some(effective_toolset),
            chat_id: Some(chat.id.clone()),
            spend: Some(spend.clone()),
            plan_mode,
        },
    ) {
        Ok(c) => c,
        Err(e) => {
            ctrl_c_task.abort();
            chat.messages.pop();
            let _ = store.save(&mut chat);
            sessions.end_turn(&chat_id);
            return Err(emit_early_err(e));
        }
    };
    cfg.max_steps = max_steps;
    cfg.persistent = persistent;

    let sink: Arc<dyn EventSink> = match &jsonl_sink {
        Some(js) => js.clone(),
        None => Arc::new(StdoutSink { verbosity }),
    };

    let stopped_check = stopped.clone();
    let mut res = run_turn(
        &sessions,
        sink,
        cfg,
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await;
    ctrl_c_task.abort();
    sessions.end_turn(&chat_id);
    sessions
        .background_processes()
        .stop_all_and_wait(std::time::Duration::from_secs(2))
        .await;
    if (interrupted.load(std::sync::atomic::Ordering::SeqCst) || *stopped_check.borrow()) && res.is_ok() {
        res = Err(anyhow::anyhow!("interrupted"));
    }
    if res.is_ok() && spend.halts() > 0 {
        res = Err(anyhow::Error::new(BudgetExhausted(format!(
            "session spending cap reached ({}); stopped before the next model request. Raise it with `--max-cost <USD>` or `[budget] session_usd`.",
            spend.snapshot().short_label()
        ))));
    }
    if let Some(js) = &jsonl_sink {
        let err_msg = res.as_ref().err().map(|e| format!("{e:#}"));
        js.emit_summary(
            &chat_id,
            &connection,
            verbosity,
            started_at.elapsed(),
            err_msg.as_deref(),
        );
        js.finish();
    }
    io::stdout().flush().ok();
    res
}
