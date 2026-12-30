//! External CLI harness backends (ACP v1 client, native Claude Code CLI, and native Codex CLI).
//!
//! Lets users drive third-party subscription-backed coding CLIs through the Entropy TUI by
//! translating each harness's structured stdio protocol into Entropy's standard [`HarnessEvent`]
//! stream and canonical OpenAI transcript messages (`Chat.messages`).

pub(crate) mod acp_client;
pub(crate) mod claude;
pub(crate) mod codex;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use entropy::{
    ApprovalPolicy, Chat, ChatStore, EventSink, ExternalHarnessKind, ExternalHarnessSpec,
    ExternalSessionMeta, HarnessEvent, ModelInfo, ReasoningEffort, ReasoningSummary, SandboxMode,
    SessionManager, ToolCall, TurnMetrics, find_binary_on_path,
};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::{Mutex, mpsc, watch};

/// Maximum stderr lines retained from an external harness child process for error diagnostics.
pub(crate) const MAX_STDERR_TAIL_LINES: usize = 24;
/// Maximum bytes retained per stderr line from an external harness child process.
const MAX_STDERR_LINE_BYTES: usize = 4 * 1024;
/// Maximum line length accepted from an external harness stdout JSON stream (16 MiB).
pub(crate) const MAX_HARNESS_LINE_BYTES: usize = 16 * 1024 * 1024;
/// Default context window hint when an external harness does not report its context size yet.
pub(crate) const DEFAULT_EXTERNAL_CONTEXT_WINDOW: u64 = 200_000;
/// Maximum warm ACP or Codex child processes kept alive concurrently.
const MAX_HARNESS_SESSIONS: usize = 8;
/// Default timeout for external harness JSON-RPC setup/control requests.
pub(crate) const HARNESS_RPC_TIMEOUT: Duration = Duration::from_secs(30);
/// Grace period after sending a cancel/interrupt before force-killing an unresponsive harness.
pub(crate) const HARNESS_CANCEL_GRACE: Duration = Duration::from_secs(4);

/// Provenance of a tool or capability surfaced in the read-only external-harness `/tools` overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExternalToolSource {
    /// Advertised live by the external harness via protocol probe, init event, or RPC.
    Live,
    /// Observed as an actual tool call in the active thread's transcript.
    Observed,
    /// Reference capability catalog for this harness (when the CLI protocol does not list tools upfront).
    Catalog,
}

impl ExternalToolSource {
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Observed => "seen",
            Self::Catalog => "info",
        }
    }

    pub const fn detail_label(self) -> &'static str {
        match self {
            Self::Live => "LIVE FROM HARNESS",
            Self::Observed => "OBSERVED IN THREAD",
            Self::Catalog => "HARNESS REFERENCE",
        }
    }
}

/// Read-only metadata for a tool or capability provided by an external CLI harness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalToolInfo {
    pub name: String,
    /// Display group in `/tools` (e.g. `"Built-in"`, `"MCP (github)"`, `"Agent Commands"`, `"Capabilities"`, `"Observed"`).
    pub category: String,
    pub source: ExternalToolSource,
    /// Concise one-line description shown in the `/tools` list row.
    pub summary: String,
    /// Detailed tool instructions / description (verbatim from harness when `instructions_from_harness` is true).
    pub instructions: Option<String>,
    /// True when `instructions` was published verbatim by the external harness protocol.
    pub instructions_from_harness: bool,
    /// Optional JSON input schema reported by the external harness (e.g. Codex MCP tools or ACP `_meta`).
    pub input_schema: Option<Value>,
}

/// Result of probing an external CLI harness binary (and optionally discovering its models & tools).
#[derive(Debug, Clone)]
pub struct ExternalProbeResult {
    pub installed: bool,
    pub models: Vec<ModelInfo>,
    pub default_model: Option<String>,
    pub tools: Vec<ExternalToolInfo>,
    pub warning: Option<String>,
}

/// Parameters passed to [`ExternalHarnessRuntime::run_turn`] for one user turn.
pub struct ExternalTurnRequest {
    pub spec: ExternalHarnessSpec,
    pub provider_id: Option<String>,
    pub workspace_root: PathBuf,
    pub prompt: String,
    pub model: Option<String>,
    pub reasoning_effort: ReasoningEffort,
    pub reasoning_summary: ReasoningSummary,
    pub approvals: ApprovalPolicy,
    pub sandbox: SandboxMode,
    pub plan_mode: bool,
    pub store: ChatStore,
}

struct WarmSession<T> {
    proc: Arc<Mutex<T>>,
    last_used: Instant,
}

/// Persistent process manager for warm external CLI harness sessions (ACP & Codex app-server),
/// keyed by `(chat_id, spec, workspace_root)`, plus live-discovered tool catalogs per harness spec.
#[derive(Default)]
pub struct ExternalHarnessRuntime {
    acp_sessions: Mutex<HashMap<SessionKey, WarmSession<acp_client::AcpClientProcess>>>,
    codex_sessions: Mutex<HashMap<SessionKey, WarmSession<codex::CodexClientProcess>>>,
    discovered_tools: std::sync::Mutex<HashMap<HarnessToolsKey, Vec<ExternalToolInfo>>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct HarnessToolsKey {
    kind: ExternalHarnessKind,
    command: String,
    args: Vec<String>,
}

impl HarnessToolsKey {
    fn from_spec(spec: &ExternalHarnessSpec) -> Self {
        Self {
            kind: spec.kind,
            command: spec.command.clone(),
            args: spec.args.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SessionKey {
    chat_id: String,
    kind: ExternalHarnessKind,
    command: String,
    args: Vec<String>,
    workspace_root: PathBuf,
}

impl SessionKey {
    fn new(chat_id: &str, spec: &ExternalHarnessSpec, workspace_root: &Path) -> Self {
        Self {
            chat_id: chat_id.to_string(),
            kind: spec.kind,
            command: spec.command.clone(),
            args: spec.args.clone(),
            workspace_root: workspace_root.to_path_buf(),
        }
    }
}

impl ExternalHarnessRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records or merges live-discovered tools for `spec` so the read-only `/tools` overlay can
    /// immediately show them across all threads sharing that harness.
    pub fn record_tools(&self, spec: &ExternalHarnessSpec, incoming: Vec<ExternalToolInfo>) {
        if incoming.is_empty() {
            return;
        }
        let key = HarnessToolsKey::from_spec(spec);
        let mut guard = self
            .discovered_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let has_live_incoming = incoming
            .iter()
            .any(|t| t.source == ExternalToolSource::Live);
        let entry = guard.entry(key).or_default();
        if has_live_incoming {
            // Once live discovery arrives from the harness, drop static reference catalog
            // placeholders (e.g. ACP `acp-agent-tools` or baseline Claude built-ins).
            entry.retain(|t| t.source != ExternalToolSource::Catalog);
        }
        let has_live_tools = has_live_incoming
            || entry.iter().any(|t| t.source == ExternalToolSource::Live);
        for tool in incoming {
            if has_live_tools && tool.source == ExternalToolSource::Catalog {
                continue;
            }
            if let Some(existing) = entry
                .iter_mut()
                .find(|t| t.name.eq_ignore_ascii_case(&tool.name) && t.category == tool.category)
            {
                if tool.source <= existing.source {
                    existing.source = tool.source;
                }
                if !tool.summary.is_empty()
                    && (existing.summary.is_empty() || tool.instructions_from_harness)
                {
                    existing.summary = tool.summary;
                }
                if tool.instructions.is_some()
                    && (tool.instructions_from_harness || !existing.instructions_from_harness)
                {
                    existing.instructions = tool.instructions;
                    existing.instructions_from_harness = tool.instructions_from_harness;
                }
                if tool.input_schema.is_some() {
                    existing.input_schema = tool.input_schema;
                }
            } else {
                entry.push(tool);
            }
        }
    }

    /// Returns the discovered tools currently cached for `spec` (falling back to the harness's
    /// default reference catalog when no live probe or init event has arrived yet).
    pub fn tools_for(&self, spec: &ExternalHarnessSpec) -> Vec<ExternalToolInfo> {
        let key = HarnessToolsKey::from_spec(spec);
        let guard = self
            .discovered_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(list) = guard.get(&key)
            && !list.is_empty()
        {
            return list.clone();
        }
        default_catalog_tools(spec)
    }

    /// Returns `true` if live tools (beyond the static reference catalog) have been recorded for `spec`.
    pub fn has_live_tools(&self, spec: &ExternalHarnessSpec) -> bool {
        let key = HarnessToolsKey::from_spec(spec);
        let guard = self
            .discovered_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard
            .get(&key)
            .is_some_and(|list| list.iter().any(|t| t.source == ExternalToolSource::Live))
    }

    /// Tears down any warm external harness subprocesses associated with `chat_id`.
    pub async fn invalidate_chat(&self, chat_id: &str) {
        {
            let mut guard = self.acp_sessions.lock().await;
            guard.retain(|k, _| k.chat_id != chat_id);
        }
        {
            let mut guard = self.codex_sessions.lock().await;
            guard.retain(|k, _| k.chat_id != chat_id);
        }
    }

    /// Tears down all warm external harness subprocesses (called on TUI exit or provider switch).
    pub async fn shutdown_all(&self) {
        self.acp_sessions.lock().await.clear();
        self.codex_sessions.lock().await.clear();
    }

    /// Executes one user turn through the configured external CLI harness, emitting standard
    /// [`HarnessEvent`] updates and persisting finalized messages + remote session metadata to `chat`.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_turn(
        &self,
        sessions: &SessionManager,
        sink: Arc<dyn EventSink>,
        req: ExternalTurnRequest,
        chat: &mut Chat,
        stopped: watch::Receiver<bool>,
        steer_rx: mpsc::UnboundedReceiver<Value>,
        follow_up_rx: mpsc::UnboundedReceiver<Value>,
    ) -> anyhow::Result<()> {
        let chat_id = chat.id.clone();
        sink.emit(HarnessEvent::State {
            chat: chat_id.clone(),
            busy: true,
            error: None,
        });

        let result = match req.spec.kind {
            ExternalHarnessKind::Acp => {
                self.run_acp_turn(sessions, &sink, req, chat, stopped, steer_rx, follow_up_rx)
                    .await
            }
            ExternalHarnessKind::ClaudeCode => {
                claude::run_claude_turn(
                    self,
                    sessions,
                    &sink,
                    req,
                    chat,
                    stopped,
                    steer_rx,
                    follow_up_rx,
                )
                .await
            }
            ExternalHarnessKind::Codex => {
                self.run_codex_turn(sessions, &sink, req, chat, stopped, steer_rx, follow_up_rx)
                    .await
            }
        };

        chat_store_best_effort(&chat_id, &result, &sink);
        result
    }

    /// Requests remote context compaction when supported by the active external harness (currently
    /// native Codex `thread/compact/start`). Returns a status message on success.
    pub async fn compact_session(
        &self,
        spec: &ExternalHarnessSpec,
        workspace_root: &Path,
        chat: &Chat,
        stopped: Option<&mut watch::Receiver<bool>>,
    ) -> anyhow::Result<String> {
        match spec.kind {
            ExternalHarnessKind::Codex => {
                let Some(ext) = chat
                    .external_session
                    .as_ref()
                    .filter(|s| s.kind == ExternalHarnessKind::Codex)
                else {
                    bail!("No active Codex session yet — send a prompt first before compacting.");
                };
                let key = SessionKey::new(&chat.id, spec, workspace_root);
                let proc = self
                    .get_or_spawn_codex(key.clone(), spec, workspace_root)
                    .await?;
                let (res, still_alive) = {
                    let mut guard = proc.lock().await;
                    let res = guard
                        .compact_thread(&ext.session_id, workspace_root, stopped)
                        .await;
                    (res, guard.is_alive())
                };
                if res.is_err() || !still_alive {
                    let mut map = self.codex_sessions.lock().await;
                    if map
                        .get(&key)
                        .is_some_and(|e| Arc::ptr_eq(&e.proc, &proc))
                    {
                        map.remove(&key);
                    }
                }
                res?;
                Ok("Requested Codex remote thread compaction (`thread/compact/start`).".into())
            }
            ExternalHarnessKind::ClaudeCode => {
                bail!(
                    "Compaction is managed automatically by Claude Code CLI (send `/compact` only works on native Entropy or Codex CLI)."
                )
            }
            ExternalHarnessKind::Acp => {
                bail!(
                    "Compaction is managed by the external ACP harness (ACP v1 does not expose a standard compact RPC)."
                )
            }
        }
    }

    async fn get_or_spawn_acp(
        &self,
        key: SessionKey,
        spec: &ExternalHarnessSpec,
        workspace_root: &Path,
    ) -> anyhow::Result<Arc<Mutex<acp_client::AcpClientProcess>>> {
        let existing = {
            let mut map = self.acp_sessions.lock().await;
            if let Some(entry) = map.get_mut(&key) {
                entry.last_used = Instant::now();
                Some(Arc::clone(&entry.proc))
            } else {
                None
            }
        };
        if let Some(existing) = existing {
            let alive = {
                let mut proc = existing.lock().await;
                proc.is_alive()
            };
            if alive {
                return Ok(existing);
            }
            let mut map = self.acp_sessions.lock().await;
            if map
                .get(&key)
                .is_some_and(|e| Arc::ptr_eq(&e.proc, &existing))
            {
                map.remove(&key);
            }
        }
        let spawned = acp_client::AcpClientProcess::spawn(spec, workspace_root).await?;
        let arc = Arc::new(Mutex::new(spawned));
        let mut map = self.acp_sessions.lock().await;
        if let Some(raced) = map.get_mut(&key) {
            raced.last_used = Instant::now();
            return Ok(Arc::clone(&raced.proc));
        }
        evict_idle_sessions_if_full(&mut map, MAX_HARNESS_SESSIONS);
        map.insert(
            key,
            WarmSession {
                proc: Arc::clone(&arc),
                last_used: Instant::now(),
            },
        );
        Ok(arc)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_acp_turn(
        &self,
        sessions: &SessionManager,
        sink: &Arc<dyn EventSink>,
        req: ExternalTurnRequest,
        chat: &mut Chat,
        stopped: watch::Receiver<bool>,
        steer_rx: mpsc::UnboundedReceiver<Value>,
        follow_up_rx: mpsc::UnboundedReceiver<Value>,
    ) -> anyhow::Result<()> {
        let key = SessionKey::new(&chat.id, &req.spec, &req.workspace_root);
        let proc = self
            .get_or_spawn_acp(key.clone(), &req.spec, &req.workspace_root)
            .await?;
        let (res, alive) = {
            let mut guard = proc.lock().await;
            let turn_res = guard
                .run_turn(sessions, sink, &req, chat, stopped, steer_rx, follow_up_rx)
                .await;
            let discovered = guard.discovered_tools();
            if !discovered.is_empty() {
                self.record_tools(&req.spec, discovered);
            }
            let alive = guard.is_alive();
            (turn_res, alive)
        };
        if res.is_err() || !alive {
            // Evict the warm process on any turn error, force-kill, or transport taint (timeout,
            // stream desync, line overflow, cancel during RPC, or child death) so subsequent turns
            // respawn cleanly and resume via `chat.external_session`.
            let mut map = self.acp_sessions.lock().await;
            if map
                .get(&key)
                .is_some_and(|e| Arc::ptr_eq(&e.proc, &proc))
            {
                map.remove(&key);
            }
        }
        res
    }

    async fn get_or_spawn_codex(
        &self,
        key: SessionKey,
        spec: &ExternalHarnessSpec,
        workspace_root: &Path,
    ) -> anyhow::Result<Arc<Mutex<codex::CodexClientProcess>>> {
        let existing = {
            let mut map = self.codex_sessions.lock().await;
            if let Some(entry) = map.get_mut(&key) {
                entry.last_used = Instant::now();
                Some(Arc::clone(&entry.proc))
            } else {
                None
            }
        };
        if let Some(existing) = existing {
            let alive = {
                let mut proc = existing.lock().await;
                proc.is_alive()
            };
            if alive {
                return Ok(existing);
            }
            let mut map = self.codex_sessions.lock().await;
            if map
                .get(&key)
                .is_some_and(|e| Arc::ptr_eq(&e.proc, &existing))
            {
                map.remove(&key);
            }
        }
        let spawned = codex::CodexClientProcess::spawn(spec, workspace_root).await?;
        let arc = Arc::new(Mutex::new(spawned));
        let mut map = self.codex_sessions.lock().await;
        if let Some(raced) = map.get_mut(&key) {
            raced.last_used = Instant::now();
            return Ok(Arc::clone(&raced.proc));
        }
        evict_idle_sessions_if_full(&mut map, MAX_HARNESS_SESSIONS);
        map.insert(
            key,
            WarmSession {
                proc: Arc::clone(&arc),
                last_used: Instant::now(),
            },
        );
        Ok(arc)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_codex_turn(
        &self,
        sessions: &SessionManager,
        sink: &Arc<dyn EventSink>,
        req: ExternalTurnRequest,
        chat: &mut Chat,
        stopped: watch::Receiver<bool>,
        steer_rx: mpsc::UnboundedReceiver<Value>,
        follow_up_rx: mpsc::UnboundedReceiver<Value>,
    ) -> anyhow::Result<()> {
        let key = SessionKey::new(&chat.id, &req.spec, &req.workspace_root);
        let proc = self
            .get_or_spawn_codex(key.clone(), &req.spec, &req.workspace_root)
            .await?;
        let (res, alive) = {
            let mut guard = proc.lock().await;
            let turn_res = guard
                .run_turn(sessions, sink, &req, chat, stopped, steer_rx, follow_up_rx)
                .await;
            if turn_res.is_ok()
                && guard.is_alive()
                && !self.has_live_tools(&req.spec)
                && let Ok(tools) = guard.list_tools().await
                && !tools.is_empty()
            {
                self.record_tools(&req.spec, tools);
            }
            let alive = guard.is_alive();
            (turn_res, alive)
        };
        if res.is_err() || !alive {
            // Evict the warm process on any turn error, force-kill, or transport taint so
            // subsequent turns respawn cleanly and resume via `chat.external_session` instead of
            // inheriting a desynchronized stdout.
            let mut map = self.codex_sessions.lock().await;
            if map
                .get(&key)
                .is_some_and(|e| Arc::ptr_eq(&e.proc, &proc))
            {
                map.remove(&key);
            }
        }
        res
    }
}

fn chat_store_best_effort(chat_id: &str, result: &anyhow::Result<()>, sink: &Arc<dyn EventSink>) {
    sink.emit(HarnessEvent::State {
        chat: chat_id.to_string(),
        busy: false,
        error: result.as_ref().err().map(|e| format!("{e:#}")),
    });
}

/// Returns a baseline capability catalog for `spec` before a live probe or turn init arrives.
pub fn default_catalog_tools(spec: &ExternalHarnessSpec) -> Vec<ExternalToolInfo> {
    match spec.kind {
        ExternalHarnessKind::ClaudeCode => claude::catalog_claude_tools(),
        ExternalHarnessKind::Codex => codex::catalog_codex_tools(ExternalToolSource::Catalog),
        ExternalHarnessKind::Acp => acp_client::catalog_acp_tools(spec),
    }
}

/// Probes whether an external harness binary is installed and discovers its available models and tools.
pub async fn probe_external_harness(
    spec: &ExternalHarnessSpec,
    workspace_root: Option<&Path>,
) -> ExternalProbeResult {
    let resolved = find_binary_on_path(&spec.command);
    if resolved.is_none() {
        return ExternalProbeResult {
            installed: false,
            models: Vec::new(),
            default_model: None,
            tools: default_catalog_tools(spec),
            warning: Some(format!(
                "External harness binary `{}` was not found on PATH. Install it and sign in before sending prompts.",
                spec.command
            )),
        };
    }

    match spec.kind {
        ExternalHarnessKind::ClaudeCode => {
            let models = claude::builtin_claude_models();
            ExternalProbeResult {
                installed: true,
                models,
                default_model: Some("default".to_string()),
                tools: claude::catalog_claude_tools(),
                warning: None,
            }
        }
        ExternalHarnessKind::Codex => {
            let cwd = workspace_root
                .map(Path::to_path_buf)
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("."));
            match tokio::time::timeout(
                Duration::from_secs(6),
                codex::probe_codex(spec, &cwd),
            )
            .await
            {
                Ok(Ok((models, default_model, tools))) if !models.is_empty() => ExternalProbeResult {
                    installed: true,
                    models,
                    default_model,
                    tools,
                    warning: None,
                },
                Ok(Ok((_, _, tools))) => ExternalProbeResult {
                    installed: true,
                    models: codex::fallback_codex_models(),
                    default_model: Some("default".to_string()),
                    tools,
                    warning: None,
                },
                Ok(Err(err)) => ExternalProbeResult {
                    installed: true,
                    models: codex::fallback_codex_models(),
                    default_model: Some("default".to_string()),
                    tools: codex::catalog_codex_tools(ExternalToolSource::Catalog),
                    warning: Some(format!(
                        "Codex CLI found, but model probe failed ({err:#}); using CLI default."
                    )),
                },
                Err(_) => ExternalProbeResult {
                    installed: true,
                    models: codex::fallback_codex_models(),
                    default_model: Some("default".to_string()),
                    tools: codex::catalog_codex_tools(ExternalToolSource::Catalog),
                    warning: None,
                },
            }
        }
        ExternalHarnessKind::Acp => {
            let cwd = workspace_root
                .map(Path::to_path_buf)
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("."));
            let fallback_models = || {
                vec![ModelInfo {
                    id: "default".to_string(),
                    context_window: None,
                    max_context_window: None,
                    label: Some("harness default".to_string()),
                    load_status: None,
                    rank: None,
                }]
            };
            match tokio::time::timeout(
                Duration::from_secs(6),
                acp_client::probe_acp(spec, &cwd),
            )
            .await
            {
                Ok(Ok((models, default_model, tools))) => {
                    let final_models = if models.is_empty() {
                        fallback_models()
                    } else {
                        models
                    };
                    let final_default = default_model.or_else(|| Some("default".to_string()));
                    ExternalProbeResult {
                        installed: true,
                        models: final_models,
                        default_model: final_default,
                        tools: if tools.is_empty() {
                            acp_client::catalog_acp_tools(spec)
                        } else {
                            tools
                        },
                        warning: None,
                    }
                }
                _ => ExternalProbeResult {
                    installed: true,
                    models: fallback_models(),
                    default_model: Some("default".to_string()),
                    tools: acp_client::catalog_acp_tools(spec),
                    warning: None,
                },
            }
        }
    }
}

/// Resolves once `*rx` becomes `true`, dropping the non-`Send` `watch::Ref` immediately so
/// callers remain `Send` across `tokio::select!` arms.
pub(crate) async fn wait_cancelled(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

/// Builds a `tokio::process::Command` for spawning an external harness subprocess with piped stdio,
/// isolated process group on Unix, stripped terminal-resume token, and `kill_on_drop(true)`.
/// Codex config key for its auto-compaction trigger (tokens). Codex caps it at 90% of the window.
pub(crate) const CODEX_AUTO_COMPACT_KEY: &str = "model_auto_compact_token_limit";
/// Claude Code env var for the context size it compacts at (tokens, minimum 100k).
pub(crate) const CLAUDE_AUTO_COMPACT_ENV: &str = "CLAUDE_CODE_AUTO_COMPACT_WINDOW";
const CLAUDE_AUTO_COMPACT_MIN: u64 = 100_000;

/// Auto-compaction trigger (tokens) Entropy wants an external harness to use, or `None` to leave
/// the harness on its own default: only when the user set a threshold (globally, per profile or
/// per model) or the model has a long-context price tier.
pub(crate) fn harness_compaction_threshold(
    config: &entropy::EntropyConfig,
    connection: &crate::connect::Connection,
) -> Option<u64> {
    let cfg = connection.effective_compaction(config);
    if !cfg.has_threshold_override() || connection.context_window == 0 {
        return None;
    }
    Some(
        entropy::ContextBudget::for_window_and_wire(connection.context_window, connection.wire)
            .with_compaction_config(&cfg)
            .compact_threshold(),
    )
}

/// Passes `threshold` to harnesses that expose an auto-compaction setting, unless the profile's
/// own `args` / `env` already set it:
/// - Codex: `-c model_auto_compact_token_limit=<tokens>` ahead of the subcommand.
/// - Claude Code: `CLAUDE_CODE_AUTO_COMPACT_WINDOW=<tokens>` (raised to its 100k minimum).
///
/// ACP harnesses have no standard setting and are left unchanged.
pub(crate) fn spec_with_compaction_threshold(
    mut spec: ExternalHarnessSpec,
    threshold: Option<u64>,
) -> ExternalHarnessSpec {
    let Some(tokens) = threshold.filter(|t| *t > 0) else {
        return spec;
    };
    match spec.kind {
        ExternalHarnessKind::Codex => {
            if !spec.args.iter().any(|a| a.contains(CODEX_AUTO_COMPACT_KEY)) {
                let mut args = vec!["-c".to_string(), format!("{CODEX_AUTO_COMPACT_KEY}={tokens}")];
                args.append(&mut spec.args);
                spec.args = args;
            }
        }
        ExternalHarnessKind::ClaudeCode => {
            let user_set = spec.env.contains_key(CLAUDE_AUTO_COMPACT_ENV)
                || spec.args.iter().any(|a| a.starts_with("--autocompact"));
            if !user_set {
                spec.env.insert(
                    CLAUDE_AUTO_COMPACT_ENV.to_string(),
                    tokens.max(CLAUDE_AUTO_COMPACT_MIN).to_string(),
                );
            }
        }
        _ => {}
    }
    spec
}

/// `true` when Codex `args` name a subcommand, i.e. contain more than `-c key=value` overrides.
pub(crate) fn codex_args_have_subcommand(args: &[String]) -> bool {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "-c" || a == "--config" {
            it.next();
        } else if !(a.starts_with("--config=") || a.starts_with("-c=")) {
            return true;
        }
    }
    false
}

pub(crate) fn build_harness_command(
    spec: &ExternalHarnessSpec,
    extra_args: &[String],
    workspace_root: &Path,
) -> Command {
    let mut cmd = Command::new(&spec.command);
    cmd.args(&spec.args);
    cmd.args(extra_args);
    cmd.current_dir(workspace_root);
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);
    cmd.env_remove("OSC7577_TOKEN");
    #[cfg(unix)]
    cmd.process_group(0);
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }
    cmd
}

fn evict_idle_sessions_if_full<T>(map: &mut HashMap<SessionKey, WarmSession<T>>, max_sessions: usize) {
    while map.len() >= max_sessions {
        let victim = map
            .iter()
            .filter(|(_, v)| v.proc.try_lock().is_ok())
            .min_by_key(|(_, v)| v.last_used)
            .map(|(k, _)| k.clone());
        let Some(key) = victim else {
            break;
        };
        map.remove(&key);
    }
}

/// Spawns a background reader that captures the trailing stderr lines of a child process with a
/// hard per-line byte cap so noisy or newline-less stderr cannot grow memory unboundedly.
pub(crate) fn spawn_stderr_collector<R: AsyncRead + Unpin + Send + 'static>(
    mut stderr: R,
) -> Arc<Mutex<VecDeque<String>>> {
    let tail = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_TAIL_LINES)));
    let tail_bg = Arc::clone(&tail);
    tokio::spawn(async move {
        let mut chunk = [0u8; 4096];
        let mut cur_line: Vec<u8> = Vec::with_capacity(256);
        let mut truncated = false;
        let flush_line = |line_bytes: &mut Vec<u8>, was_truncated: &mut bool| -> Option<String> {
            let mut s = String::from_utf8_lossy(line_bytes).trim().to_string();
            line_bytes.clear();
            let trunc = std::mem::replace(was_truncated, false);
            if s.is_empty() {
                return None;
            }
            if trunc {
                s.push('…');
            }
            Some(s)
        };
        loop {
            match stderr.read(&mut chunk).await {
                Ok(0) => {
                    if let Some(line) = flush_line(&mut cur_line, &mut truncated) {
                        let mut guard = tail_bg.lock().await;
                        if guard.len() >= MAX_STDERR_TAIL_LINES {
                            guard.pop_front();
                        }
                        guard.push_back(line);
                    }
                    break;
                }
                Ok(n) => {
                    for &b in &chunk[..n] {
                        if b == b'\n' {
                            if let Some(line) = flush_line(&mut cur_line, &mut truncated) {
                                let mut guard = tail_bg.lock().await;
                                if guard.len() >= MAX_STDERR_TAIL_LINES {
                                    guard.pop_front();
                                }
                                guard.push_back(line);
                            }
                        } else if cur_line.len() < MAX_STDERR_LINE_BYTES {
                            cur_line.push(b);
                        } else {
                            truncated = true;
                        }
                    }
                }
                Err(_) => break,
            }
        }
    });
    tail
}

/// Formats the captured stderr tail for inclusion in an error message.
pub(crate) async fn format_stderr_tail(tail: &Arc<Mutex<VecDeque<String>>>) -> String {
    let guard = tail.lock().await;
    if guard.is_empty() {
        String::new()
    } else {
        let joined: Vec<&str> = guard.iter().map(String::as_str).collect();
        format!("\nStderr:\n{}", joined.join("\n"))
    }
}

/// Cancel-safe bounded line reader for external harness stdio streams.
///
/// Retaining the partial line buffer inside `self` guarantees that cancelling `next_line().await`
/// inside `tokio::select!` or `tokio::time::timeout` never discards bytes already consumed from
/// the underlying [`tokio::io::AsyncBufRead`].
pub(crate) struct BoundedLineReader<R> {
    reader: R,
    buf: Vec<u8>,
    max_bytes: usize,
    overflowed: bool,
}

impl<R: tokio::io::AsyncBufRead + Unpin> BoundedLineReader<R> {
    pub(crate) fn new(reader: R, max_bytes: usize) -> Self {
        Self {
            reader,
            buf: Vec::with_capacity(8192),
            max_bytes,
            overflowed: false,
        }
    }

    pub(crate) async fn next_line(&mut self) -> anyhow::Result<Option<String>> {
        loop {
            let available = self
                .reader
                .fill_buf()
                .await
                .context("reading external harness stdout")?;
            if available.is_empty() {
                if self.overflowed {
                    self.overflowed = false;
                    self.buf.clear();
                    bail!(
                        "external harness emitted a single line exceeding {} bytes",
                        self.max_bytes
                    );
                }
                if self.buf.is_empty() {
                    return Ok(None);
                }
                break;
            }
            if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                let take = pos + 1;
                if self.overflowed {
                    self.reader.consume(take);
                    self.overflowed = false;
                    self.buf.clear();
                    bail!(
                        "external harness emitted a single line exceeding {} bytes",
                        self.max_bytes
                    );
                }
                if self.buf.len().saturating_add(pos) > self.max_bytes {
                    self.reader.consume(take);
                    self.buf.clear();
                    bail!(
                        "external harness emitted a single line exceeding {} bytes",
                        self.max_bytes
                    );
                }
                self.buf.extend_from_slice(&available[..pos]);
                self.reader.consume(take);
                break;
            }
            let n = available.len();
            if self.overflowed {
                self.reader.consume(n);
                continue;
            }
            if self.buf.len().saturating_add(n) > self.max_bytes {
                self.buf.clear();
                self.overflowed = true;
                self.reader.consume(n);
                continue;
            }
            self.buf.extend_from_slice(available);
            self.reader.consume(n);
        }
        let line = String::from_utf8_lossy(&self.buf)
            .trim_end_matches(['\r', '\n'])
            .to_string();
        self.buf.clear();
        if self.buf.capacity() > 64 * 1024 {
            self.buf.shrink_to(8192);
        }
        Ok(Some(line))
    }
}

/// Extracts plain text from a canonical Entropy OpenAI-format user message JSON value.
pub(crate) fn extract_prompt_text_from_message(msg: &Value) -> String {
    match &msg["content"] {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                if p["type"].as_str() == Some("text") {
                    p["text"].as_str()
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Normalizes an external harness tool name & arguments into Entropy's familiar tool card names
/// (`bash`, `read`, `edit`, `write`, `glob`, `grep`, etc.) so Entropy's transcript cards, live
/// command tracker, and approval diff previews work out of the box.
pub(crate) fn normalize_external_tool_call(
    raw_name: &str,
    raw_args: &Value,
) -> (String, String) {
    let lower = raw_name.trim().to_ascii_lowercase();
    let canonical_name = match lower.as_str() {
        "bash" | "shell" | "execute" | "exec" | "commandexecution" | "command_execution"
        | "run_command" | "run_shell_command" | "terminal" => "bash".to_string(),
        "read" | "read_file" | "readfile" | "view_file" | "fs_read" => "read".to_string(),
        "edit" | "str_replace" | "edit_file" | "apply_patch" | "filechange" | "file_change"
        | "multiedit" | "multi_edit" => "edit".to_string(),
        "write" | "write_file" | "writefile" | "create_file" => "write".to_string(),
        "glob" | "find_files" | "list_files" | "ls" => "glob".to_string(),
        "grep" | "search" | "ripgrep" | "grep_search" | "code_search" => "grep".to_string(),
        "websearch" | "web_search" => "web_search".to_string(),
        "webfetch" | "web_fetch" => "web_fetch".to_string(),
        _ => raw_name.trim().to_string(),
    };

    // Normalize common argument keys so Entropy's tool card summarizer & bash tracker recognize them.
    let normalized_args = if canonical_name == "bash" {
        if let Some(obj) = raw_args.as_object() {
            let cmd = obj
                .get("command")
                .or_else(|| obj.get("cmd"))
                .and_then(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    Value::Array(arr) => Some(
                        arr.iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(" "),
                    ),
                    _ => None,
                });
            if let Some(command) = cmd {
                let mut m = serde_json::Map::new();
                m.insert("command".into(), Value::String(command));
                if let Some(cwd) = obj.get("cwd").or_else(|| obj.get("workdir")).and_then(Value::as_str) {
                    m.insert("cwd".into(), Value::String(cwd.to_string()));
                }
                if let Some(desc) = obj.get("description").and_then(Value::as_str) {
                    m.insert("description".into(), Value::String(desc.to_string()));
                }
                Value::Object(m)
            } else {
                raw_args.clone()
            }
        } else if let Some(s) = raw_args.as_str() {
            json!({ "command": s })
        } else {
            raw_args.clone()
        }
    } else if matches!(canonical_name.as_str(), "read" | "edit" | "write") {
        if let Some(obj) = raw_args.as_object() {
            let mut m = obj.clone();
            if !m.contains_key("path")
                && let Some(fp) = obj
                    .get("file_path")
                    .or_else(|| obj.get("filePath"))
                    .or_else(|| obj.get("file"))
                    .or_else(|| obj.get("target_file"))
                    .cloned()
            {
                m.insert("path".into(), fp);
            }
            if canonical_name == "edit"
                && !m.contains_key("old")
                && let Some(old) = obj.get("old_string").or_else(|| obj.get("oldText")).cloned()
            {
                m.insert("old".into(), old);
            }
            if canonical_name == "edit"
                && !m.contains_key("new")
                && let Some(new) = obj.get("new_string").or_else(|| obj.get("newText")).cloned()
            {
                m.insert("new".into(), new);
            }
            Value::Object(m)
        } else {
            raw_args.clone()
        }
    } else {
        raw_args.clone()
    };

    let args_str = match &normalized_args {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
    };
    (canonical_name, args_str)
}

/// Emits and records a single assistant message announcing one or more tool calls so Entropy's
/// transcript renders the live tool cards and preserves OpenAI/Anthropic/Gemini pairing invariants.
pub(crate) fn emit_assistant_tool_calls(
    sink: &Arc<dyn EventSink>,
    chat: &mut Chat,
    calls: &[(String, String, String)],
    leading_text: Option<&str>,
    leading_reasoning: Option<&str>,
) {
    if calls.is_empty() {
        return;
    }
    let tool_calls: Vec<Value> = calls
        .iter()
        .map(|(call_id, tool_name, arguments)| {
            json!({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": arguments,
                }
            })
        })
        .collect();
    let mut msg = json!({
        "role": "assistant",
        "content": leading_text.unwrap_or(""),
        "tool_calls": tool_calls,
    });
    if let Some(r) = leading_reasoning.filter(|s| !s.trim().is_empty()) {
        msg["reasoning_content"] = Value::String(r.to_string());
    }
    chat.messages.push(msg.clone());
    sink.emit(HarnessEvent::Message {
        chat: chat.id.clone(),
        message: msg,
    });
}

/// Emits and records an assistant message announcing a tool call so Entropy's transcript renders
/// the live tool card immediately.
pub(crate) fn emit_assistant_tool_call(
    sink: &Arc<dyn EventSink>,
    chat: &mut Chat,
    call_id: &str,
    tool_name: &str,
    arguments: &str,
    leading_text: Option<&str>,
    leading_reasoning: Option<&str>,
) {
    emit_assistant_tool_calls(
        sink,
        chat,
        &[(call_id.to_string(), tool_name.to_string(), arguments.to_string())],
        leading_text,
        leading_reasoning,
    );
}

/// Emits and records a `role: "tool"` completion result matching a prior `call_id`.
pub(crate) fn emit_tool_result(
    sink: &Arc<dyn EventSink>,
    chat: &mut Chat,
    call_id: &str,
    tool_name: &str,
    content: String,
) {
    let msg = json!({
        "role": "tool",
        "tool_call_id": call_id,
        "name": tool_name,
        "content": content,
    });
    chat.messages.push(msg.clone());
    sink.emit(HarnessEvent::Message {
        chat: chat.id.clone(),
        message: msg,
    });
}

/// Emits and records a final assistant text message (with optional reasoning block).
pub(crate) fn emit_assistant_text(
    sink: &Arc<dyn EventSink>,
    chat: &mut Chat,
    content: &str,
    reasoning: Option<&str>,
) {
    if content.trim().is_empty() && reasoning.is_none_or(|r| r.trim().is_empty()) {
        return;
    }
    let mut msg = json!({
        "role": "assistant",
        "content": content,
    });
    if let Some(r) = reasoning.filter(|s| !s.trim().is_empty()) {
        msg["reasoning_content"] = Value::String(r.to_string());
    }
    chat.messages.push(msg.clone());
    sink.emit(HarnessEvent::Message {
        chat: chat.id.clone(),
        message: msg,
    });
}

/// Persists updated `external_session` metadata onto `chat` and flushes to disk asynchronously.
pub(crate) async fn persist_external_chat(
    store: &ChatStore,
    chat: &mut Chat,
    kind: ExternalHarnessKind,
    provider: Option<&str>,
    session_id: Option<&str>,
) {
    if let Some(sid) = session_id.filter(|s| !s.trim().is_empty()) {
        chat.external_session = Some(ExternalSessionMeta {
            kind,
            provider: provider.map(str::to_string),
            session_id: sid.to_string(),
        });
    }
    let _ = store.save_async(chat).await;
}

/// Helper to bridge an external permission request into Entropy's `SessionManager::wait_approval`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn request_external_approval(
    sessions: &SessionManager,
    sink: &Arc<dyn EventSink>,
    chat_id: &str,
    call_id: &str,
    tool_name: &str,
    arguments: &str,
    approvals: ApprovalPolicy,
    stopped: &mut watch::Receiver<bool>,
) -> bool {
    if *stopped.borrow() {
        return false;
    }
    if approvals == ApprovalPolicy::Never || sessions.is_auto_allow_session_for_chat(chat_id) {
        return true;
    }
    let call = ToolCall {
        id: call_id.to_string(),
        name: tool_name.to_string(),
        arguments: arguments.to_string(),
    };
    sessions
        .wait_approval(sink.as_ref(), chat_id, &call, stopped)
        .await
}

/// Usage totals for one completed external harness turn, reported by each driver.
pub(crate) struct HarnessTurnUsage {
    /// Display label of the harness for `/stats` (see [`entropy::harness_label`]).
    pub harness: String,
    /// Model that served the turn (see [`harness_usage_model`]).
    pub model: String,
    pub elapsed_ms: u64,
    pub tool_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    /// Cost reported by the harness itself (authoritative when present).
    pub reported_cost_usd: Option<f64>,
}

/// Picks the model to attribute harness usage to: the model the harness reported, else the one
/// Entropy configured, else `fallback` (the harness name). Ignores blanks and `"default"`.
pub(crate) fn harness_usage_model(
    reported: Option<&str>,
    configured: Option<&str>,
    fallback: &str,
) -> String {
    [reported, configured]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
        .unwrap_or(fallback)
        .to_string()
}

/// Emits final [`HarnessEvent::Metrics`] after an external turn completes and records the turn
/// in the persistent usage ledger behind `/stats` (skipped when the turn reported no usage).
pub(crate) async fn emit_turn_metrics(
    sink: &Arc<dyn EventSink>,
    store: &ChatStore,
    chat_id: &str,
    usage: HarnessTurnUsage,
) {
    sink.emit(HarnessEvent::Metrics {
        chat: chat_id.to_string(),
        metrics: TurnMetrics {
            steps: 1,
            tool_calls: usage.tool_calls,
            elapsed_ms: usage.elapsed_ms,
            llm_ms: usage.elapsed_ms,
            tool_ms: 0,
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            estimated_cost_usd: usage.reported_cost_usd,
        },
    });
    let delta = entropy::HarnessUsageDelta {
        usage: entropy::UsageDelta {
            chat_id: chat_id.to_string(),
            model: usage.model,
            turns: 1,
            steps: 1,
            tool_calls: usage.tool_calls as u64,
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            llm_ms: usage.elapsed_ms,
            ..Default::default()
        },
        harness: usage.harness,
        reported_cost_usd: usage.reported_cost_usd,
    };
    if delta.is_empty() {
        return;
    }
    // Best-effort like the built-in engine's ledger write: stats must never fail a turn.
    let _ = entropy::UsageStore::for_chat_store(store)
        .record_harness_async(delta)
        .await;
}
