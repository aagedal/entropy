//! **Entropy** — a lean, standalone, UI-agnostic coding agent harness tuned for local models.
//!
//! Embeddable in host applications without pulling in terminal or GUI frameworks:
//! - [`prompt`]: Lean system prompt with `AGENTS.md` / `CLAUDE.md`, project memory, and trusted
//!   `.entropy/SYSTEM.md` overrides.
//! - [`tools`] & [`edit`]: 7 core tools (`read`, `glob`, `grep`, `write`, `edit`, `bash`, and
//!   isolated `subagent` delegation) plus zero-idle-cost optional tools (`lsp`, `web_fetch`,
//!   `web_search`, MCP, and custom tools), with forgiving multi-strategy edits, opt-in `hashline`
//!   mode, and pluggable [`tools::CommandRunner`] / [`sandbox`] execution.
//! - [`wire`] & [`engine`]: Native OpenAI Completions, OpenAI Responses, Anthropic Messages, and
//!   Google Gemini streaming adapters with mid-turn steering, follow-up queues, approvals, hooks,
//!   and sub-agents.
//! - [`context`] & [`chat`]: Live token estimation, epoch-scoped pruning, two-stage compaction,
//!   and persistent JSON transcripts with checkpoints and chat branching (`fork`).

pub mod agents;
pub mod approval;
pub mod attachments;
pub mod automations;
pub mod budget;
pub mod chat;
pub mod checkpoint;
pub mod config;
pub mod context;
pub mod doctor;
pub mod edit;
pub mod edit_journal;
pub mod engine;
pub mod events;
pub mod explain;
pub mod files;
pub(crate) mod fs_util;
pub mod git;
pub mod hooks;
pub mod import;
pub mod lsp;
pub mod mcp;
pub mod memory_review;
pub mod memory_supersede;
pub mod mentions;
pub mod models;
pub mod path_rules;
pub mod plans;
pub mod profile;
pub mod prompt;
pub mod sandbox;
pub mod secrets;
pub mod session_index;
pub mod skills;
pub mod ssh;
pub mod subagent;
pub mod tools;
pub mod update;
pub mod usage_stats;
pub mod wire;
pub mod workflows;

pub use agents::{
    AgentScope, CustomAgent, build_custom_agent_request, default_global_agent_dirs,
    discover_agents, discover_agents_in, format_agent_index, parse_agent_markdown,
};
pub use approval::{
    ApprovalDecision, ApprovalOrigin, ApprovalRules, GuardianVerdict, PolicyCheckReport,
    extract_bash_command, parse_guardian_verdict, review_tool_call,
    has_shell_metacharacters, is_destructive_infra_or_sql_command, matches_command_prefix,
    session_tool_approval_key, suggest_command_prefix,
};
pub use attachments::{
    DEFAULT_IMAGE_MAX_DIMENSION, ImageAttachment, MAX_IMAGES_PER_MESSAGE, ProcessedImage,
    build_tool_message, build_user_message, encode_tool_image_result, maybe_resize_image_bytes,
};
pub use automations::{AutomationConfig, CronSchedule, ScheduleSpec};
pub use budget::{BudgetLevel, SpendSnapshot, SpendTracker};
pub use chat::{
    Chat, ChatSearchHit, ChatStore, ChatSummary, Compaction, DanglingToolCall, ExportFormat,
    ExternalSessionMeta, ReconcileReport, SubagentMeta, TaskItem, TaskStatus, format_task_list,
    interrupted_tool_receipt, project_id_for_path, user_message_title_source,
};
pub use checkpoint::{
    CheckpointRecorder, RestoreReport, TurnCheckpoint, TurnDiff, capture_git_tree_snapshot,
    diff_git_trees, diff_turn_at, diff_turn_at_in, restore_git_tree_snapshot,
};
pub use config::{
    BudgetConfig, CompactionConfig, CustomLongContextPricing, CustomModelPricing, CustomToolConfig, DEFAULT_MAX_CONVERSATION_WIDTH,
    EntropyConfig, KeybindingSpec, LoadedConfig, McpOAuthConfig,
    ApprovalsReviewer, ClassifierConfig, McpServerConfig, ModesConfig, OracleConfig,
    ProfileConfig, ProjectConfigSplit,
    ResolvedEndpointConfig, SubagentConfig, TerminalConfig, TerminalNotifications,
    TrustedWorkspaceEntry, WORKSPACE_GENERAL_TRUST_DIGEST,
    WebSearchConfig, WebSearchProviderKind, WorkspaceTrustStatus, WorkspaceTrustStore,
    config_sha256_hex, format_headers_spec, parse_header_entry, parse_headers_spec,
    validate_profile_name,
};
pub use config::settings::{
    ConfigTable, ResolvedSetting, SETTINGS, SettingApply, SettingDescriptor, SettingKind,
    SettingLayers, SettingSource, SettingValue, applied_project_table, filter_settings, find_setting,
    read_config_table, resolve_setting, write_user_setting,
};
pub use context::{
    ANTHROPIC_1M_SOFT_COMPACT_TOKENS, price_tier_compaction_cap, COMPACT_TARGET_FRACTION, CompactionPlan, ContextBudget,
    PruneReport, PruneState, TokenCalibrator, parse_compaction_buffer, plan_compaction_for_budget,
};
pub use doctor::{
    AuditFinding, AuditSeverity, AuditSourceSummary, DoctorReport, LocalServerSnapshot,
    audit_workspace, local_server_findings, local_server_snapshot,
};
pub use edit::{
    EditMode, EditOutcome, EditPreview, EditSpec, HashlineEditSpec, MAX_PREVIEW_FILE_BYTES,
    MatchStrategy, apply_edit, apply_hashline_edits, apply_multi_edit, format_hashline,
    line_content_hash, parse_hashline_ref, preview_edit_or_write, preview_edit_or_write_with_rules,
    unified_diff,
};
pub use engine::{
    ApprovalPolicy, DoomLoopGuard, EventSink, GOAL_MAX_STEPS, HandoffResult, HarnessEvent,
    MAX_STEPS, ModelEndpoint, PendingUserQuestion, PrefixChange, PrefixFingerprint,
    REPROCESS_WARN_MIN_TOKENS, ReprocessNotice, SessionManager, StopReason, StreamReply,
    SubagentHandler, TokenUsage, ToolCall, TurnConfig, TurnMetrics, UserQuestionAnswer,
    UserQuestionItem, ask_user_tool_definition, compact_chat, compact_chat_before,
    compact_chat_with_config, compact_chat_with_focus, contains_unparsed_tool_call,
    estimate_compaction_usage, handoff_chat, is_reprocess_notice, reprocess_notice,
    is_short_intent_without_action, normalize_inline_thinking, normalize_side_chat_history,
    run_turn, side_chat_reply, side_chat_reply_with_masker, side_chat_reply_with_usage,
};
pub use events::{DEFAULT_EVENT_LOG_CAPACITY, EventLog, SequencedEvent};
pub use explain::{CommandExplanation, CommandRisk, explain_shell_command};
pub use git::{
    CommitResult, EphemeralWorktree, GitSummary, GitWorktreeEntry, PrDraft, PullRequestInfo,
    PushResult, ReviewDiff, ReviewTarget, SessionWorktreeInfo, WorktreeChanges,
    create_or_attach_session_worktree, create_or_attach_session_worktree_with_rules,
    list_git_worktrees, parse_git_worktree_porcelain, run_worktree_setup_command,
};
pub use hooks::{
    HookConfig, HookEvent, HookFailurePolicy, HookRunner, PostToolHookResult, PreToolHookOutcome,
    StopHookOutcome, UserPromptHookOutcome, detect_post_edit_check, is_lsp_post_edit_mode,
    resolve_post_edit_check, resolve_post_edit_check_with_trust, standalone_subagent_hooks,
};
pub use import::{
    ImportApplyResult, ImportReport, ImportSource, ImportedMcpServer, ImportedSkill,
    ImportedSkillFormat, ImportedSkillOutcome, SKILL_IMPORT_USAGE, SkillImportApplyResult,
    SkillImportOptions, SkillImportReport, SkillImportRunOutcome, SkillImportSource, TempGitClone,
    adapt_skill_for_entropy, apply_imports_to_config, apply_skill_imports,
    default_global_skill_dest, detect_adaptation_hints, discover_imports, discover_skill_imports,
    discover_skill_imports_from_git, execute_skill_import, filter_skill_imports,
    normalize_and_validate_git_url, parse_skill_import_args, project_skill_dest,
};
pub use lsp::{
    DEFAULT_LSP_DIAGNOSTIC_WAIT, DEFAULT_LSP_EDIT_TIMEOUT, DEFAULT_LSP_QUERY_TIMEOUT,
    LspCodeAction, LspDiagnostic, LspLocation, LspManager, LspServerConfig, LspSymbol, LspTextEdit,
    LspWorkspaceEdit, LspWorkspaceSymbol, apply_lsp_text_edits, builtin_lsp_for_extension,
    file_uri_to_path, format_lsp_code_actions, format_lsp_locations, format_lsp_symbols,
    format_lsp_workspace_symbols, is_lsp_mutating_args, lsp_op_from_args, parse_workspace_edit,
    path_to_file_uri, resolve_symbol_position, select_code_action,
};
pub use mcp::{
    LAZY_MCP_THRESHOLD, MCP_STATELESS_PROTOCOL_VERSION, McpAuthOutcome, McpHttpPool, McpManager,
    McpOAuthTokenRecord, McpPromptArgument, McpPromptInfo, McpPromptMessage, McpResourceInfo,
    McpServerStatus, McpTokenStore, McpToolInfo, OAuthMetadata, PendingMcpProvider, PkcePair,
    RegisteredClient, authorize_mcp_oauth, discover_oauth_metadata, generate_pkce_pair,
    load_or_refresh_stored_token, refresh_oauth_token, register_oauth_client,
};
pub use mentions::{
    expand_special_at_mentions, expand_special_at_mentions_with_rules,
    expand_special_at_mentions_with_rules_and_masker, has_special_at_mentions, is_safe_git_ref,
};
pub use models::{
    BUILTIN_HARNESS_PRESETS, BUILTIN_PROVIDERS, CacheWarmingMode, ExternalHarnessKind,
    ExternalHarnessPreset, ExternalHarnessSpec, ModelInfo, ModelLoadStatus, LongContextPricing, ModelPricing, UsageTokens,
    ProviderPreset, ReasoningEffort, ReasoningSummary, RequestOverrides, SamplingOverrides,
    TextVerbosity,
    WireProtocol, completions_url, default_stream_idle_timeout, endpoint_url, estimate_cost_usd,
    estimate_model_pricing, fetch_models, find_binary_on_path, find_harness_preset,
    find_provider_by_url, find_provider_preset, format_usd, infer_context_window, is_local_url,
    normalize_base_url, request_router_model_load, router_load_url, suggest_profile_name_from_url,
    validate_and_normalize_endpoint_url,
};
pub use path_rules::{
    PathBoundaryRules, SUGGESTED_HIDDEN_PATHS, SUGGESTED_WRITE_PROTECTED_PATHS, glob_match_ci,
    normalize_path_rule, path_matches_rule,
};
pub use profile::{HostMemorySnapshot, RuntimeProfile, RuntimeTier, probe_host_memory};
pub use prompt::{
    LearnMemoryResult, MAX_GLOBAL_MEMORY_CHARS, MAX_MEMORY_CHARS, PROJECT_MEMORY_FILE,
    PromptBreakdown, PromptConfig, append_project_memory, append_project_memory_bullets_capped,
    clear_project_memory, distill_project_memory, distill_project_memory_with_masker,
    global_memory_path, load_global_memory,
    load_project_memory, parse_learned_memory_bullets, parse_memory_notes, project_memory_path,
    project_memory_replacement, remove_project_memory_note_at, replace_project_memory_line,
    save_learned_memory_bullets, save_raw_project_memory, tool_prompt_lines, update_project_memory_note_at,
};
pub use sandbox::{
    LandlockPolicy, LinuxSandboxBackend, SandboxMode, SandboxedShellRunner,
    build_linux_landlock_policy, build_linux_landlock_policy_with_rules, expand_sandbox_path,
    is_sandbox_denial_output,
};
pub use memory_review::{
    ApproveMode, PendingMemorySuggestion, PendingReviewQueue, SuggestionTarget,
};
pub use memory_supersede::MemoryReplacement;
pub use secrets::{
    MIN_MASKABLE_SECRET_LEN, PROVIDER_SECRET_ENV_VARS, SecretMasker, StreamingSecretMasker,
    collect_config_direct_secrets, collect_config_secret_env_vars,
    collect_endpoint_direct_secrets, register_process_stripped_env_vars, strip_provider_env,
};
pub use session_index::{SessionSearchHit, SessionSearchProvider, search_sessions_bm25};
pub use skills::{
    Skill, SkillDescriptionIssue, SkillDescriptionLint, SkillScope, SkillStaleness,
    SkillUsageStore, format_skill_index, lint_skill_descriptions, save_edited_skill_in,
};
pub use ssh::{SshCommandRunner, SshHostFileSystem, SshTarget, posix_single_quote};
pub use subagent::{
    DEFAULT_CLOUD_SUBAGENT_DURATION_SECS, DEFAULT_LOCAL_SUBAGENT_DURATION_SECS,
    DEFAULT_LOCAL_SUBAGENT_STEPS, DefaultSubagentHandler, MAX_SUBAGENT_STEPS, SubagentBudget,
    SubagentCapabilities, SubagentEvent, SubagentMode, SubagentObserver, SubagentPersistence,
    SubagentRequest, WorktreePatchInfo, build_oracle_request, build_review_request,
    build_review_request_with_intent, discard_worktree_patch, extract_user_only_intent,
    extract_worktree_patch_path, is_worktree_patch_file, list_worktree_patches,
    resolve_worktree_patch, run_subagent_loop, run_subagent_loop_with_budget,
    run_subagent_loop_with_capabilities, run_subagent_loop_with_options,
};
pub use wire::{
    CacheHint, DEFAULT_STREAM_IDLE_TIMEOUT, MAIN_CACHE_SLOT, MIN_ANSWER_HEADROOM_TOKENS,
    RateLimitSnapshot, RepetitionAbort, RepetitionChannel, RepetitionDetector, RepetitionKind,
    SUBAGENT_CACHE_SLOT, StreamOptions, StreamRepetitionGuard, answer_headroom_tokens,
    apply_cache_hints, cached_local_thinking_levels, clear_endpoint_capability_caches,
    compute_thinking_budget, find_tool_parameters_schema, format_tool_for_wire,
    format_tools_for_wire, http_client, is_context_overflow_error, latest_endpoint_rate_limit,
    parse_llama_props_thinking_levels, parse_rate_limit_headers, record_endpoint_rate_limit,
    repair_tool_arguments, repair_tool_arguments_with_schema, stream_chat_with_cache,
    visible_stream_prefix, warm_prompt_cache,
};
pub use tools::{
    BackgroundProcessManager, BackgroundProcessSnapshot, BatchQueryProvider, BoardEntry,
    BoardToolProvider, CommandOutput, CommandRunner, CustomToolRegistry, DEFAULT_FOREGROUND_BACKGROUND_SECS,
    DEFAULT_IDLE_BACKGROUND_SECS, DEFAULT_WEB_FETCH_MAX_CHARS, DEFAULT_WEB_SEARCH_MAX_CHARS,
    FileReadTracker, GitReadProvider, HARD_WEB_FETCH_MAX_CHARS, HEADLESS_IDLE_BACKGROUND_SECS,
    HostFileSystem, Kind, LocalShellRunner, MemoryToolProvider, OutputCallback, PathMapper,
    PersistentShellRunner, PostEditChecker, ReplayPolicy, SearchHit, SwarmBoard, ToolCategory,
    ToolId, ToolPreset, ToolProvider, ToolSet, ToolSetConfig, WebFetchProvider,
    WebSearchProvider, Workspace, WorkspaceFolder, clean_ansi_and_cr, cleanup_offloaded_outputs,
    clip, clip_inline, compact_command_output, html_to_markdown, inline_output_cap, is_blocked_ip,
    kind, offload_if_large, replay_policy, run_process, run_process_streaming,
    subagent_inline_output_cap,
};
pub use fs_util::resolve_real_path;
pub use update::{
    ArchiveFormat, CURRENT_VERSION, DEFAULT_RELEASE_REPO, DEFAULT_UPDATE_CHECK_TTL_SECS,
    InstallMethod, ReleaseTarget, SemVer, UpdateCheckResult, UpdateEndpoints, UpdateOptions,
    UpdateOutcome, UpdateProgress, check_for_update, check_for_update_with_endpoints,
    cleanup_old_binary, default_update_cache_path, detect_install_method,
    detect_install_method_from_path, is_update_check_disabled_by_env, normalize_release_tag,
    parse_semver, parse_sha256sums, perform_update, perform_update_with_endpoints,
    perform_update_with_endpoints_and_progress, perform_update_with_progress,
    verify_executable_magic,
};
pub use usage_stats::{
    HarnessUsageDelta, ModelStatsView, ModelUsageRecord, PricingSource, SourceTotals,
    StatsExportFormat, UsageBucket, UsageDelta, UsageLedger, UsageRange, UsageSeries,
    UsageSeriesPoint, UsageSource, UsageStatsSummary, UsageStore, utc_date_key, format_stats_csv, format_stats_json,
    format_unix_utc, harness_label, lookup_custom_pricing, parse_custom_pricing_input, resolve_model_pricing, write_stats_export,
};

/// Synthetic approval tool name used exclusively for one-shot *"Retry outside sandbox"*
/// approvals after an OS sandbox blocks a `bash` command. Never exposed in tool schemas and
/// strictly ineligible for prefix/session auto-allow inheritance.
pub const SANDBOX_RETRY_TOOL_NAME: &str = "bash:unsandboxed";

/// Resolves only once `*rx` becomes `true`. Never treats a dropped sender (`RecvError`) as cancel,
/// and drops any `watch::Ref` guard before awaiting so callers remain `Send`.
pub(crate) async fn wait_cancelled(rx: &mut tokio::sync::watch::Receiver<bool>) {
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
