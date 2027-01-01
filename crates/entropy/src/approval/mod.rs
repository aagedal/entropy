//! Granular tool approval rules, safe read-only command allowlisting, destructive command
//! denylisting, and command-prefix extraction for session-scoped approvals.
//!
//! Precedence (strictest wins):
//! 1. **Deny rules** (custom `deny_commands` + built-in dangerous patterns) → hard-blocked even
//!    when `ApprovalPolicy::Never` is active.
//! 2. **Session-approved prefixes / tools** (granted interactively via `[p]` during a session).
//! 3. **Allow rules** (custom `allow_commands` + built-in safe read-only/verify prefixes, only
//!    when the shell command contains no chaining/redirection/subshell operators and policy is not
//!    `ApprovalPolicy::Everything`).
//! 4. **Base [`ApprovalPolicy`]** (`Commands` / `Everything` / `Never`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::ApprovalPolicy;
use crate::tools::{Kind, kind};

mod dangerous;
mod guardian;
mod path_checks;
mod safety;
mod shell_parse;
#[cfg(test)]
mod tests;

pub use self::guardian::{
    GuardianVerdict, parse_guardian_verdict, review_tool_call, review_tool_call_with_usage,
};
pub use self::safety::is_destructive_infra_or_sql_command;
pub use self::shell_parse::{
    has_shell_metacharacters, matches_command_prefix, suggest_command_prefix,
};
pub(crate) use self::dangerous::contains_non_tmp_recursive_rm;
pub(crate) use self::shell_parse::{
    ScanParenResult, extract_inline_command_substitutions, scan_backtick_end,
    scan_dollar_brace_end, scan_dollar_paren_end,
};

use self::dangerous::*;
#[cfg(test)]
use self::path_checks::*;
use self::safety::*;
use self::shell_parse::*;

/// Provenance of a tool call's authorization decision, passed to [`crate::tools::ToolProvider::run_with_origin`]
/// so host embedders can distinguish an explicit human "Allow" click from policy or session rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalOrigin {
    /// Allowed automatically by the active [`ApprovalPolicy`] or built-in/configured rules.
    AutoPolicy,
    /// Allowed by the opt-in AI Guardian reviewer (`approvals_reviewer = "guardian"`).
    Guardian,
    /// Allowed by a session-scoped rule (`[p]` prefix/tool allow or `[a]` auto-allow session).
    SessionRule,
    /// Explicitly approved by the user for this specific tool call (`[y]`).
    ExplicitUser,
}

/// Decision returned by [`ApprovalRules::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalDecision {
    /// Execute without prompting.
    Allow,
    /// Require interactive user confirmation (or decline cleanly in non-interactive/headless mode).
    Ask,
    /// Hard-block execution before prompting (even under `ApprovalPolicy::Never`).
    Deny { reason: String },
}

/// Structured dry-run explanation returned by [`ApprovalRules::explain_bash_command`] (used by
/// `entropy --policy-check` so users and CI pipelines can audit permission/sandbox rules without
/// executing commands).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PolicyCheckReport {
    pub command: String,
    pub decision: String,
    pub reason: String,
    pub approval_policy: String,
    pub sandbox: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggested_prefix: Option<String>,
    pub has_shell_metacharacters: bool,
    pub trusted_verify_enabled: bool,
}

/// Configurable command/tool permission rules stored under `[permissions]` in `config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalRules {
    /// Extra command prefixes auto-allowed (for simple, non-chained commands) under `Commands`.
    #[serde(default, alias = "allow", skip_serializing_if = "Vec::is_empty")]
    pub allow_commands: Vec<String>,
    /// Command substrings/prefixes always blocked (even under `ApprovalPolicy::Never`).
    #[serde(default, alias = "deny", skip_serializing_if = "Vec::is_empty")]
    pub deny_commands: Vec<String>,
    /// Workspace-relative paths or globs completely hidden from reads, searches, and writes
    /// (e.g. `.env`, `.env.*`, `*.pem`, `secrets/`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hidden_paths: Vec<String>,
    /// Workspace-relative paths or globs kept read-only (e.g. `tests/`, `.github/workflows/`,
    /// `CODEOWNERS`, lockfiles).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub write_protected_paths: Vec<String>,
    /// Auto-allow built-in read-only/verification commands (e.g. `git status`, `cargo test`, `ls`, `rg`).
    #[serde(default = "default_true")]
    pub default_allow_safe: bool,
    /// Block built-in catastrophic/destructive shell patterns (e.g. `rm -rf /`, `git push --force`, `curl | sh`).
    #[serde(default = "default_true")]
    pub default_deny_dangerous: bool,
    /// Runtime-only flag: whether code-executing build/test verification prefixes (`cargo check`,
    /// `cargo test`, `go test`, `pytest`, `tsc --noEmit`, etc.) may be auto-allowed under
    /// `ApprovalPolicy::Commands`. Only enabled when the workspace is trusted or OS sandboxing is active.
    #[serde(skip)]
    pub allow_trusted_verify: bool,
    /// Runtime-only flag (used by Minimal Context bash-only mode): even under
    /// `ApprovalPolicy::Never`, require interactive approval (`Ask`) for recursive `rm -r`/`rm -rf`
    /// commands targeting non-`/tmp` paths (catastrophic `rm -rf` targets remain hard-denied).
    #[serde(skip)]
    pub ask_on_recursive_rm: bool,
    /// Runtime-only flag: whether an OS sandbox (`workspace` / `workspace-net`) is actively
    /// enforcing `hidden_paths` inside spawned `bash` shells. When `false` and `hidden_paths` is
    /// non-empty, bulk directory-scanning commands (`rg`, `fd`, `tree`, `ls`, `diff`, `git grep`,
    /// `git show`, `git log`, `git diff`, `git ls-files`, `git blame`) are not auto-allowed under
    /// `ApprovalPolicy::Commands`.
    #[serde(skip)]
    pub sandbox_enforces_path_rules: bool,
}

fn default_true() -> bool {
    true
}

impl Default for ApprovalRules {
    fn default() -> Self {
        Self {
            allow_commands: Vec::new(),
            deny_commands: Vec::new(),
            hidden_paths: Vec::new(),
            write_protected_paths: Vec::new(),
            default_allow_safe: true,
            default_deny_dangerous: true,
            allow_trusted_verify: false,
            ask_on_recursive_rm: false,
            sandbox_enforces_path_rules: false,
        }
    }
}

impl ApprovalRules {
    pub fn is_default(&self) -> bool {
        self.allow_commands.is_empty()
            && self.deny_commands.is_empty()
            && self.hidden_paths.is_empty()
            && self.write_protected_paths.is_empty()
            && self.default_allow_safe
            && self.default_deny_dangerous
    }

    /// Builds normalized [`crate::path_rules::PathBoundaryRules`] from `hidden_paths` and
    /// `write_protected_paths`.
    pub fn path_boundary_rules(&self) -> crate::path_rules::PathBoundaryRules {
        crate::path_rules::PathBoundaryRules::new(
            self.hidden_paths.clone(),
            self.write_protected_paths.clone(),
        )
    }

    /// Merges higher-precedence (project) rules onto `self`.
    pub fn merge(&mut self, other: Self) {
        for p in other.allow_commands {
            if !self.allow_commands.contains(&p) {
                self.allow_commands.push(p);
            }
        }
        for p in other.deny_commands {
            if !self.deny_commands.contains(&p) {
                self.deny_commands.push(p);
            }
        }
        for p in other.hidden_paths {
            if let Some(norm) = crate::path_rules::normalize_path_rule(&p)
                && !self.hidden_paths.contains(&norm)
            {
                self.hidden_paths.push(norm);
            }
        }
        for p in other.write_protected_paths {
            if let Some(norm) = crate::path_rules::normalize_path_rule(&p)
                && !self.write_protected_paths.contains(&norm)
            {
                self.write_protected_paths.push(norm);
            }
        }
        if !other.default_allow_safe {
            self.default_allow_safe = false;
        }
        if !other.default_deny_dangerous {
            self.default_deny_dangerous = false;
        }
    }

    /// Evaluates a tool call against deny rules, session overrides, allow rules, and base policy.
    ///
    /// `provider_needs_approval` supplies the baseline approval requirement for non-builtin tools
    /// (MCP / custom tools); pass `None` for built-in workspace tools.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        tool_name: &str,
        raw_args: &str,
        policy: ApprovalPolicy,
        provider_needs_approval: Option<bool>,
        session_prefixes: &[String],
        session_tools: &[String],
        session_auto_allow: bool,
    ) -> ApprovalDecision {
        self.evaluate_with_default_cwd(
            tool_name,
            raw_args,
            policy,
            provider_needs_approval,
            session_prefixes,
            session_tools,
            session_auto_allow,
            None,
        )
    }

    /// Variant of [`Self::evaluate`] that also accounts for a persistent shell's live working
    /// directory (`default_bash_cwd`, workspace-relative or absolute) whenever a `bash` tool call
    /// omits an explicit `"cwd"` argument.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_default_cwd(
        &self,
        tool_name: &str,
        raw_args: &str,
        policy: ApprovalPolicy,
        provider_needs_approval: Option<bool>,
        session_prefixes: &[String],
        session_tools: &[String],
        session_auto_allow: bool,
        default_bash_cwd: Option<&str>,
    ) -> ApprovalDecision {
        let default_bash_cwd = default_bash_cwd.map(str::trim).filter(|s| !s.is_empty());
        // 1. Check bash command deny rules FIRST (enforced even under ApprovalPolicy::Never).
        let bash_parsed = if tool_name == "bash" {
            let Some(parsed) = parse_bash_args_object(raw_args) else {
                // Fail closed if bash arguments aren't valid JSON even after repair.
                return ApprovalDecision::Ask;
            };
            let cmd = parsed
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let effective_cwd = parsed
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or(default_bash_cwd);
            if let Some(reason) = self.check_denied_command_with_cwd(cmd, effective_cwd) {
                return ApprovalDecision::Deny { reason };
            }
            Some(parsed)
        } else {
            None
        };

        // In Minimal Context mode (`ask_on_recursive_rm`), even under `ApprovalPolicy::Never`,
        // still pause to confirm non-`/tmp` recursive `rm -r`/`rm -rf`, destructive infra/SQL
        // commands (e.g. `terraform destroy`, `kubectl delete`, `DROP DATABASE`), and commands
        // referencing configured `permissions.hidden_paths` (unless the user explicitly chose
        // `[a]` auto-allow for the rest of the session).
        if !session_auto_allow
            && self.ask_on_recursive_rm
            && let Some(parsed) = bash_parsed.as_ref()
        {
            let cmd = parsed
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let trimmed = cmd.trim();
            if contains_non_tmp_recursive_rm(cmd) {
                return ApprovalDecision::Ask;
            }
            if self.default_deny_dangerous && is_destructive_infra_or_sql_command(trimmed).is_some()
            {
                return ApprovalDecision::Ask;
            }
            let effective_cwd = parsed
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or(default_bash_cwd);
            if self.bash_command_touches_hidden_path(trimmed, effective_cwd)
                || self.bash_command_unsandboxed_bulk_reader_with_hidden_paths(trimmed)
                || self.bash_command_mutates_write_protected_path(trimmed, effective_cwd)
            {
                return ApprovalDecision::Ask;
            }
        }

        // If the user explicitly pressed `[a]` ("Auto-allow session") or set policy = Never.
        if session_auto_allow || policy == ApprovalPolicy::Never {
            return ApprovalDecision::Allow;
        }

        // Parse non-bash tool arguments JSON at most once across session-key lookup and tool-kind
        // classification (`mcp_call`, `subagent`, `lsp`).
        let parsed_non_bash = if bash_parsed.is_none()
            && ((matches!(tool_name, "mcp_call" | "subagent") && !session_tools.is_empty())
                || (tool_name == "lsp"
                    && (!session_tools.is_empty() || provider_needs_approval.is_none()))
                || (tool_name == "apply_patch" && provider_needs_approval.is_none()))
        {
            parse_tool_args_object(raw_args)
        } else {
            None
        };

        // 2. Session-approved tool keys (scoped to target MCP tool for `mcp_call` and mode for
        //    `subagent` so approving one benign call never auto-approves unrelated/mutating ones).
        if !session_tools.is_empty() {
            let tool_key = session_tool_approval_key_parsed(tool_name, parsed_non_bash.as_ref());
            if !tool_key.is_empty() && session_tools.iter().any(|t| t == &tool_key) {
                return ApprovalDecision::Allow;
            }
        }

        // 3. Built-in `bash` command prefix matching (plus read-only background job inspection/stop).
        if let Some(parsed) = bash_parsed {
            let cmd = parsed
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let trimmed = cmd.trim();
            if self.default_deny_dangerous
                && is_destructive_infra_or_sql_command(trimmed).is_some()
            {
                return ApprovalDecision::Ask;
            }
            if trimmed.is_empty()
                && policy != ApprovalPolicy::Everything
                && is_bg_job_management_parsed(&parsed)
            {
                return ApprovalDecision::Allow;
            }
            let (explicit_cwd, unsafe_cwd) = match parsed.get("cwd") {
                None | Some(Value::Null) => (
                    None,
                    default_bash_cwd.is_some_and(|s| !is_safe_relative_subpath(s)),
                ),
                Some(Value::String(s)) => {
                    let t = s.trim();
                    if t.is_empty() {
                        (
                            None,
                            default_bash_cwd.is_some_and(|d| !is_safe_relative_subpath(d)),
                        )
                    } else {
                        (Some(t), !is_safe_relative_subpath(t))
                    }
                }
                Some(_) => (None, true),
            };
            let effective_cwd = explicit_cwd.or(default_bash_cwd);
            if !trimmed.is_empty()
                && !unsafe_cwd
                && !self.bash_command_touches_hidden_path(trimmed, effective_cwd)
                && !self.bash_command_unsandboxed_bulk_reader_with_hidden_paths(trimmed)
                && !self.bash_command_mutates_write_protected_path(trimmed, effective_cwd)
            {
                if !has_shell_metacharacters(trimmed) {
                    if self.is_simple_command_allowed(trimmed, policy, session_prefixes) {
                        return ApprovalDecision::Allow;
                    }
                } else if self.is_safe_pipeline_allowed(trimmed, policy, session_prefixes) {
                    return ApprovalDecision::Allow;
                }
            }
            return ApprovalDecision::Ask;
        }

        // 4. Non-bash tools: custom/MCP providers or built-in workspace tools.
        let asks = match provider_needs_approval {
            Some(needs) => needs,
            None => {
                let tool_kind = kind_for_parsed_args(tool_name, parsed_non_bash.as_ref());
                match policy {
                    ApprovalPolicy::Never => false,
                    ApprovalPolicy::Commands => tool_kind == Kind::Runs,
                    ApprovalPolicy::Everything => tool_kind != Kind::Reads,
                }
            }
        };
        if asks {
            ApprovalDecision::Ask
        } else {
            ApprovalDecision::Allow
        }
    }

    /// Returns `Some(reason)` when a tool call triggered a deterministic security guard
    /// (`hidden_paths`, `write_protected_paths`, destructive infra/SQL, minimal-mode recursive
    /// `rm`, outside-workspace `cwd`, or malformed `bash` arguments) that MUST always be reviewed
    /// by a human (never auto-approved by the AI Guardian reviewer).
    pub fn requires_human_only_review(
        &self,
        tool_name: &str,
        raw_args: &str,
        default_bash_cwd: Option<&str>,
    ) -> Option<&'static str> {
        if tool_name != "bash" {
            return None;
        }
        let default_bash_cwd = default_bash_cwd.map(str::trim).filter(|s| !s.is_empty());
        let Some(parsed) = parse_bash_args_object(raw_args) else {
            return Some("malformed bash arguments");
        };
        let cmd = parsed
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let trimmed = cmd.trim();
        if self.ask_on_recursive_rm && contains_non_tmp_recursive_rm(cmd) {
            return Some("recursive rm outside /tmp");
        }
        if self.default_deny_dangerous && is_destructive_infra_or_sql_command(trimmed).is_some() {
            return Some("destructive infrastructure or SQL command");
        }
        let (explicit_cwd, unsafe_cwd) = match parsed.get("cwd") {
            None | Some(Value::Null) => (
                None,
                default_bash_cwd.is_some_and(|s| !is_safe_relative_subpath(s)),
            ),
            Some(Value::String(s)) => {
                let t = s.trim();
                if t.is_empty() {
                    (
                        None,
                        default_bash_cwd.is_some_and(|d| !is_safe_relative_subpath(d)),
                    )
                } else {
                    (Some(t), !is_safe_relative_subpath(t))
                }
            }
            Some(_) => (None, true),
        };
        if unsafe_cwd {
            return Some("bash working directory outside workspace");
        }
        let effective_cwd = explicit_cwd.or(default_bash_cwd);
        if self.bash_command_touches_hidden_path(trimmed, effective_cwd) {
            return Some("references permissions.hidden_paths");
        }
        if self.bash_command_unsandboxed_bulk_reader_with_hidden_paths(trimmed) {
            return Some("bulk or git-history reader with permissions.hidden_paths");
        }
        if self.bash_command_mutates_write_protected_path(trimmed, effective_cwd) {
            return Some("mutates permissions.write_protected_paths");
        }
        None
    }

    /// Workspace-aware variant of [`Self::requires_human_only_review`] that also checks on-disk
    /// symlink escapes out of `workspace_root` (or into `hidden_paths` / `write_protected_paths`)
    /// so the AI Guardian reviewer cannot auto-approve a symlink escape it cannot inspect from
    /// command arguments alone.
    pub fn requires_human_only_review_in_workspace(
        &self,
        tool_name: &str,
        raw_args: &str,
        default_bash_cwd: Option<&str>,
        workspace_root: &std::path::Path,
        persisted_cwd: Option<&std::path::Path>,
    ) -> Option<&'static str> {
        if let Some(reason) = self.requires_human_only_review(tool_name, raw_args, default_bash_cwd)
        {
            return Some(reason);
        }
        if tool_name == "bash"
            && self.bash_command_escapes_workspace_via_symlink_with_default_cwd(
                raw_args,
                workspace_root,
                persisted_cwd,
            )
        {
            return Some("symlink escapes workspace");
        }
        None
    }

    /// Evaluates a shell command without executing it and explains which rule produced the
    /// decision (`allow`, `ask`, or `deny`), mirroring [`Self::evaluate`] exactly.
    pub fn explain_bash_command(
        &self,
        command: &str,
        policy: ApprovalPolicy,
        sandbox: crate::sandbox::SandboxMode,
    ) -> PolicyCheckReport {
        let raw_args = serde_json::json!({ "command": command }).to_string();
        let decision = self.evaluate("bash", &raw_args, policy, None, &[], &[], false);
        let trimmed = command.trim();
        let has_meta = has_shell_metacharacters(trimmed);
        let policy_label = match policy {
            ApprovalPolicy::Commands => "commands",
            ApprovalPolicy::Everything => "everything",
            ApprovalPolicy::Never => "never",
        };
        let (decision_label, reason) = match decision {
            ApprovalDecision::Deny { reason } => ("deny".to_string(), reason),
            ApprovalDecision::Allow => {
                let reason = if policy == ApprovalPolicy::Never {
                    "allowed because approval policy is `never` (not blocked by deny rules)".into()
                } else if !has_meta {
                    if self.allow_commands.iter().any(|p| {
                        let norm = normalize_whitespace(p);
                        !norm.is_empty() && matches_command_prefix(trimmed, &norm)
                    }) {
                        "allowed by custom `[permissions].allow_commands` rule".into()
                    } else {
                        "allowed by built-in safe read-only/verification command allowlist".into()
                    }
                } else {
                    "allowed as a safe pipeline/chain of allowlisted commands".into()
                };
                ("allow".to_string(), reason)
            }
            ApprovalDecision::Ask => {
                let reason = if self.ask_on_recursive_rm && contains_non_tmp_recursive_rm(trimmed) {
                    "requires confirmation: recursive `rm` outside `/tmp` in minimal mode".into()
                } else if self.default_deny_dangerous
                    && let Some(kind) = is_destructive_infra_or_sql_command(trimmed)
                {
                    format!("requires confirmation: destructive command ({kind})")
                } else if policy == ApprovalPolicy::Everything {
                    "requires confirmation: approval policy is `everything`".into()
                } else if trimmed.is_empty() {
                    "requires confirmation: empty command".into()
                } else if self.bash_command_touches_hidden_path(trimmed, None) {
                    "requires confirmation: command references a path matched by `permissions.hidden_paths`".into()
                } else if self.bash_command_unsandboxed_bulk_reader_with_hidden_paths(trimmed) {
                    "requires confirmation: directory/repo-scanning command could read `permissions.hidden_paths` without OS sandboxing".into()
                } else if self.bash_command_mutates_write_protected_path(trimmed, None) {
                    "requires confirmation: command may modify a path matched by `permissions.write_protected_paths` without OS sandboxing".into()
                } else if has_meta {
                    "requires confirmation: command contains shell metacharacters outside safe pipelines".into()
                } else {
                    "requires confirmation: command is not in the allowlist".into()
                };
                ("ask".to_string(), reason)
            }
        };
        PolicyCheckReport {
            command: command.to_string(),
            decision: decision_label,
            reason,
            approval_policy: policy_label.to_string(),
            sandbox: sandbox.config_value().to_string(),
            suggested_prefix: suggest_command_prefix(trimmed),
            has_shell_metacharacters: has_meta,
            trusted_verify_enabled: self.allow_trusted_verify,
        }
    }

    pub fn check_denied_command(&self, command: &str) -> Option<String> {
        self.check_denied_command_with_cwd(command, None)
    }

    pub fn check_denied_command_with_cwd(
        &self,
        command: &str,
        cwd: Option<&str>,
    ) -> Option<String> {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Only run full recursive unquoted segment collection when custom `deny_commands` are
        // configured; built-in danger checks perform their own single-pass segment scan below.
        if !self.deny_commands.is_empty() {
            // Preserve newlines (`\n`/`\r`) for shell segment splitting so multiline commands
            // (e.g. `true\nrm -rf /`) split into separate statements rather than collapsing.
            let lower_raw = trimmed.to_ascii_lowercase();
            let lower_norm = normalize_whitespace(&lower_raw);

            let mut unquoted_segments = Vec::new();
            let mut depth_exceeded = false;
            collect_unquoted_segments_recursive(
                trimmed,
                0,
                &mut unquoted_segments,
                &mut depth_exceeded,
            );

            for pattern in &self.deny_commands {
                let pat = normalize_whitespace(pattern);
                if pat.is_empty() {
                    continue;
                }
                let pat_lower = pat.to_ascii_lowercase();
                if lower_norm.contains(&pat_lower)
                    || unquoted_segments
                        .iter()
                        .any(|seg| matches_command_prefix(seg, &pat_lower) || seg.contains(&pat_lower))
                {
                    return Some(format!("matched configured deny rule `{pat}`"));
                }
            }

            if depth_exceeded {
                return Some("excessively nested or unbalanced shell quoting/substitution".to_string());
            }
        }

        if self.default_deny_dangerous
            && let Some(reason) = match_builtin_dangerous_with_dir(trimmed, cwd)
        {
            return Some(reason.to_string());
        }

        None
    }

    fn is_simple_command_allowed(
        &self,
        trimmed: &str,
        policy: ApprovalPolicy,
        session_prefixes: &[String],
    ) -> bool {
        // Session-approved prefixes take effect even under `Everything` since the user
        // explicitly clicked "Allow <prefix> this session", while still blocking built-in
        // arbitrary-command-execution / config-injection flags (e.g. `rg --pre`, `fd -x`, `git -c`).
        if session_prefixes
            .iter()
            .any(|p| matches_command_prefix(trimmed, p))
            && !has_dangerous_builtin_exec_flags(trimmed)
        {
            return true;
        }
        // Config/default safe prefixes apply under `Commands` (not `Everything`).
        if policy != ApprovalPolicy::Everything {
            if self
                .allow_commands
                .iter()
                .any(|p| matches_command_prefix(trimmed, p))
                && !has_dangerous_builtin_exec_flags(trimmed)
            {
                return true;
            }
            if self.default_allow_safe
                && is_builtin_safe_command(trimmed, self.allow_trusted_verify)
                && !has_dangerous_builtin_exec_flags(trimmed)
            {
                return true;
            }
        }
        false
    }

    /// Auto-allows simple Unix pipelines (e.g. `git log --oneline | head -20`,
    /// `cargo test 2>&1 | tail -n 30`) and `&&` chains of individually safe commands/pipelines
    /// (e.g. `cargo check && cargo test`, `git status && git diff --stat`) where every segment is
    /// individually allowed, no other shell metacharacters/substitutions/file-redirections appear,
    /// and only bare `2>&1` stderr-to-stdout merging is stripped from segments.
    fn is_safe_pipeline_allowed(
        &self,
        trimmed: &str,
        policy: ApprovalPolicy,
        session_prefixes: &[String],
    ) -> bool {
        if cfg!(windows) || policy == ApprovalPolicy::Everything {
            return false;
        }
        let Some(chains) = split_safe_unix_and_chains(trimmed) else {
            return false;
        };
        if chains.len() > 6 {
            return false;
        }
        chains.iter().enumerate().all(|(chain_idx, chain_part)| {
            let Some(segments) = split_safe_unix_pipeline(chain_part) else {
                return false;
            };
            if segments.len() > 6 {
                return false;
            }
            if chain_idx == 0
                && chains.len() >= 2
                && segments.len() == 1
                && self.default_allow_safe
                && is_safe_relative_cd_segment(chain_part)
            {
                return true;
            }
            segments.iter().enumerate().all(|(idx, seg)| {
                self.is_simple_command_allowed(seg, policy, session_prefixes)
                    || (idx > 0 && self.default_allow_safe && is_safe_stdin_pipeline_filter(seg))
            })
        })
    }
}

fn parse_tool_args_object(raw_args: &str) -> Option<Value> {
    crate::wire::parse_tool_args_object(raw_args)
}

fn parse_bash_args_object(raw_args: &str) -> Option<Value> {
    if let Some(obj) = parse_tool_args_object(raw_args) {
        return Some(obj);
    }
    // Mirror `Workspace::run_streaming_for_call_opts` schema-aware coercion so a bare JSON string
    // like `"rm -rf /"` is checked against hard-deny rules instead of downgrading to `Ask`.
    let bash_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "command": { "type": "string" }
        },
        "required": ["command"]
    });
    let repaired = crate::wire::repair_tool_arguments_with_schema(raw_args, Some(&bash_schema));
    let parsed = serde_json::from_str::<Value>(&repaired).ok()?;
    parsed.is_object().then_some(parsed)
}

fn lsp_op_from_parsed(parsed: &Value) -> Option<String> {
    parsed
        .get("op")
        .or_else(|| parsed.get("action"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

fn is_lsp_mutating_parsed(parsed: &Value) -> bool {
    match lsp_op_from_parsed(parsed).as_deref() {
        Some("rename") => true,
        Some("code_action" | "code_actions" | "fix") => match parsed.get("apply") {
            Some(Value::Bool(true)) | Some(Value::Number(_)) => true,
            Some(Value::String(s)) => !s.trim().is_empty(),
            _ => false,
        },
        _ => false,
    }
}

fn kind_for_parsed_args(tool_name: &str, parsed: Option<&Value>) -> Kind {
    if tool_name == "lsp" && parsed.is_some_and(is_lsp_mutating_parsed) {
        return Kind::Changes;
    }
    if tool_name == "apply_patch"
        && parsed
            .and_then(|v| v.get("dry_run"))
            .and_then(Value::as_bool)
            == Some(true)
    {
        return Kind::Reads;
    }
    kind(tool_name)
}

fn session_tool_approval_key_parsed(tool_name: &str, parsed: Option<&Value>) -> String {
    match tool_name {
        "mcp_call" => {
            let target = parsed
                .and_then(|v| {
                    v.get("name")
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_string())
                })
                .filter(|s| !s.is_empty());
            match target {
                Some(t) => format!("mcp_call:{t}"),
                None => String::new(),
            }
        }
        "subagent" => {
            let is_apply_patch = parsed.is_some_and(|v| match v.get("apply_patch") {
                None | Some(Value::Null) => false,
                Some(Value::String(s)) => !s.trim().is_empty(),
                Some(_) => true,
            });
            if is_apply_patch {
                return "subagent:apply_patch".to_string();
            }
            let mode = parsed
                .and_then(|v| {
                    v.get("mode")
                        .and_then(Value::as_str)
                        .map(crate::subagent::SubagentMode::parse)
                })
                .unwrap_or(crate::subagent::SubagentMode::ReadOnly);
            format!("subagent:{}", mode.label())
        }
        "lsp" => {
            if parsed.is_some_and(is_lsp_mutating_parsed) {
                let op = match parsed.and_then(lsp_op_from_parsed).as_deref() {
                    Some("code_action" | "code_actions" | "fix") => "code_action".to_string(),
                    Some(other) => other.to_string(),
                    None => "edit".to_string(),
                };
                format!("lsp:{op}")
            } else {
                "lsp:read".to_string()
            }
        }
        crate::SANDBOX_RETRY_TOOL_NAME => String::new(),
        other => other.to_string(),
    }
}

/// Returns the session-approval key for a tool call.
/// - `mcp_call` is scoped to `mcp_call:<target>` so approving one MCP tool never approves all.
/// - `subagent` is scoped to `subagent:<mode>` so approving `verify` never approves `worktree`.
/// - Other tools use their tool name directly.
pub fn session_tool_approval_key(tool_name: &str, raw_args: &str) -> String {
    let parsed = if matches!(tool_name, "mcp_call" | "subagent" | "lsp") {
        parse_tool_args_object(raw_args)
    } else {
        None
    };
    session_tool_approval_key_parsed(tool_name, parsed.as_ref())
}

/// Extracts the `"command"` string from a `bash` tool call's JSON arguments (applying the same
/// schema-aware repair pass as tool execution so bare-string / malformed JSON arguments match
/// approval checks and UI prompts).
pub fn extract_bash_command(raw_args: &str) -> String {
    parse_bash_args_object(raw_args)
        .and_then(|v| v.get("command").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_default()
}

fn is_bg_job_management_parsed(val: &Value) -> bool {
    let Some(bg) = val.get("bg").and_then(Value::as_str).map(str::trim) else {
        return false;
    };
    bg.eq_ignore_ascii_case("list")
        || bg.starts_with("output:")
        || bg.starts_with("wait:")
        || bg.starts_with("stop:")
}
