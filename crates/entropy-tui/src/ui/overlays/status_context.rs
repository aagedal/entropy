//! `/status` dashboard and `/context` visual breakdown overlays.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Paragraph};
use unicode_width::UnicodeWidthStr;

use crate::state::{AppState, ContextBreakdown};
use super::{render_wrapped_scrollable_lines, surface_style};
use super::super::{
    ALT_M_LABEL, ALT_P_LABEL, blend_color, c_accent, c_accent_alt, c_border_focus,
    c_border_subtle, c_branch, c_err, c_muted, c_ok, c_sel_bg, c_surface_bg, c_surface_fg,
    c_user_fg, c_warn,
};
use super::super::format::{
    fmt_pct_compact, fmt_tokens, fmt_tokens_detailed, sanitize_terminal_text, truncate_display,
};

pub(super) fn draw_status_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    active_tab: usize,
    scroll: usize,
) {
    const TABS: [&str; 4] = [
        "1 Overview",
        "2 Context & Cost",
        "3 Security & Sandbox",
        "4 Tools & MCP/LSP",
    ];
    let tab = active_tab % TABS.len();
    let bottom_hint = if popup.width >= 94 {
        " Tab/←→/1-4 tabs · p provider · m model · t theme · e edit config · ↑↓ scroll · Esc close "
    } else {
        " 1-4 tabs · p/m/t/e quick edit · ↑↓ scroll · Esc close "
    };
    let block = Block::default()
        .title(Span::styled(
            " Status & Settings ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(1)])
        .split(inner);

    let mut tab_spans: Vec<Span<'static>> = Vec::new();
    for (i, label) in TABS.iter().enumerate() {
        if i > 0 {
            tab_spans.push(Span::styled("  ", Style::default().fg(c_border_subtle())));
        }
        let style = if i == tab {
            if c_sel_bg() == Color::Reset {
                Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
            } else {
                Style::default()
                    .fg(c_user_fg())
                    .bg(c_sel_bg())
                    .add_modifier(Modifier::BOLD)
            }
        } else {
            Style::default().fg(c_muted())
        };
        tab_spans.push(Span::styled(format!(" {label} "), style));
    }
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(tab_spans),
            Line::from(Span::styled(
                "─".repeat(chunks[0].width as usize),
                Style::default().fg(c_border_subtle()),
            )),
        ]),
        chunks[0],
    );

    let kv = |k: &str, v: String, col: Color| -> Line<'static> {
        Line::from(vec![
            Span::styled(format!("  {k:<20}"), Style::default().fg(c_muted())),
            Span::styled(sanitize_terminal_text(&v), Style::default().fg(col)),
        ])
    };
    let kv_hint = |k: &str, v: String, col: Color, how: &str| -> Line<'static> {
        let mut spans = vec![
            Span::styled(format!("  {k:<20}"), Style::default().fg(c_muted())),
            Span::styled(sanitize_terminal_text(&v), Style::default().fg(col)),
        ];
        if !how.is_empty() {
            spans.push(Span::styled("  → ", Style::default().fg(c_border_subtle())));
            spans.push(Span::styled(how.to_string(), Style::default().fg(c_muted())));
        }
        Line::from(spans)
    };
    let section_hdr = |title: &'static str| -> Line<'static> {
        Line::from(Span::styled(
            title,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
    };

    let mut lines: Vec<Line<'static>> = Vec::new();
    let ep = state.connection.endpoint();
    match tab {
        0 => {
            let mode = if state.plan_mode {
                match state
                    .connection
                    .external_harness
                    .as_deref()
                    .map(|ext| ext.kind)
                {
                    Some(entropy::ExternalHarnessKind::ClaudeCode) => {
                        "Plan (Claude --permission-mode plan)"
                    }
                    Some(entropy::ExternalHarnessKind::Codex) => "Plan (Codex read-only sandbox)",
                    Some(entropy::ExternalHarnessKind::Acp) => "Plan (ACP best-effort)",
                    None => "Plan (read-only)",
                }
            } else if state.minimal_context {
                "Minimal (bash-only · auto-run)"
            } else {
                "Build"
            };
            let provider_hint = format!("[p] or /provider ({ALT_P_LABEL})");
            let model_hint = format!("[m] or /model ({ALT_M_LABEL})");
            let reasoning_val = match state.connection.first_step_effort {
                Some(first) => format!(
                    "effort={} · first={} · summary={}",
                    state.connection.reasoning_effort.config_value(),
                    first.config_value(),
                    state.connection.reasoning_summary.config_value(),
                ),
                None => format!(
                    "effort={} · summary={}",
                    state.connection.reasoning_effort.config_value(),
                    state.connection.reasoning_summary.config_value(),
                ),
            };
            if let Some(ext) = state.connection.external_harness.as_ref() {
                lines.push(section_hdr("External CLI Harness Backend"));
                lines.push(kv_hint(
                    "Harness",
                    format!(
                        "⇄ {} ({})",
                        sanitize_terminal_text(&state.connection.source_label),
                        ext.kind.protocol_label()
                    ),
                    c_warn(),
                    &provider_hint,
                ));
                lines.push(kv(
                    "Command",
                    ext.command_display(),
                    if state.connection.reachable { c_ok() } else { c_err() },
                ));
                lines.push(kv_hint(
                    "Model",
                    if state.connection.model.is_empty() {
                        "default (CLI managed)".into()
                    } else {
                        sanitize_terminal_text(&state.connection.model)
                    },
                    c_accent_alt(),
                    &model_hint,
                ));
                lines.push(kv(
                    "Remote session",
                    state
                        .chat
                        .external_session
                        .as_ref()
                        .map(|s| s.session_id.clone())
                        .unwrap_or_else(|| "(starts on first prompt)".into()),
                    c_muted(),
                ));
                lines.push(kv(
                    "Feature note",
                    "Tools, context pruning, MCP/LSP & sandbox run in the external CLI; /tools, /minimal, /btw, /oracle & cache warming are unavailable.".into(),
                    c_warn(),
                ));
            } else {
            lines.push(section_hdr("Endpoint & Model"));
            lines.push(kv_hint(
                "Provider / Source",
                if state.connection.auto_detected {
                    format!(
                        "{} (auto-detected)",
                        sanitize_terminal_text(&state.connection.source_label)
                    )
                } else {
                    sanitize_terminal_text(&state.connection.source_label)
                },
                c_surface_fg(),
                &provider_hint,
            ));
            lines.push(kv_hint(
                "Model",
                if state.connection.model.is_empty() {
                    "(none)".into()
                } else {
                    sanitize_terminal_text(&state.connection.model)
                },
                c_accent_alt(),
                &model_hint,
            ));
            lines.push(kv_hint(
                "Wire protocol",
                state.connection.wire.label().into(),
                c_surface_fg(),
                "config.toml: wire ([e]) or provider preset",
            ));
            lines.push(kv_hint(
                "Base URL",
                if state.connection.base_url.is_empty() {
                    "(none — auto-detect)".into()
                } else {
                    sanitize_terminal_text(&state.connection.base_url)
                },
                c_muted(),
                "/connect <url> · --url · config.toml: base_url",
            ));
            lines.push(kv_hint(
                "Reasoning",
                reasoning_val,
                c_surface_fg(),
                "/think <effort|first|summary> · --think",
            ));
            lines.push(kv_hint(
                "Idle timeout",
                {
                    let d = ep.effective_idle_timeout();
                    if d.is_zero() {
                        "disabled".into()
                    } else {
                        format!("{}s", d.as_secs())
                    }
                },
                c_surface_fg(),
                "--stream-idle-timeout · config.toml: stream_idle_timeout_secs ([e])",
            ));
            lines.push(kv_hint(
                "Cache warming",
                state.connection.cache_warming.config_value().into(),
                if state.connection.cache_warming == entropy::CacheWarmingMode::Idle {
                    c_ok()
                } else {
                    c_muted()
                },
                "config.toml: cache_warming = \"idle\"|\"off\" ([e])",
            ));
            }
            if let Some(rl) = entropy::latest_endpoint_rate_limit(&ep.completions_url) {
                let summary = rl.summary_line();
                if !summary.is_empty() {
                    let rl_color = if rl.is_low() {
                        c_err()
                    } else if rl.requests_remaining_pct().is_some_and(|p| p <= 25)
                        || rl.tokens_remaining_pct().is_some_and(|p| p <= 25)
                    {
                        c_warn()
                    } else {
                        c_ok()
                    };
                    lines.push(kv_hint(
                        "Rate limit",
                        sanitize_terminal_text(&summary),
                        rl_color,
                        "live x-ratelimit-* / anthropic-ratelimit-* headers (see [2] Telemetry)",
                    ));
                }
            }
            if state.connection.external_harness.is_none()
                && let Some(tel) = entropy::wire::cached_local_telemetry(&state.connection.base_url)
                && let Some(summary) = tel.summary()
            {
                lines.push(kv_hint(
                    "Local runtime",
                    sanitize_terminal_text(&summary),
                    c_ok(),
                    "live llama-server / Ollama / Unsloth Studio probe",
                ));
            }
            lines.push(Line::default());
            lines.push(section_hdr("Session, Appearance & Workspace"));
            lines.push(kv_hint(
                "Mode",
                mode.into(),
                if state.plan_mode || state.minimal_context {
                    c_warn()
                } else {
                    c_ok()
                },
                "Shift+Tab · /plan · /build · /minimal",
            ));
            if let Some(goal) = state.chat.goal.as_deref() {
                lines.push(kv_hint(
                    "Active goal",
                    truncate_display(&sanitize_terminal_text(goal), 44),
                    c_warn(),
                    "/goal status · /goal clear",
                ));
            }
            lines.push(kv_hint(
                "Theme",
                super::super::active_theme_name().to_string(),
                c_branch(),
                "[t] or /theme · ENTROPY_THEME",
            ));
            lines.push(kv_hint(
                "Transcript UI",
                format!(
                    "thinking={} · tools={}",
                    if state.show_thinking { "shown" } else { "collapsed" },
                    state.transcript_verbosity().as_str(),
                ),
                c_surface_fg(),
                &[
                    ("toggle_thinking", "/thinking"),
                    ("toggle_tool_cards", "/tools"),
                ]
                .iter()
                .map(|&(id, slash)| match state.keymap.hint(id) {
                    Some(key) => format!("{key} ({slash})"),
                    None => slash.to_string(),
                })
                .collect::<Vec<_>>()
                .join(" · "),
            ));
            let custom_keys = state.config.keybindings.len();
            let key_warnings = state.keymap.warnings.len();
            lines.push(kv_hint(
                "Keybindings",
                match (custom_keys, key_warnings) {
                    (0, _) => "defaults".to_string(),
                    (n, 0) => format!("{n} remapped action{}", if n == 1 { "" } else { "s" }),
                    (n, w) => format!(
                        "{n} remapped · {w} warning{} (see /doctor)",
                        if w == 1 { "" } else { "s" }
                    ),
                },
                if key_warnings > 0 {
                    c_warn()
                } else {
                    c_surface_fg()
                },
                "[keybindings] in config.toml · /keys",
            ));
            lines.push(kv_hint(
                "Persistent shell",
                if state.persistent_shell {
                    "enabled (cwd/env)".into()
                } else {
                    "off (ephemeral)".into()
                },
                if state.persistent_shell { c_ok() } else { c_muted() },
                "--persistent-shell · config.toml: persistent_shell",
            ));
            lines.push(kv_hint(
                "Session ID",
                state.chat.id.clone(),
                c_surface_fg(),
                "/sessions · /new · /fork",
            ));
            lines.push(kv("Workspace", state.workspace_root.display().to_string(), c_surface_fg()));
            if let Some(wt) = &state.worktree_info {
                lines.push(kv_hint(
                    "Session worktree",
                    format!("{} ({})", wt.branch, wt.path.display()),
                    c_branch(),
                    "launched via -w / --worktree",
                ));
            }
            if let Some(g) = &state.git {
                lines.push(kv_hint("Git", g.badge(), c_branch(), "/git · /diff · /commit"));
            }
            let global_cfg_display = entropy::EntropyConfig::global_path()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "~/.config/entropy/config.toml".into());
            lines.push(kv_hint(
                "Global config",
                global_cfg_display,
                c_muted(),
                "[e] /config edit · /config save · /config project",
            ));
        }
        1 => {
            if let Some(ext) = state.connection.external_harness.as_ref() {
                lines.push(section_hdr("External Harness Context Notice"));
                lines.push(kv(
                    "Managed by",
                    format!(
                        "{} ({}) — Entropy's Stage 1/2 pruning & prompt breakdown are inactive",
                        sanitize_terminal_text(&state.connection.source_label),
                        ext.kind.protocol_label(),
                    ),
                    c_warn(),
                ));
                lines.push(Line::default());
            }
            let bd = state.cached_context_breakdown();
            let bar_w = (chunks[1].width as usize).saturating_sub(4).max(20);
            lines.push(section_hdr("Context Window & Compaction"));
            lines.extend(build_context_visual_lines(&bd, state, bar_w, false));
            lines.push(Line::default());
            lines.push(kv_hint(
                "Context window",
                format!(
                    "{} / {} tokens",
                    fmt_tokens_detailed(bd.used_tokens),
                    fmt_tokens_detailed(bd.context_window),
                ),
                c_surface_fg(),
                "--context <n> · /compact [focus] · /context",
            ));
            if bd.external {
                let threshold =
                    crate::harness::harness_compaction_threshold(&state.config, &state.connection);
                let kind = state.connection.external_harness.as_ref().map(|e| e.kind);
                let text = match (threshold, kind) {
                    (Some(t), Some(entropy::ExternalHarnessKind::Codex)) => format!(
                        "managed by Codex · Entropy asks it to compact by {} ({})",
                        fmt_tokens(t),
                        crate::harness::CODEX_AUTO_COMPACT_KEY
                    ),
                    (Some(t), Some(entropy::ExternalHarnessKind::ClaudeCode)) => format!(
                        "managed by Claude Code · Entropy sets {}={}",
                        crate::harness::CLAUDE_AUTO_COMPACT_ENV,
                        fmt_tokens(t.max(100_000))
                    ),
                    (Some(_), _) => {
                        "managed by the external CLI (it has no setting for Entropy's threshold)"
                            .into()
                    }
                    (None, _) => "managed by the external CLI (use its own /compact)".into(),
                };
                lines.push(kv("Compaction", text, c_muted()));
            } else {
                lines.push(kv_hint(
                    "Stage 1 prune",
                    format!(
                        "{} ({:.0}% → {:.0}%) · pruned {} (epoch {})",
                        fmt_tokens(bd.prune_threshold),
                        bd.prune_ratio * 100.0,
                        bd.prune_target_ratio * 100.0,
                        state.chat.prune_state.pruned_count(),
                        state.chat.prune_state.epoch,
                    ),
                    c_surface_fg(),
                    "automatic (scales with window & wire)",
                ));
                lines.push(kv_hint(
                    "Stage 2 compact",
                    {
                        let eff_comp = state.connection.effective_compaction(&state.config);
                        let mut trigger_spec = if let Some(at) = eff_comp.auto_compact_at.as_deref() {
                            format!("at={at}")
                        } else {
                            format!("buffer={}", eff_comp.buffer.as_deref().unwrap_or("default"))
                        };
                        if entropy::ContextBudget::price_tier_caps_compaction(
                            state.connection.context_window,
                            state.connection.wire,
                            &eff_comp,
                        ) && let Some(tier) = eff_comp.price_tier_tokens
                        {
                            trigger_spec.push_str(&format!(
                                " · kept below {} price tier",
                                fmt_tokens(tier)
                            ));
                        }
                        format!(
                            "{} ({:.0}%) · bg={} ({}) · {trigger_spec}",
                            fmt_tokens(bd.compact_threshold),
                            bd.compact_ratio * 100.0,
                            if bd.bg_compact_threshold.is_some() { "on" } else { "off" },
                            bd.bg_compact_threshold
                                .map(fmt_tokens)
                                .unwrap_or_else(|| "off".into()),
                        )
                    },
                    c_surface_fg(),
                    "config.toml: [compaction] / [model_compaction.\"<model>\"] auto_compact_at / buffer / max_tokens / background ([e])",
                ));
            }
            lines.push(Line::default());
            lines.push(section_hdr("Session Token & Cost Telemetry"));
            lines.push(kv("Completed turns", state.session_turns.to_string(), c_surface_fg()));
            lines.push(kv(
                "Main tokens",
                format!(
                    "in {} · out {} · cached {}",
                    fmt_tokens(state.session_metrics.prompt_tokens),
                    fmt_tokens(state.session_metrics.completion_tokens),
                    fmt_tokens(state.session_metrics.cached_tokens),
                ),
                c_surface_fg(),
            ));
            if let Some(hit) = state.session_metrics.cache_hit_percent() {
                lines.push(kv("Prompt cache hit", format!("{hit}%"), c_ok()));
            }
            if state.subagent_usage.total_tokens > 0 {
                lines.push(kv(
                    "Subagent tokens",
                    format!(
                        "in {} · out {} · total {}",
                        fmt_tokens(state.subagent_usage.prompt_tokens),
                        fmt_tokens(state.subagent_usage.completion_tokens),
                        fmt_tokens(state.subagent_usage.total_tokens),
                    ),
                    c_accent_alt(),
                ));
            }
            if let Some(total_usd) = state.total_session_cost_usd() {
                let main_usd = state
                    .session_metrics
                    .estimated_cost_usd
                    .map(entropy::format_usd)
                    .unwrap_or_else(|| "$0".into());
                let sub_note = state
                    .subagent_cost_usd
                    .map(|u| format!(" (main {main_usd} + subagents {})", entropy::format_usd(u)))
                    .unwrap_or_default();
                lines.push(kv(
                    "Est. session cost",
                    format!("{}{sub_note}", entropy::format_usd(total_usd)),
                    c_ok(),
                ));
            } else {
                lines.push(kv("Est. session cost", "local / unpriced".into(), c_muted()));
            }
            {
                let snap = state.spend.snapshot();
                let color = match snap.level() {
                    entropy::BudgetLevel::Exhausted => c_err(),
                    entropy::BudgetLevel::Warning => c_warn(),
                    entropy::BudgetLevel::Normal => c_ok(),
                    entropy::BudgetLevel::Unlimited => c_muted(),
                };
                let value = if snap.limit_usd.is_some() || snap.spent_usd > 0.0 {
                    snap.summary()
                } else {
                    "no cap (`/budget <usd>` or [budget] session_usd)".to_string()
                };
                lines.push(kv("Spending budget", value, color));
            }
            if let Some(rl) = entropy::latest_endpoint_rate_limit(&ep.completions_url) {
                lines.push(Line::default());
                lines.push(section_hdr("Provider Rate Limits & Quota"));
                if let Some(rem) = rl.requests_remaining {
                    let color = match rl.requests_remaining_pct() {
                        Some(p) if p <= 10 => c_err(),
                        Some(p) if p <= 25 => c_warn(),
                        _ => c_ok(),
                    };
                    let mut val = match rl.requests_limit.filter(|&l| l > 0) {
                        Some(limit) => format!(
                            "{rem} / {limit} remaining ({}%)",
                            rl.requests_remaining_pct().unwrap_or(0)
                        ),
                        None => format!("{rem} remaining"),
                    };
                    if let Some(ref reset) = rl.requests_reset {
                        val.push_str(&format!(" · resets {}", sanitize_terminal_text(reset)));
                    }
                    lines.push(kv("Requests (RPM)", val, color));
                }
                if let Some(rem) = rl.tokens_remaining {
                    let color = match rl.tokens_remaining_pct() {
                        Some(p) if p <= 10 => c_err(),
                        Some(p) if p <= 25 => c_warn(),
                        _ => c_ok(),
                    };
                    let mut val = match rl.tokens_limit.filter(|&l| l > 0) {
                        Some(limit) => format!(
                            "{} / {} remaining ({}%)",
                            fmt_tokens_detailed(rem),
                            fmt_tokens_detailed(limit),
                            rl.tokens_remaining_pct().unwrap_or(0)
                        ),
                        None => format!("{} remaining", fmt_tokens_detailed(rem)),
                    };
                    if let Some(ref reset) = rl.tokens_reset {
                        val.push_str(&format!(" · resets {}", sanitize_terminal_text(reset)));
                    }
                    lines.push(kv("Tokens (TPM)", val, color));
                }
                if rl.unified_status.is_some() || rl.unified_reset.is_some() {
                    let status = rl.unified_status.as_deref().unwrap_or("active");
                    let color = if status.eq_ignore_ascii_case("rejected") {
                        c_err()
                    } else if status.eq_ignore_ascii_case("allowed_warning") {
                        c_warn()
                    } else {
                        c_ok()
                    };
                    let mut val = sanitize_terminal_text(status);
                    if let Some(ref reset) = rl.unified_reset {
                        val.push_str(&format!(" · resets {}", sanitize_terminal_text(reset)));
                    }
                    lines.push(kv("Plan quota", val, color));
                }
            }
        }
        2 => {
            if let Some(ext) = state.connection.external_harness.as_ref() {
                lines.push(section_hdr("External Harness Security Notice"));
                lines.push(kv(
                    "Enforcement",
                    format!(
                        "Delegated to {} ({}) — Entropy forwards approval & sandbox intent best-effort",
                        sanitize_terminal_text(&state.connection.source_label),
                        ext.kind.protocol_label(),
                    ),
                    c_warn(),
                ));
                lines.push(Line::default());
            }
            let approval_str = match state.effective_approvals() {
                entropy::ApprovalPolicy::Commands => "commands (ask shell; auto-allow safe reads)",
                entropy::ApprovalPolicy::Everything => "everything (ask edits + shell)",
                entropy::ApprovalPolicy::Never
                    if state.sessions.is_auto_allow_session_for_chat(&state.chat.id) =>
                {
                    "auto-allow for session"
                }
                entropy::ApprovalPolicy::Never => "never (auto-run; denylist active)",
            };
            let trust_str = match &state.workspace_trust {
                entropy::WorkspaceTrustStatus::NoProjectConfig => "no project .entropy/config.toml",
                entropy::WorkspaceTrustStatus::SafeOnly => "safe-only settings",
                entropy::WorkspaceTrustStatus::Trusted { .. } => "trusted (SHA-256 pinned)",
                entropy::WorkspaceTrustStatus::Untrusted { .. } => "untrusted (sensitive settings withheld)",
            };
            lines.push(section_hdr("Approvals, Sandbox & Workspace Trust"));
            lines.push(kv_hint(
                "Approval policy",
                approval_str.into(),
                c_surface_fg(),
                "/approvals commands|everything|never|reset · --approvals",
            ));
            lines.push(kv_hint(
                "OS sandbox",
                state.sandbox.config_value().into(),
                if state.sandbox.is_enabled() { c_ok() } else { c_warn() },
                "/sandbox workspace|workspace-net|off · --sandbox",
            ));
            let writable_val = if state.config.sandbox_writable_paths.is_empty() {
                "(workspace + temp only)".into()
            } else {
                state.config.sandbox_writable_paths.join(", ")
            };
            lines.push(kv_hint(
                "Writable paths",
                writable_val,
                if state.config.sandbox_writable_paths.is_empty() {
                    c_muted()
                } else {
                    c_surface_fg()
                },
                "config.toml: sandbox_writable_paths = [...] ([e])",
            ));
            lines.push(kv_hint(
                "Workspace trust",
                trust_str.into(),
                if state.workspace_trust.is_untrusted() { c_warn() } else { c_ok() },
                "/trust · /trust revoke · --trust-workspace",
            ));
            lines.push(kv_hint(
                "Safe-read auto",
                if state.config.permissions.default_allow_safe { "on" } else { "off" }.into(),
                c_surface_fg(),
                "config.toml: [permissions].default_allow_safe ([e])",
            ));
            lines.push(kv_hint(
                "Danger denylist",
                if state.config.permissions.default_deny_dangerous { "on" } else { "off" }.into(),
                if state.config.permissions.default_deny_dangerous { c_ok() } else { c_err() },
                "config.toml: [permissions].default_deny_dangerous ([e])",
            ));
            let allow_val = if state.config.permissions.allow_commands.is_empty() {
                "(none)".into()
            } else {
                state.config.permissions.allow_commands.join(", ")
            };
            lines.push(kv_hint(
                "Allow rules",
                allow_val,
                if state.config.permissions.allow_commands.is_empty() {
                    c_muted()
                } else {
                    c_ok()
                },
                "config.toml: [permissions].allow_commands · [P] on prompt",
            ));
            let deny_val = if state.config.permissions.deny_commands.is_empty() {
                "(none)".into()
            } else {
                state.config.permissions.deny_commands.join(", ")
            };
            lines.push(kv_hint(
                "Deny rules",
                deny_val,
                if state.config.permissions.deny_commands.is_empty() {
                    c_muted()
                } else {
                    c_err()
                },
                "config.toml: [permissions].deny_commands ([e])",
            ));
            let sess_prefixes = state
                .sessions
                .session_allowed_prefixes_for_chat(&state.chat.id);
            if !sess_prefixes.is_empty() {
                lines.push(kv_hint(
                    "Session prefixes",
                    sess_prefixes.join(", "),
                    c_accent_alt(),
                    "/approvals reset to clear",
                ));
            }
        }
        _ => {
            if let Some(ext) = state.connection.external_harness.as_ref() {
                lines.push(section_hdr("External Harness Tools & Extensions Notice"));
                lines.push(kv(
                    "Owned by",
                    format!(
                        "{} ({}) — Entropy's tool presets, MCP & LSP integrations are not used for turns",
                        sanitize_terminal_text(&state.connection.source_label),
                        ext.kind.protocol_label(),
                    ),
                    c_warn(),
                ));
                lines.push(Line::default());
            }
            let active_ts = state.effective_toolset();
            let minimal_active =
                active_ts.is_bash_only() && state.capabilities.bash && state.capabilities.edits;
            lines.push(section_hdr("Built-in Capabilities & Extensions"));
            let active_tools_str = if minimal_active {
                "bash (minimal context mode)".to_string()
            } else if active_ts.is_empty() {
                "none (Chat Only — 0 schema tok)".to_string()
            } else {
                let mut caps: Vec<&str> = Vec::new();
                if active_ts.read { caps.push("read"); }
                if active_ts.glob { caps.push("glob"); }
                if active_ts.grep { caps.push("grep"); }
                if state.capabilities.edits && active_ts.write { caps.push("write"); }
                if state.capabilities.edits && active_ts.edit { caps.push("edit"); }
                if state.capabilities.edits && active_ts.apply_patch { caps.push("apply_patch"); }
                if state.capabilities.bash && active_ts.bash { caps.push("bash"); }
                if state.capabilities.subagents && active_ts.subagent { caps.push("subagent"); }
                if state.capabilities.subagents && active_ts.subagent && active_ts.swarm { caps.push("swarm"); }
                if active_ts.board { caps.push("board"); }
                if active_ts.tasks { caps.push("tasks"); }
                if active_ts.ask_user { caps.push("ask_user"); }
                if active_ts.memory { caps.push("memory"); }
                if active_ts.git_read { caps.push("git_read"); }
                if active_ts.web_fetch && state.sandbox.allows_network() { caps.push("web_fetch"); }
                if active_ts.web_search && state.sandbox.allows_network() { caps.push("web_search"); }
                if caps.is_empty() {
                    "(none)".to_string()
                } else {
                    format!("{} ({})", caps.join(", "), active_ts.preset_label())
                }
            };
            lines.push(kv_hint(
                "Active tools",
                active_tools_str,
                c_surface_fg(),
                "/tools · Shift+Tab (Plan/Build) · /minimal · --tools",
            ));
            let web_search_val = if minimal_active {
                "disabled (Minimal preset)".into()
            } else if !active_ts.web_search {
                "off".into()
            } else if !state.sandbox.allows_network() {
                format!("blocked by sandbox ({})", state.config.web_search.effective_provider().as_str())
            } else {
                format!("on ({})", state.config.web_search.effective_provider().as_str())
            };
            lines.push(kv_hint(
                "Web search",
                web_search_val,
                if !minimal_active
                    && active_ts.web_search
                    && state.sandbox.allows_network()
                {
                    c_ok()
                } else {
                    c_muted()
                },
                "/tools · /web-search on|off · config.toml: [web_search] ([e])",
            ));
            let web_fetch_val = if minimal_active {
                "disabled (Minimal preset)".into()
            } else if !active_ts.web_fetch {
                "off".into()
            } else if !state.sandbox.allows_network() {
                "blocked by offline sandbox".into()
            } else {
                "on".into()
            };
            lines.push(kv_hint(
                "Web fetch",
                web_fetch_val,
                if !minimal_active
                    && active_ts.web_fetch
                    && state.sandbox.allows_network()
                {
                    c_ok()
                } else {
                    c_muted()
                },
                "/tools · --web-fetch · config.toml: web_fetch = true ([e])",
            ));
            lines.push(kv_hint(
                "Post-edit check",
                state
                    .post_edit_check
                    .clone()
                    .unwrap_or_else(|| "off".into()),
                c_surface_fg(),
                "/check <cmd|lsp|auto|off> · config.toml: post_edit_check",
            ));
            let lsp_active = !minimal_active
                && state.lsp_manager.is_some()
                && state.capabilities.bash
                && !state.sandbox.is_enabled();
            let lsp_auto = entropy::is_lsp_post_edit_mode(state.post_edit_check.as_deref());
            let lsp_custom = state.config.lsp.len();
            let lsp_label = if lsp_active {
                match (lsp_auto, lsp_custom) {
                    (true, 0) => "active (auto-detect)".into(),
                    (true, n) => format!("active (auto + {n} custom)"),
                    (false, n) => format!("active ({n} configured)"),
                }
            } else if minimal_active {
                "disabled (minimal context mode)".into()
            } else if state.lsp_manager.is_some() {
                "disabled (sandbox / plan / no-bash)".into()
            } else {
                "inactive".into()
            };
            lines.push(kv_hint(
                "LSP servers",
                lsp_label,
                if lsp_active { c_ok() } else { c_muted() },
                "/check lsp · config.toml: [lsp.<name>] ([e])",
            ));
            lines.push(kv_hint(
                "Custom tools",
                if minimal_active && !state.config.tools.is_empty() {
                    format!("{} (disabled in minimal mode)", state.config.tools.len())
                } else {
                    state.config.tools.len().to_string()
                },
                if minimal_active { c_muted() } else { c_surface_fg() },
                "config.toml: [[tools]] ([e])",
            ));
            lines.push(kv_hint(
                "Lifecycle hooks",
                state.config.hooks.len().to_string(),
                c_surface_fg(),
                "config.toml: [[hooks]] ([e])",
            ));
            lines.push(kv_hint(
                "Discovered skills",
                if minimal_active && !state.skills.is_empty() {
                    format!("{} (suppressed in minimal mode)", state.skills.len())
                } else {
                    state.skills.len().to_string()
                },
                if minimal_active { c_muted() } else { c_surface_fg() },
                "/skills · /import skills · .entropy/skills/",
            ));
            lines.push(Line::default());
            lines.push(section_hdr(if minimal_active {
                "MCP Servers (suppressed in minimal context mode)"
            } else {
                "MCP Servers"
            }));
            let mcp_statuses = state
                .mcp_manager
                .as_ref()
                .map(|m| m.live_statuses())
                .unwrap_or_else(|| state.mcp_statuses.clone());
            if mcp_statuses.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  None configured — run `/import` or add `[mcp.<name>]` in config.toml ([e]).",
                    Style::default().fg(c_muted()),
                )));
            } else {
                for st in &mcp_statuses {
                    let (mark, col) = if st.connected { ("●", c_ok()) } else { ("✖", c_err()) };
                    let proto = st
                        .protocol
                        .as_deref()
                        .map(|p| format!(" [{}]", sanitize_terminal_text(p)))
                        .unwrap_or_default();
                    let detail = if st.connected {
                        format!(
                            "{} tools · {} res · {} prompts",
                            st.tools.len(),
                            st.resources,
                            st.prompts
                        )
                    } else {
                        st.error
                            .as_deref()
                            .map(sanitize_terminal_text)
                            .unwrap_or_else(|| "disconnected".into())
                    };
                    lines.push(Line::from(vec![
                        Span::styled(format!("  {mark} "), Style::default().fg(col)),
                        Span::styled(
                            sanitize_terminal_text(&st.name),
                            Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(format!("{proto} — {detail}"), Style::default().fg(c_muted())),
                    ]));
                }
                lines.push(Line::from(Span::styled(
                    "  Manage via `/mcp`, `/mcp auth <server>`, `/mcp reconnect`, or `[mcp.<name>]` in config.toml ([e]).",
                    Style::default().fg(c_muted()),
                )));
            }
        }
    }

    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled("  Tip: ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
        Span::styled(
            "Press [p] provider, [m] model, [t] theme, or [e] to edit config.toml directly (auto-reloads on save); use `/config save` to persist session defaults.",
            Style::default().fg(c_muted()),
        ),
    ]));

    render_wrapped_scrollable_lines(frame, chunks[1], state, scroll, lines);
}

/// Builds the Mistral Vibe-style stacked proportional context bar + color-swatched legend rows
/// shared by both `/context` (`Overlay::Context`) and `/status` Tab 1.
fn build_context_visual_lines(
    bd: &ContextBreakdown,
    state: &AppState,
    bar_w: usize,
    include_header: bool,
) -> Vec<Line<'static>> {
    struct Segment {
        label: &'static str,
        tokens: u64,
        detail: Option<String>,
        color: Color,
        mono_glyph: &'static str,
    }

    let mono_mode = c_border_subtle() == Color::Reset;
    let c_sys = c_accent_alt();
    let c_mem = c_accent();
    let c_tools = c_warn();
    let c_skills = c_branch();
    let c_conv = c_ok();
    let c_tool_out = blend_color(c_ok(), c_accent_alt(), 0.50);
    let c_free = if mono_mode {
        c_muted()
    } else {
        blend_color(c_surface_bg(), c_muted(), 0.35)
    };
    let c_buf = if mono_mode {
        c_surface_fg()
    } else {
        blend_color(c_surface_bg(), c_muted(), 0.62)
    };

    let tool_detail = if bd.mcp_tool_count > 0 {
        format!(
            "{} tools · {} MCP",
            bd.tool_count, bd.mcp_tool_count
        )
    } else if bd.tool_count > 0 {
        format!(
            "{} tool{}",
            bd.tool_count,
            if bd.tool_count == 1 { "" } else { "s" }
        )
    } else {
        String::new()
    };
    let skills_detail = if bd.skills_count > 0 {
        format!(
            "{} skill{}",
            bd.skills_count,
            if bd.skills_count == 1 { "" } else { "s" }
        )
    } else {
        String::new()
    };
    let conv_detail = if bd.conversation_messages > 0 {
        format!(
            "{} msg{}",
            bd.conversation_messages,
            if bd.conversation_messages == 1 { "" } else { "s" }
        )
    } else {
        String::new()
    };
    let pruned_n = state.chat.prune_state.pruned_count();
    let tool_out_detail = match (bd.tool_output_messages, pruned_n) {
        (0, 0) => String::new(),
        (n, 0) => format!("{} result{}", n, if n == 1 { "" } else { "s" }),
        (n, p) => format!("{} result{} · {} pruned", n, if n == 1 { "" } else { "s" }, p),
    };

    let mut segments: Vec<Segment> = Vec::with_capacity(8);
    segments.push(Segment {
        label: if bd.external { "Harness prompt & tools" } else { "System prompt" },
        tokens: bd.system_prompt_tokens,
        detail: (bd.external && !bd.used_is_reported)
            .then(|| "reported after first turn".to_string()),
        color: c_sys,
        mono_glyph: "█",
    });
    if bd.memory_and_rules_tokens > 0 {
        segments.push(Segment {
            label: "Memory & rules",
            tokens: bd.memory_and_rules_tokens,
            detail: None,
            color: c_mem,
            mono_glyph: "▓",
        });
    }
    if !bd.external {
        segments.push(Segment {
            label: "Tool definitions",
            tokens: bd.tool_definitions_tokens,
            detail: (!tool_detail.is_empty()).then_some(tool_detail),
            color: c_tools,
            mono_glyph: "▓",
        });
        segments.push(Segment {
            label: "Skills",
            tokens: bd.skills_tokens,
            detail: (!skills_detail.is_empty()).then_some(skills_detail),
            color: c_skills,
            mono_glyph: "▒",
        });
    }
    segments.push(Segment {
        label: "Conversation",
        tokens: bd.conversation_tokens,
        detail: (!conv_detail.is_empty()).then_some(conv_detail),
        color: c_conv,
        mono_glyph: "█",
    });
    if bd.tool_outputs_tokens > 0 || bd.tool_output_messages > 0 || pruned_n > 0 {
        segments.push(Segment {
            label: "Tool outputs",
            tokens: bd.tool_outputs_tokens,
            detail: (!tool_out_detail.is_empty()).then_some(tool_out_detail),
            color: c_tool_out,
            mono_glyph: "▓",
        });
    }
    segments.push(Segment {
        label: "Free space",
        tokens: bd.free_space_tokens,
        detail: None,
        color: c_free,
        mono_glyph: "░",
    });
    if !bd.external {
        segments.push(Segment {
            label: "Compaction buffer",
            tokens: bd.compaction_buffer_tokens,
            detail: None,
            color: c_buf,
            mono_glyph: "▒",
        });
    }

    let mut lines: Vec<Line<'static>> = Vec::new();
    let window = bd.context_window.max(1);
    if include_header {
        let used_pct = fmt_pct_compact(bd.used_tokens, window);
        let used_str = fmt_tokens_detailed(bd.used_tokens);
        let win_str = fmt_tokens_detailed(bd.context_window);
        let mut hdr_spans = vec![
            Span::styled("  Context   ", Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD)),
            Span::styled(
                format!("{used_pct} "),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "({used_str} of {win_str} tokens{})",
                    if bd.used_is_reported { "" } else { ", est." }
                ),
                Style::default().fg(c_muted()),
            ),
        ];
        if !state.connection.model.is_empty() {
            hdr_spans.push(Span::styled(
                format!("  ·  {}", sanitize_terminal_text(&state.connection.model)),
                Style::default().fg(c_muted()),
            ));
        }
        lines.push(Line::from(hdr_spans));
        lines.push(Line::default());
    }

    // Proportional cell allocation across `bar_w` columns so every non-zero segment is visible.
    let bar_w = bar_w.max(20);
    let compact_col = ((bd.compact_ratio as f64 * bar_w as f64).round() as usize)
        .clamp(1, bar_w.saturating_sub(1));
    let total_bar_toks: u64 = segments.iter().map(|s| s.tokens).sum::<u64>().max(1);
    let mut cells: Vec<usize> = segments
        .iter()
        .map(|s| {
            if s.tokens == 0 {
                0
            } else {
                (((s.tokens as f64 / total_bar_toks as f64) * bar_w as f64).round() as usize).max(1)
            }
        })
        .collect();
    let mut allocated: usize = cells.iter().sum();
    while allocated > bar_w {
        if let Some((idx, _)) = cells
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 1)
            .max_by_key(|(_, c)| **c)
        {
            cells[idx] -= 1;
            allocated -= 1;
        } else {
            break;
        }
    }
    while allocated < bar_w {
        if let Some((idx, _)) = segments
            .iter()
            .enumerate()
            .max_by_key(|(_, s)| s.tokens)
        {
            cells[idx] += 1;
            allocated += 1;
        } else {
            break;
        }
    }

    // Caret marker line above the bar (`▼ auto-compact at 80%`).
    let compact_pct = (bd.compact_ratio * 100.0).round() as u64;
    let label_right = format!("▼ auto-compact at {compact_pct}%");
    let label_left = format!("auto-compact at {compact_pct}% ▼");
    let marker_line = if compact_col + label_right.width() <= bar_w {
        Line::from(vec![
            Span::raw(format!("  {}", " ".repeat(compact_col))),
            Span::styled(label_right, Style::default().fg(c_muted())),
        ])
    } else {
        let start = (compact_col + 1).saturating_sub(label_left.width());
        Line::from(vec![
            Span::raw(format!("  {}", " ".repeat(start))),
            Span::styled(label_left, Style::default().fg(c_muted())),
        ])
    };
    lines.push(marker_line);

    // Full-width color-coded stacked proportional bar.
    let mut bar_spans: Vec<Span<'static>> = Vec::with_capacity(segments.len() + 1);
    bar_spans.push(Span::raw("  "));
    for (seg, width) in segments.iter().zip(cells.iter()) {
        if *width == 0 {
            continue;
        }
        let glyph = if mono_mode { seg.mono_glyph } else { "█" };
        bar_spans.push(Span::styled(
            glyph.repeat(*width),
            Style::default().fg(seg.color),
        ));
    }
    lines.push(Line::from(bar_spans));
    lines.push(Line::default());

    // Aligned color-swatched breakdown legend.
    for seg in &segments {
        let pct_str = fmt_pct_compact(seg.tokens, window);
        let tok_str = fmt_tokens_detailed(seg.tokens);
        let detail_suffix = seg
            .detail
            .as_deref()
            .map(|d| format!(" · {d}"))
            .unwrap_or_default();
        let swatch = if mono_mode { seg.mono_glyph } else { "█" };
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(format!("{swatch}{swatch}"), Style::default().fg(seg.color)),
            Span::raw(" "),
            Span::styled(
                format!("{:<18}", seg.label),
                Style::default().fg(c_surface_fg()),
            ),
            Span::styled(
                format!("{pct_str:>4} "),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({tok_str} tokens{detail_suffix})"),
                Style::default().fg(c_muted()),
            ),
        ]));
    }

    lines
}

/// Renders the dedicated visual `/context` breakdown modal (inspired by Mistral Vibe).
pub(super) fn draw_context_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    bd: &ContextBreakdown,
    scroll: usize,
) {
    let block = Block::default()
        .title(Span::styled(
            " Context ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " Esc close · [ ] resize · a auto · c compact · r refresh · s status ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let bar_w = (inner.width as usize).saturating_sub(4).max(20);
    let mut lines = build_context_visual_lines(bd, state, bar_w, true);

    lines.push(Line::default());
    let rule_w = (inner.width as usize).saturating_sub(4).max(12);
    lines.push(Line::from(Span::styled(
        format!("  {}", "─".repeat(rule_w)),
        Style::default().fg(c_border_subtle()),
    )));
    lines.push(Line::default());

    let mode = if state.plan_mode {
        "Plan (read-only)"
    } else if state.minimal_context {
        "Minimal (bash-only)"
    } else {
        "Build"
    };
    let mut meta_parts = vec![
        format!("Mode: {mode}"),
        format!("Think: {}", state.connection.reasoning_effort.config_value()),
    ];
    if bd.external {
        meta_parts.push(format!(
            "Harness: {} (window & compaction reported by the CLI)",
            sanitize_terminal_text(&state.connection.source_label)
        ));
    } else {
        meta_parts.push(format!("Sandbox: {}", state.sandbox.config_value()));
        meta_parts.push(format!(
            "Prune @ {:.0}% → {:.0}%",
            bd.prune_ratio * 100.0,
            bd.prune_target_ratio * 100.0
        ));
    }
    if let Some(bg) = bd.bg_compact_threshold {
        meta_parts.push(format!("BG compact @ {}", fmt_tokens_detailed(bg)));
    }
    lines.push(Line::from(Span::styled(
        format!("  {}", meta_parts.join("  ·  ")),
        Style::default().fg(c_muted()),
    )));

    // Context window origin / model capability note + override hint.
    let detected_ctx = state.connection.detected_context_window();
    let max_cap = state.connection.max_context_window_capability();
    let overridden = state.connection.is_context_window_overridden();
    let win_note = match (overridden, detected_ctx, max_cap) {
        _ if bd.external => format!(
            "  Window: {} ({})",
            fmt_tokens(bd.context_window),
            if bd.used_is_reported { "reported by harness" } else { "estimated until first turn" },
        ),
        (true, Some(det), Some(cap)) if cap > det => format!(
            "  Window: {} (override · backend {} · model max {})",
            fmt_tokens(bd.context_window),
            fmt_tokens(det),
            fmt_tokens(cap),
        ),
        (true, Some(det), _) => format!(
            "  Window: {} (override · backend {})",
            fmt_tokens(bd.context_window),
            fmt_tokens(det),
        ),
        (false, Some(_), Some(cap)) if cap > bd.context_window => format!(
            "  Window: {} (backend · model max {} · `[` `]` or `/context <size>` to override)",
            fmt_tokens(bd.context_window),
            fmt_tokens(cap),
        ),
        _ => format!(
            "  Window: {} (auto · `[` `]` or `/context <size>` to override)",
            fmt_tokens(bd.context_window),
        ),
    };
    lines.push(Line::from(Span::styled(
        win_note,
        Style::default().fg(if overridden { c_accent_alt() } else { c_muted() }),
    )));

    if state.usage_cached > 0 || state.usage_cache_write > 0 || state.chat.compaction.is_some() {
        let mut cache_parts = Vec::new();
        if state.usage_cached > 0 {
            if state.usage_used > 0 {
                let pct_hit = ((state.usage_cached.min(state.usage_used) as f64
                    / state.usage_used as f64)
                    * 100.0)
                    .round() as u64;
                cache_parts.push(format!(
                    "Cache: {pct_hit}% hit ({} cached)",
                    fmt_tokens_detailed(state.usage_cached)
                ));
            } else {
                cache_parts.push(format!(
                    "Cache: {} cached",
                    fmt_tokens_detailed(state.usage_cached)
                ));
            }
        }
        if state.usage_cache_write > 0 {
            cache_parts.push(format!("{} written", fmt_tokens_detailed(state.usage_cache_write)));
        }
        if let Some(c) = &state.chat.compaction {
            cache_parts.push(format!("Compacted first {} msgs", c.before_index));
        }
        lines.push(Line::from(Span::styled(
            format!("  {}", cache_parts.join("  ·  ")),
            Style::default().fg(c_ok()),
        )));
    }

    let runtime_profile = entropy::RuntimeProfile::detect(&state.connection.endpoint());
    lines.push(Line::from(Span::styled(
        format!("  Profile: {}", runtime_profile.summary()),
        Style::default().fg(c_muted()),
    )));

    if let Some(last) = &state.last_turn_metrics {
        let mut parts = vec![
            format!("LLM {}", crate::state::fmt_duration_ms(last.llm_ms)),
            format!("tools {}", crate::state::fmt_duration_ms(last.tool_ms)),
            format!("{} step{}", last.steps, if last.steps == 1 { "" } else { "s" }),
        ];
        if let Some(tps) = last.tokens_per_sec() {
            parts.push(format!("{tps:.0} tok/s"));
        }
        if let Some(usd) = last.estimated_cost_usd {
            parts.push(format!("~{}", entropy::format_usd(usd)));
        }
        lines.push(Line::from(Span::styled(
            format!(
                "  Last turn: {} ({})",
                crate::state::fmt_duration_ms(last.elapsed_ms),
                parts.join(" · ")
            ),
            Style::default().fg(c_muted()),
        )));
    }
    if state.subagent_usage.total_tokens > 0 {
        let sub_cost = state
            .subagent_cost_usd
            .map(|u| format!(" · ~{}", entropy::format_usd(u)))
            .unwrap_or_default();
        lines.push(Line::from(Span::styled(
            format!(
                "  Subagents: {} tokens{sub_cost}",
                fmt_tokens_detailed(state.subagent_usage.total_tokens)
            ),
            Style::default().fg(c_branch()),
        )));
    }

    render_wrapped_scrollable_lines(frame, inner, state, scroll, lines);
}
