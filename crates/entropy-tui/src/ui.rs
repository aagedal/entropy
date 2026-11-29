//! Ratatui rendering for Entropy TUI: chat-window bubble layout (user right-aligned,
//! Entropy left-aligned) with subtle tinted fills, colored diffs, markdown formatting,
//! rounded composer & modals, inline approval banner, and live context gauge.

use std::collections::HashMap;

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Paragraph, Scrollbar,
    ScrollbarOrientation, ScrollbarState, Wrap,
};
use serde_json::Value;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::state::{
    AgentDetailView, AppState, Overlay, PendingApproval, SlashSuggestion, approval_label,
    build_session_tree, filtered_models, filtered_providers, truncate_inline,
};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

// Platform-appropriate modifier label (`Opt` on macOS, `Alt` on Linux/Windows).
#[cfg(target_os = "macos")]
pub const ALT_P_LABEL: &str = "Opt+P";
#[cfg(not(target_os = "macos"))]
pub const ALT_P_LABEL: &str = "Alt+P";

#[cfg(target_os = "macos")]
pub const ALT_M_LABEL: &str = "Opt+M";
#[cfg(not(target_os = "macos"))]
pub const ALT_M_LABEL: &str = "Alt+M";

#[cfg(target_os = "macos")]
pub const ALT_R_LABEL: &str = "Opt+R";
#[cfg(not(target_os = "macos"))]
pub const ALT_R_LABEL: &str = "Alt+R";

#[cfg(target_os = "macos")]
pub const ALT_ENTER_LABEL: &str = "Opt+Enter";
#[cfg(not(target_os = "macos"))]
pub const ALT_ENTER_LABEL: &str = "Alt+Enter";

#[cfg(target_os = "macos")]
pub const ALT_ARROWS_LABEL: &str = "Opt+← / Opt+→";
#[cfg(not(target_os = "macos"))]
pub const ALT_ARROWS_LABEL: &str = "Alt+← / Alt+→";

#[cfg(target_os = "macos")]
const ALT_ARROWS_COMPACT: &str = "Opt+←/→";
#[cfg(not(target_os = "macos"))]
const ALT_ARROWS_COMPACT: &str = "Alt+←/→";

// Cohesive, low-fatigue truecolor palette (cool charcoal-slate surfaces + restrained accents).
const ACCENT: Color = Color::Rgb(86, 196, 190);       // Calm teal brand / focus
const ACCENT_ALT: Color = Color::Rgb(126, 174, 242);  // Soft sky blue (models, paths)
const BRANCH: Color = Color::Rgb(179, 146, 240);      // Soft lavender (git branches, profiles, forks)
const MUTED: Color = Color::Rgb(136, 146, 162);       // Neutral readable slate
const BORDER_SUBTLE: Color = Color::Rgb(62, 70, 84);  // Quiet chrome border
const BORDER_FOCUS: Color = Color::Rgb(86, 142, 158); // Soft active composer border
const OK: Color = Color::Rgb(102, 198, 144);          // Calm emerald green
const WARN: Color = Color::Rgb(226, 178, 84);         // Warm amber
const ERR: Color = Color::Rgb(235, 118, 112);         // Soft coral red
const CODE_FG: Color = Color::Rgb(240, 208, 140);     // Warm sand for inline code

// Chat bubble & chrome surfaces.
const USER_BG: Color = Color::Rgb(22, 46, 56);        // Calm deep slate-teal user bubble
const USER_BORDER: Color = Color::Rgb(58, 122, 140);  // Matching muted teal border
const USER_FG: Color = Color::Rgb(234, 244, 248);     // Crisp near-white text

const BOT_BG: Color = Color::Rgb(26, 30, 38);         // Elevated slate card for Entropy
const BOT_BORDER: Color = Color::Rgb(60, 69, 84);     // Subtle slate border
const BOT_FG: Color = Color::Rgb(228, 233, 242);      // Clean readable body text

const TOOL_BG: Color = Color::Rgb(21, 24, 31);        // Slightly recessed card for tools
const TOOL_BORDER: Color = Color::Rgb(54, 62, 76);    // Muted tool border

const SEL_BG: Color = Color::Rgb(30, 52, 66);         // Calm list selection tint
const KEY_BG: Color = Color::Rgb(34, 40, 52);         // Subtle keycap chip surface
const CODE_BG: Color = Color::Rgb(17, 20, 26);        // Dark recessed code block surface
const DIFF_ADD_BG: Color = Color::Rgb(20, 46, 32);    // Subtle emerald diff add row
const DIFF_DEL_BG: Color = Color::Rgb(56, 23, 27);    // Subtle crimson diff del row
const ERR_BG: Color = Color::Rgb(46, 21, 24);         // Subtle crimson error card
const NOTICE_BG: Color = Color::Rgb(24, 31, 42);      // Subtle blue-slate info pill

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BubbleAlign {
    Left,
    Right,
    Center,
}

pub fn draw(frame: &mut Frame, state: &AppState) {
    let area = frame.area();
    let subagent_pill_height = if state.subagent_order.is_empty() { 0 } else { 1 };
    let approval_height = if state.pending_approval.is_some() { 5 } else { 0 };
    let queued_height = if state.queued_prompt.is_some() { 1 } else { 0 };
    let attach_height = if state.pending_images.is_empty() { 0 } else { 1 };
    let composer_inner_w = area.width.saturating_sub(2).max(1) as usize;
    let (wrapped_rows, _) = state.composer.wrapped_layout(composer_inner_w);
    let composer_lines = wrapped_rows.len().clamp(1, 6);
    let composer_height = (composer_lines as u16) + 2;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),                    // Top status bar
            Constraint::Min(3),                       // Chat transcript viewport
            Constraint::Length(subagent_pill_height), // Compact sub-agent status pill (0 when none)
            Constraint::Length(approval_height),      // Inline approval bar (0 when none)
            Constraint::Length(queued_height),        // Queued prompt strip while connecting (0 when none)
            Constraint::Length(attach_height),        // Pending image chips (0 when none)
            Constraint::Length(composer_height),      // Multi-line composer
            Constraint::Length(1),                    // Bottom keybind footer
        ])
        .split(area);

    draw_header(frame, chunks[0], state);
    draw_transcript(frame, chunks[1], state);
    if !state.subagent_order.is_empty() {
        draw_subagent_pill(frame, chunks[2], state);
    }
    if let Some(pending) = &state.pending_approval {
        draw_approval_bar(frame, chunks[3], pending);
    }
    if state.queued_prompt.is_some() {
        draw_queued_prompt_strip(frame, chunks[4], state);
    }
    if !state.pending_images.is_empty() {
        draw_attachments_strip(frame, chunks[5], state);
    }
    draw_composer(frame, chunks[6], state);
    draw_footer(frame, chunks[7], state);

    let suggestions = state.slash_suggestions();
    if !suggestions.is_empty() {
        draw_slash_popup(frame, area, chunks[6], &suggestions, state.slash_selected);
    } else {
        let at_items = state.at_suggestions();
        if !at_items.is_empty() {
            draw_at_popup(frame, area, chunks[6], &at_items, state.at_selected);
        }
    }

    if let Some(overlay) = &state.overlay {
        draw_overlay(frame, area, state, overlay);
    }
}

fn draw_queued_prompt_strip(frame: &mut Frame, area: Rect, state: &AppState) {
    let Some(queued) = &state.queued_prompt else {
        return;
    };
    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let max_preview = area.width.saturating_sub(48) as usize;
    let preview = truncate_inline(&queued.text, max_preview.max(12));
    let spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(" {spin} Queued "),
            Style::default()
                .fg(Color::Black)
                .bg(ACCENT)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!(" \"{preview}\""), Style::default().fg(BOT_FG)),
        Span::styled(
            " · waiting for backend (Esc cancels)",
            Style::default().fg(MUTED),
        ),
    ];
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_subagent_pill(frame: &mut Frame, area: Rect, state: &AppState) {
    let total = state.subagent_order.len();
    let mut running = 0usize;
    let mut done = 0usize;
    let mut failed = 0usize;
    let mut tokens = 0u64;
    let mut latest_label = String::new();

    for id in &state.subagent_order {
        if let Some(sub) = state.active_subagents.get(id) {
            tokens = tokens.saturating_add(sub.tokens);
            if sub.is_running() {
                running += 1;
                latest_label = format!("[{}] {}", sub.role, sub.title);
            } else if sub.status == "done" {
                done += 1;
            } else {
                failed += 1;
            }
        }
    }

    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let (badge_icon, badge_color) = if running > 0 {
        (spin, ACCENT)
    } else if failed > 0 {
        ("◇", WARN)
    } else {
        ("◇", OK)
    };

    let mut summary_parts = Vec::new();
    if running > 0 {
        summary_parts.push(format!("{running} running"));
    }
    if done > 0 {
        summary_parts.push(format!("{done} done"));
    }
    if failed > 0 {
        summary_parts.push(format!("{failed} stopped"));
    }
    let tok_str = if tokens > 0 {
        format!(" · {} tok", fmt_tokens(tokens))
    } else {
        String::new()
    };

    let mut spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(" {badge_icon} {total} agent{} ", if total == 1 { "" } else { "s" }),
            Style::default()
                .fg(Color::Black)
                .bg(badge_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {}{tok_str}", summary_parts.join(" · ")),
            Style::default().fg(BOT_FG),
        ),
    ];
    if !latest_label.is_empty() {
        spans.push(Span::styled(
            format!(" · {}", truncate_inline(&latest_label, 36)),
            Style::default().fg(MUTED),
        ));
    }
    spans.push(Span::styled(
        "  (Ctrl+A /agents)",
        Style::default().fg(ACCENT),
    ));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_header(frame: &mut Frame, area: Rect, state: &AppState) {
    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let mut left: Vec<Span<'static>> = vec![
        Span::raw(" "),
        Span::styled("◆ ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
        Span::styled("ENTROPY", Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD)),
    ];

    if state.plan_mode {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            " PLAN ",
            Style::default()
                .fg(Color::Black)
                .bg(WARN)
                .add_modifier(Modifier::BOLD),
        ));
    }

    if state.sandbox.is_enabled() {
        left.push(Span::raw(" "));
        left.push(Span::styled(
            format!(" {} ", state.sandbox.short_label().to_ascii_uppercase()),
            Style::default().fg(OK).bg(DIFF_ADD_BG).add_modifier(Modifier::BOLD),
        ));
    }

    if state.busy {
        let timer = if let Some(started) = state.turn_started_at {
            format!("  {spin} {:.1}s", started.elapsed().as_secs_f32())
        } else {
            format!("  {spin}")
        };
        left.push(Span::styled(timer, Style::default().fg(ACCENT)));
    }

    left.push(Span::styled("  ", Style::default()));
    left.push(Span::styled(
        state.project_name.clone(),
        Style::default().fg(BOT_FG),
    ));

    if let Some(git) = &state.git {
        let color = if git.dirty > 0 { WARN } else { BRANCH };
        left.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
        left.push(Span::styled(format!("⎇ {}", git.badge()), Style::default().fg(color)));
    }

    // Only show non-default badges on left to keep normal sessions calm.
    if state.approvals == entropy::ApprovalPolicy::Never {
        left.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
        left.push(Span::styled("auto", Style::default().fg(WARN)));
    } else if state.approvals == entropy::ApprovalPolicy::Everything {
        left.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
        left.push(Span::styled(approval_label(state.approvals), Style::default().fg(MUTED)));
    }
    if let Some(mgr) = &state.mcp_manager
        && mgr.tool_count() > 0
    {
        left.push(Span::styled(
            format!(" · mcp:{}", mgr.tool_count()),
            Style::default().fg(MUTED),
        ));
    }
    if state.chat.parent_id.is_some() {
        left.push(Span::styled(" · branch", Style::default().fg(BRANCH)));
    }
    if state.inline_mode {
        left.push(Span::styled(" · inline", Style::default().fg(MUTED)));
    }
    if state.raw_mode {
        left.push(Span::styled(" · raw", Style::default().fg(WARN)));
    }

    // Right-aligned telemetry: model · source · context meter.
    let model_display = if !state.connection.model.is_empty() {
        state.connection.model.clone()
    } else if state.connection.connecting {
        "connecting…".to_string()
    } else {
        "(no model)".to_string()
    };

    let status_span = if state.connection.connecting {
        Span::styled(
            format!(" ({spin} {})", state.connection.source_label),
            Style::default().fg(ACCENT),
        )
    } else if state.connection.reachable {
        Span::styled(
            format!(" ({})", state.connection.source_label),
            Style::default().fg(MUTED),
        )
    } else if state.connection.missing_required_key() {
        Span::styled(
            format!(" ({}: key needed)", state.connection.source_label),
            Style::default().fg(WARN).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            " (offline)",
            Style::default().fg(ERR).add_modifier(Modifier::BOLD),
        )
    };

    let pct = if state.usage_size > 0 {
        ((state.usage_used as f64 / state.usage_size as f64) * 100.0).round() as u64
    } else {
        0
    };
    let usage_color = if pct >= 80 {
        ERR
    } else if pct >= 60 {
        WARN
    } else if state.usage_used > 0 {
        OK
    } else {
        MUTED
    };
    let bar = context_meter_bar(pct, 5);
    let usage_text = if state.usage_used > 0 {
        if state.usage_cached > 0 {
            let hit_pct = ((state.usage_cached.min(state.usage_used) as f64
                / state.usage_used as f64)
                * 100.0)
                .round() as u64;
            format!("{bar} {pct}% ⚡{hit_pct}%")
        } else {
            format!("{bar} {pct}%")
        }
    } else {
        format!("{bar} {}", fmt_tokens(state.usage_size))
    };

    let think_span = if state.connection.reasoning_effort != entropy::ReasoningEffort::Auto {
        Some(Span::styled(
            format!(" · think:{}", state.connection.reasoning_effort.short_label()),
            Style::default().fg(MUTED),
        ))
    } else {
        None
    };

    let mut right: Vec<Span<'static>> = vec![
        Span::styled(model_display, Style::default().fg(ACCENT_ALT)),
        status_span,
    ];
    if let Some(span) = think_span {
        right.push(span);
    }
    right.extend([
        Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)),
        Span::styled(usage_text, Style::default().fg(usage_color)),
        Span::raw(" "),
    ]);

    let total_w = area.width as usize;
    let left_w: usize = left.iter().map(|s| s.content.width()).sum();
    let right_w: usize = right.iter().map(|s| s.content.width()).sum();

    let mut combined = left;
    if left_w + right_w + 2 <= total_w {
        combined.push(Span::raw(" ".repeat(total_w - left_w - right_w)));
        combined.extend(right);
    } else {
        combined.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
        combined.extend(right);
    }

    frame.render_widget(Paragraph::new(Line::from(combined)), area);
}

fn context_meter_bar(pct: u64, slots: usize) -> String {
    let clamped = pct.min(100) as usize;
    let filled = (clamped * slots).div_ceil(100).min(slots);
    let mut s = String::with_capacity(slots * 3);
    for i in 0..slots {
        s.push(if i < filled { '▓' } else { '░' });
    }
    s
}

fn draw_transcript(frame: &mut Frame, area: Rect, state: &AppState) {
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(BORDER_SUBTLE));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let width = inner.width.saturating_sub(1).max(16) as usize;
    let lines = build_transcript_lines(state, width);

    let total_lines = lines.len();
    let visible = inner.height as usize;
    let max_scroll = total_lines.saturating_sub(visible);
    state.max_scroll.set(max_scroll);

    let clamped_from_bottom = if state.auto_follow || max_scroll == 0 {
        0
    } else {
        state.scroll_from_bottom.min(max_scroll)
    };
    let scroll_top = max_scroll.saturating_sub(clamped_from_bottom);

    let paragraph = Paragraph::new(lines)
        .scroll((scroll_top.min(u16::MAX as usize) as u16, 0));
    frame.render_widget(paragraph, inner);

    if max_scroll > 0 && inner.width > 2 && inner.height > 2 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some(" "))
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(BORDER_SUBTLE));
        frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
    }
}

fn build_transcript_lines(state: &AppState, width: usize) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::default());

    // Centered welcome card when starting an empty chat.
    if state.chat.messages.is_empty()
        && state.streaming_content.is_empty()
        && state.streaming_reasoning.is_empty()
    {
        let card_max = width.saturating_sub(6).min(76);
        let card_inner = card_max.saturating_sub(4).max(16);
        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
        let backend_line = if state.connection.connecting {
            vec![
                Span::styled("Backend    ", Style::default().fg(MUTED)),
                Span::styled(
                    format!(
                        "{spin} Connecting to {}… (type right away!)",
                        state.connection.source_label
                    ),
                    Style::default().fg(ACCENT),
                ),
            ]
        } else if state.connection.reachable {
            vec![
                Span::styled("Backend    ", Style::default().fg(MUTED)),
                Span::styled(
                    truncate_display(
                        &format!(
                            "{} · {}",
                            state.connection.source_label,
                            if state.connection.model.is_empty() {
                                "(no model)"
                            } else {
                                &state.connection.model
                            }
                        ),
                        card_inner.saturating_sub(11),
                    ),
                    Style::default().fg(OK),
                ),
            ]
        } else {
            vec![
                Span::styled("Backend    ", Style::default().fg(MUTED)),
                Span::styled(
                    format!("offline — press {ALT_P_LABEL} (`/provider`) or `/connect`"),
                    Style::default().fg(WARN),
                ),
            ]
        };

        let mut body: Vec<Vec<Span<'static>>> = vec![
            backend_line,
            vec![
                Span::styled("Workspace  ", Style::default().fg(MUTED)),
                Span::styled(
                    truncate_display(&state.workspace_root.display().to_string(), card_inner.saturating_sub(11)),
                    Style::default().fg(ACCENT_ALT),
                ),
            ],
        ];
        if !state.skills.is_empty() {
            let names: Vec<String> = state.skills.iter().take(6).map(|s| format!("/{}", s.name)).collect();
            body.push(vec![
                Span::styled("Skills     ", Style::default().fg(MUTED)),
                Span::styled(names.join("  "), Style::default().fg(ACCENT)),
            ]);
        }
        body.push(vec![]);
        body.push(vec![
            Span::styled(
                "Type a prompt below, ",
                Style::default().fg(MUTED),
            ),
            Span::styled("/", Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD)),
            Span::styled(" for commands, or ", Style::default().fg(MUTED)),
            Span::styled("?", Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD)),
            Span::styled(" for shortcuts.", Style::default().fg(MUTED)),
        ]);
        render_bubble(
            &mut out,
            BubbleAlign::Center,
            vec![Span::styled(
                "◆ Entropy",
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            )],
            body,
            card_max,
            width,
            BOT_BORDER,
            BOT_BG,
        );
        out.push(Line::default());
    }

    // Map tool_call_id -> (name, arguments) and track which calls already have tool output cards.
    let mut call_meta: HashMap<String, (String, String)> = HashMap::new();
    let mut completed_calls: std::collections::HashSet<String> = std::collections::HashSet::new();
    for msg in &state.chat.messages {
        if let Some(calls) = msg["tool_calls"].as_array() {
            for c in calls {
                if let Some(id) = c["id"].as_str() {
                    let name = c["function"]["name"].as_str().unwrap_or("tool").to_string();
                    let args = c["function"]["arguments"].as_str().unwrap_or("").to_string();
                    call_meta.insert(id.to_string(), (name, args));
                }
            }
        }
        if msg["role"].as_str() == Some("tool")
            && let Some(id) = msg["tool_call_id"].as_str()
        {
            completed_calls.insert(id.to_string());
        }
    }

    // Width budgets: user bubbles snug on right (up to 72%), assistant cards on left (up to 84%).
    let user_max_box = ((width * 72) / 100).max(20).min(width.saturating_sub(2));
    let bot_max_box = ((width * 84) / 100).max(24).min(width.saturating_sub(2));

    let start_idx = if state.inline_mode {
        state.emitted_message_count.min(state.chat.messages.len())
    } else {
        0
    };
    if start_idx == 0 {
        push_notices_at(&mut out, state, 0, width, bot_max_box);
    }

    for (idx, msg) in state.chat.messages.iter().enumerate().skip(start_idx) {
        if state.raw_mode {
            push_raw_message_lines(&mut out, msg, &call_meta, state.show_thinking, width);
            push_notices_at(&mut out, state, idx + 1, width, bot_max_box);
            continue;
        }
        if let Some(comp) = &state.chat.compaction
            && comp.before_index == idx
        {
            push_centered_divider(&mut out, "compacted earlier turns into summary", width, BRANCH);
            out.push(Line::default());
        }

        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                let text = extract_text(&msg["content"]);
                let images = extract_image_names(&msg["content"]);
                let inner_max = user_max_box.saturating_sub(4).max(12);
                let mut body: Vec<Vec<Span<'static>>> = Vec::new();
                if !images.is_empty() {
                    let badges = images
                        .iter()
                        .map(|n| format!("[img: {n}]"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    body.push(vec![Span::styled(
                        truncate_display(&badges, inner_max),
                        Style::default().fg(ACCENT),
                    )]);
                }
                if !text.trim().is_empty() || body.is_empty() {
                    for line in wrap_plain(&text, inner_max) {
                        body.push(vec![Span::styled(line, Style::default().fg(USER_FG))]);
                    }
                }
                render_bubble(
                    &mut out,
                    BubbleAlign::Right,
                    vec![Span::styled(
                        "You",
                        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    )],
                    body,
                    user_max_box,
                    width,
                    USER_BORDER,
                    USER_BG,
                );
                out.push(Line::default());
            }
            "assistant" => {
                let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
                let content = msg["content"].as_str().unwrap_or("").trim();
                let calls = msg["tool_calls"].as_array();

                if !reasoning.is_empty() {
                    render_thinking(&mut out, reasoning, state.show_thinking, bot_max_box, width, false);
                }

                if !content.is_empty() {
                    let inner_max = bot_max_box.saturating_sub(4).max(16);
                    let body = render_markdown_rows(content, inner_max);
                    render_bubble(
                        &mut out,
                        BubbleAlign::Left,
                        vec![Span::styled(
                            "◆ Entropy",
                            Style::default().fg(OK).add_modifier(Modifier::BOLD),
                        )],
                        body,
                        bot_max_box,
                        width,
                        BOT_BORDER,
                        BOT_BG,
                    );
                    out.push(Line::default());
                }

                if let Some(calls) = calls {
                    for call in calls {
                        let id = call["id"].as_str().unwrap_or("");
                        if !id.is_empty() && completed_calls.contains(id) {
                            continue;
                        }
                        let name = call["function"]["name"].as_str().unwrap_or("tool");
                        let args = call["function"]["arguments"].as_str().unwrap_or("");
                        if let Some(live) = state.live_tool_outputs.get(id) {
                            let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
                            render_live_tool_card(
                                &mut out,
                                spin,
                                name,
                                args,
                                live,
                                state.expand_tools,
                                bot_max_box,
                                width,
                            );
                            out.push(Line::default());
                            continue;
                        }
                        let summary = summarize_tool_args(name, args);
                        out.push(Line::from(vec![
                            Span::raw("  "),
                            Span::styled("⚙ ", Style::default().fg(WARN)),
                            Span::styled(
                                name.to_string(),
                                Style::default().fg(WARN).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                format!(" {}", truncate_display(&summary, bot_max_box.saturating_sub(name.len() + 8))),
                                Style::default().fg(MUTED),
                            ),
                        ]));
                    }
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                let (tool_name, tool_args) = call_meta
                    .get(call_id)
                    .map(|(n, a)| (n.as_str(), a.as_str()))
                    .unwrap_or(("tool", ""));
                let content = msg["content"].as_str().unwrap_or("");
                render_tool_card(
                    &mut out,
                    tool_name,
                    tool_args,
                    content,
                    state.expand_tools,
                    bot_max_box,
                    width,
                );
                out.push(Line::default());
            }
            _ => {}
        }

        push_notices_at(&mut out, state, idx + 1, width, bot_max_box);
    }

    // Live streaming reasoning & assistant bubble.
    if state.busy {
        if !state.streaming_reasoning.is_empty() {
            render_thinking(
                &mut out,
                &state.streaming_reasoning,
                state.show_thinking,
                bot_max_box,
                width,
                true,
            );
        }
        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
        if !state.streaming_content.is_empty() {
            let inner_max = bot_max_box.saturating_sub(4).max(16);
            let body = render_markdown_rows(&state.streaming_content, inner_max);
            render_bubble(
                &mut out,
                BubbleAlign::Left,
                vec![Span::styled(
                    format!("{spin} Entropy"),
                    Style::default().fg(OK).add_modifier(Modifier::BOLD),
                )],
                body,
                bot_max_box,
                width,
                OK,
                BOT_BG,
            );
            out.push(Line::default());
        } else if state.streaming_reasoning.is_empty() && state.pending_approval.is_none() {
            render_bubble(
                &mut out,
                BubbleAlign::Left,
                vec![Span::styled(
                    format!("{spin} Entropy"),
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )],
                vec![vec![Span::styled(
                    "thinking…",
                    Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
                )]],
                28.min(bot_max_box),
                width,
                BOT_BORDER,
                BOT_BG,
            );
            out.push(Line::default());
        }
    }

    out
}

/// Renders a rounded, tinted chat bubble aligned left, right, or centered.
#[allow(clippy::too_many_arguments)]
fn render_bubble(
    out: &mut Vec<Line<'static>>,
    align: BubbleAlign,
    label_spans: Vec<Span<'static>>,
    body_rows: Vec<Vec<Span<'static>>>,
    max_box_width: usize,
    viewport_width: usize,
    border_color: Color,
    fill_bg: Color,
) {
    let max_box = max_box_width.max(12).min(viewport_width);
    let max_inner = max_box.saturating_sub(4).max(8);

    let label_w: usize = label_spans.iter().map(|s| s.content.width()).sum();
    let max_body_w: usize = body_rows
        .iter()
        .map(|row| row.iter().map(|s| s.content.width()).sum::<usize>())
        .max()
        .unwrap_or(0);

    // Snug fit to content, bounded by `max_inner`.
    let inner_w = max_body_w.max(label_w + 2).min(max_inner).max(8);
    let box_w = inner_w + 4; // "│ " + inner_w + " │"

    let left_pad = match align {
        BubbleAlign::Left => 1,
        BubbleAlign::Right => viewport_width.saturating_sub(box_w + 1),
        BubbleAlign::Center => viewport_width.saturating_sub(box_w) / 2,
    };
    let pad_str = " ".repeat(left_pad);

    let border_style = Style::default().fg(border_color);
    let side_style = Style::default().fg(border_color).bg(fill_bg);
    let fill_style = Style::default().bg(fill_bg);

    // Top border: ╭─ <label> ───╮ (or right-labeled for user bubbles: ╭─── <label> ─╮)
    let mut top_spans: Vec<Span<'static>> = Vec::new();
    if left_pad > 0 {
        top_spans.push(Span::raw(pad_str.clone()));
    }
    if label_w == 0 {
        top_spans.push(Span::styled(
            format!("╭{}╮", "─".repeat(box_w.saturating_sub(2))),
            border_style,
        ));
    } else {
        // Reserve 1 char for '╭', 1 for '─', 1 for ' ', label_w, 1 for ' ', 1 for '╮' => 5 + label_w
        let dashes = box_w.saturating_sub(5 + label_w);
        if align == BubbleAlign::Right {
            top_spans.push(Span::styled(
                format!("╭{} ", "─".repeat(dashes.max(1))),
                border_style,
            ));
            top_spans.extend(label_spans);
            top_spans.push(Span::styled(" ─╮", border_style));
        } else {
            top_spans.push(Span::styled("╭─ ", border_style));
            top_spans.extend(label_spans);
            top_spans.push(Span::styled(
                format!(" {}╮", "─".repeat(dashes.max(1))),
                border_style,
            ));
        }
    }
    out.push(Line::from(top_spans));

    // Body rows with exact display-width padding so the right border aligns cleanly.
    let rows = if body_rows.is_empty() {
        vec![vec![]]
    } else {
        body_rows
    };
    for row in rows {
        let mut line_spans: Vec<Span<'static>> = Vec::new();
        if left_pad > 0 {
            line_spans.push(Span::raw(pad_str.clone()));
        }
        line_spans.push(Span::styled("│ ", side_style));

        let mut used_w = 0usize;
        for span in row {
            let clean = sanitize_terminal_text(&span.content);
            let sw = clean.width();
            if used_w >= inner_w {
                break;
            }
            let style = if span.style.bg.is_none() {
                span.style.bg(fill_bg)
            } else {
                span.style
            };
            if used_w + sw <= inner_w {
                line_spans.push(Span::styled(clean, style));
                used_w += sw;
            } else {
                let remaining = inner_w.saturating_sub(used_w);
                let cut = truncate_display(&clean, remaining);
                used_w += cut.width();
                line_spans.push(Span::styled(cut, style));
                break;
            }
        }
        if used_w < inner_w {
            line_spans.push(Span::styled(" ".repeat(inner_w - used_w), fill_style));
        }
        line_spans.push(Span::styled(" │", side_style));
        out.push(Line::from(line_spans));
    }

    // Bottom border: ╰────────╯
    let mut bot_spans: Vec<Span<'static>> = Vec::new();
    if left_pad > 0 {
        bot_spans.push(Span::raw(pad_str));
    }
    bot_spans.push(Span::styled(
        format!("╰{}╯", "─".repeat(box_w.saturating_sub(2))),
        border_style,
    ));
    out.push(Line::from(bot_spans));
}

fn push_centered_divider(out: &mut Vec<Line<'static>>, text: &str, width: usize, color: Color) {
    let label = format!(" {text} ");
    let label_w = label.width();
    let total_dashes = width.saturating_sub(label_w + 4);
    let left = total_dashes / 2;
    let right = total_dashes.saturating_sub(left);
    out.push(Line::from(vec![
        Span::raw("  "),
        Span::styled("─".repeat(left), Style::default().fg(BORDER_SUBTLE)),
        Span::styled(label, Style::default().fg(color)),
        Span::styled("─".repeat(right), Style::default().fg(BORDER_SUBTLE)),
    ]));
}

fn push_notices_at(
    out: &mut Vec<Line<'static>>,
    state: &AppState,
    idx: usize,
    width: usize,
    bot_max_box: usize,
) {
    for n in state.notices.iter().filter(|n| n.after_message == idx) {
        let max_box = bot_max_box.min(width.saturating_sub(4));
        let inner_max = max_box.saturating_sub(4).max(16);
        if n.is_error {
            let body: Vec<Vec<Span<'static>>> = wrap_plain(&n.text, inner_max)
                .into_iter()
                .map(|line| vec![Span::styled(line, Style::default().fg(ERR))])
                .collect();
            render_bubble(
                out,
                BubbleAlign::Left,
                vec![Span::styled(
                    "✖ Error",
                    Style::default().fg(ERR).add_modifier(Modifier::BOLD),
                )],
                body,
                max_box,
                width,
                ERR,
                ERR_BG,
            );
        } else {
            let body: Vec<Vec<Span<'static>>> = wrap_plain(&n.text, inner_max)
                .into_iter()
                .map(|line| vec![Span::styled(line, Style::default().fg(ACCENT_ALT))])
                .collect();
            render_bubble(
                out,
                BubbleAlign::Center,
                vec![Span::styled("ℹ", Style::default().fg(ACCENT_ALT))],
                body,
                max_box,
                width,
                BORDER_SUBTLE,
                NOTICE_BG,
            );
        }
        out.push(Line::default());
    }
}

fn render_thinking(
    out: &mut Vec<Line<'static>>,
    reasoning: &str,
    expanded: bool,
    bot_max_box: usize,
    width: usize,
    live: bool,
) {
    if !expanded {
        let chars = reasoning.chars().count();
        let label = if live {
            format!("  ▸ thinking… ({chars} chars · Ctrl+T to expand)")
        } else {
            format!("  ▸ thought ({chars} chars · Ctrl+T to expand)")
        };
        out.push(Line::from(Span::styled(label, Style::default().fg(MUTED))));
        return;
    }

    let inner_max = bot_max_box.saturating_sub(4).max(16);
    let body: Vec<Vec<Span<'static>>> = wrap_plain(reasoning, inner_max)
        .into_iter()
        .map(|line| {
            vec![Span::styled(
                line,
                Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
            )]
        })
        .collect();
    render_bubble(
        out,
        BubbleAlign::Left,
        vec![Span::styled(
            if live { "thinking…" } else { "thought" },
            Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
        )],
        body,
        bot_max_box,
        width,
        BORDER_SUBTLE,
        TOOL_BG,
    );
}

fn push_raw_message_lines(
    out: &mut Vec<Line<'static>>,
    msg: &Value,
    call_meta: &HashMap<String, (String, String)>,
    show_thinking: bool,
    width: usize,
) {
    match msg["role"].as_str().unwrap_or("") {
        "user" => {
            out.push(Line::from(Span::styled(
                "You:",
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            )));
            for line in wrap_plain(&extract_text(&msg["content"]), width) {
                out.push(Line::from(Span::styled(line, Style::default().fg(USER_FG))));
            }
            out.push(Line::default());
        }
        "assistant" => {
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
            if show_thinking && !reasoning.is_empty() {
                out.push(Line::from(Span::styled("[thinking]", Style::default().fg(MUTED))));
                for line in wrap_plain(reasoning, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(MUTED))));
                }
            }
            let content = msg["content"].as_str().unwrap_or("").trim();
            if !content.is_empty() {
                out.push(Line::from(Span::styled(
                    "Entropy:",
                    Style::default().fg(OK).add_modifier(Modifier::BOLD),
                )));
                for line in wrap_plain(content, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(BOT_FG))));
                }
                out.push(Line::default());
            }
        }
        "tool" => {
            let call_id = msg["tool_call_id"].as_str().unwrap_or("");
            let (name, args) = call_meta
                .get(call_id)
                .map(|(n, a)| (n.as_str(), a.as_str()))
                .unwrap_or(("tool", ""));
            let summary = summarize_tool_args(name, args);
            out.push(Line::from(Span::styled(
                format!("[{name} {summary}]"),
                Style::default().fg(WARN),
            )));
            let content = msg["content"].as_str().unwrap_or("").trim();
            for line in content.lines().take(12) {
                out.push(Line::from(Span::styled(
                    truncate_display(line, width),
                    Style::default().fg(MUTED),
                )));
            }
            out.push(Line::default());
        }
        _ => {}
    }
}

/// Renders one finalized chat message as clean lines suitable for `terminal.insert_before` in `--inline` mode.
pub fn render_message_for_scrollback(
    msg: &Value,
    call_meta: &HashMap<String, (String, String)>,
    show_thinking: bool,
    expand_tools: bool,
    raw_mode: bool,
    width: usize,
) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    if raw_mode {
        push_raw_message_lines(&mut out, msg, call_meta, show_thinking, width);
        return out;
    }
    let user_max_box = ((width * 72) / 100).max(20).min(width.saturating_sub(2));
    let bot_max_box = ((width * 84) / 100).max(24).min(width.saturating_sub(2));
    match msg["role"].as_str().unwrap_or("") {
        "user" => {
            let text = extract_text(&msg["content"]);
            let inner_max = user_max_box.saturating_sub(4).max(12);
            let body: Vec<Vec<Span<'static>>> = wrap_plain(&text, inner_max)
                .into_iter()
                .map(|line| vec![Span::styled(line, Style::default().fg(USER_FG))])
                .collect();
            render_bubble(
                &mut out,
                BubbleAlign::Right,
                vec![Span::styled(
                    "You",
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )],
                body,
                user_max_box,
                width,
                USER_BORDER,
                USER_BG,
            );
            out.push(Line::default());
        }
        "assistant" => {
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
            let content = msg["content"].as_str().unwrap_or("").trim();
            if !reasoning.is_empty() {
                render_thinking(&mut out, reasoning, show_thinking, bot_max_box, width, false);
            }
            if !content.is_empty() {
                let inner_max = bot_max_box.saturating_sub(4).max(16);
                let body = render_markdown_rows(content, inner_max);
                render_bubble(
                    &mut out,
                    BubbleAlign::Left,
                    vec![Span::styled(
                        "◆ Entropy",
                        Style::default().fg(OK).add_modifier(Modifier::BOLD),
                    )],
                    body,
                    bot_max_box,
                    width,
                    BOT_BORDER,
                    BOT_BG,
                );
                out.push(Line::default());
            }
        }
        "tool" => {
            let call_id = msg["tool_call_id"].as_str().unwrap_or("");
            let (name, args) = call_meta
                .get(call_id)
                .map(|(n, a)| (n.as_str(), a.as_str()))
                .unwrap_or(("tool", ""));
            let content = msg["content"].as_str().unwrap_or("");
            render_tool_card(&mut out, name, args, content, expand_tools, bot_max_box, width);
            out.push(Line::default());
        }
        _ => {}
    }
    out
}

/// Formats the full chat transcript as clean, borderless plain text for `Alt+R` native scrollback view.
pub fn format_plain_transcript(state: &AppState) -> String {
    let mut call_meta: HashMap<String, (String, String)> = HashMap::new();
    for msg in &state.chat.messages {
        if let Some(calls) = msg["tool_calls"].as_array() {
            for c in calls {
                if let Some(id) = c["id"].as_str() {
                    let name = c["function"]["name"].as_str().unwrap_or("tool").to_string();
                    let args = c["function"]["arguments"].as_str().unwrap_or("").to_string();
                    call_meta.insert(id.to_string(), (name, args));
                }
            }
        }
    }

    let mut out = String::new();
    for msg in &state.chat.messages {
        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                out.push_str("=== You ===\n");
                out.push_str(&extract_text(&msg["content"]));
                out.push_str("\n\n");
            }
            "assistant" => {
                let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
                if state.show_thinking && !reasoning.is_empty() {
                    out.push_str("[thinking]\n");
                    out.push_str(reasoning);
                    out.push_str("\n\n");
                }
                let content = msg["content"].as_str().unwrap_or("").trim();
                if !content.is_empty() {
                    out.push_str("=== Entropy ===\n");
                    out.push_str(content);
                    out.push_str("\n\n");
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                let (name, args) = call_meta
                    .get(call_id)
                    .map(|(n, a)| (n.as_str(), a.as_str()))
                    .unwrap_or(("tool", ""));
                let summary = summarize_tool_args(name, args);
                out.push_str(&format!("[tool: {name} {summary}]\n"));
                let content = msg["content"].as_str().unwrap_or("").trim();
                if state.expand_tools {
                    out.push_str(content);
                } else {
                    for line in content.lines().take(20) {
                        out.push_str(line);
                        out.push('\n');
                    }
                    let total = content.lines().count();
                    if total > 20 {
                        out.push_str(&format!("… ({} more lines)\n", total - 20));
                    }
                }
                out.push('\n');
            }
            _ => {}
        }
    }
    if !state.streaming_content.trim().is_empty() {
        out.push_str("=== Entropy (streaming) ===\n");
        out.push_str(&state.streaming_content);
        out.push('\n');
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_live_tool_card(
    out: &mut Vec<Line<'static>>,
    spinner: &str,
    tool_name: &str,
    tool_args: &str,
    live_output: &str,
    expand_tools: bool,
    bot_max_box: usize,
    width: usize,
) {
    let inner_max = bot_max_box.saturating_sub(4).max(16);
    let summary = summarize_tool_args(tool_name, tool_args);
    let label_spans = vec![
        Span::styled(
            format!("{spinner} {tool_name} "),
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            truncate_display(&summary, inner_max.saturating_sub(tool_name.len() + 14)),
            Style::default().fg(MUTED),
        ),
        Span::styled(" (running)", Style::default().fg(ACCENT)),
    ];

    let clean = sanitize_terminal_multiline(live_output.trim_end());
    let all_lines: Vec<&str> = clean.lines().collect();
    let max_lines = if expand_tools { 120 } else { 10 };
    let start = all_lines.len().saturating_sub(max_lines);
    let mut body: Vec<Vec<Span<'static>>> = Vec::new();
    if start > 0 {
        body.push(vec![Span::styled(
            format!("… ({start} earlier lines · Ctrl+E to toggle full output)"),
            Style::default().fg(MUTED),
        )]);
    }
    for line in &all_lines[start..] {
        body.push(vec![Span::styled(
            truncate_display(line, inner_max),
            Style::default().fg(BOT_FG),
        )]);
    }
    if body.is_empty() {
        body.push(vec![Span::styled("running…", Style::default().fg(MUTED))]);
    }
    render_bubble(
        out,
        BubbleAlign::Left,
        label_spans,
        body,
        bot_max_box,
        width,
        ACCENT,
        TOOL_BG,
    );
}

#[allow(clippy::too_many_arguments)]
fn render_tool_card(
    out: &mut Vec<Line<'static>>,
    tool_name: &str,
    tool_args: &str,
    content: &str,
    expand_tools: bool,
    bot_max_box: usize,
    width: usize,
) {
    let trimmed = content.trim();
    let is_error = trimmed.starts_with("Error:")
        || trimmed.starts_with("Not run:")
        || trimmed.starts_with("The user declined");

    let inner_max = bot_max_box.saturating_sub(4).max(16);
    let summary = summarize_tool_args(tool_name, tool_args);
    let label_spans = if summary.is_empty() {
        vec![Span::styled(
            format!("⚙ {tool_name}"),
            Style::default()
                .fg(if is_error { ERR } else { WARN })
                .add_modifier(Modifier::BOLD),
        )]
    } else {
        vec![
            Span::styled(
                format!("⚙ {tool_name} "),
                Style::default()
                    .fg(if is_error { ERR } else { WARN })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                truncate_display(&summary, inner_max.saturating_sub(tool_name.len() + 6)),
                Style::default().fg(MUTED),
            ),
        ]
    };

    if trimmed.is_empty() {
        render_bubble(
            out,
            BubbleAlign::Left,
            label_spans,
            vec![vec![Span::styled("(no output)", Style::default().fg(MUTED))]],
            bot_max_box,
            width,
            TOOL_BORDER,
            TOOL_BG,
        );
        return;
    }

    let mut body: Vec<Vec<Span<'static>>> = Vec::new();

    // Render unified diffs from `edit` with tinted green/red rows.
    let clean_content = sanitize_terminal_multiline(trimmed);
    if tool_name == "edit" && clean_content.contains("\n@@") {
        let all_lines: Vec<&str> = clean_content.lines().collect();
        let max_lines = if expand_tools { 250 } else { 22 };
        for line in all_lines.iter().take(max_lines) {
            let style = if line.starts_with('+') && !line.starts_with("+++") {
                Style::default().fg(OK).bg(DIFF_ADD_BG)
            } else if line.starts_with('-') && !line.starts_with("---") {
                Style::default().fg(ERR).bg(DIFF_DEL_BG)
            } else if line.starts_with("@@") {
                Style::default().fg(ACCENT)
            } else {
                Style::default().fg(MUTED)
            };
            body.push(vec![Span::styled(truncate_display(line, inner_max), style)]);
        }
        if all_lines.len() > max_lines {
            body.push(vec![Span::styled(
                format!("… ({} more diff lines · Ctrl+E to expand)", all_lines.len() - max_lines),
                Style::default().fg(MUTED),
            )]);
        }
        render_bubble(
            out,
            BubbleAlign::Left,
            label_spans,
            body,
            bot_max_box,
            width,
            TOOL_BORDER,
            TOOL_BG,
        );
        return;
    }

    let max_lines = if expand_tools {
        250
    } else if tool_name == "bash" || is_error {
        12
    } else {
        6
    };
    let all_lines: Vec<&str> = clean_content.lines().collect();
    let style = if is_error {
        Style::default().fg(ERR)
    } else {
        Style::default().fg(MUTED)
    };
    for line in all_lines.iter().take(max_lines) {
        body.push(vec![Span::styled(truncate_display(line, inner_max), style)]);
    }
    if all_lines.len() > max_lines {
        body.push(vec![Span::styled(
            format!("… ({} more lines · Ctrl+E to expand)", all_lines.len() - max_lines),
            Style::default().fg(MUTED),
        )]);
    }

    render_bubble(
        out,
        BubbleAlign::Left,
        label_spans,
        body,
        bot_max_box,
        width,
        if is_error { ERR } else { TOOL_BORDER },
        if is_error { ERR_BG } else { TOOL_BG },
    );
}

fn render_markdown_rows(text: &str, width: usize) -> Vec<Vec<Span<'static>>> {
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut in_code_block = false;
    let mut code_lang = String::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();
        if let Some(fence_rest) = trimmed.strip_prefix("```") {
            in_code_block = !in_code_block;
            let label = fence_rest.trim();
            if in_code_block {
                code_lang = label.to_string();
                let hdr = if label.is_empty() {
                    "┌─ code".to_string()
                } else {
                    format!("┌─ {label}")
                };
                rows.push(vec![Span::styled(hdr, Style::default().fg(MUTED))]);
            } else {
                code_lang.clear();
                rows.push(vec![Span::styled("└─", Style::default().fg(MUTED))]);
            }
            continue;
        }

        if in_code_block {
            let clipped = truncate_display(raw_line, width.saturating_sub(2));
            let mut spans = vec![Span::styled("│ ", Style::default().fg(MUTED).bg(CODE_BG))];
            spans.extend(crate::highlight::highlight_line(&code_lang, &clipped));
            rows.push(spans);
            continue;
        }

        if let Some(h) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            for wrapped in wrap_plain(h, width) {
                rows.push(vec![Span::styled(
                    wrapped,
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )]);
            }
            continue;
        }

        if raw_line.trim().is_empty() {
            rows.push(vec![]);
            continue;
        }

        for wrapped in wrap_plain(raw_line, width) {
            rows.push(parse_inline_spans(&wrapped));
        }
    }
    rows
}

fn parse_inline_spans(line: &str) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut buf = String::new();
    let mut chars = line.chars().peekable();
    let mut in_code = false;
    let mut in_bold = false;

    let flush = |spans: &mut Vec<Span<'static>>, buf: &mut String, in_code: bool, in_bold: bool| {
        if buf.is_empty() {
            return;
        }
        let s = std::mem::take(buf);
        let style = if in_code {
            Style::default().fg(CODE_FG).bg(CODE_BG)
        } else if in_bold {
            Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(BOT_FG)
        };
        spans.push(Span::styled(s, style));
    };

    while let Some(ch) = chars.next() {
        if ch == '`' {
            flush(&mut spans, &mut buf, in_code, in_bold);
            in_code = !in_code;
        } else if !in_code && ch == '*' && chars.peek() == Some(&'*') {
            chars.next();
            flush(&mut spans, &mut buf, in_code, in_bold);
            in_bold = !in_bold;
        } else {
            buf.push(ch);
        }
    }
    flush(&mut spans, &mut buf, in_code, in_bold);
    spans
}

fn draw_approval_bar(frame: &mut Frame, area: Rect, pending: &PendingApproval) {
    let summary = summarize_tool_args(&pending.name, &pending.arguments);
    let mut action_spans = vec![
        Span::styled("[y]", Style::default().fg(OK).add_modifier(Modifier::BOLD)),
        Span::raw(" Allow   "),
    ];
    if let Some(prefix) = pending.suggested_prefix() {
        let label = format!(" Allow `{}` (session)   ", truncate_inline(&prefix, 20));
        action_spans.push(Span::styled(
            "[p]",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ));
        action_spans.push(Span::raw(label));
    }
    action_spans.extend([
        Span::styled("[a]", Style::default().fg(WARN).add_modifier(Modifier::BOLD)),
        Span::raw(" Auto-all   "),
        Span::styled("[n]", Style::default().fg(ERR).add_modifier(Modifier::BOLD)),
        Span::raw(" Deny"),
    ]);

    let lines = vec![
        Line::from(vec![
            Span::styled(
                format!(" {} ", pending.name),
                Style::default()
                    .fg(Color::Black)
                    .bg(WARN)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::raw(truncate_inline(&summary, area.width.saturating_sub(16) as usize)),
        ]),
        Line::from(action_spans),
    ];
    let block = Block::default()
        .title(" Tool Approval Required ")
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(WARN));
    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), area);
}

fn draw_composer(frame: &mut Frame, area: Rect, state: &AppState) {
    let (title, border_color) = if state.pending_approval.is_some() {
        (" Approval ", WARN)
    } else if state.composer.text.starts_with('!') && !state.busy {
        (" Shell ! ", WARN)
    } else if state.busy {
        (
            if cfg!(target_os = "macos") {
                " Steer · Opt+Enter follow-up "
            } else {
                " Steer · Alt+Enter follow-up "
            },
            ACCENT,
        )
    } else if state.connection.connecting {
        (" Connecting… (Enter queues) ", BORDER_FOCUS)
    } else if state.plan_mode {
        (" Plan (read-only) ", WARN)
    } else if !state.composer.text.is_empty() {
        (" Prompt ", BORDER_FOCUS)
    } else {
        (" Prompt ", BORDER_SUBTLE)
    };

    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(if border_color == BORDER_SUBTLE {
                MUTED
            } else {
                border_color
            }),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);

    if state.composer.text.is_empty() && !state.busy {
        let placeholder = if state.plan_mode {
            "Ask Entropy to inspect, plan, or review…"
        } else {
            "Ask Entropy to inspect, edit, or run tests…"
        };
        let display = Paragraph::new(Span::styled(placeholder, Style::default().fg(MUTED)));
        frame.render_widget(display.block(block), area);
        if state.overlay.is_none()
            && state.pending_approval.is_none()
            && inner.width > 0
            && inner.height > 0
        {
            frame.set_cursor_position((inner.x, inner.y));
        }
        return;
    }

    let inner_w = inner.width.max(1) as usize;
    let inner_h = inner.height.max(1) as usize;
    let (wrapped_rows, (cursor_row, cursor_col)) = state.composer.wrapped_layout(inner_w);
    let scroll_y = if cursor_row >= inner_h {
        cursor_row + 1 - inner_h
    } else {
        0
    };
    let visible_lines: Vec<Line<'static>> = wrapped_rows
        .into_iter()
        .skip(scroll_y)
        .take(inner_h)
        .map(Line::from)
        .collect();
    frame.render_widget(Paragraph::new(visible_lines).block(block), area);

    if state.overlay.is_none()
        && state.pending_approval.is_none()
        && inner.width > 0
        && inner.height > 0
    {
        let vis_row = cursor_row.saturating_sub(scroll_y);
        let x = inner.x + (cursor_col as u16).min(inner.width.saturating_sub(1));
        let y = inner.y + (vis_row as u16).min(inner.height.saturating_sub(1));
        frame.set_cursor_position((x, y));
    }
}

fn draw_slash_popup(
    frame: &mut Frame,
    screen: Rect,
    composer_area: Rect,
    suggestions: &[SlashSuggestion],
    selected: usize,
) {
    const MAX_VISIBLE: usize = 8;
    let visible_count = suggestions.len().min(MAX_VISIBLE);
    let height = (visible_count as u16) + 2;
    let max_above = composer_area.y.saturating_sub(1);
    if max_above < 3 {
        return;
    }
    let popup_h = height.min(max_above);
    let popup_w = composer_area.width.clamp(34, 78).min(screen.width);
    let popup_y = composer_area.y.saturating_sub(popup_h);
    let popup_area = Rect {
        x: composer_area.x,
        y: popup_y,
        width: popup_w,
        height: popup_h,
    };

    frame.render_widget(Clear, popup_area);

    let sel = selected.min(suggestions.len().saturating_sub(1));
    let inner_rows = popup_h.saturating_sub(2) as usize;
    let window_start = if sel >= inner_rows {
        sel + 1 - inner_rows
    } else {
        0
    };
    let window_end = (window_start + inner_rows).min(suggestions.len());

    let inner_w = popup_w.saturating_sub(2) as usize;
    let items: Vec<ListItem> = suggestions[window_start..window_end]
        .iter()
        .enumerate()
        .map(|(offset, item)| {
            let is_sel = window_start + offset == sel;
            let row_bg = if is_sel { USER_BG } else { BOT_BG };
            let prefix = if is_sel { "▸ " } else { "  " };

            let mut spans = vec![
                Span::styled(
                    prefix,
                    Style::default()
                        .fg(if is_sel { ACCENT } else { MUTED })
                        .bg(row_bg),
                ),
                Span::styled(
                    item.label.clone(),
                    Style::default()
                        .fg(if is_sel { USER_FG } else { ACCENT })
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                ),
            ];
            let mut used = prefix.width() + item.label.width();

            if !item.arg_hint.is_empty() {
                let hint = format!(" {}", item.arg_hint);
                used += hint.width();
                spans.push(Span::styled(hint, Style::default().fg(MUTED).bg(row_bg)));
            }

            let col_target = 24usize.min(inner_w / 2);
            let gap = col_target.saturating_sub(used).max(2);
            spans.push(Span::styled(" ".repeat(gap), Style::default().bg(row_bg)));
            used += gap;

            let badge_text = item.badge.as_ref().map(|b| format!(" [{b}]"));
            let badge_w = badge_text.as_ref().map_or(0, |b| b.width());
            let desc_budget = inner_w.saturating_sub(used + badge_w + 1);
            if desc_budget > 3 {
                let desc = truncate_display(&item.description, desc_budget);
                used += desc.width();
                spans.push(Span::styled(
                    desc,
                    Style::default()
                        .fg(if is_sel { USER_FG } else { MUTED })
                        .bg(row_bg),
                ));
            }
            if let Some(badge) = badge_text
                && used + badge_w <= inner_w
            {
                used += badge_w;
                spans.push(Span::styled(
                    badge,
                    Style::default().fg(ACCENT_ALT).bg(row_bg),
                ));
            }
            if used < inner_w {
                spans.push(Span::styled(
                    " ".repeat(inner_w - used),
                    Style::default().bg(row_bg),
                ));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();

    let count_label = if suggestions.len() > inner_rows {
        format!(" ({}/{}) ", sel + 1, suggestions.len())
    } else {
        String::new()
    };
    let title = format!(" Commands{count_label}· Tab complete · Enter run · Esc hide ");
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACCENT))
        .style(Style::default().bg(BOT_BG));

    frame.render_widget(List::new(items).block(block), popup_area);
}

fn draw_attachments_strip(frame: &mut Frame, area: Rect, state: &AppState) {
    let mut spans = vec![Span::styled(" Attached: ", Style::default().fg(MUTED))];
    for img in &state.pending_images {
        spans.push(Span::styled(
            format!(" {} ({}KB) ", img.name, img.size_bytes.div_ceil(1024)),
            Style::default().fg(USER_FG).bg(USER_BG),
        ));
        spans.push(Span::raw(" "));
    }
    spans.push(Span::styled("(/detach to clear)", Style::default().fg(MUTED)));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_at_popup(
    frame: &mut Frame,
    screen: Rect,
    composer_area: Rect,
    items: &[String],
    selected: usize,
) {
    const MAX_VISIBLE: usize = 8;
    let visible_count = items.len().min(MAX_VISIBLE);
    let height = (visible_count as u16) + 2;
    let max_above = composer_area.y.saturating_sub(1);
    if max_above < 3 {
        return;
    }
    let popup_h = height.min(max_above);
    let popup_w = composer_area.width.clamp(32, 74).min(screen.width);
    let popup_y = composer_area.y.saturating_sub(popup_h);
    let popup_area = Rect {
        x: composer_area.x,
        y: popup_y,
        width: popup_w,
        height: popup_h,
    };

    frame.render_widget(Clear, popup_area);

    let sel = selected.min(items.len().saturating_sub(1));
    let inner_rows = popup_h.saturating_sub(2) as usize;
    let window_start = if sel >= inner_rows {
        sel + 1 - inner_rows
    } else {
        0
    };
    let window_end = (window_start + inner_rows).min(items.len());
    let inner_w = popup_w.saturating_sub(2) as usize;

    let list_items: Vec<ListItem> = items[window_start..window_end]
        .iter()
        .enumerate()
        .map(|(offset, path)| {
            let is_sel = window_start + offset == sel;
            let row_bg = if is_sel { USER_BG } else { BOT_BG };
            let prefix = if is_sel { "▸ @" } else { "  @" };
            let shown = truncate_display(path, inner_w.saturating_sub(prefix.width() + 1));
            let used = prefix.width() + shown.width();
            let mut spans = vec![
                Span::styled(
                    prefix,
                    Style::default()
                        .fg(if is_sel { ACCENT } else { MUTED })
                        .bg(row_bg),
                ),
                Span::styled(
                    shown,
                    Style::default()
                        .fg(if is_sel { USER_FG } else { BOT_FG })
                        .bg(row_bg),
                ),
            ];
            if used < inner_w {
                spans.push(Span::styled(" ".repeat(inner_w - used), Style::default().bg(row_bg)));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();

    let block = Block::default()
        .title(" Files (@mention · Tab/Enter insert · ↑↓ pick · Esc hide) ")
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACCENT_ALT))
        .style(Style::default().bg(BOT_BG));
    frame.render_widget(List::new(list_items).block(block), popup_area);
}

fn draw_footer(frame: &mut Frame, area: Rect, state: &AppState) {
    let clamped = state.scroll_from_bottom.min(state.max_scroll.get());
    let mut left: Vec<Span<'static>> = vec![Span::raw(" ")];

    let push_hint = |spans: &mut Vec<Span<'static>>, key: &str, label: &str| {
        if spans.len() > 1 {
            spans.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
        }
        spans.push(Span::styled(
            key.to_string(),
            Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(format!(" {label}"), Style::default().fg(MUTED)));
    };

    if state.busy {
        push_hint(&mut left, "Enter", "steer");
        push_hint(&mut left, ALT_ENTER_LABEL, "follow-up");
        push_hint(&mut left, "Esc", "stop");
    } else if state.queued_prompt.is_some() {
        push_hint(&mut left, "Esc", "cancel queued");
        push_hint(&mut left, ALT_P_LABEL, "provider");
    } else {
        push_hint(
            &mut left,
            "Shift+Tab",
            if state.plan_mode { "build" } else { "plan" },
        );
        push_hint(&mut left, ALT_P_LABEL, "provider");
        push_hint(&mut left, ALT_M_LABEL, "model");
        push_hint(&mut left, "Ctrl+S", "sessions");
    }

    if !state.auto_follow && clamped > 0 {
        left.push(Span::styled(
            format!(" · +{clamped} (End)"),
            Style::default().fg(WARN),
        ));
    }

    let full_chip = if !state.busy
        && let Some(last) = &state.last_turn_metrics
    {
        let mut chip = if last.tool_ms > 0 {
            format!(
                "{} (llm {} · tools {})",
                crate::state::fmt_duration_ms(last.elapsed_ms),
                crate::state::fmt_duration_ms(last.llm_ms),
                crate::state::fmt_duration_ms(last.tool_ms),
            )
        } else {
            crate::state::fmt_duration_ms(last.elapsed_ms)
        };
        if let Some(usd) = state.session_metrics.estimated_cost_usd {
            chip.push_str(&format!(" · {}", entropy::format_usd(usd)));
        }
        Some(chip)
    } else {
        None
    };

    let short_chip = if !state.busy
        && let Some(last) = &state.last_turn_metrics
    {
        let mut chip = crate::state::fmt_duration_ms(last.elapsed_ms);
        if let Some(usd) = state.session_metrics.estimated_cost_usd {
            chip.push_str(&format!(" · {}", entropy::format_usd(usd)));
        }
        Some(chip)
    } else {
        None
    };

    let build_right = |chip: Option<&str>, include_commands: bool| -> Vec<Span<'static>> {
        let mut r = Vec::new();
        if let Some(c) = chip {
            r.push(Span::styled(c.to_string(), Style::default().fg(MUTED)));
            r.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
        }
        r.push(Span::styled(
            "?",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ));
        r.push(Span::styled(" shortcuts", Style::default().fg(MUTED)));
        if include_commands && !state.busy {
            r.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
            r.push(Span::styled(
                "/",
                Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD),
            ));
            r.push(Span::styled(" commands", Style::default().fg(MUTED)));
        }
        r.push(Span::raw(" "));
        r
    };

    let total_w = area.width as usize;
    let left_w: usize = left.iter().map(|s| s.content.width()).sum();

    let candidates: Vec<Vec<Span<'static>>> = match (&full_chip, &short_chip) {
        (Some(full), Some(short)) => vec![
            build_right(Some(full), true),
            build_right(Some(short), true),
            build_right(Some(short), false),
            build_right(None, true),
        ],
        _ => vec![build_right(None, true)],
    };

    let mut combined = left;
    if let Some((right, right_w)) = candidates
        .into_iter()
        .map(|r| {
            let w: usize = r.iter().map(|s| s.content.width()).sum();
            (r, w)
        })
        .find(|(_, w)| left_w + *w + 2 <= total_w)
    {
        combined.push(Span::raw(" ".repeat(total_w - left_w - right_w)));
        combined.extend(right);
    } else if left_w + 12 <= total_w {
        combined.push(Span::styled(" · ", Style::default().fg(BORDER_SUBTLE)));
        combined.push(Span::styled(
            "?",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ));
        combined.push(Span::styled(" keys", Style::default().fg(MUTED)));
    }

    frame.render_widget(Paragraph::new(Line::from(combined)), area);
}

fn draw_overlay(frame: &mut Frame, area: Rect, state: &AppState, overlay: &Overlay) {
    let popup = match overlay {
        Overlay::Agents { .. } | Overlay::Diff { .. } => centered_rect(88, 82, area),
        Overlay::Providers { .. } | Overlay::Shortcuts { .. } => centered_rect(82, 76, area),
        _ => centered_rect(74, 68, area),
    };
    frame.render_widget(Clear, popup);

    match overlay {
        Overlay::Agents { selected, detail } => {
            if let Some(view) = detail {
                draw_agent_detail_overlay(frame, popup, state, view);
            } else {
                draw_agents_list_overlay(frame, popup, state, *selected);
            }
        }
        Overlay::Diff { title, lines, scroll } => {
            draw_diff_overlay(frame, popup, title, lines, *scroll);
        }
        Overlay::Rewind { turns, selected } => {
            let block = Block::default()
                .title(Span::styled(" Rewind / Fork ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Enter fork+edit · r rewind+restore · f fork · Esc close ", Style::default().fg(MUTED)))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(BORDER_FOCUS))
                .style(Style::default().bg(BOT_BG));
            let inner_w = popup.width.saturating_sub(4) as usize;
            let list_items: Vec<ListItem> = turns
                .iter()
                .map(|t| {
                    let ckpt = if t.has_checkpoint { " [ckpt]" } else { "" };
                    let prefix = format!("Turn #{:<2}{ckpt}  ", t.turn_number);
                    let preview = truncate_inline(&t.prompt, inner_w.saturating_sub(prefix.len() + 2));
                    ListItem::new(format!("{prefix}{preview}"))
                })
                .collect();
            let list = List::new(list_items)
                .block(block)
                .highlight_style(
                    Style::default()
                        .fg(USER_FG)
                        .bg(SEL_BG)
                        .add_modifier(Modifier::BOLD),
                );
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(turns.len().saturating_sub(1))));
            frame.render_stateful_widget(list, popup, &mut list_state);
        }
        Overlay::Sessions { items, filter, selected } => {
            let rows = build_session_tree(items, filter);
            let block = Block::default()
                .title(Span::styled(" Sessions ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Enter resume · Ctrl+N new · Ctrl+D delete · Esc close ", Style::default().fg(MUTED)))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(BORDER_FOCUS))
                .style(Style::default().bg(BOT_BG));
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);
            draw_filter_bar(frame, chunks[0], filter, items.len(), rows.len());
            if rows.is_empty() {
                let msg = if items.is_empty() {
                    "No saved sessions in this workspace yet.\nPress Ctrl+N to start a new chat."
                } else {
                    "No sessions match the filter."
                };
                frame.render_widget(Paragraph::new(msg).style(Style::default().fg(MUTED)), chunks[1]);
                return;
            }
            let inner_w = chunks[1].width.saturating_sub(2) as usize;
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let list_items: Vec<ListItem> = rows
                .iter()
                .map(|row| {
                    let c = row.summary;
                    let is_active = c.id == state.chat.id;
                    let active = if is_active { "● " } else { "  " };
                    let fork_tag = if row.orphaned_branch {
                        " [branch]".to_string()
                    } else if let Some(at) = c.forked_at {
                        format!(" [@#{at}]")
                    } else {
                        String::new()
                    };
                    let meta = format!(
                        "  {}m · {}",
                        c.message_count,
                        fmt_relative_age(now_secs, c.updated)
                    );
                    let title_budget = inner_w
                        .saturating_sub(2 + row.prefix.width() + fork_tag.width() + meta.width());
                    let mut spans = vec![
                        Span::styled(
                            active,
                            Style::default().fg(if is_active { OK } else { MUTED }),
                        ),
                        Span::styled(row.prefix.clone(), Style::default().fg(BORDER_SUBTLE)),
                        Span::styled(
                            truncate_display(&c.title, title_budget.max(10)),
                            Style::default()
                                .fg(if is_active { ACCENT } else { BOT_FG })
                                .add_modifier(if is_active || row.depth == 0 {
                                    Modifier::BOLD
                                } else {
                                    Modifier::empty()
                                }),
                        ),
                    ];
                    if !fork_tag.is_empty() {
                        spans.push(Span::styled(fork_tag, Style::default().fg(BRANCH)));
                    }
                    spans.push(Span::styled(meta, Style::default().fg(MUTED)));
                    ListItem::new(Line::from(spans))
                })
                .collect();
            let list = List::new(list_items).highlight_style(
                Style::default()
                    .bg(SEL_BG)
                    .add_modifier(Modifier::BOLD),
            );
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(rows.len().saturating_sub(1))));
            frame.render_stateful_widget(list, chunks[1], &mut list_state);
        }
        Overlay::Models { items, filter, selected, loading, error } => {
            let filtered = filtered_models(items, filter);
            let block = Block::default()
                .title(Span::styled(
                    format!(" Models · {} ", state.connection.source_label),
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(" Enter select · Ctrl+R refresh · Esc close ", Style::default().fg(MUTED)))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(BORDER_FOCUS))
                .style(Style::default().bg(BOT_BG));
            if *loading && items.is_empty() {
                frame.render_widget(Paragraph::new("Loading `/v1/models`…").block(block), popup);
                return;
            }
            if let Some(err) = error {
                frame.render_widget(
                    Paragraph::new(format!(
                        "Could not fetch models:\n{err}\n\nPress Ctrl+R to retry, or {ALT_P_LABEL} (`/provider`) to switch provider."
                    ))
                    .style(Style::default().fg(ERR))
                    .wrap(Wrap { trim: false })
                    .block(block),
                    popup,
                );
                return;
            }
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);
            draw_filter_bar(frame, chunks[0], filter, items.len(), filtered.len());
            if filtered.is_empty() {
                let msg = if items.is_empty() {
                    "Server returned no loaded models.\nLoad a model and press Ctrl+R to refresh."
                } else {
                    "No models match the filter."
                };
                frame.render_widget(Paragraph::new(msg).style(Style::default().fg(MUTED)), chunks[1]);
                return;
            }
            let list_items: Vec<ListItem> = filtered
                .iter()
                .map(|m| {
                    let is_active = m.id == state.connection.model;
                    let active = if is_active { "● " } else { "  " };
                    let ctx = m
                        .context_window
                        .map(|c| format!("  {}", fmt_tokens(c)))
                        .unwrap_or_default();
                    ListItem::new(Line::from(vec![
                        Span::styled(active, Style::default().fg(if is_active { OK } else { MUTED })),
                        Span::styled(
                            m.id.clone(),
                            Style::default().fg(if is_active { ACCENT } else { BOT_FG }),
                        ),
                        Span::styled(ctx, Style::default().fg(MUTED)),
                    ]))
                })
                .collect();
            let list = List::new(list_items).highlight_style(
                Style::default()
                    .bg(SEL_BG)
                    .add_modifier(Modifier::BOLD),
            );
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(filtered.len().saturating_sub(1))));
            frame.render_stateful_widget(list, chunks[1], &mut list_state);
        }
        Overlay::Providers { items, filter, selected } => {
            let filtered = filtered_providers(items, filter);
            let block = Block::default()
                .title(Span::styled(" Providers & Profiles ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Enter switch · Ctrl+S pin to project · Esc close ", Style::default().fg(MUTED)))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(BORDER_FOCUS))
                .style(Style::default().bg(BOT_BG));
            let inner = block.inner(popup);
            frame.render_widget(block, popup);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);
            draw_filter_bar(frame, chunks[0], filter, items.len(), filtered.len());
            if filtered.is_empty() {
                frame.render_widget(
                    Paragraph::new("No providers or profiles match the filter.")
                        .style(Style::default().fg(MUTED)),
                    chunks[1],
                );
                return;
            }
            let inner_w = chunks[1].width.saturating_sub(2) as usize;
            let list_items: Vec<ListItem> = filtered
                .iter()
                .map(|p| {
                    let active = if p.is_active { "● " } else { "  " };
                    let cat_color = match p.category {
                        "Profile" => BRANCH,
                        "Local" => OK,
                        _ => ACCENT_ALT,
                    };
                    let status_color = if p.key_ready { OK } else { WARN };
                    let status_text = format!(" [{}]", p.status);
                    let detail_budget = inner_w
                        .saturating_sub(p.label.width() + p.category.len() + status_text.width() + 10);
                    ListItem::new(Line::from(vec![
                        Span::styled(active, Style::default().fg(OK)),
                        Span::styled(
                            format!("[{:<7}] ", p.category),
                            Style::default().fg(cat_color),
                        ),
                        Span::styled(
                            p.label.clone(),
                            Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("  {}", truncate_display(&p.detail, detail_budget.max(8))),
                            Style::default().fg(MUTED),
                        ),
                        Span::styled(status_text, Style::default().fg(status_color)),
                    ]))
                })
                .collect();
            let list = List::new(list_items).highlight_style(
                Style::default()
                    .bg(SEL_BG)
                    .add_modifier(Modifier::BOLD),
            );
            let mut list_state = ListState::default();
            list_state.select(Some((*selected).min(filtered.len().saturating_sub(1))));
            frame.render_stateful_widget(list, chunks[1], &mut list_state);
        }
        Overlay::Skills { items, selected } => {
            let block = Block::default()
                .title(Span::styled(" Skills ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Enter insert `/skill` · Esc close ", Style::default().fg(MUTED)))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(BORDER_FOCUS))
                .style(Style::default().bg(BOT_BG));
            if items.is_empty() {
                frame.render_widget(
                    Paragraph::new(
                        "No SKILL.md files found.\nAdd skills in `.entropy/skills/<name>/SKILL.md` or `~/.config/entropy/skills/<name>/SKILL.md`.",
                    )
                    .style(Style::default().fg(MUTED))
                    .wrap(Wrap { trim: false })
                    .block(block),
                    popup,
                );
                return;
            }
            let list_items: Vec<ListItem> = items
                .iter()
                .map(|s| {
                    ListItem::new(format!(
                        "/{:<18} [{}]  {}",
                        s.name,
                        s.scope.label(),
                        s.description
                    ))
                })
                .collect();
            let list = List::new(list_items)
                .block(block)
                .highlight_style(
                    Style::default()
                        .fg(USER_FG)
                        .bg(SEL_BG)
                        .add_modifier(Modifier::BOLD),
                );
            let mut list_state = ListState::default();
            list_state.select(Some(*selected));
            frame.render_stateful_widget(list, popup, &mut list_state);
        }
        Overlay::Mcp => {
            let mut lines: Vec<Line<'static>> = Vec::new();
            lines.push(Line::from(Span::styled(
                "MCP Servers",
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            )));
            if state.mcp_statuses.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  None configured. Add `[mcp.<name>]` to ~/.config/entropy/config.toml or .entropy/config.toml.",
                    Style::default().fg(MUTED),
                )));
            } else {
                for st in &state.mcp_statuses {
                    let (mark, col) = if st.connected { ("●", OK) } else { ("✖", ERR) };
                    let detail = if st.connected {
                        format!("{} tool(s): {}", st.tools.len(), st.tools.join(", "))
                    } else {
                        st.error.clone().unwrap_or_else(|| "disconnected".into())
                    };
                    lines.push(Line::from(vec![
                        Span::styled(format!("  {mark} "), Style::default().fg(col)),
                        Span::styled(st.name.clone(), Style::default().add_modifier(Modifier::BOLD)),
                        Span::styled(format!(" ({}) — {detail}", st.command), Style::default().fg(MUTED)),
                    ]));
                }
            }
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                "Custom Tools ([[tools]])",
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            )));
            if state.config.tools.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  None configured. Add `[[tools]]` entries to config.toml.",
                    Style::default().fg(MUTED),
                )));
            } else {
                for t in &state.config.tools {
                    lines.push(Line::from(vec![
                        Span::styled(format!("  ⚙ {}", t.name), Style::default().fg(WARN)),
                        Span::styled(format!(" — {}", t.description), Style::default().fg(MUTED)),
                    ]));
                }
            }
            let block = Block::default()
                .title(Span::styled(" MCP & Custom Tools ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" Esc or Enter to close ", Style::default().fg(MUTED)))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(BORDER_FOCUS))
                .style(Style::default().bg(BOT_BG));
            frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
        }
        Overlay::Shortcuts { scroll } => {
            draw_shortcuts_overlay(frame, popup, *scroll);
        }
        Overlay::Help => {
            let lines = vec![
                Line::from(Span::styled("Backend & Modes", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD))),
                Line::from("  /provider [name]     Switch local server, cloud API preset, or profile"),
                Line::from("  /model [id]          Pick or filter active model"),
                Line::from("  /connect [tgt] [key] Auto-detect local servers or connect to preset/URL"),
                Line::from("  /plan · /build       Toggle read-only Plan mode vs Build mode"),
                Line::from("  /sandbox [mode]      OS shell sandbox: workspace | workspace-net | off"),
                Line::from("  /approvals <mode>    Approval policy: commands | everything | never"),
                Line::from("  /config [save|project|show]  Save global defaults or pin .entropy/config.toml"),
                Line::default(),
                Line::from(Span::styled("Sessions, History & Context", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD))),
                Line::from("  /sessions            Browse & filter hierarchical session tree"),
                Line::from("  /new · /fork         Start a fresh session or branch current chat"),
                Line::from("  /undo · /rewind      Revert last turn's file edits · rewind/fork any turn"),
                Line::from("  /context · /compact  Inspect token budget · compact earlier turns"),
                Line::from("  /agents              Inspect, navigate, or cancel sub-agents"),
                Line::default(),
                Line::from(Span::styled("Git, Tools & Utilities", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD))),
                Line::from("  /diff [args] · /git  Colored working-tree diff · status & open PR"),
                Line::from("  /commit [msg]        Stage all & commit (AI-drafts message if omitted)"),
                Line::from("  /push · /pr [--draft] Push branch · open/view GitHub PR"),
                Line::from("  /check [cmd|off]     Run post-edit checker (e.g. cargo check)"),
                Line::from("  /copy · /attach      Copy last response · attach image (/detach)"),
                Line::from("  /think [level]       Set reasoning budget: auto | off | low | medium | high"),
                Line::from("  /tools · /thinking   Toggle expanded tool output · reasoning blocks"),
                Line::from("  /mcp · /skills       Inspect MCP/custom tools · browse SKILL.md skills"),
                Line::from("  /keys · /quit        Open keyboard shortcuts viewer · exit Entropy"),
            ];
            let block = Block::default()
                .title(Span::styled(" Slash Commands ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)))
                .title_bottom(Span::styled(" ? keyboard shortcuts · Esc close ", Style::default().fg(MUTED)))
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(BORDER_FOCUS))
                .style(Style::default().bg(BOT_BG));
            frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
        }
    }
}

fn draw_shortcuts_overlay(frame: &mut Frame, popup: Rect, scroll: usize) {
    let block = Block::default()
        .title(Span::styled(
            " Keyboard Shortcuts ",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " ↑↓ scroll · /help commands · Esc or ? close ",
            Style::default().fg(MUTED),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(BORDER_FOCUS))
        .style(Style::default().bg(BOT_BG));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let subagents_desc = format!("Inspect, cycle ({ALT_ARROWS_COMPACT}), or cancel sub-agents");
    let sections: &[(&str, &[(&str, &str)])] = &[
        (
            "Frequent & Modes",
            &[
                ("Shift+Tab", "Toggle Plan (read-only) ↔ Build mode"),
                (ALT_P_LABEL, "Switch local server, cloud API provider, or profile"),
                (ALT_M_LABEL, "Filter & switch active model"),
                ("Ctrl+S", "Open hierarchical sessions tree"),
                ("? / F1", "Open this keyboard shortcuts viewer (when input empty / anytime)"),
                ("Ctrl+Q", "Quit Entropy (or double-tap Ctrl+C)"),
            ],
        ),
        (
            "During a Turn",
            &[
                ("Enter", "Send prompt · mid-turn steer while busy · queue while connecting"),
                (ALT_ENTER_LABEL, "Queue follow-up message (runs after current turn completes)"),
                ("Esc / Ctrl+C", "Stop running turn (or cancel queued prompt & restore draft)"),
                ("y / n / a", "Allow · deny · auto-allow session on tool approval prompt"),
                ("Ctrl+A", subagents_desc.as_str()),
            ],
        ),
        (
            "Transcript & History",
            &[
                ("Esc × 2", "Rewind or fork from any prior user turn (restores checkpoints)"),
                ("Ctrl+T", "Collapse / expand model reasoning blocks"),
                ("Ctrl+E", "Toggle compact vs. full tool output (when composer empty)"),
                ("Ctrl+O", "Copy last assistant response to clipboard (OSC 52 + OS)"),
                (ALT_R_LABEL, "Toggle borderless raw native scrollback for text selection"),
                ("PgUp / PgDn", "Scroll transcript (also Ctrl+U / Ctrl+D / mouse wheel / End)"),
            ],
        ),
        (
            "Composer & Quick Prefixes",
            &[
                ("Shift+Enter", "Insert newline (Up/Down moves across lines, then history)"),
                (ALT_ARROWS_LABEL, "Jump backward / forward by word"),
                ("Ctrl+W / Ctrl+K", "Delete previous word · kill to end of line"),
                ("Ctrl+G", "Edit current draft in external $VISUAL / $EDITOR"),
                ("/ · @ · !", "Slash command autocomplete · @file fuzzy attach · !local shell"),
            ],
        ),
    ];

    let mut lines: Vec<Line<'static>> = Vec::new();
    for (idx, (heading, entries)) in sections.iter().enumerate() {
        if idx > 0 {
            lines.push(Line::default());
        }
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                (*heading).to_string(),
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            ),
        ]));
        for &(keys, desc) in *entries {
            let key_chip = format!(" {keys:<15} ");
            lines.push(Line::from(vec![
                Span::raw("  "),
                Span::styled(
                    key_chip,
                    Style::default()
                        .fg(ACCENT_ALT)
                        .bg(KEY_BG)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw("  "),
                Span::styled((*desc).to_string(), Style::default().fg(BOT_FG)),
            ]));
        }
    }

    let max_scroll = lines.len().saturating_sub(inner.height as usize);
    let scroll_top = scroll.min(max_scroll);
    frame.render_widget(
        Paragraph::new(lines)
            .scroll((scroll_top.min(u16::MAX as usize) as u16, 0))
            .wrap(Wrap { trim: false }),
        inner,
    );
    if max_scroll > 0 && inner.width > 2 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(BORDER_SUBTLE));
        frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
    }
}

fn draw_filter_bar(frame: &mut Frame, area: Rect, filter: &str, total: usize, shown: usize) {
    let spans = if filter.is_empty() {
        vec![
            Span::styled(" ⌕ ", Style::default().fg(ACCENT)),
            Span::styled(
                format!("Type to filter ({total})…"),
                Style::default().fg(MUTED),
            ),
        ]
    } else {
        vec![
            Span::styled(" ⌕ ", Style::default().fg(ACCENT)),
            Span::styled(
                filter.to_string(),
                Style::default().fg(USER_FG).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  ({shown}/{total})"),
                Style::default().fg(MUTED),
            ),
        ]
    };
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_agents_list_overlay(frame: &mut Frame, popup: Rect, state: &AppState, selected: usize) {
    let block = Block::default()
        .title(" Sub-agents (Enter inspect · x cancel running · Esc close) ")
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACCENT));

    if state.subagent_order.is_empty() {
        frame.render_widget(
            Paragraph::new("No sub-agents have run in this session yet.\nWhen Entropy delegates read-only research, sub-agents appear here.")
                .style(Style::default().fg(MUTED))
                .wrap(Wrap { trim: false })
                .block(block),
            popup,
        );
        return;
    }

    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let inner_w = popup.width.saturating_sub(4) as usize;
    let items: Vec<ListItem> = state
        .subagent_order
        .iter()
        .filter_map(|id| state.active_subagents.get(id))
        .map(|sub| {
            let (icon, col) = if sub.is_running() {
                (spin, ACCENT)
            } else if sub.status == "done" {
                ("✓", OK)
            } else if sub.status == "cancelled" {
                ("⊘", WARN)
            } else {
                ("✗", ERR)
            };
            let steps_str = format!("{} step{}", sub.steps.len(), if sub.steps.len() == 1 { "" } else { "s" });
            let elapsed = sub.elapsed_display();
            let tok_str = if sub.tokens > 0 {
                format!("{} tok", fmt_tokens(sub.tokens))
            } else {
                "—".into()
            };
            let meta_right = format!(
                "  {} · {} · {} · {}",
                truncate_inline(&sub.model, 22),
                steps_str,
                elapsed,
                tok_str
            );
            let title_budget = inner_w.saturating_sub(meta_right.width() + sub.role.width() + 8);
            let line = Line::from(vec![
                Span::styled(format!("{icon} "), Style::default().fg(col).add_modifier(Modifier::BOLD)),
                Span::styled(format!("[{}] ", sub.role), Style::default().fg(ACCENT_ALT)),
                Span::styled(
                    truncate_inline(&sub.title, title_budget.max(12)),
                    Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD),
                ),
                Span::styled(meta_right, Style::default().fg(MUTED)),
            ]);
            ListItem::new(line)
        })
        .collect();

    let list = List::new(items)
        .block(block)
        .highlight_style(Style::default().bg(USER_BG).add_modifier(Modifier::BOLD));
    let mut list_state = ListState::default();
    list_state.select(Some(selected.min(state.subagent_order.len().saturating_sub(1))));
    frame.render_stateful_widget(list, popup, &mut list_state);
}

fn draw_agent_detail_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    view: &AgentDetailView,
) {
    let total = state.subagent_order.len();
    if total == 0 {
        return;
    }
    let idx = view.index.min(total - 1);
    let sub_id = &state.subagent_order[idx];
    let Some(sub) = state.active_subagents.get(sub_id) else {
        return;
    };

    let parent_label = truncate_inline(&state.chat.title, 28);
    let sub_label = truncate_inline(&format!("[{}] {}", sub.role, sub.title), 36);
    let sibling_tag = if total > 1 {
        format!(" ({}/{total})", idx + 1)
    } else {
        String::new()
    };
    let cancel_hint = if sub.is_running() { " · x cancel" } else { "" };
    let title = format!(
        " {parent_label} › {sub_label}{sibling_tag} · Enter/e expand · a all · {ALT_ARROWS_COMPACT} siblings{cancel_hint} · Esc back "
    );

    let block = Block::default()
        .title(truncate_display(&title, popup.width.saturating_sub(2) as usize))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if sub.is_running() { ACCENT } else { OK }));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let width = inner.width.saturating_sub(2).max(16) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    // Breadcrumb & telemetry strip.
    let status_color = if sub.is_running() {
        ACCENT
    } else if sub.status == "done" {
        OK
    } else if sub.status == "cancelled" {
        WARN
    } else {
        ERR
    };
    lines.push(Line::from(vec![
        Span::styled("Parent ", Style::default().fg(MUTED)),
        Span::styled(parent_label, Style::default().fg(BOT_FG)),
        Span::styled(" › ", Style::default().fg(ACCENT)),
        Span::styled(
            format!("Sub-agent [{}] {}", sub.role, sub.title),
            Style::default().fg(ACCENT_ALT).add_modifier(Modifier::BOLD),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("Status: ", Style::default().fg(MUTED)),
        Span::styled(sub.status.clone(), Style::default().fg(status_color).add_modifier(Modifier::BOLD)),
        Span::styled(" · Model: ", Style::default().fg(MUTED)),
        Span::styled(sub.model.clone(), Style::default().fg(BOT_FG)),
        Span::styled(" · Steps: ", Style::default().fg(MUTED)),
        Span::styled(sub.steps.len().to_string(), Style::default().fg(BOT_FG)),
        Span::styled(" · Elapsed: ", Style::default().fg(MUTED)),
        Span::styled(sub.elapsed_display(), Style::default().fg(BOT_FG)),
        Span::styled(" · Tokens: ", Style::default().fg(MUTED)),
        Span::styled(
            if sub.tokens > 0 { fmt_tokens(sub.tokens) } else { "—".into() },
            Style::default().fg(BOT_FG),
        ),
    ]));
    lines.push(Line::from(Span::styled(
        "─".repeat(width),
        Style::default().fg(BORDER_SUBTLE),
    )));

    // Prompt section.
    if !sub.prompt.is_empty() {
        lines.push(Line::from(Span::styled(
            "Task Prompt",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        )));
        for l in wrap_plain(&sub.prompt, width) {
            lines.push(Line::from(Span::styled(l, Style::default().fg(USER_FG))));
        }
        lines.push(Line::default());
    }

    // Tool steps with expandable outputs.
    if !sub.steps.is_empty() {
        lines.push(Line::from(Span::styled(
            format!(
                "Steps ({}) — Tab/n/p focus · Enter/e toggle output · a toggle all",
                sub.steps.len()
            ),
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        )));
        for (s_idx, step) in sub.steps.iter().enumerate() {
            let focused = s_idx == view.focused_step.min(sub.steps.len().saturating_sub(1));
            let expanded = view.expand_all || view.expanded_steps.contains(&s_idx);
            let (mark, col) = match step.status.as_str() {
                "done" => ("✓", OK),
                "failed" => ("✗", ERR),
                _ => (SPINNER[(state.tick as usize) % SPINNER.len()], ACCENT),
            };
            let arrow = if expanded { "▾" } else { "▸" };
            let row_bg = if focused { USER_BG } else { Color::Reset };
            let out_lines: Vec<&str> = step.output.lines().collect();
            let count_hint = if step.output.is_empty() {
                String::new()
            } else {
                format!(" ({} lines)", out_lines.len())
            };
            lines.push(Line::from(vec![
                Span::styled(format!("{arrow} "), Style::default().fg(ACCENT).bg(row_bg)),
                Span::styled(format!("#{:<2} ", s_idx + 1), Style::default().fg(MUTED).bg(row_bg)),
                Span::styled(format!("{mark} "), Style::default().fg(col).bg(row_bg)),
                Span::styled(
                    truncate_display(&step.label(), width.saturating_sub(24)),
                    Style::default()
                        .fg(if focused { USER_FG } else { BOT_FG })
                        .bg(row_bg)
                        .add_modifier(if focused { Modifier::BOLD } else { Modifier::empty() }),
                ),
                Span::styled(count_hint, Style::default().fg(MUTED).bg(row_bg)),
            ]));

            if !step.output.is_empty() {
                let clean = sanitize_terminal_multiline(step.output.trim_end());
                let all: Vec<&str> = clean.lines().collect();
                if expanded {
                    for line in all.iter().take(200) {
                        lines.push(Line::from(Span::styled(
                            format!("    {}", truncate_display(line, width.saturating_sub(4))),
                            Style::default().fg(MUTED),
                        )));
                    }
                    if all.len() > 200 {
                        lines.push(Line::from(Span::styled(
                            format!("    … ({} more lines)", all.len() - 200),
                            Style::default().fg(MUTED),
                        )));
                    }
                } else if let Some(first) = all.first() {
                    lines.push(Line::from(Span::styled(
                        format!("    {}", truncate_display(first, width.saturating_sub(4))),
                        Style::default().fg(BORDER_SUBTLE),
                    )));
                }
            }
        }
        lines.push(Line::default());
    }

    // Live output or final synthesis summary.
    if let Some(live) = &sub.live_text
        && !live.trim().is_empty()
    {
        lines.push(Line::from(Span::styled(
            "Streaming Output",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        )));
        for l in wrap_plain(live, width) {
            lines.push(Line::from(Span::styled(l, Style::default().fg(BOT_FG))));
        }
        lines.push(Line::default());
    }
    if let Some(result) = &sub.result
        && !result.trim().is_empty()
    {
        lines.push(Line::from(Span::styled(
            "Final Summary",
            Style::default().fg(OK).add_modifier(Modifier::BOLD),
        )));
        for row in render_markdown_rows(result, width) {
            lines.push(Line::from(row));
        }
    }

    let max_scroll = lines.len().saturating_sub(inner.height as usize);
    let scroll_top = view.scroll.min(max_scroll);
    frame.render_widget(
        Paragraph::new(lines).scroll((scroll_top.min(u16::MAX as usize) as u16, 0)),
        inner,
    );
    if max_scroll > 0 && inner.width > 2 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(BORDER_SUBTLE));
        frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
    }
}

fn draw_diff_overlay(
    frame: &mut Frame,
    popup: Rect,
    title: &str,
    diff_lines: &[String],
    scroll: usize,
) {
    let block = Block::default()
        .title(format!(" {title} (↑↓/j/k/PgUp/PgDn scroll · g/G top/bottom · Esc close) "))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACCENT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let width = inner.width.saturating_sub(2).max(16) as usize;
    let rendered: Vec<Line<'static>> = diff_lines
        .iter()
        .map(|raw| {
            let line = truncate_display(raw, width);
            let style = if line.starts_with("diff --git") {
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
            } else if line.starts_with("+++") || line.starts_with("---") {
                Style::default().fg(ACCENT_ALT)
            } else if line.starts_with("@@") {
                Style::default().fg(ACCENT)
            } else if line.starts_with('+') {
                Style::default().fg(OK).bg(DIFF_ADD_BG)
            } else if line.starts_with('-') {
                Style::default().fg(ERR).bg(DIFF_DEL_BG)
            } else {
                Style::default().fg(BOT_FG)
            };
            Line::from(Span::styled(line, style))
        })
        .collect();

    let max_scroll = rendered.len().saturating_sub(inner.height as usize);
    let scroll_top = scroll.min(max_scroll);
    frame.render_widget(
        Paragraph::new(rendered).scroll((scroll_top.min(u16::MAX as usize) as u16, 0)),
        inner,
    );
    if max_scroll > 0 && inner.width > 2 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(BORDER_SUBTLE));
        frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, area: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

fn summarize_tool_args(name: &str, raw_args: &str) -> String {
    let args: Value = serde_json::from_str(raw_args).unwrap_or_default();
    match name {
        "read" => {
            let path = args["path"].as_str().unwrap_or("");
            match (args["start_line"].as_u64(), args["end_line"].as_u64()) {
                (Some(s), Some(e)) => format!("{path}:{s}-{e}"),
                (Some(s), None) => format!("{path}:{s}+"),
                _ => path.to_string(),
            }
        }
        "write" | "edit" => args["path"].as_str().unwrap_or("").to_string(),
        "glob" => args["pattern"].as_str().unwrap_or("").to_string(),
        "grep" => {
            let pat = args["pattern"].as_str().unwrap_or("");
            if let Some(p) = args["path"].as_str().filter(|s| !s.is_empty()) {
                format!("/{pat}/ in {p}")
            } else {
                format!("/{pat}/")
            }
        }
        "bash" => truncate_inline(args["command"].as_str().unwrap_or(""), 90),
        "subagent" => {
            let role = args["role"].as_str().unwrap_or("Explore");
            let desc = args["description"].as_str().unwrap_or("");
            format!("[{role}] {desc}")
        }
        _ => truncate_inline(raw_args, 80),
    }
}

fn extract_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                    && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn extract_image_names(content: &Value) -> Vec<String> {
    let Some(parts) = content.as_array() else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        if matches!(
            part.get("type").and_then(Value::as_str),
            Some("image_url" | "input_image" | "image")
        ) {
            let name = part
                .get("entropy_image_name")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("image-{}", idx + 1));
            names.push(name);
        }
    }
    names
}

fn fmt_tokens(n: u64) -> String {
    if n >= 1_000 {
        format!("{:.1}k", (n as f64) / 1_000.0)
    } else {
        n.to_string()
    }
}

fn fmt_relative_age(now_secs: u64, ts_secs: u64) -> String {
    let diff = now_secs.saturating_sub(ts_secs);
    if diff < 60 {
        "now".into()
    } else if diff < 3_600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86_400 {
        format!("{}h ago", diff / 3_600)
    } else {
        format!("{}d ago", diff / 86_400)
    }
}

/// Strips ANSI escape sequences, expands tabs to spaces, and removes control chars on one line
/// so `ratatui`'s cell buffer never desynchronizes from the terminal emulator during scrolling.
fn sanitize_terminal_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\x1b' => {
                // Skip CSI (`ESC [ ... <final>`) or OSC (`ESC ] ... BEL/ST`) or single escape byte.
                match chars.peek().copied() {
                    Some('[') => {
                        chars.next();
                        for c in chars.by_ref() {
                            if ('@'..='~').contains(&c) {
                                break;
                            }
                        }
                    }
                    Some(']') => {
                        chars.next();
                        while let Some(c) = chars.next() {
                            if c == '\x07' {
                                break;
                            }
                            if c == '\x1b' && chars.peek() == Some(&'\\') {
                                chars.next();
                                break;
                            }
                        }
                    }
                    Some(_) => {
                        chars.next();
                    }
                    None => {}
                }
            }
            '\t' => out.push_str("  "),
            '\r' | '\n' => {}
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Sanitizes multi-line text while preserving `\n` line breaks.
fn sanitize_terminal_multiline(s: &str) -> String {
    s.split('\n')
        .map(sanitize_terminal_text)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Truncates `s` to fit within `max_width` terminal display columns.
fn truncate_display(s: &str, max_width: usize) -> String {
    let clean = sanitize_terminal_text(s);
    if max_width == 0 {
        return String::new();
    }
    if clean.width() <= max_width {
        return clean;
    }
    let limit = max_width.saturating_sub(1);
    let mut out = String::new();
    let mut used = 0usize;
    for ch in clean.chars() {
        let w = ch.width().unwrap_or(0);
        if used + w > limit {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

/// Display-width-aware word wrapper so rounded bubbles never overflow or misalign.
fn wrap_plain(text: &str, max_width: usize) -> Vec<String> {
    let clean = sanitize_terminal_multiline(text);
    let max_w = max_width.max(8);
    let mut lines = Vec::new();
    for para in clean.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_w = 0usize;
        for word in para.split_inclusive(char::is_whitespace) {
            let word_w = word.width();
            if !current.is_empty() && current_w + word_w > max_w {
                lines.push(current.trim_end().to_string());
                current.clear();
                current_w = 0;
            }
            if word.trim_end().width() > max_w {
                // Hard-wrap very long unbroken tokens (URLs, paths, hashes).
                for ch in word.chars() {
                    let cw = ch.width().unwrap_or(0);
                    if current_w + cw > max_w && !current.is_empty() {
                        lines.push(current.trim_end().to_string());
                        current.clear();
                        current_w = 0;
                    }
                    current.push(ch);
                    current_w += cw;
                }
            } else {
                current.push_str(word);
                current_w += word_w;
            }
        }
        if !current.is_empty() {
            lines.push(current.trim_end().to_string());
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connect::Connection;
    use crate::state::{ActiveSubagent, PendingApproval, WorkspaceCapabilities};
    use entropy::{ApprovalPolicy, Chat, ChatStore, ModelInfo};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use serde_json::json;

    #[test]
    fn renders_chat_window_bubbles_with_user_right_and_entropy_left() {
        let root = std::env::temp_dir().join(format!("entropy-tui-ui-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        let store = ChatStore::at(root.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({ "role": "user", "content": "Fix the greeting in src/lib.rs" }));
        chat.messages.push(json!({
            "role": "assistant",
            "reasoning": "Let me inspect and update the file.",
            "content": "Updating `src/lib.rs` now.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": { "name": "edit", "arguments": "{\"path\":\"src/lib.rs\"}" }
            }]
        }));
        chat.messages.push(json!({
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,1 +1,1 @@\n-old\n+new"
        }));

        let conn = Connection {
            base_url: "http://127.0.0.1:8787/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: vec![ModelInfo {
                id: "qwen3-coder".into(),
                context_window: Some(65_536),
            }],
            source_label: "Agent Superviser".into(),
            profile: None,
            provider: Some("superviser".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Auto,
            api_key_env: None,
            reachable: true,
            connecting: false,
            startup_warning: None,
        };
        let mut state = AppState::new(
            root.clone(),
            store,
            conn,
            entropy::EntropyConfig::default(),
            ApprovalPolicy::Commands,
            WorkspaceCapabilities {
                edits: true,
                bash: true,
                subagents: true,
            },
            chat,
        );
        state.git = Some(entropy::GitSummary {
            branch: "main".into(),
            detached: false,
            upstream: Some("origin/main".into()),
            dirty: 2,
            ahead: 0,
            behind: 0,
        });
        state.usage_used = 12_400;
        state.pending_approval = Some(PendingApproval {
            chat: state.chat.id.clone(),
            call: "call_2".into(),
            name: "bash".into(),
            arguments: r#"{"command":"cargo test"}"#.into(),
        });
        state.subagent_order.push("sub_1".into());
        state.active_subagents.insert(
            "sub_1".into(),
            ActiveSubagent {
                id: "sub_1".into(),
                child_chat_id: None,
                role: "Explore".into(),
                title: "Find tests".into(),
                prompt: "Locate all test modules".into(),
                model: "qwen3-coder".into(),
                status: "running".into(),
                started_at: None,
                elapsed_ms: 1_200,
                tokens: 1_500,
                steps: vec![crate::state::SubagentStep {
                    step_id: "s1".into(),
                    verb: "Search".into(),
                    subject: "tests/".into(),
                    status: "done".into(),
                    output: "tests/basic.rs".into(),
                }],
                live_text: None,
                result: None,
            },
        );

        let backend = TestBackend::new(100, 38);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| draw(f, &state)).unwrap();

        let buf = terminal.backend().buffer().clone();
        let rows: Vec<String> = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect();
        let screen = rows.join("\n");

        assert!(screen.contains("ENTROPY"), "header missing brand:\n{screen}");
        assert!(screen.contains("qwen3-coder"), "header missing model:\n{screen}");
        assert!(screen.contains("Tool Approval Required"), "approval bar missing:\n{screen}");
        assert!(screen.contains("cargo test"), "approval command missing:\n{screen}");
        assert!(screen.contains("1 agent") && screen.contains("Ctrl+A /agents"), "compact subagent pill missing:\n{screen}");

        // Verify footer telemetry chip renders cleanly when idle on a wide terminal.
        state.busy = false;
        state.pending_approval = None;
        let metrics = entropy::TurnMetrics {
            steps: 2,
            tool_calls: 1,
            elapsed_ms: 3_800,
            llm_ms: 3_100,
            tool_ms: 700,
            prompt_tokens: 8_000,
            completion_tokens: 200,
            cached_tokens: 6_000,
            cache_write_tokens: 0,
            estimated_cost_usd: Some(0.015),
        };
        state.session_metrics.accumulate(&metrics);
        state.last_turn_metrics = Some(metrics);
        // Verify compact footer telemetry chip on 100-col terminal and full breakdown on 140-col.
        terminal.draw(|f| draw(f, &state)).unwrap();
        let foot_buf = terminal.backend().buffer().clone();
        let foot_screen: String = (0..foot_buf.area.height)
            .map(|y| (0..foot_buf.area.width).map(|x| foot_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            foot_screen.contains("3.8s · $0.015"),
            "100-col footer missing compact latency/cost chip:\n{foot_screen}"
        );
        let mut wide_terminal = Terminal::new(TestBackend::new(140, 32)).unwrap();
        wide_terminal.draw(|f| draw(f, &state)).unwrap();
        let wide_buf = wide_terminal.backend().buffer().clone();
        let wide_screen: String = (0..wide_buf.area.height)
            .map(|y| (0..wide_buf.area.width).map(|x| wide_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            wide_screen.contains("3.8s (llm 3.1s · tools 700ms) · $0.015"),
            "140-col footer missing full latency/cost chip:\n{wide_screen}"
        );
        state.busy = true;

        // Render Plan mode badge, queued prompt strip, and /provider overlay.
        state.toggle_plan_mode();
        state.queued_prompt = Some(crate::state::QueuedPrompt {
            text: "Explain Cargo.toml".into(),
            images: Vec::new(),
        });
        state.open_providers_overlay();
        terminal.draw(|f| draw(f, &state)).unwrap();
        let prov_buf = terminal.backend().buffer().clone();
        let prov_screen: String = (0..prov_buf.area.height)
            .map(|y| (0..prov_buf.area.width).map(|x| prov_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(prov_screen.contains("PLAN"), "header missing PLAN badge:\n{prov_screen}");
        assert!(prov_screen.contains("Queued") && prov_screen.contains("Explain Cargo.toml"), "queued prompt strip missing:\n{prov_screen}");
        assert!(prov_screen.contains("Providers & Profiles") && prov_screen.contains("OpenRouter"), "provider overlay missing:\n{prov_screen}");
        state.overlay = None;
        state.queued_prompt = None;
        state.toggle_plan_mode();

        // Render /agents overlay list view and detail view with breadcrumb.
        state.overlay = Some(Overlay::Agents { selected: 0, detail: None });
        terminal.draw(|f| draw(f, &state)).unwrap();
        let agents_buf = terminal.backend().buffer().clone();
        let agents_screen: String = (0..agents_buf.area.height)
            .map(|y| (0..agents_buf.area.width).map(|x| agents_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(agents_screen.contains("Find tests") && agents_screen.contains("1.5k tok"), "agents list missing:\n{agents_screen}");

        state.overlay = Some(Overlay::Agents {
            selected: 0,
            detail: Some(AgentDetailView {
                index: 0,
                scroll: 0,
                expanded_steps: std::collections::HashSet::from([0]),
                focused_step: 0,
                expand_all: false,
            }),
        });
        terminal.draw(|f| draw(f, &state)).unwrap();
        let detail_buf = terminal.backend().buffer().clone();
        let detail_screen: String = (0..detail_buf.area.height)
            .map(|y| (0..detail_buf.area.width).map(|x| detail_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(detail_screen.contains("›") && detail_screen.contains("tests/basic.rs"), "agent detail missing breadcrumb/step output:\n{detail_screen}");
        state.overlay = None;

        // User bubble must be right-aligned; Entropy bubble must be left-aligned.
        let user_row = rows
            .iter()
            .find(|r| r.contains("Fix the greeting"))
            .expect("user bubble row missing");
        let user_col = user_row.find("Fix the greeting").unwrap();
        assert!(
            user_col > 40,
            "expected user message on right side, got col {user_col}:\n{user_row}"
        );

        let bot_row = rows
            .iter()
            .find(|r| r.contains("Updating"))
            .expect("entropy bubble row missing");
        let bot_col = bot_row.find("Updating").unwrap();
        assert!(
            bot_col < 10,
            "expected entropy message on left side, got col {bot_col}:\n{bot_row}"
        );

        // Verify offline header state renders "(offline)".
        state.connection.reachable = false;
        state.overlay = None;
        terminal.draw(|f| draw(f, &state)).unwrap();
        let offline_header: String = (0..terminal.backend().buffer().area.width)
            .map(|x| terminal.backend().buffer()[(x, 0)].symbol())
            .collect();
        assert!(
            offline_header.contains("(offline)"),
            "header missing offline tag: {offline_header}"
        );

        // Verify slash-command autosuggest popup renders above the composer when typing `/co`.
        state.pending_approval = None;
        state.composer.clear();
        state.composer.insert_str("/co");
        state.on_composer_edited();
        terminal.draw(|f| draw(f, &state)).unwrap();
        let popup_buf = terminal.backend().buffer().clone();
        let popup_screen: String = (0..popup_buf.area.height)
            .map(|y| {
                (0..popup_buf.area.width)
                    .map(|x| popup_buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(popup_screen.contains("Commands"), "slash popup missing:\n{popup_screen}");
        assert!(popup_screen.contains("/connect"), "slash popup missing /connect:\n{popup_screen}");
        assert!(popup_screen.contains("/compact"), "slash popup missing /compact:\n{popup_screen}");
        state.composer.clear();

        // Also render the Keyboard Shortcuts viewer, Help overlay, and narrow terminal cleanly without panics.
        state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
        terminal.draw(|f| draw(f, &state)).unwrap();
        let keys_buf = terminal.backend().buffer().clone();
        let keys_screen: String = (0..keys_buf.area.height)
            .map(|y| (0..keys_buf.area.width).map(|x| keys_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            keys_screen.contains("Keyboard Shortcuts") && keys_screen.contains("Frequent & Modes"),
            "shortcuts overlay missing:\n{keys_screen}"
        );

        state.overlay = Some(Overlay::Help);
        terminal.draw(|f| draw(f, &state)).unwrap();

        let narrow_backend = TestBackend::new(48, 22);
        let mut narrow_term = Terminal::new(narrow_backend).unwrap();
        state.overlay = None;
        narrow_term.draw(|f| draw(f, &state)).unwrap();

        // Scroll clamping: scrolling up past max_scroll must clamp rather than overshoot.
        let max = state.max_scroll.get();
        state.scroll_up(9_999);
        assert_eq!(state.scroll_from_bottom, max);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sanitizes_tabs_and_ansi_escapes_before_rendering() {
        assert_eq!(
            sanitize_terminal_text("     1\t\x1b[32m[workspace]\x1b[0m\r"),
            "     1  [workspace]"
        );
        assert_eq!(
            sanitize_terminal_text("\x1b]0;title\x07hello\t\x00world"),
            "hello  world"
        );
    }
}
