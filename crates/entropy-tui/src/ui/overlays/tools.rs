//! Tools manager, tool payload inspector, and web-tools confirmation overlays.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, List, ListItem, ListState, Paragraph};
use unicode_width::UnicodeWidthStr;

use crate::state::{AppState, truncate_inline};
use super::{list_highlight_style, render_scrollable_modal_lines, surface_style};
use super::super::{
    c_accent, c_accent_alt, c_border_focus, c_border_subtle, c_err, c_muted, c_ok, c_sel_bg,
    c_surface_fg, c_user_fg, c_warn,
};
use super::super::format::{sanitize_terminal_text, truncate_display, wrap_plain};

pub(super) fn draw_tools_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    draft: entropy::ToolSet,
    selected: usize,
) {
    use entropy::{ToolCategory, ToolId, ToolPreset};

    let edit_mode = state.config.edit_mode.unwrap_or_default();
    let lsp_available = state.lsp_manager.is_some();
    let est_tokens = draft.estimated_schema_tokens(edit_mode, lsp_available);
    let enabled_count = draft.enabled_count();
    let total_count = ToolId::ALL.len();
    let preset_label = draft.preset_label();
    let active_model = (!state.connection.model.trim().is_empty())
        .then_some(state.connection.model.trim());
    let active_profile = state
        .connection
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let has_profile_save = active_profile
        .is_some_and(|p| state.config.profiles.contains_key(p));

    let title = format!(
        " Tools & Presets — {preset_label} ({enabled_count}/{total_count} · ~{est_tokens} tok) "
    );
    let bottom_hint = if popup.width >= 112 {
        if has_profile_save {
            " Space toggle · i inspect · 1-6/Tab preset · Enter apply · m model · p profile · s global · Esc "
        } else {
            " Space toggle · i inspect · 1-6/Tab preset · Enter apply · m save model · s save global · Esc "
        }
    } else if popup.width >= 80 {
        " Space toggle · i inspect · 1-6 preset · Enter apply · m model · s global · Esc "
    } else {
        " Space · i inspect · 1-6 · Enter · m/s · Esc "
    };

    let block = Block::default()
        .title(Span::styled(
            title,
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
        .constraints([Constraint::Length(4), Constraint::Min(1)])
        .split(inner);

    // Header Row 0: Preset bar
    let matched = draft.matching_preset();
    let mut preset_spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    for (idx, preset) in ToolPreset::ALL.iter().enumerate() {
        if idx > 0 {
            preset_spans.push(Span::raw(" "));
        }
        let is_active = matched == Some(*preset);
        let style = if is_active {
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
        preset_spans.push(Span::styled(
            format!(" [{}] {} ", idx + 1, preset.label()),
            style,
        ));
    }
    if matched.is_none() {
        preset_spans.push(Span::raw(" "));
        preset_spans.push(Span::styled(
            " Custom ",
            Style::default()
                .fg(c_accent_alt())
                .add_modifier(Modifier::BOLD),
        ));
    }

    // Header Row 1: Preset description + saved scope badge
    let desc_text = matched
        .map(ToolPreset::description)
        .unwrap_or("Custom tool selection (press 1-6 or Tab to jump to a preset)");
    let mut desc_spans: Vec<Span<'static>> = vec![
        Span::raw("  "),
        Span::styled(desc_text, Style::default().fg(c_surface_fg())),
    ];
    if let Some(m) = active_model {
        let has_saved = state
            .config
            .lookup_model_toolset(m)
            .is_some_and(|t| !t.is_empty());
        let suffix = if has_saved {
            format!("  · model `{}` (saved)", sanitize_terminal_text(m))
        } else {
            format!("  · model `{}`", sanitize_terminal_text(m))
        };
        desc_spans.push(Span::styled(
            suffix,
            Style::default().fg(if has_saved { c_ok() } else { c_muted() }),
        ));
    }

    // Header Row 2: Pending delta / KV-cache note
    let current_ts = state.effective_toolset();
    let changed = draft != current_ts;
    let status_line = if changed {
        let note = if state.chat.messages.is_empty() {
            "  Pending changes — press Enter to apply for this session, or m/s to save."
        } else {
            "  Pending changes — press Enter to apply (changing tools resets prompt/KV cache on next turn)."
        };
        Line::from(Span::styled(note, Style::default().fg(c_warn())))
    } else if state.plan_mode {
        Line::from(Span::styled(
            "  Plan mode active: edit/bash and side-effecting tools stay listed but are refused until Build mode.",
            Style::default().fg(c_muted()),
        ))
    } else {
        Line::from(Span::styled(
            "  Space toggles a tool · i inspects exact model payload · 1-6/Tab switches preset · m/s saves.",
            Style::default().fg(c_muted()),
        ))
    };

    let header_lines = vec![
        Line::from(preset_spans),
        Line::from(desc_spans),
        status_line,
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    // Body: Grouped tool list with non-selectable category headers
    let bash_only = draft.is_bash_only();
    let inner_w = chunks[1].width.saturating_sub(4) as usize;
    let mut items: Vec<ListItem<'static>> = Vec::new();
    let mut tool_row_indices: Vec<usize> = Vec::with_capacity(ToolId::ALL.len());

    for cat in ToolCategory::ALL {
        items.push(ListItem::new(Line::from(Span::styled(
            format!("  {}", cat.label()),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))));
        for id in ToolId::ALL.into_iter().filter(|id| id.category() == cat) {
            tool_row_indices.push(items.len());
            let enabled = draft.is_enabled(id);
            let lock_reason: Option<&'static str> = match id {
                ToolId::Write | ToolId::Edit | ToolId::ApplyPatch
                    if !state.build_capabilities.edits =>
                {
                    Some("locked: --no-edits")
                }
                ToolId::Bash if !state.build_capabilities.bash => Some("locked: --no-bash"),
                ToolId::Subagent | ToolId::Swarm if !state.build_capabilities.subagents => {
                    Some("locked: --no-subagents")
                }
                ToolId::Swarm if !draft.subagent => Some("requires subagent"),
                ToolId::WebFetch | ToolId::WebSearch if !state.sandbox.allows_network() => {
                    Some("offline sandbox")
                }
                ToolId::Lsp if !lsp_available => Some("inactive"),
                ToolId::Mcp if state.config.mcp.is_empty() => Some("none configured"),
                ToolId::Custom if state.config.tools.is_empty() => Some("none configured"),
                _ => None,
            };
            let is_hard_locked = matches!(
                lock_reason,
                Some("locked: --no-edits" | "locked: --no-bash" | "locked: --no-subagents")
            );
            let effective_on = enabled && !is_hard_locked;
            let check = if effective_on { "[x]" } else { "[ ]" };
            let check_col = if is_hard_locked {
                c_muted()
            } else if effective_on {
                c_ok()
            } else {
                c_muted()
            };
            let name_style = if effective_on {
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(c_muted())
            };
            let tok_est = if effective_on && !(id == ToolId::Lsp && !lsp_available) {
                id.estimated_schema_tokens(edit_mode, bash_only)
            } else {
                0
            };
            let tok_label = if tok_est > 0 {
                format!("~{:>3} tok", tok_est)
            } else if matches!(id, ToolId::Mcp | ToolId::Custom) && effective_on {
                "   dyn  ".to_string()
            } else {
                "   0 tok".to_string()
            };
            let tok_col = if tok_est > 0 { c_accent_alt() } else { c_muted() };

            let prefix_len = 2 + 4 + 12 + 9 + 2; // indent + check + name + tok + gaps
            let note_str = lock_reason.map(|r| format!(" ({r})")).unwrap_or_default();
            let avail_desc = inner_w.saturating_sub(prefix_len + note_str.len());
            let desc = truncate_inline(id.summary(), avail_desc);

            let mut spans = vec![
                Span::raw("  "),
                Span::styled(check, Style::default().fg(check_col)),
                Span::raw(" "),
                Span::styled(format!("{:<11}", id.as_str()), name_style),
                Span::raw(" "),
                Span::styled(tok_label, Style::default().fg(tok_col)),
                Span::raw("  "),
                Span::styled(
                    desc,
                    Style::default().fg(if effective_on { c_surface_fg() } else { c_muted() }),
                ),
            ];
            if !note_str.is_empty() {
                spans.push(Span::styled(
                    note_str,
                    Style::default().fg(if is_hard_locked { c_warn() } else { c_muted() }),
                ));
            }
            items.push(ListItem::new(Line::from(spans)));
        }
    }

    let sel_idx = selected.min(ToolId::ALL.len().saturating_sub(1));
    let visual_row = tool_row_indices.get(sel_idx).copied().unwrap_or(1);
    let list = List::new(items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ")
        .scroll_padding(chunks[1].height as usize / 3);
    let mut list_state = ListState::default();
    list_state.select(Some(visual_row));
    frame.render_stateful_widget(list, chunks[1], &mut list_state);
}

pub(super) fn draw_tool_payload_inspector(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    draft: entropy::ToolSet,
    selected: usize,
    view: crate::state::ToolInspectState,
) {
    use entropy::ToolId;

    let idx = selected.min(ToolId::ALL.len().saturating_sub(1));
    let id = ToolId::ALL[idx];
    let info = state.inspect_tool_payload(draft, id);
    let active_fmt_label = if view.show_canonical {
        "canonical (openai)".to_string()
    } else {
        format!("wire: {}", info.wire.label())
    };
    let shown_tokens = if view.show_canonical {
        info.canonical_tokens
    } else {
        info.wire_tokens
    };
    let shown_bytes = if view.show_canonical {
        info.canonical_bytes
    } else {
        info.wire_bytes
    };

    let title = format!(
        " Tool Payload · {} ({}/{}) · {} · ~{} tok ",
        info.id.as_str(),
        idx + 1,
        ToolId::ALL.len(),
        active_fmt_label,
        shown_tokens,
    );
    let bottom_hint = if popup.width >= 104 {
        " ↑↓/PgUp/PgDn scroll · [ ] prev/next · f format (wire/canonical) · Space toggle · c copy JSON · Esc back "
    } else if popup.width >= 74 {
        " ↑↓ scroll · [ ] tool · f wire/canon · Space toggle · c copy · Esc back "
    } else {
        " ↑↓ · [ ] · f fmt · Space · c copy · Esc "
    };

    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(bottom_hint, popup.width.saturating_sub(2) as usize),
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

    let text_width = inner.width.saturating_sub(2).max(20) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    // Status & metadata summary block
    let (status_badge, status_color) = if info.will_send {
        ("[SENT TO MODEL]", c_ok())
    } else if info.enabled_in_draft {
        ("[INACTIVE / BLOCKED]", c_warn())
    } else {
        ("[DISABLED — PREVIEW]", c_muted())
    };
    let mut header_spans = vec![
        Span::styled(
            format!(" {}", id.as_str()),
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            status_badge,
            Style::default()
                .fg(status_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            format!("[{}]", id.category().label()),
            Style::default().fg(c_accent_alt()),
        ),
    ];
    if let Some(delta) = info.swarm_delta_tokens {
        header_spans.push(Span::styled(
            format!("  (+~{delta} tok over base subagent)"),
            Style::default().fg(c_accent_alt()),
        ));
    }
    lines.push(Line::from(header_spans));

    let defs = info.displayed_definitions(view.show_canonical);
    let meta = format!(
        " Format: {active_fmt_label} · {} definition{} · ~{shown_tokens} tok · {shown_bytes} B (compact JSON)",
        defs.len(),
        if defs.len() == 1 { "" } else { "s" },
    );
    for wrapped in wrap_plain(&meta, text_width) {
        lines.push(Line::from(Span::styled(
            wrapped,
            Style::default().fg(c_muted()),
        )));
    }
    if let Some(reason) = &info.status_reason {
        for wrapped in wrap_plain(&format!(" Note: {reason}"), text_width) {
            lines.push(Line::from(Span::styled(
                wrapped,
                Style::default().fg(if info.will_send { c_muted() } else { c_warn() }),
            )));
        }
    }
    if !view.show_canonical
        && let Some(wrapper_note) = info.wire_wrapper_note
    {
        for wrapped in wrap_plain(&format!(" Wire wrapper: {wrapper_note}"), text_width) {
            lines.push(Line::from(Span::styled(
                wrapped,
                Style::default().fg(c_muted()),
            )));
        }
    }
    lines.push(Line::from(Span::styled(
        "─".repeat(text_width),
        Style::default().fg(c_border_subtle()),
    )));

    // Section 1: Human-readable Tool Instructions & Parameters
    let parsed_instructions: Vec<crate::state::ParsedToolInstructions> = info
        .canonical_definitions
        .iter()
        .map(crate::state::extract_tool_instructions)
        .collect();
    lines.push(Line::from(Span::styled(
        " Tool Instructions",
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
    )));
    if parsed_instructions.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (No tool instructions produced for the current configuration.)",
            Style::default().fg(c_muted()),
        )));
    } else {
        for (idx_p, parsed) in parsed_instructions.iter().enumerate() {
            if parsed_instructions.len() > 1 {
                if idx_p > 0 {
                    lines.push(Line::default());
                }
                lines.push(Line::from(Span::styled(
                    format!(
                        "  [{}/{}] {}",
                        idx_p + 1,
                        parsed_instructions.len(),
                        sanitize_terminal_text(&parsed.name)
                    ),
                    Style::default()
                        .fg(c_accent_alt())
                        .add_modifier(Modifier::BOLD),
                )));
            }
            if let Some(desc) = &parsed.description {
                for raw_para in desc.lines() {
                    let clean = sanitize_terminal_text(raw_para);
                    if clean.trim().is_empty() {
                        lines.push(Line::default());
                    } else {
                        for wrapped in wrap_plain(&clean, text_width.saturating_sub(2).max(16)) {
                            lines.push(Line::from(Span::styled(
                                format!("  {wrapped}"),
                                Style::default().fg(c_surface_fg()),
                            )));
                        }
                    }
                }
            } else {
                lines.push(Line::from(Span::styled(
                    "  (No description text in tool schema.)",
                    Style::default().fg(c_muted()),
                )));
            }
            if !parsed.params.is_empty() {
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "  Parameters:",
                    Style::default()
                        .fg(c_surface_fg())
                        .add_modifier(Modifier::BOLD),
                )));
                for p in &parsed.params {
                    let req_badge = if p.required { "*" } else { "" };
                    let head = format!(
                        "    • {}{} ({})",
                        sanitize_terminal_text(&p.name),
                        req_badge,
                        sanitize_terminal_text(&p.kind)
                    );
                    if let Some(pdesc) = &p.description {
                        let combined = format!("{head}: {}", sanitize_terminal_text(pdesc));
                        for (w_i, wrapped) in
                            wrap_plain(&combined, text_width.saturating_sub(2).max(16))
                                .into_iter()
                                .enumerate()
                        {
                            let prefix = if w_i == 0 { "" } else { "      " };
                            lines.push(Line::from(Span::styled(
                                format!("{prefix}{wrapped}"),
                                Style::default().fg(if p.required {
                                    c_surface_fg()
                                } else {
                                    c_muted()
                                }),
                            )));
                        }
                    } else {
                        lines.push(Line::from(Span::styled(
                            head,
                            Style::default().fg(if p.required {
                                c_surface_fg()
                            } else {
                                c_muted()
                            }),
                        )));
                    }
                }
            }
        }
    }

    lines.push(Line::default());
    lines.push(Line::from(Span::styled(
        "─".repeat(text_width),
        Style::default().fg(c_border_subtle()),
    )));

    // Section 2: Exact JSON tool definition(s) sent to the model
    lines.push(Line::from(Span::styled(
        format!(
            " Tool Schema JSON ({})",
            if view.show_canonical {
                "Canonical OpenAI format"
            } else {
                info.wire.label()
            }
        ),
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
    )));
    if defs.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (No tool JSON definitions produced for the current configuration.)",
            Style::default().fg(c_muted()),
        )));
    } else {
        for (def_idx, def) in defs.iter().enumerate() {
            if defs.len() > 1 {
                let fn_name = def
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .or_else(|| def.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("unnamed");
                let def_toks = entropy::context::estimate_value_tokens(def);
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    format!(
                        "  [{}/{}] {} (~{} tok)",
                        def_idx + 1,
                        defs.len(),
                        sanitize_terminal_text(fn_name),
                        def_toks
                    ),
                    Style::default()
                        .fg(c_accent_alt())
                        .add_modifier(Modifier::BOLD),
                )));
            }
            let pretty = serde_json::to_string_pretty(def).unwrap_or_default();
            let mut in_block_comment = false;
            for raw_line in pretty.lines() {
                let clean = sanitize_terminal_text(raw_line);
                for wrapped in wrap_plain(&clean, text_width.saturating_sub(2).max(16)) {
                    let mut spans = vec![Span::raw("  ")];
                    spans.extend(crate::highlight::highlight_line_stateful(
                        crate::highlight::Lang::Json,
                        &wrapped,
                        &mut in_block_comment,
                    ));
                    lines.push(Line::from(spans));
                }
            }
        }
    }

    // Section 2: System-prompt lines gated by this tool
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(
        "─".repeat(text_width),
        Style::default().fg(c_border_subtle()),
    )));
    lines.push(Line::from(Span::styled(
        " System Prompt Guidance Gated by This Tool",
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
    )));
    if info.prompt_lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (None — this tool adds no dedicated lines to the system prompt beyond its JSON schema.)",
            Style::default().fg(c_muted()),
        )));
    } else {
        for line in &info.prompt_lines {
            let clean = sanitize_terminal_text(line);
            for wrapped in wrap_plain(&format!("  • {clean}"), text_width) {
                lines.push(Line::from(Span::styled(
                    wrapped,
                    Style::default().fg(c_surface_fg()),
                )));
            }
        }
    }

    let visible_h = inner.height as usize;
    let total_lines = lines.len();
    let max_scroll = total_lines.saturating_sub(visible_h);
    state.overlay_max_scroll.set(max_scroll);
    let clamped_scroll = view.scroll.min(max_scroll);

    let scroll_area = if total_lines > visible_h && inner.width > 2 {
        let split = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(1), Constraint::Length(1)])
            .split(inner);
        super::super::render_scrollbar(frame, split[1], max_scroll, clamped_scroll, visible_h);
        split[0]
    } else {
        inner
    };

    frame.render_widget(
        Paragraph::new(lines).scroll((clamped_scroll as u16, 0)),
        scroll_area,
    );
}

pub(super) fn draw_external_tools_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    selected: usize,
) {
    use crate::harness::ExternalToolSource;

    let entries = state.external_tools_snapshot();
    let total = entries.len();
    let live_count = entries
        .iter()
        .filter(|e| e.info.source == ExternalToolSource::Live)
        .count();
    let observed_total_calls: usize = entries.iter().map(|e| e.observed_calls).sum();
    let source_label = sanitize_terminal_text(&state.connection.source_label);
    let proto = state
        .connection
        .external_harness
        .as_deref()
        .map_or("external", |s| s.kind.protocol_label());
    let cmd_display = state
        .connection
        .external_harness
        .as_deref()
        .map(|s| sanitize_terminal_text(&s.command_display()))
        .unwrap_or_default();

    let title = format!(
        " Tools [READ-ONLY] — {source_label} ({proto}) · {total} tool{} ",
        if total == 1 { "" } else { "s" }
    );
    let bottom_hint = if popup.width >= 96 {
        " ↑↓ navigate · Enter/i inspect instructions · r refresh probe · Esc close "
    } else if popup.width >= 68 {
        " ↑↓ move · Enter/i inspect · r refresh · Esc close "
    } else {
        " ↑↓ · Enter/i · r · Esc "
    };

    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(bottom_hint, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_warn()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(1)])
        .split(inner);

    let ext_badge = state
        .connection
        .external_harness_badge()
        .unwrap_or_else(|| "EXT".to_string());
    let discovery_status = if live_count > 0 {
        format!("{live_count} live from harness")
    } else {
        "reference catalog (send a turn or press r to probe live)".to_string()
    };
    let obs_suffix = if observed_total_calls > 0 {
        format!(
            " · {observed_total_calls} call{} observed in thread",
            if observed_total_calls == 1 { "" } else { "s" }
        )
    } else {
        String::new()
    };

    let header_lines = vec![
        Line::from(vec![
            Span::raw(" "),
            Span::styled(
                format!(" {ext_badge} "),
                Style::default()
                    .fg(c_surface_fg())
                    .bg(c_sel_bg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(
                " READ-ONLY ",
                Style::default()
                    .fg(c_warn())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" · `{cmd_display}`"),
                Style::default().fg(c_muted()),
            ),
        ]),
        Line::from(Span::styled(
            truncate_display(
                &format!("  Status: {discovery_status}{obs_suffix}"),
                chunks[0].width as usize,
            ),
            Style::default().fg(if live_count > 0 { c_ok() } else { c_surface_fg() }),
        )),
        Line::from(Span::styled(
            truncate_display(
                "  Tools are owned by the external harness (toggles disabled). Press Enter or i to inspect instructions.",
                chunks[0].width as usize,
            ),
            Style::default().fg(c_muted()),
        )),
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    if entries.is_empty() {
        frame.render_widget(
            Paragraph::new("  No external harness tools discovered yet. Press `r` to probe.")
                .style(Style::default().fg(c_muted())),
            chunks[1],
        );
        return;
    }

    let inner_w = chunks[1].width.saturating_sub(4) as usize;
    let mut items: Vec<ListItem<'static>> = Vec::new();
    let mut tool_row_indices: Vec<usize> = Vec::with_capacity(entries.len());
    let mut last_category: Option<&str> = None;

    for entry in &entries {
        if last_category != Some(entry.info.category.as_str()) {
            last_category = Some(entry.info.category.as_str());
            items.push(ListItem::new(Line::from(Span::styled(
                format!("  {}", sanitize_terminal_text(&entry.info.category)),
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ))));
        }
        tool_row_indices.push(items.len());
        let src_badge = format!("[{}]", entry.info.source.badge());
        let src_col = match entry.info.source {
            ExternalToolSource::Live => c_ok(),
            ExternalToolSource::Observed => c_accent(),
            ExternalToolSource::Catalog => c_muted(),
        };
        let mut tags = String::new();
        if entry.observed_calls > 0 {
            tags.push_str(&format!(" ({}x)", entry.observed_calls));
        }
        if entry.info.input_schema.is_some() {
            tags.push_str(" [schema]");
        } else if entry.info.instructions_from_harness {
            tags.push_str(" [docs]");
        }

        let clean_name = sanitize_terminal_text(&entry.info.name);
        let name_col_w = 30usize.min(inner_w / 3).max(12);
        let shown_name = truncate_display(&clean_name, name_col_w);
        let pad = name_col_w.saturating_sub(shown_name.width());
        let prefix_len = 2 + src_badge.width() + 1 + name_col_w + 2 + tags.width();
        let avail_desc = inner_w.saturating_sub(prefix_len);
        let desc = truncate_inline(&sanitize_terminal_text(&entry.info.summary), avail_desc);

        let mut spans = vec![
            Span::raw("  "),
            Span::styled(src_badge, Style::default().fg(src_col)),
            Span::raw(" "),
            Span::styled(
                format!("{shown_name}{}", " ".repeat(pad)),
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(desc, Style::default().fg(c_surface_fg())),
        ];
        if !tags.is_empty() {
            spans.push(Span::styled(tags, Style::default().fg(c_accent_alt())));
        }
        items.push(ListItem::new(Line::from(spans)));
    }

    let sel_idx = selected.min(entries.len().saturating_sub(1));
    let visual_row = tool_row_indices.get(sel_idx).copied().unwrap_or(1);
    let list = List::new(items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ")
        .scroll_padding(chunks[1].height as usize / 3);
    let mut list_state = ListState::default();
    list_state.select(Some(visual_row));
    frame.render_stateful_widget(list, chunks[1], &mut list_state);
}

pub(super) fn draw_external_tool_inspector(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    selected: usize,
    view: crate::state::ToolInspectState,
) {
    use crate::harness::ExternalToolSource;

    let entries = state.external_tools_snapshot();
    if entries.is_empty() {
        draw_external_tools_overlay(frame, popup, state, 0);
        return;
    }
    let idx = selected.min(entries.len().saturating_sub(1));
    let entry = &entries[idx];
    let clean_name = sanitize_terminal_text(&entry.info.name);
    let source_label = sanitize_terminal_text(&state.connection.source_label);

    let title = format!(
        " Tool Instructions [READ-ONLY] · {clean_name} ({}/{}) ",
        idx + 1,
        entries.len(),
    );
    let bottom_hint = if popup.width >= 96 {
        " ↑↓/PgUp/PgDn scroll · [ ] prev/next tool · c copy instructions/schema · Esc back "
    } else if popup.width >= 68 {
        " ↑↓ scroll · [ ] tool · c copy · Esc back "
    } else {
        " ↑↓ · [ ] · c · Esc "
    };

    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(bottom_hint, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_warn()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let text_width = inner.width.saturating_sub(2).max(20) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    let src_col = match entry.info.source {
        ExternalToolSource::Live => c_ok(),
        ExternalToolSource::Observed => c_accent(),
        ExternalToolSource::Catalog => c_muted(),
    };
    lines.push(Line::from(vec![
        Span::styled(
            format!(" {clean_name}"),
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            format!("[{}]", entry.info.source.detail_label()),
            Style::default().fg(src_col).add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            format!("[{}]", sanitize_terminal_text(&entry.info.category)),
            Style::default().fg(c_accent_alt()),
        ),
    ]));
    lines.push(Line::from(Span::styled(
        format!(
            " Harness: {source_label} (read-only) · Observed calls in thread: {}",
            entry.observed_calls
        ),
        Style::default().fg(c_muted()),
    )));
    lines.push(Line::from(Span::styled(
        "─".repeat(text_width),
        Style::default().fg(c_border_subtle()),
    )));

    // Section 1: Tool Instructions / Description
    let inst_heading = if entry.info.instructions_from_harness {
        " Tool Instructions (Verbatim from External Harness)"
    } else {
        " Tool Instructions & Capability Summary"
    };
    lines.push(Line::from(Span::styled(
        inst_heading,
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
    )));
    if let Some(inst) = &entry.info.instructions {
        for raw_para in inst.lines() {
            let clean = sanitize_terminal_text(raw_para);
            if clean.trim().is_empty() {
                lines.push(Line::default());
            } else {
                for wrapped in wrap_plain(&clean, text_width.saturating_sub(2).max(16)) {
                    lines.push(Line::from(Span::styled(
                        format!("  {wrapped}"),
                        Style::default().fg(c_surface_fg()),
                    )));
                }
            }
        }
    } else {
        lines.push(Line::from(Span::styled(
            "  (No instructions published by this external harness for this tool.)",
            Style::default().fg(c_muted()),
        )));
    }

    // Section 2: Parameters & JSON Input Schema (if published by the harness)
    if let Some(schema) = &entry.info.input_schema {
        let params = crate::state::extract_schema_params(schema);
        if !params.is_empty() {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                " Parameters",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            )));
            for p in &params {
                let req = if p.required { "*" } else { "" };
                let head = format!(
                    "  • {}{} ({})",
                    sanitize_terminal_text(&p.name),
                    req,
                    sanitize_terminal_text(&p.kind)
                );
                if let Some(pdesc) = &p.description {
                    let combined = format!("{head}: {}", sanitize_terminal_text(pdesc));
                    for (w_i, wrapped) in
                        wrap_plain(&combined, text_width.saturating_sub(2).max(16))
                            .into_iter()
                            .enumerate()
                    {
                        let prefix = if w_i == 0 { "" } else { "    " };
                        lines.push(Line::from(Span::styled(
                            format!("{prefix}{wrapped}"),
                            Style::default().fg(if p.required {
                                c_surface_fg()
                            } else {
                                c_muted()
                            }),
                        )));
                    }
                } else {
                    lines.push(Line::from(Span::styled(
                        head,
                        Style::default().fg(if p.required {
                            c_surface_fg()
                        } else {
                            c_muted()
                        }),
                    )));
                }
            }
        }
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            "─".repeat(text_width),
            Style::default().fg(c_border_subtle()),
        )));
        lines.push(Line::from(Span::styled(
            " Input Schema / Protocol Metadata JSON",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        )));
        let pretty = serde_json::to_string_pretty(schema).unwrap_or_default();
        let mut in_block_comment = false;
        for raw_line in pretty.lines() {
            let clean = sanitize_terminal_text(raw_line);
            for wrapped in wrap_plain(&clean, text_width.saturating_sub(2).max(16)) {
                let mut spans = vec![Span::raw("  ")];
                spans.extend(crate::highlight::highlight_line_stateful(
                    crate::highlight::Lang::Json,
                    &wrapped,
                    &mut in_block_comment,
                ));
                lines.push(Line::from(spans));
            }
        }
    }

    // Section 3: Observed call sample (if invoked during this thread)
    if let Some(sample) = &entry.last_args_sample {
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            "─".repeat(text_width),
            Style::default().fg(c_border_subtle()),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                " Latest Observed Arguments ({} call{} in thread)",
                entry.observed_calls,
                if entry.observed_calls == 1 { "" } else { "s" }
            ),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        )));
        let formatted = serde_json::from_str::<serde_json::Value>(sample)
            .ok()
            .and_then(|v| serde_json::to_string_pretty(&v).ok())
            .unwrap_or_else(|| sample.clone());
        let mut in_block_comment = false;
        for raw_line in formatted.lines().take(60) {
            let clean = sanitize_terminal_text(raw_line);
            for wrapped in wrap_plain(&clean, text_width.saturating_sub(2).max(16)) {
                let mut spans = vec![Span::raw("  ")];
                spans.extend(crate::highlight::highlight_line_stateful(
                    crate::highlight::Lang::Json,
                    &wrapped,
                    &mut in_block_comment,
                ));
                lines.push(Line::from(spans));
            }
        }
    }

    let visible_h = inner.height as usize;
    let total_lines = lines.len();
    let max_scroll = total_lines.saturating_sub(visible_h);
    state.overlay_max_scroll.set(max_scroll);
    let clamped_scroll = view.scroll.min(max_scroll);

    let scroll_area = if total_lines > visible_h && inner.width > 2 {
        let split = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(1), Constraint::Length(1)])
            .split(inner);
        super::super::render_scrollbar(frame, split[1], max_scroll, clamped_scroll, visible_h);
        split[0]
    } else {
        inner
    };

    frame.render_widget(
        Paragraph::new(lines).scroll((clamped_scroll as u16, 0)),
        scroll_area,
    );
}

pub(super) fn draw_web_tools_confirm_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    pending: entropy::ToolSet,
    offline_sandbox: bool,
) {
    let bullet = |label: &'static str, body: String, color: Color| -> Line<'static> {
        Line::from(vec![
            Span::styled("  • ", Style::default().fg(color)),
            Span::styled(
                label,
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(body, Style::default().fg(c_surface_fg())),
        ])
    };
    let mut enabled_web = Vec::new();
    if pending.web_search {
        enabled_web.push("web_search");
    }
    if pending.web_fetch {
        enabled_web.push("web_fetch");
    }
    let web_list = enabled_web.join(" & ");

    let (heading, lines, bottom_hint) = if offline_sandbox {
        (
            " Web Tools Blocked by Offline Sandbox ",
            vec![
                Line::from(Span::styled(
                    format!("⚠ Enabling {web_list} while offline OS sandbox (`workspace`) is active"),
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                )),
                Line::default(),
                bullet(
                    "Current sandbox (`workspace`): ",
                    "Blocks all outbound network access — web_search and web_fetch will stay inactive until network access is enabled.".into(),
                    c_warn(),
                ),
                bullet(
                    "Recommended (`workspace-net`): ",
                    "Keeps filesystem writes confined to workspace + temp and blocks credentials, while permitting outbound web requests.".into(),
                    c_ok(),
                ),
                bullet(
                    "Prompt-injection caution: ",
                    "Web content is untrusted external data wrapped in <untrusted_web_results> / <untrusted_web_content>; keep approvals enabled when combining web access with shell commands.".into(),
                    c_accent(),
                ),
                Line::default(),
                Line::from(vec![
                    Span::styled("  [n] ", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled("Switch OS sandbox to `workspace-net` and enable web tools (Recommended)", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [k] ", Style::default().fg(c_warn()).add_modifier(Modifier::BOLD)),
                    Span::styled("Keep offline sandbox (apply toolset, keep web tools blocked)", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [Esc] ", Style::default().fg(c_muted()).add_modifier(Modifier::BOLD)),
                    Span::styled("Cancel and return to session", Style::default().fg(c_muted())),
                ]),
            ],
            " n workspace-net + enable · k keep offline · Esc cancel ",
        )
    } else {
        (
            " Web Tools Security & Sandbox Notice ",
            vec![
                Line::from(Span::styled(
                    format!("⚠ Enabling {web_list} without an active OS sandbox"),
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                )),
                Line::default(),
                bullet(
                    "Untrusted external input: ",
                    "Search snippets and fetched pages may contain prompt-injection attempts. Entropy enforces SSRF IP blocking and untrusted-content tags, but OS sandboxing adds defense-in-depth.".into(),
                    c_warn(),
                ),
                bullet(
                    "Current sandbox (`off`): ",
                    format!(
                        "Shell commands run directly on the host (approvals: {}).",
                        match state.effective_approvals() {
                            entropy::ApprovalPolicy::Commands => "commands",
                            entropy::ApprovalPolicy::Everything => "everything",
                            entropy::ApprovalPolicy::Never => "never",
                        }
                    ),
                    c_err(),
                ),
                bullet(
                    "Recommended (`workspace-net`): ",
                    "Confines filesystem writes to workspace + temp and isolates credentials while allowing outbound web search/fetch.".into(),
                    c_ok(),
                ),
                Line::default(),
                Line::from(vec![
                    Span::styled("  [s] ", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled("Enable `workspace-net` OS sandbox + web tools (Recommended)", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [y] ", Style::default().fg(c_warn()).add_modifier(Modifier::BOLD)),
                    Span::styled("Enable web tools without OS sandbox", Style::default().fg(c_surface_fg())),
                ]),
                Line::from(vec![
                    Span::styled("  [Esc] ", Style::default().fg(c_muted()).add_modifier(Modifier::BOLD)),
                    Span::styled("Cancel", Style::default().fg(c_muted())),
                ]),
            ],
            " s enable + workspace-net · y enable without sandbox · Esc cancel ",
        )
    };

    let block = Block::default()
        .title(Span::styled(
            heading,
            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_warn()))
        .style(surface_style());
    render_scrollable_modal_lines(frame, popup, state, block, lines);
}
