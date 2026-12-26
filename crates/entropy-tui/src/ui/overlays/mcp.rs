//! MCP server list, tool browser, and server detail overlays.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, List, ListItem, Paragraph, Wrap};

use crate::state::{AppState, truncate_inline};
use super::{render_wrapped_scrollable_lines, surface_style};
use super::super::{
    SPINNER, c_accent, c_accent_alt, c_border_focus, c_border_subtle, c_err, c_muted, c_ok,
    c_sel_bg, c_surface_fg, c_user_fg, c_warn,
};
use super::super::format::{fmt_tokens, sanitize_terminal_text};

pub(super) fn draw_mcp_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    mcp: &crate::state::McpOverlayState,
) {
    if let Some(detail) = &mcp.detail {
        draw_mcp_server_detail(frame, popup, state, mcp, detail);
        return;
    }

    let live_statuses = state
        .mcp_manager
        .as_ref()
        .map(|m| m.live_statuses())
        .unwrap_or_else(|| state.mcp_statuses.clone());
    let status_map: std::collections::HashMap<&str, &entropy::McpServerStatus> = live_statuses
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let server_names = state.mcp_overlay_server_names();

    let total_servers = server_names.len();
    let connected_count = live_statuses.iter().filter(|s| s.connected).count();
    let total_tools: usize = live_statuses
        .iter()
        .filter(|s| s.connected)
        .map(|s| s.tools.len())
        .sum();
    let total_res: usize = live_statuses
        .iter()
        .filter(|s| s.connected)
        .map(|s| s.resources)
        .sum();
    let total_prompts: usize = live_statuses
        .iter()
        .filter(|s| s.connected)
        .map(|s| s.prompts)
        .sum();
    let enabled_draft_count = server_names
        .iter()
        .filter(|name| {
            mcp.draft_enabled
                .get(name.as_str())
                .copied()
                .or_else(|| state.config.mcp.get(name.as_str()).map(|c| c.enabled))
                .unwrap_or(false)
        })
        .count();

    let connecting = state.mcp_pending.is_some();
    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
    let title = if connecting {
        format!(" MCP Manager — {spin} connecting… ({total_servers} configured) ")
    } else if total_servers == 0 {
        " MCP Manager — 0 servers configured ".to_string()
    } else {
        format!(
            " MCP Manager — {connected_count}/{total_servers} connected · {total_tools} tools "
        )
    };

    let bottom_hint = if mcp.add_form.is_some() {
        if popup.width >= 92 {
            " Tab/↑↓ field · Space transport · Enter save global · Ctrl+S session only · Esc cancel "
        } else {
            " Tab field · Space type · Enter save · ^S session · Esc "
        }
    } else if mcp.tab == 1 {
        " 1/2/Tab switch · ↑↓ scroll · e edit config.toml · Esc/Enter close "
    } else if popup.width >= 106 {
        " Enter/→ tools · Space toggle · s save · a add · r reconnect · o oauth · x remove · e edit · Esc "
    } else if popup.width >= 76 {
        " Enter tools · Space toggle · s save · a add · r reconn · x del · Esc "
    } else {
        " Enter · Space · s · a · r · Esc "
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
    if inner.width < 10 || inner.height < 5 {
        return;
    }

    // Inline "Add MCP Server" form view.
    if let Some(form) = &mcp.add_form {
        let mut lines: Vec<Line<'static>> = vec![
            Line::from(Span::styled(
                "  Add MCP Server",
                Style::default()
                    .fg(c_accent())
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                "  Configure a local stdio command or remote Streamable HTTP endpoint.",
                Style::default().fg(c_muted()),
            )),
            Line::default(),
        ];

        let field_row = |label: &str, value: &str, placeholder: &str, focused: bool| -> Line<'static> {
            let ptr = if focused { "▸ " } else { "  " };
            let lbl_style = if focused {
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(c_muted())
            };
            let clean_val = sanitize_terminal_text(value);
            let mut spans = vec![
                Span::styled(ptr, lbl_style),
                Span::styled(format!("{label:<14}"), lbl_style),
            ];
            if clean_val.is_empty() {
                if focused {
                    spans.push(Span::styled("▏", Style::default().fg(c_accent())));
                    spans.push(Span::styled(
                        placeholder.to_string(),
                        Style::default().fg(c_muted()),
                    ));
                } else {
                    spans.push(Span::styled(
                        placeholder.to_string(),
                        Style::default().fg(c_muted()),
                    ));
                }
            } else {
                spans.push(Span::styled(
                    clean_val,
                    Style::default()
                        .fg(c_surface_fg())
                        .add_modifier(if focused {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ));
                if focused {
                    spans.push(Span::styled("▏", Style::default().fg(c_accent())));
                }
            }
            Line::from(spans)
        };

        lines.push(field_row("Name", &form.name, "e.g. github, context7, filesystem", form.field == 0));

        // Transport selector row.
        let t_focus = form.field == 1;
        let t_ptr = if t_focus { "▸ " } else { "  " };
        let t_lbl_style = if t_focus {
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        let http_chip_style = if form.is_http {
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        let stdio_chip_style = if !form.is_http {
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        lines.push(Line::from(vec![
            Span::styled(t_ptr, t_lbl_style),
            Span::styled(format!("{:<14}", "Transport"), t_lbl_style),
            Span::styled(
                if form.is_http { "(●) Streamable HTTP" } else { "( ) Streamable HTTP" },
                http_chip_style,
            ),
            Span::raw("   "),
            Span::styled(
                if !form.is_http { "(●) Stdio command" } else { "( ) Stdio command" },
                stdio_chip_style,
            ),
            Span::styled("   (Space toggles)", Style::default().fg(c_muted())),
        ]));

        if form.is_http {
            lines.push(field_row(
                "Endpoint URL",
                &form.target,
                "https://mcp.example.com/mcp",
                form.field == 2,
            ));
            lines.push(field_row(
                "Bearer Env",
                &form.bearer_token_env,
                "(optional, e.g. GITHUB_TOKEN — or press [o] after adding for OAuth)",
                form.field == 3,
            ));
        } else {
            lines.push(field_row(
                "Command",
                &form.target,
                "npx -y @modelcontextprotocol/server-filesystem .",
                form.field == 2,
            ));
        }

        lines.push(Line::default());
        if let Some(err) = &form.error {
            lines.push(Line::from(vec![
                Span::raw("  "),
                Span::styled(
                    format!("✖ {}", sanitize_terminal_text(err)),
                    Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
                ),
            ]));
            lines.push(Line::default());
        }
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled("[Enter]", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
            Span::styled(" Add & save globally   ", Style::default().fg(c_surface_fg())),
            Span::styled("[Ctrl+S]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::styled(" Add for session only   ", Style::default().fg(c_surface_fg())),
            Span::styled("[Esc]", Style::default().fg(c_muted()).add_modifier(Modifier::BOLD)),
            Span::styled(" Cancel", Style::default().fg(c_muted())),
        ]));

        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(1)])
        .split(inner);

    // Header Row 0: Tab pills + live summary counts
    let active_tab_style = if c_sel_bg() == Color::Reset {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .fg(c_user_fg())
            .bg(c_sel_bg())
            .add_modifier(Modifier::BOLD)
    };
    let mut tab_spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(" [1] MCP Servers ({total_servers}) "),
            if mcp.tab == 0 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
        Span::raw(" "),
        Span::styled(
            format!(" [2] Custom Tools ({}) ", state.config.tools.len()),
            if mcp.tab == 1 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
    ];
    if mcp.tab == 0 && total_servers > 0 {
        let mut meta = vec![format!("{enabled_draft_count}/{total_servers} enabled")];
        if total_res > 0 {
            meta.push(format!("{total_res} res"));
        }
        if total_prompts > 0 {
            meta.push(format!("{total_prompts} prompts"));
        }
        tab_spans.push(Span::styled(
            format!("   ·  {}", meta.join(" · ")),
            Style::default().fg(c_muted()),
        ));
    }

    // Header Row 1: Global toolset / pending changes / connecting banner
    let has_pending = state.mcp_draft_has_changes(mcp);
    let status_line = if state.minimal_context {
        Line::from(Span::styled(
            "  ⚠ MCP is suppressed in Minimal (bash-only) mode — run `/minimal off` to enable.",
            Style::default().fg(c_warn()),
        ))
    } else if !state.toolset.mcp {
        Line::from(vec![
            Span::styled(
                "  ⚠ MCP tools are OFF in /tools — press ",
                Style::default().fg(c_warn()),
            ),
            Span::styled(
                "[m]",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" to enable MCP tools.", Style::default().fg(c_warn())),
        ])
    } else if let Some(target) = &mcp.confirm_delete {
        Line::from(Span::styled(
            format!(
                "  ⚠ Press [x] or [Ctrl+D] again to remove `{}` from config.toml (Esc cancels).",
                sanitize_terminal_text(target)
            ),
            Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
        ))
    } else if has_pending {
        Line::from(Span::styled(
            "  Pending changes — press Enter to apply for this session, or [s] to save globally.",
            Style::default().fg(c_warn()),
        ))
    } else if connecting {
        Line::from(Span::styled(
            format!("  {spin} Connecting to enabled MCP servers…"),
            Style::default().fg(c_accent()),
        ))
    } else {
        Line::from(Span::styled(
            "  Enter/→ inspects server tools · Space toggles server · [a] add · [r] reconnect · [x] remove.",
            Style::default().fg(c_muted()),
        ))
    };

    // Header Row 2: Sandbox / import context note
    let sandbox_note = if state.sandbox == entropy::SandboxMode::Workspace {
        Line::from(Span::styled(
            "  Sandbox `workspace` active: stdio & HTTP MCP blocked (use `/sandbox workspace-net` for HTTP).",
            Style::default().fg(c_muted()),
        ))
    } else if state.sandbox == entropy::SandboxMode::WorkspaceNet {
        Line::from(Span::styled(
            "  Sandbox `workspace-net` active: HTTP MCP allowed · local stdio MCP blocked.",
            Style::default().fg(c_muted()),
        ))
    } else {
        Line::from(Span::styled(
            "  Tip: run `/import` to import existing MCP servers from Claude, Cursor, Codex, or Pi.",
            Style::default().fg(c_muted()),
        ))
    };

    let header_lines = vec![
        Line::from(tab_spans),
        status_line,
        sandbox_note,
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    // Tab 1: Custom Tools (`[[tools]]`)
    if mcp.tab == 1 {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if state.config.tools.is_empty() {
            lines.push(Line::from(Span::styled(
                "  None configured. Add `[[tools]]` entries to ~/.config/entropy/config.toml ([e]).",
                Style::default().fg(c_muted()),
            )));
        } else {
            for t in &state.config.tools {
                let ro_tag = if t.read_only { " [read-only]" } else { "" };
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("  ⚙ {}", sanitize_terminal_text(&t.name)),
                        Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(ro_tag, Style::default().fg(c_ok())),
                    Span::styled(
                        format!(" — {}", sanitize_terminal_text(&t.description)),
                        Style::default().fg(c_surface_fg()),
                    ),
                ]));
                lines.push(Line::from(Span::styled(
                    format!("      $ {}", sanitize_terminal_text(&t.command)),
                    Style::default().fg(c_muted()),
                )));
            }
        }
        render_wrapped_scrollable_lines(frame, chunks[1], state, state.overlay_scroll, lines);
        return;
    }

    // Tab 0: MCP Servers list + Selected Server Detail Pane
    if server_names.is_empty() {
        let empty_lines = vec![
            Line::default(),
            Line::from(Span::styled(
                "  No MCP servers configured yet.",
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            )),
            Line::default(),
            Line::from(vec![
                Span::raw("  Press "),
                Span::styled("[a]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                Span::styled(
                    " to add a stdio or Streamable HTTP MCP server right here,",
                    Style::default().fg(c_muted()),
                ),
            ]),
            Line::from(vec![
                Span::raw("  press "),
                Span::styled("[e]", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
                Span::styled(
                    " to edit config.toml directly, or run ",
                    Style::default().fg(c_muted()),
                ),
                Span::styled("/import", Style::default().fg(c_accent_alt())),
                Span::styled(" to migrate existing servers.", Style::default().fg(c_muted())),
            ]),
        ];
        frame.render_widget(Paragraph::new(empty_lines), chunks[1]);
        return;
    }

    let show_detail = chunks[1].height >= 9;
    let (list_area, detail_area) = if show_detail {
        let detail_h = 5u16.min(chunks[1].height.saturating_sub(3));
        let split = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(3), Constraint::Length(detail_h)])
            .split(chunks[1]);
        (split[0], Some(split[1]))
    } else {
        (chunks[1], None)
    };

    let sel = mcp.selected.min(server_names.len().saturating_sub(1));
    let inner_w = list_area.width.saturating_sub(4) as usize;
    let mut items: Vec<ListItem<'static>> = Vec::with_capacity(server_names.len());

    for name in &server_names {
        let cfg = state.config.mcp.get(name.as_str());
        let st = status_map.get(name.as_str()).copied();
        let cfg_enabled = cfg.is_none_or(|c| c.enabled);
        let draft_en = mcp
            .draft_enabled
            .get(name.as_str())
            .copied()
            .unwrap_or(cfg_enabled);
        let cfg_ro = cfg.is_some_and(|c| c.trust_readonly_hints);
        let draft_ro = mcp
            .draft_trust_ro
            .get(name.as_str())
            .copied()
            .unwrap_or(cfg_ro);
        let all_srv_tools = state.mcp_server_all_tools(name);
        let draft_disabled_set = mcp.draft_disabled_tools.get(name.as_str());
        let cfg_disabled_set: std::collections::BTreeSet<&str> = cfg
            .map(|c| c.disabled_tools.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let disabled_differs = draft_disabled_set.is_some_and(|set| {
            set.len() != cfg_disabled_set.len()
                || set
                    .iter()
                    .any(|item| !cfg_disabled_set.contains(item.as_str()))
        });
        let enabled_tools_in_draft = all_srv_tools
            .iter()
            .filter(|t| {
                !draft_disabled_set.is_some_and(|set| {
                    set.contains(&t.remote_name) || set.contains(&t.qualified_name)
                })
            })
            .count();
        let modified = draft_en != cfg_enabled || draft_ro != cfg_ro || disabled_differs;
        let is_http = cfg.is_some_and(entropy::McpServerConfig::is_http);

        let blocked_reason: Option<&'static str> = cfg.and_then(|c| {
            if !state.capabilities.edits && !state.capabilities.bash {
                Some("locked: read-only")
            } else if c.is_http() && !state.sandbox.allows_network() {
                Some("blocked: offline sandbox")
            } else if !c.is_http() && (!state.capabilities.bash || state.sandbox.is_enabled()) {
                Some("blocked: sandbox/no-bash")
            } else {
                None
            }
        });

        let (dot, dot_col, status_summary, status_col) = if !draft_en {
            ("○", c_muted(), "disabled".to_string(), c_muted())
        } else if let Some(reason) = blocked_reason {
            ("⊘", c_warn(), reason.to_string(), c_warn())
        } else if connecting && st.is_none() {
            (spin, c_accent(), "connecting…".to_string(), c_accent())
        } else if let Some(s) = st {
            if s.connected {
                let total_t = all_srv_tools.len().max(s.tools.len());
                let tool_part = if !all_srv_tools.is_empty() && enabled_tools_in_draft < total_t {
                    format!("{enabled_tools_in_draft}/{total_t} tools")
                } else {
                    format!("{total_t} tool{}", if total_t == 1 { "" } else { "s" })
                };
                let mut parts = vec![tool_part];
                if s.resources > 0 {
                    parts.push(format!("{} res", s.resources));
                }
                if s.prompts > 0 {
                    parts.push(format!("{} prm", s.prompts));
                }
                let col = if !all_srv_tools.is_empty() && enabled_tools_in_draft < total_t {
                    c_warn()
                } else {
                    c_ok()
                };
                ("●", c_ok(), parts.join(" · "), col)
            } else if s.error.as_deref() == Some("disabled") {
                ("○", c_muted(), "pending enable".to_string(), c_warn())
            } else {
                let err = s
                    .error
                    .as_deref()
                    .map(sanitize_terminal_text)
                    .unwrap_or_else(|| "disconnected".into());
                ("✖", c_err(), truncate_inline(&err, 28), c_err())
            }
        } else {
            ("○", c_muted(), "not connected".to_string(), c_muted())
        };

        let check = if draft_en { "[x]" } else { "[ ]" };
        let check_col = if draft_en { c_ok() } else { c_muted() };
        let transport_lbl = if is_http { "HTTP " } else { "stdio" };
        let clean_name = sanitize_terminal_text(name);
        let display_name = if modified {
            format!("{clean_name}*")
        } else {
            clean_name
        };
        let target_raw = cfg
            .map(|c| {
                if c.is_http() {
                    c.target_display()
                } else if c.args.is_empty() {
                    c.command.clone()
                } else {
                    format!("{} {}", c.command, c.args.join(" "))
                }
            })
            .or_else(|| st.map(|s| s.command.clone()))
            .unwrap_or_default();
        let target_clean = sanitize_terminal_text(&target_raw);

        let name_col_w = 18usize.min(inner_w / 3).max(10);
        let name_padded = format!(
            "{:<width$}",
            truncate_inline(&display_name, name_col_w),
            width = name_col_w
        );
        let status_w = 22usize.min(inner_w / 3).max(12);
        let status_padded = format!(
            "{:<width$}",
            truncate_inline(&status_summary, status_w),
            width = status_w
        );
        let fixed_w = 2 + 4 + 2 + name_col_w + 1 + 6 + 2 + status_w + 2;
        let target_budget = inner_w.saturating_sub(fixed_w);

        let mut spans = vec![
            Span::raw("  "),
            Span::styled(check, Style::default().fg(check_col)),
            Span::raw(" "),
            Span::styled(format!("{dot} "), Style::default().fg(dot_col)),
            Span::styled(
                name_padded,
                if draft_en {
                    Style::default()
                        .fg(c_surface_fg())
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(c_muted())
                },
            ),
            Span::raw(" "),
            Span::styled(
                transport_lbl,
                Style::default().fg(if is_http { c_accent_alt() } else { c_muted() }),
            ),
            Span::raw("  "),
            Span::styled(status_padded, Style::default().fg(status_col)),
        ];
        if draft_ro {
            spans.push(Span::styled(" RO", Style::default().fg(c_ok())));
        }
        if target_budget >= 6 && !target_clean.is_empty() {
            spans.push(Span::raw("  "));
            spans.push(Span::styled(
                truncate_inline(&target_clean, target_budget),
                Style::default().fg(c_muted()),
            ));
        }
        items.push(ListItem::new(Line::from(spans)));
    }

    let visible_rows = list_area.height as usize;
    let (win_start, win_end) = super::super::centered_scroll_window(items.len(), sel, visible_rows);
    let windowed: Vec<ListItem<'static>> = items
        .into_iter()
        .skip(win_start)
        .take(win_end.saturating_sub(win_start))
        .collect();
    let mut list_state = ratatui::widgets::ListState::default();
    list_state.select(Some(sel.saturating_sub(win_start)));

    let list_widget = List::new(windowed)
        .highlight_style(if c_sel_bg() == Color::Reset {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default().bg(c_sel_bg())
        })
        .highlight_symbol("▸");
    frame.render_stateful_widget(list_widget, list_area, &mut list_state);

    // Selected server detail pane.
    if let Some(d_area) = detail_area
        && let Some(sel_name) = server_names.get(sel)
    {
        let cfg = state.config.mcp.get(sel_name.as_str());
        let st = status_map.get(sel_name.as_str()).copied();
        let d_w = d_area.width.saturating_sub(4) as usize;
        let mut d_lines: Vec<Line<'static>> = vec![Line::from(Span::styled(
            "─".repeat(d_area.width as usize),
            Style::default().fg(c_border_subtle()),
        ))];

        let target_full = cfg
            .map(|c| {
                if c.is_http() {
                    c.target_display()
                } else if c.args.is_empty() {
                    c.command.clone()
                } else {
                    format!("{} {}", c.command, c.args.join(" "))
                }
            })
            .or_else(|| st.map(|s| s.command.clone()))
            .unwrap_or_default();
        let draft_ro = mcp
            .draft_trust_ro
            .get(sel_name.as_str())
            .copied()
            .or_else(|| cfg.map(|c| c.trust_readonly_hints))
            .unwrap_or(false);
        let auth_badge = if let Some(c) = cfg {
            if c.oauth.is_some() {
                "OAuth"
            } else if let Some(env_k) = c.bearer_token_env.as_deref() {
                if !env_k.is_empty() { "Bearer env" } else { "none" }
            } else if c.bearer_token.is_some() {
                "Bearer token"
            } else if !c.headers.is_empty() {
                "custom headers"
            } else {
                "none"
            }
        } else {
            "none"
        };
        let proto_note = st
            .and_then(|s| s.protocol.as_deref())
            .map(|p| format!(" · proto {}", sanitize_terminal_text(p)))
            .unwrap_or_default();

        d_lines.push(Line::from(vec![
            Span::styled(
                format!("  {} ", sanitize_terminal_text(sel_name)),
                Style::default()
                    .fg(c_accent())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                truncate_inline(&sanitize_terminal_text(&target_full), d_w.saturating_sub(sel_name.len() + 4)),
                Style::default().fg(c_surface_fg()),
            ),
        ]));
        d_lines.push(Line::from(Span::styled(
            format!(
                "  Auth: {auth_badge} · trust_readonly_hints: {} ([t]){proto_note}",
                if draft_ro { "on" } else { "off" }
            ),
            Style::default().fg(c_muted()),
        )));

        if let Some(s) = st {
            if s.connected {
                let tools_summary = if s.tools.is_empty() {
                    "(no tools advertised)".to_string()
                } else {
                    let clean: Vec<String> = s
                        .tools
                        .iter()
                        .take(12)
                        .map(|t| sanitize_terminal_text(t))
                        .collect();
                    let extra = if s.tools.len() > 12 {
                        format!(" (+{} more)", s.tools.len() - 12)
                    } else {
                        String::new()
                    };
                    format!("{}{extra}", clean.join(", "))
                };
                d_lines.push(Line::from(vec![
                    Span::styled("  Tools: ", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
                    Span::styled(
                        truncate_inline(&tools_summary, d_w.saturating_sub(28)),
                        Style::default().fg(c_surface_fg()),
                    ),
                    Span::styled("  (Enter/→ to manage)", Style::default().fg(c_accent())),
                ]));
            } else if let Some(err) = s.error.as_deref() {
                let err_clean = sanitize_terminal_text(err);
                let hint = if cfg.is_some_and(entropy::McpServerConfig::is_http) {
                    " ([o] OAuth · [r] retry)"
                } else {
                    " ([r] retry)"
                };
                d_lines.push(Line::from(vec![
                    Span::styled("  Error: ", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
                    Span::styled(
                        truncate_inline(&err_clean, d_w.saturating_sub(7 + hint.len())),
                        Style::default().fg(c_err()),
                    ),
                    Span::styled(hint, Style::default().fg(c_muted())),
                ]));
            }
        }
        frame.render_widget(Paragraph::new(d_lines), d_area);
    }
}

fn estimate_mcp_tool_tokens(tool: &entropy::McpToolInfo) -> usize {
    let schema_bytes = tool.input_schema.to_string().len();
    let total_bytes = tool.qualified_name.len() + tool.description.len() + schema_bytes + 48;
    total_bytes.div_ceil(4).max(20)
}

fn summarize_mcp_tool_params(schema: &serde_json::Value) -> String {
    let Some(props) = schema.get("properties").and_then(serde_json::Value::as_object) else {
        return "(no parameters)".to_string();
    };
    if props.is_empty() {
        return "(no parameters)".to_string();
    }
    let required: std::collections::HashSet<&str> = schema
        .get("required")
        .and_then(serde_json::Value::as_array)
        .map(|arr| arr.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default();
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort_by(|a, b| {
        let ra = required.contains(a.as_str());
        let rb = required.contains(b.as_str());
        rb.cmp(&ra).then_with(|| a.cmp(b))
    });
    let mut parts = Vec::with_capacity(keys.len().min(12));
    for key in keys.iter().take(12) {
        let ptype = props
            .get(*key)
            .and_then(|v| v.get("type"))
            .and_then(|t| {
                t.as_str().map(str::to_string).or_else(|| {
                    t.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(serde_json::Value::as_str)
                            .collect::<Vec<_>>()
                            .join("|")
                    })
                })
            })
            .unwrap_or_else(|| "any".into());
        let req_mark = if required.contains(key.as_str()) {
            "*"
        } else {
            ""
        };
        parts.push(format!("{}{req_mark} ({ptype})", sanitize_terminal_text(key)));
    }
    if keys.len() > 12 {
        parts.push(format!("+{} more", keys.len() - 12));
    }
    parts.join(", ")
}

fn draw_mcp_server_detail(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    mcp: &crate::state::McpOverlayState,
    detail: &crate::state::McpServerDetailView,
) {
    let srv_name = detail.server_name.as_str();
    let cfg = state.config.mcp.get(srv_name);
    let live_statuses = state
        .mcp_manager
        .as_ref()
        .map(|m| m.live_statuses())
        .unwrap_or_else(|| state.mcp_statuses.clone());
    let st = live_statuses.iter().find(|s| s.name == srv_name);
    let all_tools = state.mcp_server_all_tools(srv_name);
    let filtered_tools = state.mcp_filtered_server_tools(srv_name, &detail.filter);
    let resources = state.mcp_server_resources(srv_name);
    let prompts = state.mcp_server_prompts(srv_name);

    let draft_disabled = mcp.draft_disabled_tools.get(srv_name);
    let is_tool_enabled_in_draft = |tool: &entropy::McpToolInfo| -> bool {
        !draft_disabled.is_some_and(|set| {
            set.contains(&tool.remote_name) || set.contains(&tool.qualified_name)
        })
    };
    let enabled_tool_count = all_tools.iter().filter(|t| is_tool_enabled_in_draft(t)).count();
    let total_tool_count = all_tools.len();
    let est_enabled_tokens: usize = all_tools
        .iter()
        .filter(|t| is_tool_enabled_in_draft(t))
        .map(estimate_mcp_tool_tokens)
        .sum();

    let draft_en = mcp
        .draft_enabled
        .get(srv_name)
        .copied()
        .or_else(|| cfg.map(|c| c.enabled))
        .unwrap_or(true);
    let draft_ro = mcp
        .draft_trust_ro
        .get(srv_name)
        .copied()
        .or_else(|| cfg.map(|c| c.trust_readonly_hints))
        .unwrap_or(false);

    let status_tag = if !draft_en {
        "○ disabled"
    } else if st.is_some_and(|s| s.connected) {
        "● connected"
    } else if state.mcp_pending.is_some() {
        "◌ connecting…"
    } else {
        "✖ disconnected"
    };
    let title = format!(
        " MCP Server: {} — {status_tag} ({enabled_tool_count}/{total_tool_count} tools) ",
        sanitize_terminal_text(srv_name)
    );

    let bottom_hint = if detail.filtering {
        " Type to filter tools · Enter/↓ done filtering · Esc exit filter "
    } else if detail.sub_tab == 0 {
        if popup.width >= 104 {
            " Space toggle tool · a all · n none · / filter · Enter apply · s save · 1-3 tab · Esc back "
        } else if popup.width >= 76 {
            " Space toggle · a/n all/none · / filter · Enter apply · s save · Esc back "
        } else {
            " Space · a/n · / · Enter · s · Esc "
        }
    } else {
        " 1-3/Tab switch · ↑↓ scroll · Esc/Backspace back to servers "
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
    if inner.width < 12 || inner.height < 6 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(5), Constraint::Min(1)])
        .split(inner);

    let active_tab_style = if c_sel_bg() == Color::Reset {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .fg(c_user_fg())
            .bg(c_sel_bg())
            .add_modifier(Modifier::BOLD)
    };
    let res_count = resources.len().max(st.map_or(0, |s| s.resources));
    let prm_count = prompts.len().max(st.map_or(0, |s| s.prompts));
    let mut tab_spans = vec![
        Span::raw(" "),
        Span::styled(
            format!(" [1] Tools ({enabled_tool_count}/{total_tool_count}) "),
            if detail.sub_tab == 0 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
        Span::raw(" "),
        Span::styled(
            format!(" [2] Resources ({res_count}) "),
            if detail.sub_tab == 1 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
        Span::raw(" "),
        Span::styled(
            format!(" [3] Prompts ({prm_count}) "),
            if detail.sub_tab == 2 {
                active_tab_style
            } else {
                Style::default().fg(c_muted())
            },
        ),
    ];
    if total_tool_count > 0 {
        let lazy_note = if enabled_tool_count > entropy::LAZY_MCP_THRESHOLD {
            " (lazy)"
        } else {
            ""
        };
        tab_spans.push(Span::styled(
            format!("  · ~{} tok{lazy_note}", fmt_tokens(est_enabled_tokens as u64)),
            Style::default().fg(c_accent_alt()),
        ));
    }

    let hdr_w = chunks[0].width.saturating_sub(4) as usize;
    let transport_str = if cfg.is_some_and(entropy::McpServerConfig::is_http) {
        "HTTP"
    } else {
        "stdio"
    };
    let target_full = cfg
        .map(|c| {
            if c.is_http() {
                c.target_display()
            } else if c.args.is_empty() {
                c.command.clone()
            } else {
                format!("{} {}", c.command, c.args.join(" "))
            }
        })
        .or_else(|| st.map(|s| s.command.clone()))
        .unwrap_or_default();
    let proto_str = st
        .and_then(|s| s.protocol.as_deref())
        .or_else(|| cfg.and_then(|c| c.protocol.as_deref()))
        .map(|p| format!(" · proto {}", sanitize_terminal_text(p)))
        .unwrap_or_default();
    let target_line = Line::from(vec![
        Span::styled("  Target: ", Style::default().fg(c_muted())),
        Span::styled(
            format!("[{transport_str}] "),
            Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            truncate_inline(&sanitize_terminal_text(&target_full), hdr_w.saturating_sub(18 + proto_str.len())),
            Style::default().fg(c_surface_fg()),
        ),
        Span::styled(proto_str, Style::default().fg(c_muted())),
    ]);

    let auth_desc = if let Some(c) = cfg {
        if c.oauth.is_some() {
            "OAuth 2.0".to_string()
        } else if let Some(env_k) = c.bearer_token_env.as_deref().filter(|s| !s.is_empty()) {
            format!("Bearer ${}", sanitize_terminal_text(env_k))
        } else if c.bearer_token.is_some() {
            "Bearer token".to_string()
        } else if !c.headers.is_empty() {
            format!("{} custom header(s)", c.headers.len())
        } else if !c.env.is_empty() {
            format!("{} env var(s)", c.env.len())
        } else {
            "none".to_string()
        }
    } else {
        "none".to_string()
    };
    let meta_line = Line::from(vec![
        Span::styled("  Auth: ", Style::default().fg(c_muted())),
        Span::styled(auth_desc, Style::default().fg(c_surface_fg())),
        Span::styled("  ·  readOnlyHint trust: ", Style::default().fg(c_muted())),
        Span::styled(
            if draft_ro { "on" } else { "off" },
            Style::default().fg(if draft_ro { c_ok() } else { c_muted() }),
        ),
        Span::styled(" ([t])", Style::default().fg(c_muted())),
    ]);

    let has_pending = state.mcp_draft_has_changes(mcp);
    let third_line = if detail.filtering || !detail.filter.is_empty() {
        let mut spans = vec![
            Span::styled("  Filter: ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::styled(
                sanitize_terminal_text(&detail.filter),
                Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
            ),
        ];
        if detail.filtering {
            spans.push(Span::styled("▏", Style::default().fg(c_accent())));
        }
        spans.push(Span::styled(
            format!("  ({}/{total_tool_count} shown · Esc clears)", filtered_tools.len()),
            Style::default().fg(c_muted()),
        ));
        Line::from(spans)
    } else if let Some(err) = st.and_then(|s| (!s.connected).then_some(s.error.as_deref())).flatten() {
        Line::from(vec![
            Span::styled("  Error: ", Style::default().fg(c_err()).add_modifier(Modifier::BOLD)),
            Span::styled(
                truncate_inline(&sanitize_terminal_text(err), hdr_w.saturating_sub(10)),
                Style::default().fg(c_err()),
            ),
        ])
    } else if has_pending {
        Line::from(Span::styled(
            "  Pending tool changes — press Enter to apply live (no reconnect), or [s] to save globally.",
            Style::default().fg(c_warn()),
        ))
    } else {
        Line::from(Span::styled(
            "  Space disables/enables individual tools · [a] enable all · [n] disable all · [/] filter.",
            Style::default().fg(c_muted()),
        ))
    };

    let header_lines = vec![
        Line::from(tab_spans),
        target_line,
        meta_line,
        third_line,
        Line::from(Span::styled(
            "─".repeat(chunks[0].width as usize),
            Style::default().fg(c_border_subtle()),
        )),
    ];
    frame.render_widget(Paragraph::new(header_lines), chunks[0]);

    // Sub-tab 1: Resources
    if detail.sub_tab == 1 {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if resources.is_empty() {
            lines.push(Line::from(Span::styled(
                "  No resources advertised by this server.",
                Style::default().fg(c_muted()),
            )));
        } else {
            for r in &resources {
                let mime = r
                    .mime_type
                    .as_deref()
                    .map(|m| format!(" [{}]", sanitize_terminal_text(m)))
                    .unwrap_or_default();
                lines.push(Line::from(vec![
                    Span::styled("  ◆ ", Style::default().fg(c_accent())),
                    Span::styled(
                        sanitize_terminal_text(&r.name),
                        Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(mime, Style::default().fg(c_accent_alt())),
                ]));
                lines.push(Line::from(Span::styled(
                    format!("      {}", sanitize_terminal_text(&r.uri)),
                    Style::default().fg(c_muted()),
                )));
                if !r.description.trim().is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("      {}", sanitize_terminal_text(r.description.trim())),
                        Style::default().fg(c_surface_fg()),
                    )));
                }
            }
        }
        render_wrapped_scrollable_lines(frame, chunks[1], state, detail.scroll, lines);
        return;
    }

    // Sub-tab 2: Prompts
    if detail.sub_tab == 2 {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if prompts.is_empty() {
            lines.push(Line::from(Span::styled(
                "  No prompt templates advertised by this server.",
                Style::default().fg(c_muted()),
            )));
        } else {
            for p in &prompts {
                let arg_sig = if p.arguments.is_empty() {
                    String::new()
                } else {
                    let args: Vec<String> = p
                        .arguments
                        .iter()
                        .map(|a| {
                            if a.required {
                                format!("{}*", sanitize_terminal_text(&a.name))
                            } else {
                                sanitize_terminal_text(&a.name)
                            }
                        })
                        .collect();
                    format!(" ({})", args.join(", "))
                };
                lines.push(Line::from(vec![
                    Span::styled("  ▸ ", Style::default().fg(c_accent_alt())),
                    Span::styled(
                        format!("/mcp:{}:{}", sanitize_terminal_text(srv_name), sanitize_terminal_text(&p.name)),
                        Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(arg_sig, Style::default().fg(c_accent())),
                ]));
                if !p.description.trim().is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("      {}", sanitize_terminal_text(p.description.trim())),
                        Style::default().fg(c_muted()),
                    )));
                }
            }
        }
        render_wrapped_scrollable_lines(frame, chunks[1], state, detail.scroll, lines);
        return;
    }

    // Sub-tab 0: Discovered Tools with per-tool enable/disable checkboxes + selected tool inspector.
    if filtered_tools.is_empty() {
        let msg = if all_tools.is_empty() {
            if !draft_en {
                "  Server is currently disabled. Enable it from the server list to discover its tools."
            } else if st.is_some_and(|s| s.connected) {
                "  Connected, but this server did not advertise any tools."
            } else {
                "  No discovered tools yet. Press [r] to reconnect or [o] to authenticate."
            }
        } else {
            "  No tools match the current filter. Press Esc to clear filter."
        };
        frame.render_widget(
            Paragraph::new(vec![
                Line::default(),
                Line::from(Span::styled(msg, Style::default().fg(c_muted()))),
            ]),
            chunks[1],
        );
        return;
    }

    let show_tool_inspector = chunks[1].height >= 10;
    let (list_area, inspector_area) = if show_tool_inspector {
        let insp_h = 5u16.min(chunks[1].height.saturating_sub(3));
        let split = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(3), Constraint::Length(insp_h)])
            .split(chunks[1]);
        (split[0], Some(split[1]))
    } else {
        (chunks[1], None)
    };

    let sel = detail.selected_tool.min(filtered_tools.len().saturating_sub(1));
    let inner_w = list_area.width.saturating_sub(4) as usize;
    let name_w = 24usize.min(inner_w / 3).max(12);
    let mut items: Vec<ListItem<'static>> = Vec::with_capacity(filtered_tools.len());

    for tool in &filtered_tools {
        let enabled = is_tool_enabled_in_draft(tool);
        let check = if enabled { "[x]" } else { "[ ]" };
        let check_col = if enabled { c_ok() } else { c_muted() };
        let clean_name = sanitize_terminal_text(&tool.remote_name);
        let name_padded = format!("{:<w$}", truncate_inline(&clean_name, name_w), w = name_w);
        let name_style = if enabled {
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(c_muted())
                .add_modifier(Modifier::CROSSED_OUT)
        };
        let badge = if tool.destructive_hint == Some(true) {
            Some((" [!] ", c_err()))
        } else if tool.read_only_hint == Some(true) {
            Some((" [RO]", c_ok()))
        } else {
            None
        };
        let tok_est = if enabled {
            estimate_mcp_tool_tokens(tool)
        } else {
            0
        };
        let tok_lbl = if tok_est > 0 {
            format!(" ~{:>3}t", tok_est)
        } else {
            "   off".to_string()
        };
        let badge_w = 5usize;
        let used = 2 + 4 + name_w + badge_w + tok_lbl.len() + 2;
        let desc_budget = inner_w.saturating_sub(used);
        let first_desc_line = tool.description.lines().next().unwrap_or("").trim();

        let mut spans = vec![
            Span::raw("  "),
            Span::styled(check, Style::default().fg(check_col)),
            Span::raw(" "),
            Span::styled(name_padded, name_style),
        ];
        if let Some((b_txt, b_col)) = badge {
            spans.push(Span::styled(b_txt, Style::default().fg(b_col)));
        } else {
            spans.push(Span::raw("     "));
        }
        spans.push(Span::styled(
            tok_lbl,
            Style::default().fg(if enabled { c_accent_alt() } else { c_muted() }),
        ));
        if desc_budget >= 6 && !first_desc_line.is_empty() {
            spans.push(Span::raw("  "));
            spans.push(Span::styled(
                truncate_inline(&sanitize_terminal_text(first_desc_line), desc_budget),
                Style::default().fg(if enabled { c_surface_fg() } else { c_muted() }),
            ));
        }
        items.push(ListItem::new(Line::from(spans)));
    }

    let visible_rows = list_area.height as usize;
    let (win_start, win_end) = super::super::centered_scroll_window(items.len(), sel, visible_rows);
    let windowed: Vec<ListItem<'static>> = items
        .into_iter()
        .skip(win_start)
        .take(win_end.saturating_sub(win_start))
        .collect();
    let mut list_state = ratatui::widgets::ListState::default();
    list_state.select(Some(sel.saturating_sub(win_start)));

    let list_widget = List::new(windowed)
        .highlight_style(if c_sel_bg() == Color::Reset {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default().bg(c_sel_bg())
        })
        .highlight_symbol("▸");
    frame.render_stateful_widget(list_widget, list_area, &mut list_state);

    // Bottom selected-tool inspector box.
    if let Some(i_area) = inspector_area
        && let Some(tool) = filtered_tools.get(sel)
    {
        let i_w = i_area.width.saturating_sub(4) as usize;
        let enabled = is_tool_enabled_in_draft(tool);
        let mut hints = Vec::new();
        if tool.read_only_hint == Some(true) {
            hints.push("read-only");
        }
        if tool.destructive_hint == Some(true) {
            hints.push("destructive");
        }
        let hint_str = if hints.is_empty() {
            String::new()
        } else {
            format!(" · {}", hints.join(", "))
        };
        let mut i_lines = vec![
            Line::from(Span::styled(
                "─".repeat(i_area.width as usize),
                Style::default().fg(c_border_subtle()),
            )),
            Line::from(vec![
                Span::styled(
                    format!("  {} ", sanitize_terminal_text(&tool.remote_name)),
                    Style::default()
                        .fg(if enabled { c_accent() } else { c_muted() })
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        "({}) · {}{hint_str}",
                        sanitize_terminal_text(&tool.qualified_name),
                        if enabled { "enabled" } else { "disabled" }
                    ),
                    Style::default().fg(c_muted()),
                ),
            ]),
        ];
        let desc_clean = sanitize_terminal_text(tool.description.trim());
        if !desc_clean.is_empty() {
            i_lines.push(Line::from(Span::styled(
                format!("  {}", truncate_inline(&desc_clean, i_w)),
                Style::default().fg(c_surface_fg()),
            )));
        }
        let params_summary = summarize_mcp_tool_params(&tool.input_schema);
        i_lines.push(Line::from(vec![
            Span::styled("  Params: ", Style::default().fg(c_muted())),
            Span::styled(
                truncate_inline(&params_summary, i_w.saturating_sub(8)),
                Style::default().fg(c_accent_alt()),
            ),
        ]));
        frame.render_widget(Paragraph::new(i_lines), i_area);
    }
}
