//! Stats, entropy animation, copy picker, shortcuts, diff, API key prompt, and skill detail overlays.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, List, ListItem, ListState, Paragraph, Wrap,
};
use unicode_width::UnicodeWidthStr;

use crate::state::{AppState, CopyFilterTab, CopyItem, CopyItemKind, truncate_inline};
use super::{draw_filter_bar, list_highlight_style, surface_style};
use super::super::{
    ALT_ARROWS_COMPACT, ALT_ARROWS_LABEL, ALT_ENTER_LABEL, blend_color, c_accent, c_accent_alt, c_badge_fg, c_border_focus, c_border_subtle,
    c_branch, c_code_bg, c_diff_add_bg, c_diff_del_bg, c_err, c_key_bg, c_muted, c_ok,
    c_sel_bg, c_surface_bg, c_surface_fg, c_user_bg, c_user_fg, c_warn,
};
use super::super::format::{
    fmt_tokens, fmt_tokens_detailed, sanitize_terminal_multiline, sanitize_terminal_text,
    sanitize_terminal_text_cow, truncate_display, wrap_plain,
};
use super::super::transcript::{render_markdown_rows, wrap_with_continuation_prefix};

fn format_rate_per_mtok(rate: f64) -> String {
    if rate == 0.0 {
        "$0".into()
    } else if rate < 0.01 {
        format!("${rate:.4}")
    } else if rate < 1.0 {
        format!("${rate:.3}")
    } else {
        format!("${rate:.2}")
    }
}

/// Harness rows use the same color as the provider picker's `Harness` entries and the header's
/// `EXT · …` badge.
fn c_harness() -> Color {
    c_warn()
}

/// List tag, detail badge and color for a usage row's source.
fn source_style(source: entropy::UsageSource) -> (&'static str, &'static str, Color) {
    match source {
        entropy::UsageSource::Api => ("A", "API", c_accent()),
        entropy::UsageSource::Harness => ("H", "Harness", c_harness()),
        entropy::UsageSource::Local => ("L", "Local", c_accent_alt()),
    }
}

/// `format_usd`, but an exact zero reads `$0.00` rather than `$0.0000`.
fn format_usd_or_zero(usd: f64) -> String {
    if usd == 0.0 {
        "$0.00".into()
    } else {
        entropy::format_usd(usd)
    }
}

fn plural(n: impl Into<u64>) -> &'static str {
    if n.into() == 1 { "" } else { "s" }
}

pub(super) fn draw_stats_overlay(
    frame: &mut Frame,
    popup: Rect,
    summary: &entropy::UsageStatsSummary,
    selected: usize,
    cost_prompt: Option<&crate::state::StatsCostPrompt>,
    tab: crate::state::StatsTab,
    range: entropy::UsageRange,
) {
    use crate::state::StatsTab;
    let wide = popup.width >= 100;
    let bottom_hint = match (cost_prompt.is_some(), tab, wide) {
        (true, _, _) => " Enter save · empty/clear to remove · Esc cancel ",
        (false, StatsTab::Overview, true) => {
            " Tab/1-2 tabs · d/w/m or ←→ range · e export JSON · v export CSV · r refresh · Esc close "
        }
        (false, StatsTab::Overview, false) => {
            " Tab tabs · d/w/m range · e JSON · v CSV · r refresh · Esc close "
        }
        (false, StatsTab::Models, true) => {
            " Tab/1-2 tabs · ↑↓ select model · c set cost · e export JSON · v export CSV · r refresh · Esc close "
        }
        (false, StatsTab::Models, false) => {
            " Tab tabs · ↑↓ select · c cost · e JSON · v CSV · r refresh · Esc close "
        }
    };
    let outer = Block::default()
        .title(Span::styled(
            " Token Stats ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(bottom_hint, Style::default().fg(c_muted())))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);
    if inner.width < 10 || inner.height < 4 {
        return;
    }

    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1)])
        .split(inner);
    let mut tab_spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    for (i, (label, t)) in [("1 Overview", StatsTab::Overview), ("2 Models", StatsTab::Models)]
        .into_iter()
        .enumerate()
    {
        if i > 0 {
            tab_spans.push(Span::raw("  "));
        }
        let style = if t == tab {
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
    frame.render_widget(Paragraph::new(Line::from(tab_spans)), sections[0]);

    match tab {
        StatsTab::Overview => draw_stats_overview(frame, sections[1], summary, range),
        StatsTab::Models => {
            draw_stats_models(frame, sections[1], summary, selected, cost_prompt);
        }
    }
}

/// The three `TOTAL USAGE` lines shared by both tabs (activity, tokens, cost split).
fn stats_total_lines(summary: &entropy::UsageStatsSummary, width: u16) -> Vec<Line<'static>> {
    let cache_part = summary
        .overall_cache_hit_ratio()
        .map(|r| format!(" · {:.0}% cached", r * 100.0))
        .unwrap_or_default();
    let avg_tps_part = if summary.total_llm_ms > 0 && summary.total_completion_tokens > 0 {
        let tps = summary.total_completion_tokens as f64 / (summary.total_llm_ms as f64 / 1_000.0);
        format!(" · {tps:.1} tok/s")
    } else {
        String::new()
    };
    let mut cost_spans = vec![Span::styled("  Cost   ", Style::default().fg(c_muted()))];
    // Narrow panes show the harness estimate on its own line instead of clipping it.
    let mut harness_line: Option<Line<'static>> = None;
    if summary.has_any_priced_model {
        // Actual pay-per-token spend first; harness costs are estimates kept apart.
        cost_spans.push(Span::styled(
            format_usd_or_zero(summary.api_cost_usd),
            Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
        ));
        cost_spans.push(Span::styled(" API", Style::default().fg(c_muted())));
        if summary.local_cost_usd > 0.0 {
            cost_spans.push(Span::styled(
                format!(" · Local {}", entropy::format_usd(summary.local_cost_usd)),
                Style::default().fg(c_muted()),
            ));
        }
        let unpriced = (summary.unpriced_local_models > 0)
            .then(|| format!(" · {} local unpriced", summary.unpriced_local_models));
        if summary.harness_estimated_cost_usd > 0.0 {
            let harness = format!(
                " · ≈{} via harnesses",
                entropy::format_usd(summary.harness_estimated_cost_usd)
            );
            const LONG: &str = " (estimated, may be covered by subscription)";
            let used: usize = cost_spans.iter().map(|s| s.width()).sum::<usize>()
                + harness.width()
                + unpriced.as_deref().map_or(0, UnicodeWidthStr::width);
            let fits = |extra: usize| used + extra <= width as usize;
            let estimate = Span::styled(
                harness.trim_start_matches(" · ").to_string(),
                Style::default().fg(c_harness()),
            );
            if fits(LONG.width()) || fits(" (est.)".len()) {
                let note = if fits(LONG.width()) { LONG } else { " (est.)" };
                cost_spans.push(Span::styled(" · ", Style::default().fg(c_muted())));
                cost_spans.push(estimate);
                cost_spans.push(Span::styled(note, Style::default().fg(c_muted())));
            } else {
                let usd = entropy::format_usd(summary.harness_estimated_cost_usd);
                let text = if usd.width() + 30 <= width as usize {
                    format!("≈{usd} via harnesses")
                } else {
                    format!("≈{usd} harnesses")
                };
                harness_line = Some(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(text, Style::default().fg(c_harness())),
                    Span::styled(" (est.)", Style::default().fg(c_muted())),
                ]));
            }
        }
        if let Some(unpriced) = unpriced {
            cost_spans.push(Span::styled(unpriced, Style::default().fg(c_muted())));
        }
    } else if summary.total_models == 0 {
        cost_spans.push(Span::styled("$0.00", Style::default().fg(c_muted())));
    } else {
        cost_spans.push(Span::styled(
            "unpriced (press c to set optional $/1M cost)",
            Style::default().fg(c_muted()),
        ));
    }

    vec![
        Line::from(vec![
            Span::styled(
                "  TOTAL USAGE  ",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "{} model{} · {} turn{} · {} step{} · {} tool{}{avg_tps_part}",
                    summary.total_models,
                    plural(summary.total_models as u64),
                    summary.total_turns,
                    plural(summary.total_turns),
                    summary.total_steps,
                    plural(summary.total_steps),
                    summary.total_tool_calls,
                    plural(summary.total_tool_calls),
                ),
                Style::default().fg(c_muted()),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Tokens ", Style::default().fg(c_muted())),
            Span::styled(
                fmt_tokens_detailed(summary.total_tokens),
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  ({} in · {} out{cache_part})",
                    fmt_tokens(summary.total_prompt_tokens),
                    fmt_tokens(summary.total_completion_tokens),
                ),
                Style::default().fg(c_muted()),
            ),
        ]),
        Line::from(cost_spans),
    ]
    .into_iter()
    .chain(harness_line)
    .collect()
}

fn stats_empty_lines() -> Vec<Line<'static>> {
    vec![
        Line::default(),
        Line::from(Span::styled(
            "  No token usage recorded yet.",
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD),
        )),
        Line::default(),
        Line::from(Span::styled(
            "  Send a prompt to start tracking per-model token usage and API/local costs.",
            Style::default().fg(c_muted()),
        )),
        Line::from(Span::styled(
            "  You can also pre-configure local model costs with `/stats cost <model> <$/1M>`.",
            Style::default().fg(c_muted()),
        )),
    ]
}

fn section_title(title: impl Into<String>) -> Span<'static> {
    Span::styled(
        title.into(),
        Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
    )
}

/// Overview tab: accumulated totals, per-source breakdown, top models and the usage graph.
fn draw_stats_overview(
    frame: &mut Frame,
    area: Rect,
    summary: &entropy::UsageStatsSummary,
    range: entropy::UsageRange,
) {
    if area.height < 3 {
        return;
    }
    let mut totals = stats_total_lines(summary, area.width);
    if summary.models.is_empty() {
        totals.extend(stats_empty_lines());
        frame.render_widget(Paragraph::new(totals).wrap(Wrap { trim: false }), area);
        return;
    }
    totals.push(Line::default());
    // Totals + blank, source table (4) + blank, then the graph.
    let table_h: u16 = if area.height >= 16 { 5 } else { 0 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(totals.len() as u16),
            Constraint::Length(table_h),
            Constraint::Min(0),
        ])
        .split(area);
    frame.render_widget(Paragraph::new(totals), chunks[0]);

    if table_h > 0 {
        // The source table needs ~66 columns; top models go beside it when there's room.
        let side_by_side = chunks[1].width >= 100;
        let cols = if side_by_side {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Length(66), Constraint::Min(30)])
                .split(chunks[1])
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(100), Constraint::Length(0)])
                .split(chunks[1])
        };
        frame.render_widget(
            Paragraph::new(stats_source_lines(summary, cols[0].width < 60)),
            cols[0],
        );
        if side_by_side {
            frame.render_widget(
                Paragraph::new(stats_top_model_lines(summary, cols[1].width as usize)),
                cols[1],
            );
        }
    }

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let series = summary.usage_series(range, now);
    draw_usage_chart(frame, chunks[2], &series, summary.history_since);
}

/// `BY SOURCE` table: one row per API / harness / local with tokens, share and cost.
fn stats_source_lines(summary: &entropy::UsageStatsSummary, compact: bool) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(section_title("  BY SOURCE"))];
    let denom = summary.total_tokens.max(1) as f64;
    for source in [
        entropy::UsageSource::Api,
        entropy::UsageSource::Harness,
        entropy::UsageSource::Local,
    ] {
        let t = summary.source_totals(source);
        let (tag, name, col) = source_style(source);
        let dim = t.models == 0;
        let fg = if dim { c_muted() } else { c_surface_fg() };
        let share = t.total_tokens as f64 / denom * 100.0;
        let (cost, cost_col) = match source {
            _ if dim => ("—".to_string(), c_muted()),
            entropy::UsageSource::Harness if t.cost_usd > 0.0 => {
                let usd = entropy::format_usd(t.cost_usd);
                let text = if compact { format!("≈{usd}") } else { format!("≈{usd} est.") };
                (text, c_harness())
            }
            entropy::UsageSource::Local if t.cost_usd == 0.0 => ("unpriced".into(), c_muted()),
            _ if t.cost_usd == 0.0 && t.unpriced_models == t.models => {
                ("unpriced".into(), c_muted())
            }
            _ => (format_usd_or_zero(t.cost_usd), c_ok()),
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!("  {tag} "),
                Style::default().fg(if dim { c_muted() } else { col }),
            ),
            Span::styled(format!("{name:<8}"), Style::default().fg(fg)),
            Span::styled(
                if compact {
                    format!("{:>7} {:>3.0}%  ", fmt_tokens(t.total_tokens), share)
                } else {
                    format!(
                        "{:>7} tok {:>3.0}%  {:>2} model{:<1} {:>4} turn{:<1}  ",
                        fmt_tokens(t.total_tokens),
                        share,
                        t.models,
                        plural(t.models as u64),
                        t.turns,
                        plural(t.turns),
                    )
                },
                Style::default().fg(fg),
            ),
            Span::styled(cost, Style::default().fg(cost_col)),
        ]));
    }
    lines
}

/// `TOP MODELS` list (by total tokens) for the Overview's right column.
fn stats_top_model_lines(summary: &entropy::UsageStatsSummary, width: usize) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(section_title("TOP MODELS"))];
    for m in summary.models.iter().take(4) {
        let (tag, _, col) = source_style(m.record.source());
        let tok = fmt_tokens(m.record.total_tokens());
        let pct = format!("{:.0}%", m.token_share * 100.0);
        let budget = width.saturating_sub(tok.width() + pct.width() + 6).max(6);
        let name = truncate_display(&sanitize_terminal_text(&m.record.display_label()), budget);
        let pad = budget.saturating_sub(name.width());
        lines.push(Line::from(vec![
            Span::styled(format!("{tag} "), Style::default().fg(col)),
            Span::styled(name, Style::default().fg(c_surface_fg())),
            Span::raw(" ".repeat(pad + 1)),
            Span::styled(tok, Style::default().fg(c_surface_fg())),
            Span::styled(format!(" {pct:>4}"), Style::default().fg(c_muted())),
        ]));
    }
    lines
}

/// Stacked token bars (API / harness / local) for `series`, with range picker, total/peak labels
/// and an x axis. Degrades to fewer bars, then to text only, in small areas.
fn draw_usage_chart(
    frame: &mut Frame,
    area: Rect,
    series: &entropy::UsageSeries,
    history_since: u64,
) {
    use entropy::UsageRange;
    if area.height < 2 || area.width < 12 {
        return;
    }
    let width = area.width as usize;
    let unit = if series.range == UsageRange::Day { "HOUR" } else { "DAY" };
    let narrow = width < 72;
    let mut title = if narrow {
        let span = match series.range {
            UsageRange::Day => "24h",
            UsageRange::Week => "7d",
            UsageRange::Month => "30d",
        };
        vec![
            section_title(format!("  TOKENS/{unit} ")),
            Span::styled(format!("· {span} UTC "), Style::default().fg(c_muted())),
        ]
    } else {
        vec![
            section_title(format!("  TOKENS PER {unit} ")),
            Span::styled(
                format!("· {} (UTC)  ", series.range.description()),
                Style::default().fg(c_muted()),
            ),
        ]
    };
    for (key, r) in [('d', UsageRange::Day), ('w', UsageRange::Week), ('m', UsageRange::Month)] {
        let label = if !narrow {
            format!(" {key} {} ", r.label())
        } else {
            format!(" {key} ")
        };
        let style = if r == series.range {
            Style::default()
                .fg(c_badge_fg())
                .bg(c_accent())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(c_muted())
        };
        title.push(Span::styled(label, style));
    }

    let total = series.total_tokens();
    let max = series.max_tokens();
    let mut info = vec![Span::styled(
        format!("  total {}", fmt_tokens(total)),
        Style::default().fg(c_surface_fg()),
    )];
    if let Some(peak) = series
        .points
        .iter()
        .rev()
        .find(|p| p.bucket.total_tokens() == max && max > 0)
    {
        let at = if series.range == UsageRange::Day {
            format!("{}:00", peak.label)
        } else {
            peak.label.clone()
        };
        info.push(Span::styled(
            format!(" · peak {} ({at})", fmt_tokens(max)),
            Style::default().fg(c_muted()),
        ));
    }
    let sum_by = |f: fn(&entropy::UsageBucket) -> u64| -> u64 {
        series.points.iter().map(|p| f(&p.bucket)).sum()
    };
    let legend = [
        (entropy::UsageSource::Api, sum_by(|b| b.api_tokens)),
        (entropy::UsageSource::Harness, sum_by(|b| b.harness_tokens)),
        (entropy::UsageSource::Local, sum_by(|b| b.local_tokens)),
    ];
    if width >= 60 {
        for (source, tokens) in legend {
            if tokens > 0 {
                let (_, name, col) = source_style(source);
                info.push(Span::raw("  "));
                info.push(Span::styled("■ ", Style::default().fg(col)));
                info.push(Span::styled(name, Style::default().fg(c_muted())));
            }
        }
    }

    let note = if !series.history_truncated {
        None
    } else if history_since == 0 {
        Some(if narrow {
            "  No history yet; graph starts now.".to_string()
        } else {
            "  No usage history yet: the graph fills in as you use models from now on.".to_string()
        })
    } else {
        let since = entropy::utc_date_key(history_since);
        Some(if narrow {
            format!("  History since {since} UTC")
        } else {
            format!("  History starts {since} (UTC); earlier usage only counts in the totals.")
        })
    };

    let mut header = vec![Line::from(title), Line::from(info)];
    let reserved = 2 + 1 + u16::from(note.is_some());
    let bar_rows = area.height.saturating_sub(reserved) as usize;
    if total == 0 || bar_rows < 2 {
        if total == 0 {
            header.push(Line::from(Span::styled(
                format!("  No usage in the {}.", series.range.description()),
                Style::default().fg(c_muted()),
            )));
        }
        if let Some(note) = note {
            header.push(Line::from(Span::styled(note, Style::default().fg(c_muted()))));
        }
        frame.render_widget(Paragraph::new(header).wrap(Wrap { trim: false }), area);
        return;
    }

    // Y-axis gutter, then one slot per bar; on narrow widths only the newest bars that fit.
    let max_label = fmt_tokens(max);
    let gutter = max_label.width().max(1) + 3;
    let avail = width.saturating_sub(gutter + 1);
    let points: &[entropy::UsageSeriesPoint] = if avail < series.points.len() {
        &series.points[series.points.len() - avail..]
    } else {
        &series.points
    };
    if points.is_empty() {
        frame.render_widget(Paragraph::new(header), area);
        return;
    }
    let slot = (avail / points.len()).max(1);
    let gap = usize::from(slot >= 3);
    let bar_w = (slot - gap).min(8);
    let slot_pad = slot - bar_w;

    const EIGHTHS: [&str; 9] = [" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];
    let full = (bar_rows * 8) as f64;
    // Cumulative heights (in eighths of a row): API at the bottom, then harness, then local.
    let stacks: Vec<[usize; 3]> = points
        .iter()
        .map(|p| {
            let b = &p.bucket;
            let scale = |v: u64| -> usize {
                if v == 0 {
                    0
                } else {
                    ((v as f64 / max as f64) * full).round().max(1.0) as usize
                }
            };
            let a = scale(b.api_tokens);
            let h = scale(b.api_tokens + b.harness_tokens).max(a);
            let t = scale(b.total_tokens()).max(h);
            [a, h, t]
        })
        .collect();
    let mut lines = header;
    for row in (0..bar_rows).rev() {
        let axis = if row == bar_rows - 1 {
            max_label.clone()
        } else if row == 0 {
            "0".to_string()
        } else {
            String::new()
        };
        let mut spans = vec![Span::styled(
            format!("{axis:>w$} ┤", w = gutter - 2),
            Style::default().fg(c_muted()),
        )];
        for stack in &stacks {
            let base = row * 8;
            let filled = stack[2].saturating_sub(base).min(8);
            let (glyph, col) = if filled == 0 {
                (" ", c_muted())
            } else {
                let mid = base + filled / 2;
                let col = if mid < stack[0] {
                    source_style(entropy::UsageSource::Api).2
                } else if mid < stack[1] {
                    c_harness()
                } else {
                    source_style(entropy::UsageSource::Local).2
                };
                (EIGHTHS[filled], col)
            };
            spans.push(Span::styled(glyph.repeat(bar_w), Style::default().fg(col)));
            spans.push(Span::raw(" ".repeat(slot_pad)));
        }
        lines.push(Line::from(spans));
    }

    // X axis: labels under bars wherever they fit without colliding.
    let mut axis = " ".repeat(gutter);
    let mut next_free = gutter;
    for (i, p) in points.iter().enumerate() {
        let x = gutter + i * slot;
        if x >= next_free && x + p.label.width() <= width {
            axis.push_str(&" ".repeat(x - axis.width()));
            axis.push_str(&p.label);
            next_free = x + p.label.width() + 1;
        }
    }
    lines.push(Line::from(Span::styled(axis, Style::default().fg(c_muted()))));
    if let Some(note) = note {
        lines.push(Line::from(Span::styled(note, Style::default().fg(c_muted()))));
    }
    frame.render_widget(Paragraph::new(lines), area);
}

/// Models tab: totals header plus the per-model list / detail split pane.
fn draw_stats_models(
    frame: &mut Frame,
    inner: Rect,
    summary: &entropy::UsageStatsSummary,
    selected: usize,
    cost_prompt: Option<&crate::state::StatsCostPrompt>,
) {
    // Top overview panel + split bottom master/detail view.
    let mut overview_lines = stats_total_lines(summary, inner.width);
    let overview_h = (overview_lines.len() as u16 + 1).min(inner.height);
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(overview_h), Constraint::Min(1)])
        .split(inner);

    let rule_w = sections[0].width as usize;
    overview_lines.push(Line::from(Span::styled(
        "─".repeat(rule_w),
        Style::default().fg(c_border_subtle()),
    )));
    frame.render_widget(Paragraph::new(overview_lines), sections[0]);

    let body = sections[1];
    if summary.models.is_empty() {
        frame.render_widget(
            Paragraph::new(stats_empty_lines()).wrap(Wrap { trim: false }),
            body,
        );
        return;
    }

    let clamped_sel = selected.min(summary.models.len() - 1);
    let (left_area, right_area, side_by_side) = if body.width >= 58 {
        let left_w = ((body.width as usize) * 36 / 100)
            .clamp(22, 36)
            .min(body.width.saturating_sub(30) as usize) as u16;
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(left_w), Constraint::Min(24)])
            .split(body);
        (panes[0], panes[1], true)
    } else {
        let list_h = (summary.models.len() as u16 + 1).clamp(3, 6).min(body.height / 2);
        let panes = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(list_h), Constraint::Min(3)])
            .split(body);
        (panes[0], panes[1], false)
    };

    // 2. Left pane: selectable list of models.
    let left_header = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1)])
        .split(left_area);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                format!(" Models ({}) ", summary.models.len()),
                Style::default()
                    .fg(c_accent_alt())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("tok", Style::default().fg(c_muted())),
        ])),
        left_header[0],
    );

    let list_inner_w = left_header[1].width as usize;
    let items: Vec<ListItem> = summary
        .models
        .iter()
        .map(|m| {
            let tok_str = fmt_tokens(m.record.total_tokens());
            let (tag, _, tag_col) = source_style(m.record.source());
            // Reserve 2 (highlight symbol) + 3 (`L `) + 1 + tok_str + 1 margin.
            let name_budget = list_inner_w
                .saturating_sub(tok_str.len() + 7)
                .max(6);
            let name = truncate_display(
                &sanitize_terminal_text(&m.record.display_label()),
                name_budget,
            );
            let pad = name_budget.saturating_sub(name.width());
            ListItem::new(Line::from(vec![
                Span::styled(format!("{tag} "), Style::default().fg(tag_col)),
                Span::styled(name, Style::default().fg(c_surface_fg())),
                Span::raw(" ".repeat(pad + 1)),
                Span::styled(tok_str, Style::default().fg(c_muted())),
            ]))
        })
        .collect();
    let list = List::new(items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ");
    let mut list_state = ListState::default();
    list_state.select(Some(clamped_sel));
    frame.render_stateful_widget(list, left_header[1], &mut list_state);

    // 3. Right pane: detailed stats for the selected model (+ optional inline cost editor).
    let detail_block = if side_by_side {
        Block::default()
            .borders(Borders::LEFT)
            .border_style(Style::default().fg(c_border_subtle()))
            .style(surface_style())
    } else {
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(c_border_subtle()))
            .style(surface_style())
    };
    let detail_inner = detail_block.inner(right_area);
    frame.render_widget(detail_block, right_area);
    if detail_inner.width < 8 || detail_inner.height < 2 {
        return;
    }

    let m = &summary.models[clamped_sel];
    let r = &m.record;
    let prompt_h = if cost_prompt.is_some() { 4u16 } else { 0u16 };
    let detail_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(prompt_h.min(detail_inner.height)),
        ])
        .split(detail_inner);

    let w = detail_chunks[0].width.saturating_sub(2) as usize;
    let is_harness = r.source() == entropy::UsageSource::Harness;
    let (_, ep_label, ep_col) = source_style(r.source());
    let ep_badge = if is_harness {
        " HARNESS ".to_string()
    } else {
        format!(" {ep_label} ")
    };
    let model_title = truncate_display(
        &sanitize_terminal_text(&r.model),
        w.saturating_sub(ep_badge.len() + 3).max(8),
    );
    let bar_w = w.saturating_sub(24).clamp(8, 28);
    let filled = ((m.token_share * bar_w as f64).round() as usize).min(bar_w);
    let share_bar = format!("{}{}", "█".repeat(filled), "░".repeat(bar_w - filled));

    let row_kv = |label: &'static str, val: String, val_col: Color| -> Line<'static> {
        Line::from(vec![
            Span::styled(format!("  {label:<12} "), Style::default().fg(c_muted())),
            Span::styled(val, Style::default().fg(val_col)),
        ])
    };

    let mut lines: Vec<Line<'static>> = vec![
        Line::from(vec![
            Span::raw(" "),
            Span::styled(
                model_title,
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(
                ep_badge,
                Style::default()
                    .fg(c_badge_fg())
                    .bg(ep_col)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(Span::styled(
            format!(" {}", "─".repeat(w.max(1))),
            Style::default().fg(c_border_subtle()),
        )),
    ];

    if !r.provider.is_empty() {
        lines.push(row_kv(
            if r.harness.is_empty() { "Endpoint" } else { "Harness" },
            sanitize_terminal_text(&r.provider),
            c_surface_fg(),
        ));
    }
    lines.push(Line::from(vec![
        Span::styled(format!("  {:<12} ", "Share"), Style::default().fg(c_muted())),
        Span::styled(share_bar, Style::default().fg(ep_col)),
        Span::styled(
            format!("  {:.1}%", m.token_share * 100.0),
            Style::default().fg(c_surface_fg()),
        ),
    ]));
    lines.push(row_kv(
        "Total",
        fmt_tokens_detailed(r.total_tokens()),
        c_surface_fg(),
    ));
    lines.push(row_kv(
        "  Prompt",
        format!(
            "{}  (uncached {})",
            fmt_tokens_detailed(r.prompt_tokens),
            fmt_tokens(r.uncached_prompt_tokens())
        ),
        c_surface_fg(),
    ));
    if r.cached_tokens > 0 || r.cache_write_tokens > 0 {
        let hit_note = r
            .cache_hit_ratio()
            .map(|ratio| format!(" · {:.0}% hit", ratio * 100.0))
            .unwrap_or_default();
        lines.push(row_kv(
            "  Cached",
            format!(
                "{} read · {} write{hit_note}",
                fmt_tokens(r.cached_tokens),
                fmt_tokens(r.cache_write_tokens)
            ),
            c_ok(),
        ));
    }
    lines.push(row_kv(
        "  Output",
        fmt_tokens_detailed(r.completion_tokens),
        c_surface_fg(),
    ));
    lines.push(row_kv(
        "Activity",
        format!(
            "{} session{} · {} turn{} · {} step{} · {} tool{}",
            r.sessions,
            if r.sessions == 1 { "" } else { "s" },
            r.turns,
            if r.turns == 1 { "" } else { "s" },
            r.steps,
            if r.steps == 1 { "" } else { "s" },
            r.tool_calls,
            if r.tool_calls == 1 { "" } else { "s" },
        ),
        c_surface_fg(),
    ));
    if let Some(tps) = r.avg_tokens_per_sec() {
        let secs = r.llm_ms as f64 / 1_000.0;
        lines.push(row_kv(
            "Throughput",
            format!("{tps:.1} tok/s  ({secs:.1}s LLM time)"),
            c_accent_alt(),
        ));
    }
    if r.last_used_at > 0 {
        let last = entropy::format_unix_utc(r.last_used_at)
            .replace('T', " ")
            .replace('Z', " UTC");
        lines.push(row_kv("Last used", last, c_muted()));
    }

    lines.push(Line::default());
    let harness_name = sanitize_terminal_text(&r.harness);
    let src_badge: (String, Color) = match m.pricing_source {
        entropy::PricingSource::Custom => ("custom".into(), c_accent_alt()),
        entropy::PricingSource::BuiltInApi => ("built-in API".into(), c_accent()),
        entropy::PricingSource::Reported => (format!("reported by {harness_name}"), c_harness()),
        entropy::PricingSource::Unpriced => {
            if r.is_local {
                ("local · optional".into(), c_muted())
            } else {
                ("unpriced".into(), c_muted())
            }
        }
    };
    // Harness costs are estimates: subscription plans aren't billed per token.
    let harness_note = |reported: bool| -> Line<'static> {
        let how = if reported {
            format!("Reported by {harness_name}")
        } else {
            "Priced from the API table".to_string()
        };
        Line::from(Span::styled(
            format!("  {how}; subscription use isn't billed per token."),
            Style::default().fg(c_muted()),
        ))
    };
    lines.push(Line::from(vec![
        Span::styled(
            "  Cost & Pricing  ",
            Style::default()
                .fg(c_accent())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!("[{}]", src_badge.0), Style::default().fg(src_badge.1)),
    ]));
    if let Some(pricing) = m.pricing {
        lines.push(row_kv(
            "  Rate / 1M",
            format!(
                "{} in / {} out",
                format_rate_per_mtok(pricing.input_per_mtok),
                format_rate_per_mtok(pricing.output_per_mtok),
            ),
            c_surface_fg(),
        ));
        if (pricing.cache_read_per_mtok - pricing.input_per_mtok).abs() > 1e-6
            || (pricing.cache_write_per_mtok - pricing.input_per_mtok).abs() > 1e-6
        {
            lines.push(row_kv(
                "  Cache / 1M",
                format!(
                    "{} read / {} write",
                    format_rate_per_mtok(pricing.cache_read_per_mtok),
                    format_rate_per_mtok(pricing.cache_write_per_mtok),
                ),
                c_muted(),
            ));
        }
        if let Some(tier) = pricing.long_context {
            lines.push(row_kv(
                "  Long context",
                format!(
                    "{} in / {} out above {} prompt tokens",
                    format_rate_per_mtok(tier.input_per_mtok),
                    format_rate_per_mtok(tier.output_per_mtok),
                    crate::ui::fmt_tokens(tier.above_tokens),
                ),
                c_muted(),
            ));
        }
        if let Some(usd) = m.estimated_cost_usd {
            if is_harness {
                lines.push(row_kv(
                    "  Est. cost",
                    format!("≈{}", entropy::format_usd(usd)),
                    c_harness(),
                ));
                lines.push(harness_note(!r.reported_usage.is_zero()));
            } else {
                lines.push(row_kv("  Est. cost", entropy::format_usd(usd), c_ok()));
            }
        }
        lines.push(Line::from(Span::styled(
            "  Press [c] to edit or clear custom $/1M rate.",
            Style::default().fg(c_muted()),
        )));
    } else if let (entropy::PricingSource::Reported, Some(usd)) =
        (m.pricing_source, m.estimated_cost_usd)
    {
        lines.push(row_kv(
            "  Est. cost",
            format!("≈{}", entropy::format_usd(usd)),
            c_harness(),
        ));
        lines.push(harness_note(true));
    } else if r.is_local {
        lines.push(row_kv("  Est. cost", "$0.00 (local)".into(), c_muted()));
        lines.push(Line::from(Span::styled(
            "  Press [c] to add optional $/1M cost (e.g. power / hardware).",
            Style::default().fg(c_muted()),
        )));
    } else {
        lines.push(row_kv(
            "  Est. cost",
            "— (unknown model rate)".into(),
            c_muted(),
        ));
        lines.push(Line::from(Span::styled(
            "  Press [c] to set a custom $/1M token rate.",
            Style::default().fg(c_muted()),
        )));
    }

    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: false }),
        detail_chunks[0],
    );

    if let Some(prompt) = cost_prompt
        && detail_chunks[1].height >= 3
    {
        let label = if prompt.is_local {
            " Custom local rate ($/1M tok) "
        } else {
            " Custom rate override ($/1M tok) "
        };
        let prompt_block = Block::default()
            .title(Span::styled(
                label,
                Style::default()
                    .fg(c_accent_alt())
                    .add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(c_accent_alt()))
            .style(surface_style());
        let prompt_inner = prompt_block.inner(detail_chunks[1]);
        frame.render_widget(prompt_block, detail_chunks[1]);

        let mut p_lines = vec![Line::from(vec![
            Span::styled(" $ ", Style::default().fg(c_accent())),
            Span::styled(
                prompt.input.as_str(),
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("▏", Style::default().fg(c_accent())),
        ])];
        if let Some(err) = &prompt.error {
            p_lines.push(Line::from(Span::styled(
                format!(" {err}"),
                Style::default().fg(c_err()),
            )));
        } else {
            p_lines.push(Line::from(Span::styled(
                " e.g. `0.05` or `0,05` (flat), `0.05 / 0.20` (in / out); empty clears",
                Style::default().fg(c_muted()),
            )));
        }
        frame.render_widget(Paragraph::new(p_lines), prompt_inner);
    }
}

pub(super) fn draw_entropy_overlay(
    frame: &mut Frame,
    popup: Rect,
    anim_tick: usize,
    remaining: Option<usize>,
    fullscreen: bool,
    paused: bool,
) {
    let has_color = c_accent() != Color::Reset;
    let is_paused = paused || remaining == Some(0);
    let cycle_t = (anim_tick % super::super::entropy_3d::LOOP_TICKS) as f32
        / (super::super::entropy_3d::LOOP_TICKS as f32);
    let phase = super::super::entropy_3d::EntropyPhase::from_unit(cycle_t);
    let (phase_glyph, phase_col) = match phase {
        super::super::entropy_3d::EntropyPhase::OrderPulse => ("◆", c_accent()),
        super::super::entropy_3d::EntropyPhase::Dispersion => ("✧", c_accent_alt()),
        super::super::entropy_3d::EntropyPhase::GravityWave => ("◎", c_branch()),
        super::super::entropy_3d::EntropyPhase::Reformation => ("✦", c_ok()),
    };

    if fullscreen {
        let stage_cols = (popup.width as usize).max(1);
        let stage_rows = (popup.height.saturating_sub(1) as usize).max(1);
        let braille_rows = super::super::entropy_3d::render_entropy_3d_rows_hires(
            anim_tick,
            stage_cols,
            stage_rows,
            has_color,
        );
        let mut lines: Vec<Line<'static>> = Vec::with_capacity(popup.height as usize);
        for row in braille_rows {
            lines.push(Line::from(row));
        }
        if popup.height >= 2 {
            let mut hud = vec![
                Span::styled(
                    " ❖ ENTROPY ",
                    Style::default()
                        .fg(c_accent())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("· ", Style::default().fg(c_border_subtle())),
                Span::styled(format!("{phase_glyph} "), Style::default().fg(phase_col)),
                Span::styled(
                    phase.label(),
                    Style::default().fg(blend_color(c_muted(), phase_col, 0.55)),
                ),
            ];
            if is_paused {
                hud.push(Span::styled(" · paused", Style::default().fg(c_warn())));
            }
            hud.push(Span::styled(
                if is_paused {
                    "   Space resume · r restart · f compact · Esc exit"
                } else {
                    "   Space pause · r restart · f compact · Esc exit"
                },
                Style::default().fg(c_muted()),
            ));
            lines.push(Line::from(hud).centered());
        }
        frame.render_widget(Paragraph::new(lines), popup);
        return;
    }

    let inner_w = popup.width.saturating_sub(2) as usize;
    let inner_h = popup.height.saturating_sub(2) as usize;
    let stage_cols = inner_w.saturating_sub(4).clamp(10, 26);
    let stage_rows = inner_h.saturating_sub(3).clamp(4, 7);

    let braille_rows =
        super::super::entropy_3d::render_entropy_3d_rows(anim_tick, stage_cols, stage_rows, has_color);

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(stage_rows + 3);
    lines.push(Line::default());
    let left_pad = inner_w.saturating_sub(stage_cols) / 2;
    for row in braille_rows {
        let mut spans = Vec::with_capacity(row.len() + 1);
        if left_pad > 0 {
            spans.push(Span::raw(" ".repeat(left_pad)));
        }
        spans.extend(row);
        lines.push(Line::from(spans));
    }
    lines.push(Line::default());
    let mut caption = vec![
        Span::styled(format!("{phase_glyph} "), Style::default().fg(phase_col)),
        Span::styled(
            phase.label(),
            Style::default().fg(blend_color(c_muted(), phase_col, 0.55)),
        ),
    ];
    if is_paused {
        caption.push(Span::styled("  · paused", Style::default().fg(c_muted())));
    }
    lines.push(Line::from(caption).centered());

    let block = Block::default()
        .title(Span::styled(
            " ❖ Entropy ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " f fullscreen · r replay · Esc close ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    frame.render_widget(Paragraph::new(lines).block(block), popup);
}

pub(super) fn draw_copy_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    items: &[CopyItem],
    tab: CopyFilterTab,
    filter: &str,
    selected: usize,
) {
    let mut cache = state.copy_filter_cache.borrow_mut();
    let match_indices = cache.ensure(items, tab, filter);
    let matches: Vec<&CopyItem> = match_indices.iter().map(|&idx| &items[idx]).collect();
    drop(cache);
    let title_pos = if matches.is_empty() {
        format!(" Copy · {} ", tab.label())
    } else {
        format!(
            " Copy · {} ({}/{}) ",
            tab.label(),
            selected.min(matches.len() - 1) + 1,
            matches.len()
        )
    };
    let block = Block::default()
        .title(Span::styled(
            title_pos,
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " Enter copy · Tab switch view · ↑↓ pick · type to filter · Esc close ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    if inner.height < 4 || inner.width < 12 {
        return;
    }

    let show_preview = inner.height >= 10 && !matches.is_empty();
    let preview_h = if show_preview {
        ((inner.height as usize) / 3).clamp(4, 9) as u16
    } else {
        0
    };
    let divider_h = if show_preview { 1 } else { 0 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),         // Category tabs
            Constraint::Length(1),         // Filter bar
            Constraint::Min(2),            // Matching item list
            Constraint::Length(divider_h), // Preview header
            Constraint::Length(preview_h), // Live preview
        ])
        .split(inner);

    // 1. Category tab bar with single-pass live counts.
    let mut tab_counts = [0usize; CopyFilterTab::ALL_TABS.len()];
    for item in items {
        for (idx, t) in CopyFilterTab::ALL_TABS.iter().enumerate() {
            if t.matches(item.kind) {
                tab_counts[idx] += 1;
            }
        }
    }
    let mut tab_spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    let mut tab_total = 0usize;
    for (idx, t) in CopyFilterTab::ALL_TABS.iter().enumerate() {
        if idx > 0 {
            tab_spans.push(Span::raw("  "));
        }
        let count = tab_counts[idx];
        let label = format!(" {} ({count}) ", t.label());
        if *t == tab {
            tab_total = count;
            let st = if c_accent() == Color::Reset {
                Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
            } else {
                Style::default()
                    .fg(c_badge_fg())
                    .bg(c_accent())
                    .add_modifier(Modifier::BOLD)
            };
            tab_spans.push(Span::styled(label, st));
        } else {
            tab_spans.push(Span::styled(label, Style::default().fg(c_muted())));
        }
    }
    frame.render_widget(Paragraph::new(Line::from(tab_spans)), chunks[0]);

    // 2. Filter bar.
    draw_filter_bar(frame, chunks[1], filter, tab_total, matches.len());

    // 3. List of matching items.
    if matches.is_empty() {
        let msg = if tab_total == 0 {
            format!(
                "No {} items in this session yet. Press Tab to switch view.",
                tab.label().to_ascii_lowercase()
            )
        } else {
            "No items match the current filter.".to_string()
        };
        frame.render_widget(
            Paragraph::new(format!("  {msg}")).style(Style::default().fg(c_muted())),
            chunks[2],
        );
        return;
    }

    let sel_idx = selected.min(matches.len() - 1);
    let inner_w = chunks[2].width.saturating_sub(2) as usize;
    let (win_start, win_end) =
        super::super::centered_scroll_window(matches.len(), sel_idx, chunks[2].height as usize);
    let list_items: Vec<ListItem> = matches[win_start..win_end]
        .iter()
        .enumerate()
        .map(|(off, item)| {
            let num_tag = format!("#{:<2} ", win_start + off + 1);
            let badge_color = match item.kind {
                CopyItemKind::BashSnippet => c_ok(),
                CopyItemKind::BashCommand => c_accent(),
                CopyItemKind::BashOutput => c_warn(),
                CopyItemKind::CodeBlock => c_accent_alt(),
                CopyItemKind::Response => c_branch(),
            };
            let badge_text = format!("[{}]", sanitize_terminal_text(&item.badge));
            let meta = if item.line_count > 1 {
                format!("  {}L", item.line_count)
            } else {
                let cc = if item.content.is_ascii() {
                    item.content.len()
                } else {
                    item.content.chars().count()
                };
                format!("  {cc}c")
            };
            let overhead = num_tag.width() + badge_text.width() + 2 + meta.width();
            let sum_budget = inner_w.saturating_sub(overhead).max(10);
            let shown = truncate_display(&item.summary, sum_budget);
            let pad = inner_w
                .saturating_sub(num_tag.width() + badge_text.width() + 1 + shown.width() + meta.width());
            ListItem::new(Line::from(vec![
                Span::styled(num_tag, Style::default().fg(c_muted())),
                Span::styled(
                    badge_text,
                    Style::default()
                        .fg(badge_color)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(" "),
                Span::styled(shown, Style::default().fg(c_surface_fg())),
                Span::raw(" ".repeat(pad)),
                Span::styled(meta, Style::default().fg(c_muted())),
            ]))
        })
        .collect();
    let list = List::new(list_items)
        .highlight_style(list_highlight_style())
        .highlight_symbol("▸ ");
    let mut list_state = ListState::default();
    list_state.select(Some(sel_idx.saturating_sub(win_start)));
    frame.render_stateful_widget(list, chunks[2], &mut list_state);

    // 4 & 5. Live preview pane for the selected item.
    if show_preview {
        let item = matches[sel_idx];
        let char_count = if item.content.is_ascii() {
            item.content.len()
        } else {
            item.content.chars().count()
        };
        let header_detail = match &item.context {
            Some(ctx) => format!(
                " Preview: $ {} ({}L · {}c) ",
                truncate_inline(ctx, (chunks[3].width as usize).saturating_sub(32).max(12)),
                item.line_count,
                char_count
            ),
            None => format!(
                " Preview ({} · {}L · {}c) ",
                sanitize_terminal_text(&item.badge),
                item.line_count,
                char_count
            ),
        };
        let rule_len = (chunks[3].width as usize).saturating_sub(header_detail.width() + 3);
        let divider = Line::from(vec![
            Span::styled(" ──", Style::default().fg(c_border_subtle())),
            Span::styled(header_detail, Style::default().fg(c_muted())),
            Span::styled("─".repeat(rule_len), Style::default().fg(c_border_subtle())),
        ]);
        frame.render_widget(Paragraph::new(divider), chunks[3]);

        let max_lines = chunks[4].height as usize;
        let max_cols = chunks[4].width.saturating_sub(2) as usize;
        let lang = match item.kind {
            CopyItemKind::BashSnippet | CopyItemKind::BashCommand => crate::highlight::Lang::Shell,
            CopyItemKind::CodeBlock => crate::highlight::detect_lang(&item.badge),
            CopyItemKind::BashOutput | CopyItemKind::Response => crate::highlight::Lang::Generic,
        };
        let is_code = matches!(
            item.kind,
            CopyItemKind::BashSnippet | CopyItemKind::BashCommand | CopyItemKind::CodeBlock
        );
        let bg = if is_code && c_code_bg() != Color::Reset {
            c_code_bg()
        } else {
            c_surface_bg()
        };
        let mut in_block_comment = false;
        let mut preview_raw: Vec<&str> = Vec::with_capacity(max_lines + 1);
        for raw in item.content.lines().take(max_lines + 1) {
            preview_raw.push(raw);
        }
        let overflow = preview_raw.len() > max_lines;
        let take_n = if overflow {
            max_lines.saturating_sub(1)
        } else {
            preview_raw.len()
        };
        let mut preview_lines: Vec<Line<'static>> = Vec::with_capacity(max_lines);
        for raw in preview_raw.iter().take(take_n) {
            let clean = truncate_display(raw, max_cols.max(8));
            let mut spans = vec![Span::styled(" ", Style::default().bg(bg))];
            if is_code {
                for mut sp in crate::highlight::highlight_line_stateful(lang, &clean, &mut in_block_comment) {
                    sp.style = sp.style.bg(bg);
                    spans.push(sp);
                }
            } else {
                spans.push(Span::styled(clean, Style::default().fg(c_surface_fg()).bg(bg)));
            }
            preview_lines.push(Line::from(spans));
        }
        if overflow {
            let rem = item.line_count.saturating_sub(take_n).max(1);
            preview_lines.push(Line::from(Span::styled(
                format!(" … +{rem} more line{}", if rem == 1 { "" } else { "s" }),
                Style::default().fg(c_muted()).bg(bg),
            )));
        }
        frame.render_widget(
            Paragraph::new(preview_lines).style(Style::default().bg(bg)),
            chunks[4],
        );
    }
}

pub(super) fn draw_shortcuts_overlay(frame: &mut Frame, popup: Rect, state: &AppState, scroll: usize) {
    let block = Block::default()
        .title(Span::styled(
            " Keyboard Shortcuts ",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            " ↑↓ scroll · /help commands · Esc or ? close ",
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_border_focus()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    // Remappable rows read the effective `[keybindings]` map so remaps show up here.
    let km = &state.keymap;
    let k = |id: &str| -> String {
        let label = km.label(id);
        if label.is_empty() { "(unbound)".into() } else { label }
    };
    let pair = |a: &str, b: &str| format!("{} · {}", k(a), k(b));
    let row = |keys: String, desc: &str| (keys, desc.to_string());
    let lit = |keys: &str, desc: &str| (keys.to_string(), desc.to_string());
    let subagents_desc = format!(
        "Inspect, cycle ({ALT_ARROWS_COMPACT}), cancel, or review/apply worktree patches (empty composer)"
    );
    let mut sections: Vec<(&str, Vec<(String, String)>)> = Vec::new();
    if !km.warnings.is_empty() {
        sections.push((
            "Keybinding Warnings",
            km.warnings.iter().map(|w| lit("⚠ [keybindings]", w)).collect(),
        ));
    }
    sections.extend([
        (
            "Frequent & Modes",
            vec![
                row(k("toggle_plan_mode"), "Toggle Plan (read-only) ↔ Build mode"),
                row(k("open_provider_picker"), "Switch local server, cloud API provider, or profile"),
                row(k("open_model_picker"), "Filter & switch active model"),
                row(k("open_threads"), "Open multi-thread overview (switch, close, archive)"),
                row(k("open_sessions"), "Open hierarchical sessions tree"),
                row(k("open_command_palette"), "Command palette: fuzzy-search every command, skill, agent & action"),
                row(k("open_shortcuts"), "Open this keyboard shortcuts viewer (`?` only when input is empty)"),
                lit("Remote Mac Opt", "Set `macos_option_shortcuts = true` in config.toml (or use F2–F5)"),
                lit("[keybindings]", "Remap actions in ~/.config/entropy/config.toml (e.g. open_commands_view = \"f6\")"),
                row(k("quit"), "Quit Entropy (or double-tap Ctrl+C)"),
            ],
        ),
        (
            "During a Turn",
            vec![
                lit("Enter", "Send prompt · mid-turn steer while busy · queue while connecting"),
                lit(ALT_ENTER_LABEL, "Queue follow-up message (runs after current turn completes)"),
                row(k("send_now"), "Send now: stop turn & send queued follow-ups + draft as one message"),
                lit("Esc / Ctrl+C", "Stop turn (restores prompt to edit if no edits yet) · cancel queued"),
                lit("y / p / P / v", "Allow · session prefix · save prefix · view full command/diff"),
                lit("a / n / f / ?", "Auto-allow session · deny · deny with feedback · explain bash cmd"),
                row(k("open_subagents"), &subagents_desc),
                row(k("open_commands_view"), "Expand ongoing & recent bash commands (full command + live output)"),
                row(k("toggle_sidebar"), "Collapse / restore docked right-hand Sub-agents & Commands sidebars"),
            ],
        ),
        (
            "Transcript & History",
            vec![
                row(k("open_transcript_search"), "Search inside current transcript (Enter / Shift+Enter to jump)"),
                row(k("open_history_search"), "Reverse search prompt history"),
                row(k("open_rewind"), "Rewind, fork, or compact up to any prior user turn (restores checkpoints)"),
                row(k("toggle_thinking"), "Collapse / expand model reasoning blocks"),
                row(k("toggle_tool_cards"), "Expand / collapse tool activity rows & cards (when composer empty; else line end)"),
                row(k("copy_last_response"), "Copy last assistant response to clipboard (OSC 52 + OS)"),
                row(k("enter_copy_mode"), "Vim transcript copy mode (hjkl · {/} user msgs · v/V · y yank)"),
                lit("Ctrl/Cmd+Click", "Open URL or workspace file:line directly from transcript"),
                row(k("open_copy_picker"), "Open /copy picker for latest bash commands, outputs & code blocks"),
                lit("Mouse drag", "Select & copy transcript text directly (2× word · 3× full line)"),
                row(k("open_raw_scrollback"), "Toggle borderless raw native scrollback for text selection"),
                row(
                    pair("jump_prev_user_message", "jump_next_user_message"),
                    "Jump to previous / next user message (also Alt+↓, Shift/Alt+PgUp/PgDn)",
                ),
                lit("PgUp / PgDn", "Scroll transcript (also Shift+↑/↓, Ctrl+U/D, mouse wheel, Home/End)"),
            ],
        ),
        (
            "Composer & Quick Prefixes",
            vec![
                lit("Shift+Enter / ^J", "Insert newline (or trailing `\\` + Enter; Up/Down moves rows then history)"),
                row(pair("pop_queued_prompt", "stash_draft"), "Pop queued · stash/pop draft (/stash)"),
                lit(ALT_ARROWS_LABEL, "Jump backward / forward by word (also Ctrl+← / Ctrl+→)"),
                lit("Ctrl+W / Alt+D", "Delete previous / next word (also Ctrl+Backspace, Ctrl+K, Ctrl+U)"),
                lit("Ctrl+Z / Ctrl+Y", "Undo / redo composer edits · ↑ on empty input restores a cleared draft"),
                row(k("paste_clipboard_image"), "Paste image directly from OS clipboard (also drag-and-drop path)"),
                row(k("edit_in_external_editor"), "Edit current draft in external $VISUAL / $EDITOR"),
                lit("/ · @ · !", "Slash autocomplete · @file / @file#start-end · !local shell"),
            ],
        ),
    ]);

    let desc_w = inner.width.saturating_sub(23).max(16) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    for (idx, (heading, entries)) in sections.iter().enumerate() {
        if idx > 0 {
            lines.push(Line::default());
        }
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                (*heading).to_string(),
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
        ]));
        for (keys, desc) in entries {
            let key_chip = format!(" {keys:<15} ");
            let wrapped = wrap_plain(desc, desc_w);
            for (w_idx, part) in wrapped.into_iter().enumerate() {
                if w_idx == 0 {
                    lines.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(
                            key_chip.clone(),
                            Style::default()
                                .fg(c_accent_alt())
                                .bg(c_key_bg())
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::raw("  "),
                        Span::styled(part, Style::default().fg(c_surface_fg())),
                    ]));
                } else {
                    lines.push(Line::from(vec![
                        Span::raw(" ".repeat(21)),
                        Span::styled(part, Style::default().fg(c_surface_fg())),
                    ]));
                }
            }
        }
    }

    let max_scroll = lines.len().saturating_sub(inner.height as usize);
    state.overlay_max_scroll.set(max_scroll);
    let scroll_top = scroll.min(max_scroll);
    let visible_end = (scroll_top + inner.height as usize).min(lines.len());
    let visible: Vec<Line<'static>> = lines.into_iter().skip(scroll_top).take(visible_end - scroll_top).collect();
    let has_sb = max_scroll > 0 && inner.width > 2;
    let text_area = if has_sb {
        Rect {
            width: inner.width.saturating_sub(1),
            ..inner
        }
    } else {
        inner
    };
    frame.render_widget(Paragraph::new(visible), text_area);
    if has_sb {
        super::super::render_scrollbar(frame, inner, max_scroll, scroll_top, inner.height as usize);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_diff_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    overlay_id: u64,
    title: &str,
    diff_lines: &[String],
    scroll: usize,
    is_split: bool,
    split_available: bool,
) {
    let layout_part = if !split_available {
        ""
    } else if is_split {
        " · s modal"
    } else {
        " · s split"
    };
    let block = Block::default()
        .title(Span::styled(
            format!(" {} ", sanitize_terminal_text(title)),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            format!(" ↑↓/j/k/PgUp/PgDn scroll · g/G top/end{layout_part} · c copy · Esc/q close "),
            Style::default().fg(c_muted()),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(c_accent()))
        .style(surface_style());
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let width = inner.width.saturating_sub(2).max(16) as usize;
    let theme_gen = super::super::theme_generation();

    let mut diff_cache = state.diff_cache.borrow_mut();
    if diff_cache.overlay_id != overlay_id
        || diff_cache.width != width
        || diff_cache.theme_gen != theme_gen
    {
        let mut wrapped_rendered: Vec<Line<'static>> = Vec::with_capacity(diff_lines.len());
        let style_hdr = Style::default().fg(c_accent()).add_modifier(Modifier::BOLD);
        let style_meta = Style::default().fg(c_accent_alt());
        let style_hunk = Style::default().fg(c_accent());
        let style_add = Style::default().fg(c_ok()).bg(c_diff_add_bg());
        let style_del = Style::default().fg(c_err()).bg(c_diff_del_bg());
        let style_plain = Style::default().fg(c_surface_fg());
        for raw in diff_lines {
            let style = if raw.starts_with("diff --git") {
                style_hdr
            } else if raw.starts_with("+++") || raw.starts_with("---") {
                style_meta
            } else if raw.starts_with("@@") {
                style_hunk
            } else if raw.starts_with('+') {
                style_add
            } else if raw.starts_with('-') {
                style_del
            } else {
                style_plain
            };
            let sanitized = sanitize_terminal_text_cow(raw);
            for text in wrap_with_continuation_prefix(&sanitized, width, "↳ ") {
                let clipped = truncate_display(&text, width);
                let mut spans = vec![Span::styled(clipped.clone(), style)];
                if style.bg.is_some() {
                    let w = clipped.width();
                    if w < width {
                        spans.push(Span::styled(" ".repeat(width - w), style));
                    }
                }
                wrapped_rendered.push(Line::from(spans));
            }
        }
        diff_cache.overlay_id = overlay_id;
        diff_cache.width = width;
        diff_cache.theme_gen = theme_gen;
        diff_cache.rendered = wrapped_rendered;
    }

    let total_wrapped = diff_cache.rendered.len();
    let max_scroll = total_wrapped.saturating_sub(inner.height as usize);
    state.overlay_max_scroll.set(max_scroll);
    let scroll_top = scroll.min(max_scroll);
    let visible_end = (scroll_top + inner.height as usize).min(total_wrapped);
    let rendered: Vec<Line<'static>> = diff_cache.rendered[scroll_top..visible_end].to_vec();
    drop(diff_cache);
    let text_area = if max_scroll > 0 && inner.width > 2 {
        Rect {
            width: inner.width - 1,
            ..inner
        }
    } else {
        inner
    };

    frame.render_widget(Paragraph::new(rendered), text_area);
    if max_scroll > 0 && inner.width > 2 {
        super::super::render_scrollbar(frame, inner, max_scroll, scroll_top, inner.height as usize);
    }
}

pub(super) fn draw_provider_api_key_prompt(
    frame: &mut Frame,
    popup: Rect,
    prompt: &crate::state::ProviderApiKeyPrompt,
) {
    let clean_label = sanitize_terminal_text(&prompt.option.label);
    let title = format!(" API Key · {clean_label} ");
    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(
                " Enter connect · Tab toggle save · Ctrl+R show/hide · Esc back ",
                popup.width.saturating_sub(2) as usize,
            ),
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

    let inner_w = inner.width.saturating_sub(2).max(16) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::default());
    let clean_detail = sanitize_terminal_text(&prompt.option.detail);
    lines.push(Line::from(vec![
        Span::raw(" "),
        Span::styled(
            clean_label,
            Style::default()
                .fg(c_surface_fg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "  ·  {}",
                truncate_display(&clean_detail, inner_w.saturating_sub(14).max(12))
            ),
            Style::default().fg(c_muted()),
        ),
    ]));
    let env_hint = match prompt.env_var.as_deref() {
        Some(env) => {
            let clean_env = sanitize_terminal_text(env);
            format!(" Paste your API key below (or export `{clean_env}` in your shell):")
        }
        None => " Paste your API key below:".to_string(),
    };
    lines.push(Line::from(Span::styled(
        env_hint,
        Style::default().fg(c_muted()),
    )));
    lines.push(Line::default());

    let field_budget = inner_w.saturating_sub(6).max(12);
    let display_input = if prompt.input.is_empty() {
        None
    } else if prompt.reveal {
        let clean = sanitize_terminal_text(&prompt.input);
        if clean.width() > field_budget {
            let tail_budget = field_budget.saturating_sub(1);
            let mut rev_graphemes = Vec::new();
            let mut w = 0usize;
            for g in unicode_segmentation::UnicodeSegmentation::graphemes(clean.as_str(), true).rev()
            {
                let gw = unicode_width::UnicodeWidthStr::width(g);
                if w + gw > tail_budget {
                    break;
                }
                w += gw;
                rev_graphemes.push(g);
            }
            rev_graphemes.reverse();
            let tail: String = rev_graphemes.into_iter().collect();
            Some(format!("…{tail}"))
        } else {
            Some(clean)
        }
    } else {
        let count = prompt.input.chars().count().min(field_budget);
        Some("•".repeat(count))
    };
    let field_line = match display_input {
        Some(shown) => {
            let pad = field_budget.saturating_sub(shown.width());
            Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    " › ",
                    Style::default().fg(c_accent()).bg(c_user_bg()),
                ),
                Span::styled(
                    shown,
                    Style::default()
                        .fg(c_user_fg())
                        .bg(c_user_bg())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("▏", Style::default().fg(c_accent()).bg(c_user_bg())),
                Span::styled(" ".repeat(pad), Style::default().bg(c_user_bg())),
            ])
        }
        None => {
            let placeholder = truncate_display("Paste or type API key…", field_budget);
            let pad = field_budget.saturating_sub(placeholder.width());
            Line::from(vec![
                Span::raw(" "),
                Span::styled(
                    " › ",
                    Style::default().fg(c_accent()).bg(c_user_bg()),
                ),
                Span::styled("▏", Style::default().fg(c_accent()).bg(c_user_bg())),
                Span::styled(placeholder, Style::default().fg(c_muted()).bg(c_user_bg())),
                Span::styled(" ".repeat(pad), Style::default().bg(c_user_bg())),
            ])
        }
    };
    lines.push(field_line);
    lines.push(Line::default());

    let (checkbox, save_label, save_color) = if prompt.save_to_global {
        (
            "[x]",
            " Save key to ~/.config/entropy/config.toml (0600)",
            c_ok(),
        )
    } else {
        (
            "[ ]",
            " Use for this session only (press Tab to save in ~/.config/entropy/config.toml)",
            c_muted(),
        )
    };
    lines.push(Line::from(vec![
        Span::raw(" "),
        Span::styled(
            checkbox,
            Style::default()
                .fg(if prompt.save_to_global { c_ok() } else { c_accent() })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(save_label, Style::default().fg(save_color)),
    ]));

    if let Some(err) = prompt.error.as_deref() {
        lines.push(Line::default());
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(
                sanitize_terminal_text(err),
                Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
            ),
        ]));
    }

    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .style(surface_style()),
        inner,
    );
}

pub(super) fn draw_skill_detail_overlay(
    frame: &mut Frame,
    popup: Rect,
    state: &AppState,
    items: &[entropy::Skill],
    selected: usize,
    scroll: usize,
) {
    let idx = selected.min(items.len().saturating_sub(1));
    let Some(skill) = items.get(idx) else {
        return;
    };
    let clean_name = sanitize_terminal_text(&skill.name);
    let sibling_tag = if items.len() > 1 {
        format!(" ({}/{})", idx + 1, items.len())
    } else {
        String::new()
    };
    let title = format!(" Skill · /{clean_name}{sibling_tag} ");
    let nav_hint = if items.len() > 1 {
        " ↑↓/PgUp/PgDn scroll · [ ] prev/next · Enter insert `/skill` · ←/Esc back "
    } else {
        " ↑↓/PgUp/PgDn scroll · Enter insert `/skill` · ←/Esc back "
    };
    let block = Block::default()
        .title(Span::styled(
            truncate_display(&title, popup.width.saturating_sub(2) as usize),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            truncate_display(nav_hint, popup.width.saturating_sub(2) as usize),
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

    let text_width = inner.width.saturating_sub(1).max(16) as usize;
    let theme_gen = super::super::theme_generation();
    {
        let mut cache = state.skill_detail_cache.borrow_mut();
        let hit = cache.valid
            && cache.skill_path == skill.path
            && cache.instructions_len == skill.instructions.len()
            && cache.width == text_width
            && cache.theme_gen == theme_gen;
        if !hit {
            let mut lines: Vec<Line<'static>> = Vec::new();
            let display_path = sanitize_terminal_text(&skill.path.display().to_string());
            lines.push(Line::from(vec![
                Span::styled(
                    format!("/{clean_name}"),
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                ),
                Span::raw("  "),
                Span::styled(
                    format!("[{}]", skill.scope.label()),
                    Style::default().fg(c_accent_alt()),
                ),
            ]));
            for wrapped_src in wrap_plain(&format!("Source: {display_path}"), text_width) {
                lines.push(Line::from(Span::styled(
                    wrapped_src,
                    Style::default().fg(c_muted()),
                )));
            }
            if !skill.description.trim().is_empty() {
                let clean_desc = sanitize_terminal_text(&skill.description);
                for (idx, wrapped_desc) in
                    wrap_plain(&format!("Summary: {clean_desc}"), text_width)
                        .into_iter()
                        .enumerate()
                {
                    if idx == 0 {
                        if let Some(rest) = wrapped_desc.strip_prefix("Summary: ") {
                            lines.push(Line::from(vec![
                                Span::styled("Summary: ", Style::default().fg(c_muted())),
                                Span::styled(
                                    rest.to_string(),
                                    Style::default().fg(c_surface_fg()),
                                ),
                            ]));
                        } else {
                            lines.push(Line::from(Span::styled(
                                wrapped_desc,
                                Style::default().fg(c_surface_fg()),
                            )));
                        }
                    } else {
                        lines.push(Line::from(Span::styled(
                            wrapped_desc,
                            Style::default().fg(c_surface_fg()),
                        )));
                    }
                }
            }
            lines.push(Line::from(Span::styled(
                "─".repeat(text_width),
                Style::default().fg(c_border_subtle()),
            )));
            lines.push(Line::default());

            let body_text = sanitize_terminal_multiline(&skill.instructions);
            if body_text.trim().is_empty() {
                lines.push(Line::from(Span::styled(
                    "(This skill has no instruction body.)",
                    Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
                )));
            } else {
                for row in render_markdown_rows(&body_text, text_width) {
                    let adapted: Vec<Span<'static>> = row
                        .into_iter()
                        .map(|mut sp| {
                            if sp.style.fg.is_none() || sp.style.fg == Some(Color::Reset) {
                                sp.style = sp.style.fg(c_surface_fg());
                            }
                            sp
                        })
                        .collect();
                    lines.push(Line::from(adapted));
                }
            }
            cache.valid = true;
            cache.skill_path = skill.path.clone();
            cache.instructions_len = skill.instructions.len();
            cache.width = text_width;
            cache.theme_gen = theme_gen;
            cache.lines = lines;
        }
    }

    let cache = state.skill_detail_cache.borrow();
    let total = cache.lines.len();
    let view_h = inner.height as usize;
    let max_scroll = total.saturating_sub(view_h);
    state.overlay_max_scroll.set(max_scroll);
    let clamped_scroll = scroll.min(max_scroll);
    let text_area = if total > view_h && inner.width > 2 {
        Rect {
            width: inner.width.saturating_sub(1),
            ..inner
        }
    } else {
        inner
    };
    let visible: Vec<Line<'static>> = cache
        .lines
        .iter()
        .skip(clamped_scroll)
        .take(view_h)
        .cloned()
        .collect();
    frame.render_widget(Paragraph::new(visible), text_area);
    if total > view_h && inner.width > 2 {
        super::super::render_scrollbar(frame, inner, max_scroll, clamped_scroll, view_h);
    }
}
