"""Zero-dependency Min/Avg/Max range-whisker chart generators (SVG, HTML, Markdown ASCII)."""

from __future__ import annotations

import html
from typing import Any

# Colorblind-friendly palette keyed by harness name (fallback cycles deterministically).
HARNESS_COLORS: dict[str, str] = {
    "entropy": "#2563eb",
    "entropy-minimal": "#0ea5e9",
    "entropy-hashline": "#4f46e5",
    "entropy-baseline": "#64748b",
    "entropy-fixed": "#16a34a",
    "claude": "#d97706",
    "codex": "#059669",
    "opencode": "#7c3aed",
    "pi": "#dc2626",
    "omp": "#0891b2",
    "vibe": "#ea580c",
    "a0lite": "#db2777",
    "freehand": "#14b8a6",
}
FALLBACK_PALETTE: list[str] = [
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#dc2626",
    "#0891b2",
    "#db2777",
    "#4f46e5",
]


def _color_for(harness: str, index: int) -> str:
    return HARNESS_COLORS.get(harness, FALLBACK_PALETTE[index % len(FALLBACK_PALETTE)])


def _multi_model_harnesses(entries: list[dict[str, Any]]) -> set[str]:
    models_by_harness: dict[str, set[str]] = {}
    for entry in entries:
        h = str(entry.get("harness", ""))
        m = str(entry.get("model") or "")
        models_by_harness.setdefault(h, set()).add(m)
    return {h for h, ms in models_by_harness.items() if len(ms) > 1}


def _entry_label(entry: dict[str, Any], multi_model: set[str]) -> str:
    harness = str(entry.get("harness", ""))
    model = str(entry.get("model") or "").strip()
    if harness in multi_model and model:
        return f"{harness} [{model}]"
    return harness


def _fmt_tok(val: float) -> str:
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"{val / 1_000:.1f}k"
    return f"{val:.0f}"


def _fmt_metric(val: float | None, unit: str) -> str:
    if val is None:
        return "—"
    if unit == "%":
        return f"{val:.1f}%"
    if unit == "s":
        return f"{val:.1f}s"
    if unit == "tok":
        return _fmt_tok(val)
    return f"{val:.2f}"


def _ascii_whisker_bar(
    min_v: float,
    avg_v: float,
    max_v: float,
    scale_max: float,
    width: int = 34,
) -> str:
    """Renders a Unicode bar for `avg_v` overlaid with a thin `─` min..max whisker line."""
    if scale_max <= 0:
        return " " * width

    def pos(v: float) -> int:
        return max(0, min(width - 1, int(round((v / scale_max) * (width - 1)))))

    avg_end = max(0, min(width, int(round((avg_v / scale_max) * width))))
    p_min = pos(min_v)
    p_avg = pos(avg_v)
    p_max = pos(max_v)

    chars = [" "] * width
    for i in range(avg_end):
        chars[i] = "█"

    if p_max > p_min:
        for i in range(p_min, p_max + 1):
            chars[i] = "═" if i < avg_end else "─"
        chars[p_min] = "├"
        chars[p_max] = "┤"
        chars[p_avg] = "┼"
    elif avg_end == 0 and avg_v > 0:
        chars[0] = "▏"
    return "".join(chars)


def render_ascii_range_charts(
    agg: list[dict[str, Any]],
    harness_agg: list[dict[str, Any]],
) -> str:
    """Renders compact Unicode Min/Avg/Max range-whisker graphs for Markdown/terminal output."""
    if not agg:
        return ""
    lines: list[str] = [
        "## Visual Range Charts (Avg Bar + Thin Min–Max Whisker)",
        "",
        "Legend: `█` = average (mean), `├────┼────┤` = thin line spanning `min` to `max` (`┼` = average).",
        "",
    ]

    if harness_agg:
        multi_overall = _multi_model_harnesses(harness_agg)
        lines.append("### Overall Across Scenarios")
        lines.append("```text")
        metrics = [
            ("Cache Hit %", "min_cache_hit_pct", "mean_cache_hit_pct", "max_cache_hit_pct", "%", 100.0),
            ("Elapsed Time (s)", "min_elapsed_s", "mean_elapsed_s", "max_elapsed_s", "s", None),
            (
                "Cumulative Prompt Tokens",
                "min_cumulative_prompt_tokens",
                "mean_cumulative_prompt_tokens",
                "max_cumulative_prompt_tokens",
                "tok",
                None,
            ),
        ]
        name_w = max((len(_entry_label(h, multi_overall)) for h in harness_agg), default=8)
        for title, k_min, k_avg, k_max, unit, fixed_max in metrics:
            valid = [h for h in harness_agg if h.get(k_avg) is not None]
            if not valid:
                continue
            scale_max = fixed_max if fixed_max is not None else max(
                float(h[k_max]) for h in valid
            ) or 1.0
            lines.append(f"{title}:")
            for h in valid:
                mn = float(h[k_min])
                av = float(h[k_avg])
                mx = float(h[k_max])
                bar = _ascii_whisker_bar(mn, av, mx, scale_max)
                lines.append(
                    f"  {_entry_label(h, multi_overall).ljust(name_w)}  [{bar}]  "
                    f"min {_fmt_metric(mn, unit)} | avg {_fmt_metric(av, unit)} | max {_fmt_metric(mx, unit)}"
                )
            lines.append("")
        lines.append("```")
        lines.append("")

    # Per-scenario breakdown
    by_scen: dict[str, list[dict[str, Any]]] = {}
    for item in agg:
        by_scen.setdefault(str(item["scenario"]), []).append(item)

    lines.append("### Per-Scenario Min / Avg / Max Breakdown")
    lines.append("```text")
    for scen_id, items in by_scen.items():
        multi_scen = _multi_model_harnesses(items)
        name_w = max((len(_entry_label(x, multi_scen)) for x in items), default=8)
        lines.append(f"[{scen_id}]")
        max_el = max((float(x.get("max_elapsed_s") or 0.0) for x in items), default=1.0) or 1.0
        for x in items:
            pass_tag = f"{x['passed']}/{x['trials']}"
            el_bar = _ascii_whisker_bar(
                float(x["min_elapsed_s"]),
                float(x["mean_elapsed_s"]),
                float(x["max_elapsed_s"]),
                max_el,
                width=22,
            )
            ch_avg = x.get("mean_cache_hit_pct")
            if ch_avg is not None:
                ch_str = (
                    f"cache {float(x['min_cache_hit_pct']):4.1f}%/"
                    f"{float(ch_avg):4.1f}%/{float(x['max_cache_hit_pct']):4.1f}%"
                )
            else:
                ch_str = "cache —"
            lines.append(
                f"  {_entry_label(x, multi_scen).ljust(name_w)} ({pass_tag})  "
                f"time [{el_bar}] {float(x['min_elapsed_s']):.1f}/{float(x['mean_elapsed_s']):.1f}/{float(x['max_elapsed_s']):.1f}s  "
                f"{ch_str}  "
                f"tok {_fmt_tok(float(x['min_cumulative_prompt_tokens']))}/"
                f"{_fmt_tok(float(x['mean_cumulative_prompt_tokens']))}/"
                f"{_fmt_tok(float(x['max_cumulative_prompt_tokens']))}"
            )
        lines.append("")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _svg_panel(
    x0: float,
    y0: float,
    width: float,
    title: str,
    subtitle: str,
    entries: list[dict[str, Any]],
    k_min: str,
    k_avg: str,
    k_max: str,
    unit: str,
    fixed_max: float | None,
    harness_index: dict[str, int],
) -> tuple[str, float]:
    """Draws one clean SVG card with avg bars and thin min–max range whisker lines."""
    row_h = 32.0
    pad_top = 48.0
    pad_bottom = 26.0
    valid = [e for e in entries if e.get(k_avg) is not None]
    multi_model = _multi_model_harnesses(valid)

    def _row_label(entry: dict[str, Any]) -> str:
        pass_badge = (
            f" ({entry['passed']}/{entry['trials']})"
            if "passed" in entry and "trials" in entry
            else ""
        )
        return _entry_label(entry, multi_model) + pass_badge

    max_label_chars = max((len(_row_label(e)) for e in valid), default=12)
    label_w = max(128.0, min(260.0, max_label_chars * 7.2 + 22.0))
    value_w = 178.0
    bar_x = x0 + label_w
    bar_w = max(80.0, width - label_w - value_w - 18.0)

    panel_h = pad_top + max(1, len(valid)) * row_h + pad_bottom

    if fixed_max is not None:
        scale_max = fixed_max
    else:
        raw_max = max((float(e[k_max]) for e in valid), default=1.0)
        scale_max = raw_max * 1.12 if raw_max > 0 else 1.0

    parts: list[str] = [
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{width:.1f}" height="{panel_h:.1f}" '
        f'rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{x0 + 14:.1f}" y="{y0 + 22:.1f}" font-size="13" font-weight="700" fill="#0f172a">'
        f"{html.escape(title)}</text>",
        f'<text x="{x0 + 14:.1f}" y="{y0 + 37:.1f}" font-size="10.5" fill="#64748b">'
        f"{html.escape(subtitle)}</text>",
    ]

    # Vertical gridlines (0%, 25%, 50%, 75%, 100%)
    grid_top = y0 + pad_top - 4.0
    grid_bot = y0 + panel_h - pad_bottom + 2.0
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = bar_x + frac * bar_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{grid_top:.1f}" x2="{gx:.1f}" y2="{grid_bot:.1f}" '
            f'stroke="#f1f5f9" stroke-width="1"/>'
        )
        tick_label = _fmt_metric(scale_max * frac, unit)
        parts.append(
            f'<text x="{gx:.1f}" y="{grid_bot + 13:.1f}" font-size="9.5" text-anchor="middle" fill="#94a3b8">'
            f"{html.escape(tick_label)}</text>"
        )

    for idx, entry in enumerate(valid):
        ry = y0 + pad_top + idx * row_h
        cy = ry + row_h * 0.5
        harness = str(entry["harness"])
        color = _color_for(harness, harness_index.get(harness, idx))

        mn = float(entry[k_min])
        av = float(entry[k_avg])
        mx = float(entry[k_max])

        x_min = bar_x + max(0.0, min(1.0, mn / scale_max)) * bar_w
        x_avg = bar_x + max(0.0, min(1.0, av / scale_max)) * bar_w
        x_max = bar_x + max(0.0, min(1.0, mx / scale_max)) * bar_w

        # Harness label + pass badge if present
        parts.append(
            f'<text x="{bar_x - 10:.1f}" y="{cy + 4:.1f}" font-size="11.5" font-weight="600" '
            f'text-anchor="end" fill="#1e293b">{html.escape(_row_label(entry))}</text>'
        )

        # Average bar (soft translucent fill with crisp colored left-to-avg bar)
        bw = max(2.0, x_avg - bar_x)
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{cy - 8.5:.1f}" width="{bw:.1f}" height="17" '
            f'rx="3" fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-opacity="0.65" stroke-width="1"/>'
        )

        # Thin min-to-max range whisker line + end caps + average dot
        parts.append(
            f'<line class="minmax-whisker" x1="{x_min:.1f}" y1="{cy:.1f}" x2="{x_max:.1f}" y2="{cy:.1f}" '
            f'stroke="#0f172a" stroke-width="1.5" stroke-linecap="round"/>'
        )
        parts.append(
            f'<line x1="{x_min:.1f}" y1="{cy - 5.0:.1f}" x2="{x_min:.1f}" y2="{cy + 5.0:.1f}" '
            f'stroke="#0f172a" stroke-width="1.5"/>'
        )
        parts.append(
            f'<line x1="{x_max:.1f}" y1="{cy - 5.0:.1f}" x2="{x_max:.1f}" y2="{cy + 5.0:.1f}" '
            f'stroke="#0f172a" stroke-width="1.5"/>'
        )
        parts.append(
            f'<circle cx="{x_avg:.1f}" cy="{cy:.1f}" r="3.4" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
        )

        # Explicit Min / Avg / Max readout
        readout = f"{_fmt_metric(av, unit)} ({_fmt_metric(mn, unit)}–{_fmt_metric(mx, unit)})"
        parts.append(
            f'<text x="{bar_x + bar_w + 10:.1f}" y="{cy + 4:.1f}" font-size="10.5" fill="#334155">'
            f"{html.escape(readout)}</text>"
        )

    return "\n".join(parts), panel_h


def render_svg_report(
    agg: list[dict[str, Any]],
    harness_agg: list[dict[str, Any]],
    title: str = "Benchmark Results — Avg Bar with Min–Max Range Whiskers",
) -> str:
    """Renders a standalone SVG chart showing Avg bars and thin Min–Max lines for each harness."""
    all_harnesses: list[str] = []
    for item in harness_agg + agg:
        h = str(item.get("harness", ""))
        if h and h not in all_harnesses:
            all_harnesses.append(h)
    harness_index = {h: i for i, h in enumerate(all_harnesses)}

    svg_w = 1120.0
    margin = 20.0
    gutter = 16.0
    col_w = (svg_w - 2 * margin - gutter) / 2.0

    chunks: list[str] = []
    y = 22.0

    # Header
    chunks.append(
        f'<text x="{margin:.1f}" y="{y + 16:.1f}" font-size="18" font-weight="800" fill="#0f172a">'
        f"{html.escape(title)}</text>"
    )
    chunks.append(
        f'<text x="{margin:.1f}" y="{y + 35:.1f}" font-size="11.5" fill="#475569">'
        "Shaded bar &amp; dot = average (mean) across trials · thin dark whisker line (├─●─┤) = min to max spread</text>"
    )
    y += 52.0

    # Overall summary panels (2x2 grid)
    if harness_agg:
        p1, h1 = _svg_panel(
            margin,
            y,
            col_w,
            "Overall Cache Hit %",
            "Higher is better · avg bar with min–max range",
            harness_agg,
            "min_cache_hit_pct",
            "mean_cache_hit_pct",
            "max_cache_hit_pct",
            "%",
            100.0,
            harness_index,
        )
        p2, h2 = _svg_panel(
            margin + col_w + gutter,
            y,
            col_w,
            "Overall Elapsed Time (s)",
            "Lower is better · avg bar with min–max range",
            harness_agg,
            "min_elapsed_s",
            "mean_elapsed_s",
            "max_elapsed_s",
            "s",
            None,
            harness_index,
        )
        chunks.extend([p1, p2])
        y += max(h1, h2) + gutter

        p3, h3 = _svg_panel(
            margin,
            y,
            col_w,
            "Overall Cumulative Prompt Tokens",
            "Lower is better · avg bar with min–max range",
            harness_agg,
            "min_cumulative_prompt_tokens",
            "mean_cumulative_prompt_tokens",
            "max_cumulative_prompt_tokens",
            "tok",
            None,
            harness_index,
        )
        p4, h4 = _svg_panel(
            margin + col_w + gutter,
            y,
            col_w,
            "Overall Peak Prompt Tokens",
            "Lower is better · avg bar with min–max range",
            harness_agg,
            "min_peak_prompt_tokens",
            "mean_peak_prompt_tokens",
            "max_peak_prompt_tokens",
            "tok",
            None,
            harness_index,
        )
        chunks.extend([p3, p4])
        y += max(h3, h4) + 24.0

    # Per-scenario panels (Cache Hit % on left, Elapsed Time on right for each scenario)
    by_scen: dict[str, list[dict[str, Any]]] = {}
    for item in agg:
        by_scen.setdefault(str(item["scenario"]), []).append(item)

    if by_scen:
        chunks.append(
            f'<text x="{margin:.1f}" y="{y + 14:.1f}" font-size="14.5" font-weight="700" fill="#0f172a">'
            "Per-Scenario Breakdown (Min / Avg / Max)</text>"
        )
        y += 26.0

        for scen_id, items in by_scen.items():
            left_svg, lh = _svg_panel(
                margin,
                y,
                col_w,
                f"{scen_id} — Cache Hit %",
                "avg (min–max) across trials",
                items,
                "min_cache_hit_pct",
                "mean_cache_hit_pct",
                "max_cache_hit_pct",
                "%",
                100.0,
                harness_index,
            )
            right_svg, rh = _svg_panel(
                margin + col_w + gutter,
                y,
                col_w,
                f"{scen_id} — Elapsed Time (s)",
                "avg (min–max) across trials",
                items,
                "min_elapsed_s",
                "mean_elapsed_s",
                "max_elapsed_s",
                "s",
                None,
                harness_index,
            )
            chunks.extend([left_svg, right_svg])
            y += max(lh, rh) + gutter

    total_h = y + 12.0
    body = "\n".join(chunks)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w:.0f}" height="{total_h:.0f}" '
        f'viewBox="0 0 {svg_w:.0f} {total_h:.0f}" '
        f'style="font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:#f8fafc;">\n'
        f'<rect x="0" y="0" width="{svg_w:.0f}" height="{total_h:.0f}" fill="#f8fafc"/>\n'
        f"{body}\n"
        "</svg>\n"
    )


def _fmt_failure_breakdown_html(item: dict[str, Any]) -> str:
    fb = item.get("failure_breakdown")
    if not isinstance(fb, dict):
        return "—"
    labels = [
        ("logic_fail", "logic"),
        ("max_steps", "max-steps"),
        ("context_error", "ctx-err"),
        ("timeout", "timeout"),
        ("harness_error", "harness-err"),
    ]
    to_steps = item.get("timeout_mean_steps")
    parts: list[str] = []
    for key, label in labels:
        n = int(fb.get(key, 0))
        if n <= 0:
            continue
        if key == "timeout" and to_steps is not None:
            parts.append(f"{n} {label} ({float(to_steps):.0f}st)")
        else:
            parts.append(f"{n} {label}")
    return ", ".join(parts) if parts else "—"


def render_html_report(
    agg: list[dict[str, Any]],
    harness_agg: list[dict[str, Any]],
    svg_markup: str,
    title: str = "Entropy Context-Bench Multi-Trial Report",
    baseline_comparison: dict[str, Any] | None = None,
) -> str:
    """Renders a self-contained HTML dashboard embedding the Min/Avg/Max SVG charts and tables."""
    table_rows: list[str] = []
    for item in sorted(agg, key=lambda x: (str(x["scenario"]), -float(x["blended_score"]), str(x["harness"]))):
        pass_pct = float(item["pass_rate"]) * 100.0
        trials_n = int(item["trials"])
        passed_n = int(item["passed"])
        pass_cls = "pass" if trials_n > 0 and passed_n == trials_n else ("warn" if passed_n > 0 else "fail")
        ch_str = (
            f"{float(item['min_cache_hit_pct']):.1f}% / "
            f"<strong>{float(item['mean_cache_hit_pct']):.1f}%</strong> / "
            f"{float(item['max_cache_hit_pct']):.1f}%"
            if item.get("mean_cache_hit_pct") is not None
            else "—"
        )
        el_str = (
            f"{float(item['min_elapsed_s']):.1f}s / "
            f"<strong>{float(item['mean_elapsed_s']):.1f}s</strong> / "
            f"{float(item['max_elapsed_s']):.1f}s"
        )
        tok_str = (
            f"{int(item['min_cumulative_prompt_tokens']):,} / "
            f"<strong>{float(item['mean_cumulative_prompt_tokens']):,.0f}</strong> / "
            f"{int(item['max_cumulative_prompt_tokens']):,}"
        )
        peak_str = (
            f"{int(item['min_peak_prompt_tokens']):,} / "
            f"<strong>{float(item['mean_peak_prompt_tokens']):,.0f}</strong> / "
            f"{int(item['max_peak_prompt_tokens']):,}"
        )
        fail_str = html.escape(_fmt_failure_breakdown_html(item))
        steps_str = (
            f"{int(item['min_steps'])} / <strong>{float(item['mean_steps']):.1f}</strong> / {int(item['max_steps'])}"
            if item.get("mean_steps") is not None
            else "—"
        )
        table_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(item['scenario']))}</code></td>"
            f"<td><strong>{html.escape(str(item['harness']))}</strong></td>"
            f"<td><code>{html.escape(str(item.get('model') or '—'))}</code></td>"
            f'<td class="{pass_cls}">{item["passed"]}/{item["trials"]} ({pass_pct:.0f}%)</td>'
            f"<td>{fail_str}</td>"
            f"<td class=\"num\">{steps_str}</td>"
            f"<td class=\"num\">{ch_str}</td>"
            f"<td class=\"num\">{el_str}</td>"
            f"<td class=\"num\">{peak_str}</td>"
            f"<td class=\"num\">{tok_str}</td>"
            f"<td class=\"num\">{float(item['blended_score']):.4f}</td>"
            "</tr>"
        )

    baseline_html = ""
    if baseline_comparison is not None:
        base = baseline_comparison["baseline"]
        chal = baseline_comparison["challenger"]
        verdict = str(baseline_comparison["verdict"]).upper()
        baseline_html = (
            '<div class="card"><h2>Baseline Comparison</h2>'
            f"<p><strong>Baseline:</strong> {base['passed']}/{base['trials']} ({base['pass_rate'] * 100:.1f}%), "
            f"mean tokens {base['mean_total_tokens']:,.0f}, blended {base['blended_score']:.4f}<br/>"
            f"<strong>Challenger:</strong> {chal['passed']}/{chal['trials']} ({chal['pass_rate'] * 100:.1f}%), "
            f"mean tokens {chal['mean_total_tokens']:,.0f}, blended {chal['blended_score']:.4f}<br/>"
            f"<strong>Delta:</strong> <code>{baseline_comparison['blended_delta']:+.4f}</code> → "
            f"<strong>{html.escape(verdict)}</strong></p></div>"
        )

    overall_cards = ""
    if harness_agg:
        multi_cards = _multi_model_harnesses(harness_agg)
        cards: list[str] = []
        for h in harness_agg:
            ch = (
                f"{float(h['mean_cache_hit_pct']):.1f}% ({float(h['min_cache_hit_pct']):.1f}–{float(h['max_cache_hit_pct']):.1f}%)"
                if h.get("mean_cache_hit_pct") is not None
                else "—"
            )
            fail_summary = _fmt_failure_breakdown_html(h)
            fail_line = (
                f'<div class="kpi-sub">Fails: {html.escape(fail_summary)}</div>'
                if fail_summary != "—"
                else '<div class="kpi-sub">Fails: 0</div>'
            )
            steps_line = (
                f'<div class="kpi-sub">Steps: {float(h["mean_steps"]):.1f} ({int(h["min_steps"])}–{int(h["max_steps"])})</div>'
                if h.get("mean_steps") is not None
                else ""
            )
            cards.append(
                '<div class="kpi">'
                f'<div class="kpi-title">{html.escape(_entry_label(h, multi_cards))}</div>'
                f'<div class="kpi-main">{h["passed"]}/{h["trials"]} ({float(h["pass_rate"]) * 100:.1f}%)</div>'
                f'{fail_line}'
                f'{steps_line}'
                f'<div class="kpi-sub">Cache: {ch}</div>'
                f'<div class="kpi-sub">Time: {float(h["mean_elapsed_s"]):.1f}s ({float(h["min_elapsed_s"]):.1f}–{float(h["max_elapsed_s"]):.1f}s)</div>'
                f'<div class="kpi-sub">Cum Tok: {_fmt_tok(float(h["mean_cumulative_prompt_tokens"]))} ({_fmt_tok(float(h["min_cumulative_prompt_tokens"]))}–{_fmt_tok(float(h["max_cumulative_prompt_tokens"]))})</div>'
                "</div>"
            )
        overall_cards = f'<div class="kpi-grid">{"".join(cards)}</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{ margin: 0; padding: 24px; background: #f8fafc; color: #0f172a;
          font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  .wrap {{ max-width: 1160px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px; font-size: 22px; }}
  h2 {{ margin: 0 0 12px; font-size: 16px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .kpi-title {{ font-size: 13px; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-main {{ font-size: 22px; font-weight: 800; color: #0f172a; margin: 4px 0 6px; }}
  .kpi-sub {{ font-size: 12px; color: #334155; line-height: 1.5; }}
  .chart-box {{ overflow-x: auto; }}
  .chart-box svg {{ display: block; width: 100%; height: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #334155; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pass {{ color: #15803d; font-weight: 700; }}
  .warn {{ color: #b45309; font-weight: 700; }}
  .fail {{ color: #b91c1c; font-weight: 700; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  {overall_cards}
  {baseline_html}
  <div class="card chart-box">
    {svg_markup}
  </div>
  <div class="card">
    <h2>Per-Scenario Min / Avg / Max Table</h2>
    <table>
      <thead>
        <tr>
          <th>Scenario</th>
          <th>Harness</th>
          <th>Model</th>
          <th>Pass</th>
          <th>Fail Breakdown</th>
          <th class="num">Steps (Min / Avg / Max)</th>
          <th class="num">Cache Hit % (Min / Avg / Max)</th>
          <th class="num">Elapsed (Min / Avg / Max)</th>
          <th class="num">Peak Tok (Min / Avg / Max)</th>
          <th class="num">Cum. Prompt Tok (Min / Avg / Max)</th>
          <th class="num">Blended</th>
        </tr>
      </thead>
      <tbody>
        {"".join(table_rows)}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
