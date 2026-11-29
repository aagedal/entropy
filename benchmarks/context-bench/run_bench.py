#!/usr/bin/env python3
"""
Reproducible multi-harness context-use benchmark runner & Markdown report generator.

Measures real server-tokenized context overhead, tool schema bloat, cumulative prompt tokens,
peak context usage, and KV/prompt cache hit rates across coding agent harnesses on realistic
coding scenarios (not just "hi").

Supports:
  - Recording-proxy harnesses: entropy, claude (via ANTHROPIC_BASE_URL), pi, opencode, codex
  - Native telemetry imports (--import-telemetry): e.g. Antigravity or any closed-source harness
    whose traffic cannot be routed through a plain localhost HTTP proxy.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from proxy import start_proxy_in_thread

SCENARIOS: dict[str, dict[str, str]] = {
    "S1-cold-question": {
        "title": "Cold-start coding question",
        "prompt": (
            "Explain how Entropy keeps prompt prefixes byte-identical across Stage 1 pruning epochs. "
            "Cite the exact file path and function name in 3-5 concise bullet points."
        ),
    },
    "S2-multi-read-explore": {
        "title": "Multi-file codebase trace (5-10 tool calls)",
        "prompt": (
            "Trace how a tool call flows from SSE stream parsing through approval checks, "
            "lifecycle hooks, tool execution, and chat persistence in crates/entropy/src/. "
            "List each file and function in execution order."
        ),
    },
    "S3-long-context-pressure": {
        "title": "Long-session context pressure (broad survey)",
        "prompt": (
            "Inspect every Rust source file in crates/entropy/src/ and produce a concise Markdown "
            "table with columns: Module, Key Public Types, Role in Context/Reliability."
        ),
    },
}


def summarize_trace(
    records: list[dict[str, Any]],
    harness: str,
    scenario: str,
    model_fallback: str = "",
    elapsed_s: float = 0.0,
    measurement_source: str = "proxy",
) -> dict[str, Any]:
    """Computes headline context-efficiency metrics from a single harness+scenario trace."""
    if not records:
        return {
            "harness": harness,
            "scenario": scenario,
            "model": model_fallback,
            "source": measurement_source,
            "steps": 0,
            "step0_prompt_tokens": 0,
            "peak_prompt_tokens": 0,
            "cumulative_prompt_tokens": 0,
            "cumulative_completion_tokens": 0,
            "cumulative_cached_tokens": 0,
            "cumulative_cache_write_tokens": 0,
            "cache_hit_pct": None,
            "tool_count": 0,
            "tools_chars": 0,
            "system_chars": 0,
            "elapsed_s": round(elapsed_s, 2),
        }

    first = records[0]
    prompt_list = [int(r.get("prompt_tokens") or 0) for r in records]
    comp_list = [int(r.get("completion_tokens") or 0) for r in records]
    cached_list = [int(r.get("cached_tokens") or 0) for r in records]
    write_list = [int(r.get("cache_write_tokens") or 0) for r in records]

    cum_prompt = sum(prompt_list)
    cum_cached = sum(cached_list)
    cache_hit_pct = (
        round((min(cum_cached, cum_prompt) / cum_prompt) * 100.0, 1)
        if cum_prompt > 0 and cum_cached > 0
        else None
    )

    return {
        "harness": harness,
        "scenario": scenario,
        "model": str(first.get("model") or model_fallback),
        "source": measurement_source,
        "steps": len(records),
        "step0_prompt_tokens": prompt_list[0],
        "peak_prompt_tokens": max(prompt_list),
        "cumulative_prompt_tokens": cum_prompt,
        "cumulative_completion_tokens": sum(comp_list),
        "cumulative_cached_tokens": cum_cached,
        "cumulative_cache_write_tokens": sum(write_list),
        "cache_hit_pct": cache_hit_pct,
        "tool_count": int(first.get("tool_count") or 0),
        "tools_chars": int(first.get("tools_chars") or 0),
        "system_chars": int(first.get("system_chars") or 0),
        "elapsed_s": round(elapsed_s or sum(float(r.get("latency_ms") or 0) for r in records) / 1000.0, 2),
    }


def render_markdown_report(rows: list[dict[str, Any]]) -> str:
    """Renders a publication-ready Markdown benchmark table grouped by scenario."""
    lines = [
        "# Coding Agent Harness Context-Use Benchmark",
        "",
        "Measured via transparent HTTP/SSE recording proxy (`benchmarks/context-bench/proxy.py`) "
        "using real server-reported `prompt_tokens`, `cached_tokens`, and exact request tool-schema sizes.",
        "",
    ]
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scenario.setdefault(row["scenario"], []).append(row)

    for scen_id, scen_rows in by_scenario.items():
        meta = SCENARIOS.get(scen_id, {"title": scen_id, "prompt": ""})
        lines.append(f"## {scen_id}: {meta['title']}")
        if meta.get("prompt"):
            lines.append(f"> Prompt: `{meta['prompt']}`")
        lines.append("")
        lines.append(
            "| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Elapsed |"
        )
        lines.append(
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        scen_rows_sorted = sorted(scen_rows, key=lambda r: (r["step0_prompt_tokens"] or 10**9, r["harness"]))
        for r in scen_rows_sorted:
            tools_kb = r["tools_chars"] / 1024.0
            tools_col = f"{r['tool_count']} / {tools_kb:.1f} KB" if r["tool_count"] else "—"
            cache_col = f"{r['cache_hit_pct']:.1f}%" if r["cache_hit_pct"] is not None else "—"
            lines.append(
                f"| **{r['harness']}** | `{r['model'] or '—'}` | {r['source']} | "
                f"{r['steps']} | {r['step0_prompt_tokens']:,} | {tools_col} | "
                f"{r['peak_prompt_tokens']:,} | {r['cumulative_prompt_tokens']:,} | "
                f"{cache_col} | {r['elapsed_s']:.1f}s |"
            )
        lines.append("")

    return "\n".join(lines)


def read_superviser_local_key() -> str | None:
    """Opportunistically reads Agent Superviser's local API key file on macOS/Linux."""
    candidates = [
        Path.home() / "Library" / "Application Support" / "me.aagedal.AgentSuperviser" / "keys" / "local-api-key",
        Path.home() / ".local" / "share" / "agentsuperviser" / "keys" / "local-api-key",
    ]
    for path in candidates:
        if path.is_file():
            val = path.read_text(encoding="utf-8").strip()
            if val:
                return val
    return None


def resolve_pi_bin() -> str:
    found = shutil.which("pi")
    if found:
        return found
    local_pi = Path.home() / ".local" / "bin" / "pi"
    if local_pi.is_file():
        return str(local_pi)
    return "pi"


def build_harness_command(
    harness: str,
    prompt: str,
    proxy_url: str,
    upstream: str,
    model: str,
    repo: Path,
    entropy_bin: str,
    max_steps: int,
    temp_dir: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    if harness == "entropy":
        up_lower = upstream.lower()
        if "anthropic.com" in up_lower:
            url_arg = f"{proxy_url}/v1/messages"
            if env.get("ANTHROPIC_API_KEY") and not env.get("ENTROPY_API_KEY"):
                env["ENTROPY_API_KEY"] = env["ANTHROPIC_API_KEY"]
        elif "api.openai.com" in up_lower:
            url_arg = f"{proxy_url}/v1/responses"
        else:
            url_arg = f"{proxy_url}/v1"
        cmd = [
            entropy_bin,
            str(repo),
            "--url",
            url_arg,
            "--model",
            model,
            "--approvals",
            "never",
            "--plan",
            "--max-steps",
            str(max_steps),
            "--output",
            "jsonl",
            "-p",
            prompt,
        ]
        return cmd, env

    if harness == "claude":
        env["ANTHROPIC_BASE_URL"] = proxy_url
        cmd = [
            "claude",
            "-p",
            prompt,
            "--model",
            model,
            "--permission-mode",
            "plan",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        return cmd, env

    if harness == "codex":
        env["OPENAI_BASE_URL"] = f"{proxy_url}/v1"
        if not env.get("OPENAI_API_KEY"):
            env["OPENAI_API_KEY"] = "bench-proxy"
        up_lower = upstream.lower()
        if "api.openai.com" in up_lower:
            cmd = [
                "codex",
                "exec",
                "--model",
                model,
                "--sandbox",
                "read-only",
                "--ephemeral",
                prompt,
            ]
        else:
            cmd = [
                "codex",
                "exec",
                "--ignore-user-config",
                "--ephemeral",
                "-c",
                'model_provider="bench"',
                "-c",
                f'model_providers.bench={{name="bench",base_url="{proxy_url}/v1",env_key="OPENAI_API_KEY",wire_api="responses"}}',
                "--model",
                model,
                "--sandbox",
                "read-only",
                prompt,
            ]
        return cmd, env

    if harness == "opencode":
        env["OPENAI_BASE_URL"] = f"{proxy_url}/v1"
        if not env.get("OPENAI_API_KEY"):
            env["OPENAI_API_KEY"] = "bench-proxy"
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "bench": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "BenchProxy",
                        "options": {
                            "baseURL": f"{proxy_url}/v1",
                            "apiKey": env["OPENAI_API_KEY"],
                        },
                        "models": {model: {"name": model}},
                    }
                },
            }
        )
        cmd = [
            "opencode",
            "run",
            "--standalone",
            "--archived",
            "--agent",
            "plan",
            "--model",
            f"bench/{model}",
            prompt,
        ]
        return cmd, env

    if harness == "pi":
        pi_bin = resolve_pi_bin()
        env["PI_OFFLINE"] = "1"
        up_lower = upstream.lower()
        is_anthropic = "anthropic.com" in up_lower
        api_kind = "anthropic-messages" if is_anthropic else "openai-completions"
        base_url = proxy_url if is_anthropic else f"{proxy_url}/v1"
        api_key = "$ANTHROPIC_API_KEY" if is_anthropic and env.get("ANTHROPIC_API_KEY") else "bench-proxy"
        agent_dir = (temp_dir or Path(tempfile.mkdtemp(prefix="entropy-bench-pi-"))) / "pi-agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        (agent_dir / "models.json").write_text(
            json.dumps(
                {
                    "providers": {
                        "bench": {
                            "baseUrl": base_url,
                            "api": api_kind,
                            "apiKey": api_key,
                            "models": [{"id": model}],
                        }
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        cmd = [
            pi_bin,
            "--agent-dir",
            str(agent_dir),
            "--no-session",
            "--no-mcp",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--tools",
            "read,grep,find,ls",
            "--provider",
            "bench",
            "--model",
            model,
            "-p",
            prompt,
        ]
        return cmd, env

    raise ValueError(f"Unknown harness `{harness}` (expected: entropy, claude, codex, opencode, pi)")


def run_one(
    harness: str,
    scenario: str,
    upstream: str,
    model: str,
    repo: Path,
    out_dir: Path,
    entropy_bin: str,
    max_steps: int,
    mock: bool,
    upstream_api_key: str | None = None,
) -> dict[str, Any]:
    log_path = out_dir / "traces" / f"{harness}__{scenario}.jsonl"
    if log_path.exists():
        log_path.unlink()

    server, state, port = start_proxy_in_thread(
        upstream_url=upstream,
        log_path=log_path,
        harness=harness,
        scenario=scenario,
        port=0,
        mock=mock,
        upstream_api_key=upstream_api_key,
    )
    proxy_url = f"http://127.0.0.1:{port}"
    prompt = SCENARIOS[scenario]["prompt"]

    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix=f"entropy-bench-{harness}-") as tmp:
            cmd, env = build_harness_command(
                harness,
                prompt,
                proxy_url,
                upstream,
                model,
                repo,
                entropy_bin,
                max_steps,
                temp_dir=Path(tmp),
            )
            proc = subprocess.run(
                cmd,
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            elapsed_s = time.monotonic() - t0
            if proc.returncode != 0:
                sys.stderr.write(
                    f"[warn] {harness}/{scenario} exited {proc.returncode}: {proc.stderr[:400]}\n"
                )
    finally:
        server.shutdown()
        server.server_close()

    return summarize_trace(
        state.records,
        harness=harness,
        scenario=scenario,
        model_fallback=model,
        elapsed_s=elapsed_s,
        measurement_source="mock (exact payload)" if mock else "proxy",
    )


def load_imported_telemetry(path: Path) -> list[dict[str, Any]]:
    """
    Loads out-of-band native telemetry rows (e.g. from Antigravity or another closed-source
    harness that cannot route through a localhost proxy).

    Expected JSON format: list of objects matching `summarize_trace(...)` keys (missing optional
    keys default cleanly, and `source` defaults to `"native telemetry"`).
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON array of telemetry entries")
    rows = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "harness": str(item.get("harness", "external")),
                "scenario": str(item.get("scenario", "S1-cold-question")),
                "model": str(item.get("model", "")),
                "source": str(item.get("source", "native telemetry")),
                "steps": int(item.get("steps", 1)),
                "step0_prompt_tokens": int(item.get("step0_prompt_tokens", 0)),
                "peak_prompt_tokens": int(item.get("peak_prompt_tokens", item.get("step0_prompt_tokens", 0))),
                "cumulative_prompt_tokens": int(item.get("cumulative_prompt_tokens", item.get("step0_prompt_tokens", 0))),
                "cumulative_completion_tokens": int(item.get("cumulative_completion_tokens", 0)),
                "cumulative_cached_tokens": int(item.get("cumulative_cached_tokens", 0)),
                "cumulative_cache_write_tokens": int(item.get("cumulative_cache_write_tokens", 0)),
                "cache_hit_pct": item.get("cache_hit_pct"),
                "tool_count": int(item.get("tool_count", 0)),
                "tools_chars": int(item.get("tools_chars", 0)),
                "system_chars": int(item.get("system_chars", 0)),
                "elapsed_s": float(item.get("elapsed_s", 0.0)),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-harness context-use benchmark runner")
    parser.add_argument(
        "--harnesses",
        default="entropy",
        help="Comma-separated harnesses to run: entropy,claude,codex,opencode,pi",
    )
    parser.add_argument(
        "--scenarios",
        default=",".join(SCENARIOS.keys()),
        help=f"Comma-separated scenarios ({', '.join(SCENARIOS.keys())})",
    )
    parser.add_argument("--upstream", default="http://127.0.0.1:8080/v1", help="Upstream model API URL")
    parser.add_argument("--model", required=True, help="Model ID to pass to harnesses")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Target workspace repository")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/context-bench/out"), help="Output directory")
    parser.add_argument(
        "--entropy-bin",
        default=shutil.which("entropy") or "target/debug/entropy",
        help="Path to the `entropy` binary",
    )
    parser.add_argument("--max-steps", type=int, default=15, help="Max steps for Entropy runs")
    parser.add_argument(
        "--upstream-api-key",
        default=None,
        help="Optional Bearer token injected by proxy on upstream requests (auto-reads Agent Superviser key on :8787)",
    )
    parser.add_argument(
        "--import-telemetry",
        type=Path,
        default=None,
        help="Optional JSON file with native telemetry rows (e.g. Antigravity) to include in report",
    )
    parser.add_argument("--mock", action="store_true", help="Run against offline mock SSE server")
    args = parser.parse_args()

    upstream_api_key = args.upstream_api_key
    if not upstream_api_key and ":8787" in args.upstream:
        upstream_api_key = read_superviser_local_key()

    harnesses = [h.strip() for h in args.harnesses.split(",") if h.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    for s in scenarios:
        if s not in SCENARIOS:
            parser.error(f"Unknown scenario `{s}`. Valid: {', '.join(SCENARIOS.keys())}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for scenario in scenarios:
        for harness in harnesses:
            print(f"Running {harness} on {scenario} ({args.model})…", flush=True)
            row = run_one(
                harness=harness,
                scenario=scenario,
                upstream=args.upstream,
                model=args.model,
                repo=args.repo.resolve(),
                out_dir=args.out,
                entropy_bin=args.entropy_bin,
                max_steps=args.max_steps,
                mock=args.mock,
                upstream_api_key=upstream_api_key,
            )
            rows.append(row)

    if args.import_telemetry is not None:
        rows.extend(load_imported_telemetry(args.import_telemetry))

    (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(rows)
    (args.out / "REPORT.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
