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
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from proxy import start_proxy_in_thread

SCENARIOS: dict[str, dict[str, Any]] = {
    "S1-cold-question": {
        "title": "Cold-start coding question",
        "writable": False,
        "prompt": (
            "Explain how Entropy keeps prompt prefixes byte-identical across Stage 1 pruning epochs. "
            "Cite the exact file path and function name in 3-5 concise bullet points."
        ),
    },
    "S2-multi-read-explore": {
        "title": "Multi-file codebase trace (5-10 tool calls)",
        "writable": False,
        "prompt": (
            "Trace how a tool call flows from SSE stream parsing through approval checks, "
            "lifecycle hooks, tool execution, and chat persistence in crates/entropy/src/. "
            "List each file and function in execution order."
        ),
    },
    "S3-long-context-pressure": {
        "title": "Long-session context pressure (broad survey)",
        "writable": False,
        "prompt": (
            "Inspect every Rust source file in crates/entropy/src/ and produce a concise Markdown "
            "table with columns: Module, Key Public Types, Role in Context/Reliability."
        ),
    },
    "S4-multi-turn-fix": {
        "title": "Multi-turn edit & debug fix (isolated repo copy)",
        "writable": True,
        "prompt": (
            "Two unit tests in `crates/entropy/src/context.rs` are failing "
            "(`cargo test -p entropy --lib context::tests`). "
            "1. Run `cargo test -p entropy --lib context::tests` to inspect both failures. "
            "2. Read the relevant implementation and test code in `crates/entropy/src/context.rs`. "
            "3. Fix both root causes with minimal targeted edits, and add a unit test named "
            "`token_calibrator_ignores_tiny_estimates` in `context::tests` verifying that "
            "`TokenCalibrator::record(100, 500)` leaves `ratio()` equal to `1.0`. "
            "4. Re-run `cargo test -p entropy --lib context::tests` to confirm all tests pass, "
            "then summarize your fix briefly."
        ),
    },
    "S5-compaction-retention": {
        "title": "Tight-window compaction & fact retention audit (16k ctx)",
        "writable": False,
        "context_window_override": 16384,
        "prompt": (
            "Read these five files in `crates/entropy/src/` and verify the exact numeric value of each "
            "constant plus a 1-sentence role summary of the file: "
            "1) `crates/entropy/src/engine/mod.rs` -> `MAX_STEPS`, "
            "2) `crates/entropy/src/subagent/mod.rs` -> `MAX_SUBAGENT_STEPS`, "
            "3) `crates/entropy/src/wire/mod.rs` -> `DEFAULT_STREAM_IDLE_TIMEOUT` (seconds), "
            "4) `crates/entropy/src/tools/workspace.rs` -> `MAX_READ_LINES`, "
            "5) `crates/entropy/src/mcp/mod.rs` -> `LAZY_MCP_THRESHOLD`. "
            "Output a concise 5-bullet list with exact `CONSTANT = VALUE` pairs."
        ),
    },
}

S5_EXPECTED_FACTS: list[tuple[str, str]] = [
    ("MAX_STEPS", r"\b60\b"),
    ("MAX_SUBAGENT_STEPS", r"\b12\b"),
    ("DEFAULT_STREAM_IDLE_TIMEOUT", r"\b300\b"),
    ("MAX_READ_LINES", r"\b2,?000\b"),
    ("LAZY_MCP_THRESHOLD", r"\b5\b"),
]


def extract_final_text_for_verify(harness: str, raw_stdout: str) -> str:
    """Extracts the final assistant text from JSONL / stream-json outputs when applicable."""
    if harness == "entropy":
        last_msg = ""
        for line in raw_stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "message":
                msg = ev.get("message") or {}
                if msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and msg["content"].strip():
                    last_msg = msg["content"]
        if last_msg:
            return last_msg
    elif harness == "claude":
        last_msg = ""
        for line in raw_stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "result" and isinstance(ev.get("result"), str) and ev["result"].strip():
                last_msg = ev["result"]
        if last_msg:
            return last_msg
    return raw_stdout


def verify_s5_output(harness: str, raw_stdout: str) -> tuple[bool, str]:
    """Verifies that all 5 ground-truth constants were accurately retained in the final answer."""
    text = extract_final_text_for_verify(harness, raw_stdout)
    missing: list[str] = []
    for symbol, val_pat in S5_EXPECTED_FACTS:
        pattern = re.compile(rf"{re.escape(symbol)}[^\n]{{0,120}}{val_pat}", re.IGNORECASE)
        if not pattern.search(text):
            missing.append(symbol)
    if missing:
        return False, f"missing/wrong: {', '.join(missing)}"
    return True, "pass (5/5 constants retained)"


def prepare_s4_workspace(src_repo: Path, dst_dir: Path) -> Path:
    """Creates an isolated temporary copy of the repo and seeds two realistic bugs in context.rs."""
    workspace = dst_dir / "repo"

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {
            n
            for n in names
            if n in {"target", ".git", "out", "__pycache__", ".bench-target"}
        }

    shutil.copytree(src_repo, workspace, ignore=_ignore)

    ctx_path = workspace / "crates" / "entropy" / "src" / "context.rs"
    text = ctx_path.read_text(encoding="utf-8")

    bug1_orig = "let sample = (actual_prompt_tokens as f64 / estimated as f64).clamp(0.6, 1.6);"
    bug1_seed = "let sample = (actual_prompt_tokens as f64 / estimated as f64).clamp(0.6, 10.0);"
    if bug1_orig not in text:
        raise RuntimeError("S4 setup failed: expected TokenCalibrator clamp line in context.rs")
    text = text.replace(bug1_orig, bug1_seed, 1)

    bug2_orig = "    for path in &modified_set {\n        read_set.remove(path);\n    }"
    bug2_seed = "    for _path in &modified_set {\n        // seeded bug: modified files not removed from read_set\n    }"
    if bug2_orig not in text:
        raise RuntimeError("S4 setup failed: expected collect_compacted_files dedup loop in context.rs")
    text = text.replace(bug2_orig, bug2_seed, 1)

    ctx_path.write_text(text, encoding="utf-8")
    return workspace


def verify_s4_workspace(workspace: Path, cargo_target_dir: Path) -> tuple[bool, str]:
    """Verifies S4 fixes: all context::tests pass AND the new regression test exists & passes."""
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(cargo_target_dir)

    try:
        res_all = subprocess.run(
            ["cargo", "test", "-p", "entropy", "--lib", "context::tests"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo test verification timed out"
    if res_all.returncode != 0:
        return False, "context::tests failed"

    try:
        res_new = subprocess.run(
            ["cargo", "test", "-p", "entropy", "--lib", "token_calibrator_ignores_tiny_estimates"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo test verification timed out"
    if res_new.returncode != 0 or "1 passed" not in res_new.stdout:
        return False, "missing/failing token_calibrator_ignores_tiny_estimates"

    return True, "pass (all context::tests + new test)"


def detect_model_context_window(
    upstream: str, model: str, upstream_api_key: str | None = None
) -> int | None:
    """Opportunistically queries `<upstream>/models` to learn local model `n_ctx` / `context_window`."""
    try:
        base = upstream.rstrip("/")
        url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
        headers: dict[str, str] = {}
        if upstream_api_key:
            headers["Authorization"] = f"Bearer {upstream_api_key}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("data") or []:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("id") or "")
            if item_id == model or model in (item.get("aliases") or []):
                for candidate in (
                    item.get("context_window"),
                    item.get("context_length"),
                    (item.get("meta") or {}).get("n_ctx") if isinstance(item.get("meta"), dict) else None,
                ):
                    if isinstance(candidate, int) and candidate >= 4096:
                        return candidate
    except Exception:
        return None
    return None


def summarize_trace(
    records: list[dict[str, Any]],
    harness: str,
    scenario: str,
    model_fallback: str = "",
    elapsed_s: float = 0.0,
    measurement_source: str = "proxy",
    verified: bool | None = None,
    verify_note: str = "",
    exit_code: int = 0,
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
            "pruned_steps": 0,
            "compacted_steps": 0,
            "dedup_stub_steps": 0,
            "distinct_slots": [],
            "subagent_steps": 0,
            "verified": verified,
            "verify_note": verify_note,
            "exit_code": exit_code,
            "elapsed_s": round(elapsed_s, 2),
        }

    first = records[0]
    prompt_list = [int(r.get("prompt_tokens") or 0) for r in records]
    comp_list = [int(r.get("completion_tokens") or 0) for r in records]
    cached_list = [int(r.get("cached_tokens") or 0) for r in records]
    write_list = [int(r.get("cache_write_tokens") or 0) for r in records]
    pruned_steps = sum(1 for r in records if r.get("has_pruned_stubs"))
    compacted_steps = sum(1 for r in records if r.get("has_compaction"))
    dedup_stub_steps = sum(1 for r in records if r.get("has_dedup_stubs"))
    slots = sorted({int(r["id_slot"]) for r in records if isinstance(r.get("id_slot"), int)})
    subagent_steps = sum(1 for r in records if r.get("id_slot") == 1)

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
        "pruned_steps": pruned_steps,
        "compacted_steps": compacted_steps,
        "dedup_stub_steps": dedup_stub_steps,
        "distinct_slots": slots,
        "subagent_steps": subagent_steps,
        "verified": verified,
        "verify_note": verify_note,
        "exit_code": exit_code,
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
        has_verify = any(r.get("verified") is not None for r in scen_rows)
        if has_verify:
            lines.append(
                "| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |"
            )
            lines.append(
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |"
            )
        else:
            lines.append(
                "| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Elapsed |"
            )
            lines.append(
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
        scen_rows_sorted = sorted(
            scen_rows,
            key=lambda r: (r["model"] or "", r["step0_prompt_tokens"] or 10**9, r["harness"]),
        )
        for r in scen_rows_sorted:
            tools_kb = r["tools_chars"] / 1024.0
            tools_col = f"{r['tool_count']} / {tools_kb:.1f} KB" if r["tool_count"] else "—"
            cache_col = f"{r['cache_hit_pct']:.1f}%" if r["cache_hit_pct"] is not None else "—"
            if has_verify:
                if r.get("verified") is True:
                    ver_col = "PASS"
                elif r.get("verified") is False:
                    ver_col = f"FAIL ({r.get('verify_note') or 'check'})"
                else:
                    ver_col = "—"
                lines.append(
                    f"| **{r['harness']}** | `{r['model'] or '—'}` | {r['source']} | "
                    f"{r['steps']} | {r['step0_prompt_tokens']:,} | {tools_col} | "
                    f"{r['peak_prompt_tokens']:,} | {r['cumulative_prompt_tokens']:,} | "
                    f"{cache_col} | {ver_col} | {r['elapsed_s']:.1f}s |"
                )
            else:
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
    writable: bool = False,
    context_window: int | None = None,
    cargo_target_dir: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    if cargo_target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(cargo_target_dir)

    if harness == "entropy":
        up_lower = upstream.lower()
        if "anthropic.com" in up_lower:
            url_arg = f"{proxy_url}/v1/messages"
            if env.get("ANTHROPIC_API_KEY") and not env.get("ENTROPY_API_KEY"):
                env["ENTROPY_API_KEY"] = env["ANTHROPIC_API_KEY"]
        elif "api.openai.com" in up_lower:
            url_arg = f"{proxy_url}/v1/responses"
            if env.get("OPENAI_API_KEY") and not env.get("ENTROPY_API_KEY"):
                env["ENTROPY_API_KEY"] = env["OPENAI_API_KEY"]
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
        ]
        if context_window:
            cmd.extend(["--context", str(context_window)])
        if not writable:
            cmd.append("--plan")
        cmd.extend(
            [
                "--max-steps",
                str(max_steps),
                "--output",
                "jsonl",
                "-p",
                prompt,
            ]
        )
        return cmd, env

    if harness == "claude":
        env["ANTHROPIC_BASE_URL"] = proxy_url
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        if "anthropic.com" not in upstream.lower():
            env["ANTHROPIC_AUTH_TOKEN"] = "bench-proxy"
            env["ANTHROPIC_API_KEY"] = "bench-proxy"
            env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
            env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
            env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
        cmd = [
            "claude",
            "-p",
            prompt,
            "--model",
            model,
            "--permission-mode",
            "bypassPermissions" if writable else "plan",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if writable:
            cmd.append("--dangerously-skip-permissions")
        return cmd, env

    if harness == "codex":
        env["OPENAI_BASE_URL"] = f"{proxy_url}/v1"
        if not env.get("OPENAI_API_KEY"):
            env["OPENAI_API_KEY"] = "bench-proxy"
        # Use danger-full-access on isolated temp-repo S4 runs so cargo can reuse shared CARGO_TARGET_DIR.
        sandbox_mode = "danger-full-access" if writable else "read-only"
        up_lower = upstream.lower()
        if "api.openai.com" in up_lower:
            cmd = [
                "codex",
                "exec",
                "--skip-git-repo-check",
                "--model",
                model,
                "--sandbox",
                sandbox_mode,
                "--ephemeral",
                prompt,
            ]
        else:
            cmd = [
                "codex",
                "exec",
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--ephemeral",
                "-c",
                'model_provider="bench"',
                "-c",
                f'model_providers.bench={{name="bench",base_url="{proxy_url}/v1",env_key="OPENAI_API_KEY",wire_api="responses"}}',
                "--model",
                model,
                "--sandbox",
                sandbox_mode,
                prompt,
            ]
        return cmd, env

    if harness == "opencode":
        env["OPENAI_BASE_URL"] = f"{proxy_url}/v1"
        if not env.get("OPENAI_API_KEY"):
            env["OPENAI_API_KEY"] = "bench-proxy"
        model_entry: dict[str, Any] = {"name": model}
        if context_window:
            model_entry["limit"] = {"context": context_window, "output": 8192}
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
                        "models": {model: model_entry},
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
            "build" if writable else "plan",
        ]
        if writable:
            cmd.append("--auto")
        cmd.extend(
            [
                "--model",
                f"bench/{model}",
                prompt,
            ]
        )
        return cmd, env

    if harness == "pi":
        pi_bin = resolve_pi_bin()
        env["PI_OFFLINE"] = "1"
        up_lower = upstream.lower()
        is_anthropic = "anthropic.com" in up_lower
        is_openai = "api.openai.com" in up_lower
        api_kind = "anthropic-messages" if is_anthropic else "openai-completions"
        base_url = proxy_url if is_anthropic else f"{proxy_url}/v1"
        if is_anthropic and env.get("ANTHROPIC_API_KEY"):
            api_key = "$ANTHROPIC_API_KEY"
        elif is_openai and env.get("OPENAI_API_KEY"):
            api_key = "$OPENAI_API_KEY"
        else:
            api_key = "bench-proxy"
        agent_dir = (temp_dir or Path(tempfile.mkdtemp(prefix="entropy-bench-pi-"))) / "pi-agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        pi_model: dict[str, Any] = {"id": model}
        if context_window:
            pi_model["contextWindow"] = context_window
        (agent_dir / "models.json").write_text(
            json.dumps(
                {
                    "providers": {
                        "bench": {
                            "baseUrl": base_url,
                            "api": api_kind,
                            "apiKey": api_key,
                            "models": [pi_model],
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
            "read,bash,edit,write" if writable else "read,grep,find,ls",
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
    context_window: int | None = None,
    timeout_s: int = 480,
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
    scen_meta = SCENARIOS[scenario]
    prompt = str(scen_meta["prompt"])
    writable = bool(scen_meta.get("writable", False))
    ctx_override = scen_meta.get("context_window_override")
    effective_ctx = (
        min(context_window, int(ctx_override))
        if context_window and ctx_override
        else (int(ctx_override) if ctx_override else context_window)
    )
    cargo_target_dir = (
        (repo / "target").resolve()
        if (repo / "target").is_dir()
        else (out_dir / ".bench-target").resolve()
    )

    verified: bool | None = None
    verify_note = ""
    exit_code = 0
    elapsed_s = 0.0
    stdout_text = ""
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix=f"entropy-bench-{harness}-") as tmp:
            tmp_path = Path(tmp)
            work_repo = (
                prepare_s4_workspace(repo, tmp_path)
                if scenario == "S4-multi-turn-fix"
                else repo
            )
            cmd, env = build_harness_command(
                harness,
                prompt,
                proxy_url,
                upstream,
                model,
                work_repo,
                entropy_bin,
                max_steps,
                temp_dir=tmp_path,
                writable=writable,
                context_window=effective_ctx,
                cargo_target_dir=cargo_target_dir if writable else None,
            )
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(work_repo),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                elapsed_s = time.monotonic() - t0
                exit_code = proc.returncode
                stdout_text = proc.stdout or ""
                out_txt_dir = out_dir / "outputs"
                out_txt_dir.mkdir(parents=True, exist_ok=True)
                (out_txt_dir / f"{harness}__{scenario}.txt").write_text(
                    stdout_text, encoding="utf-8"
                )
                if proc.returncode != 0:
                    sys.stderr.write(
                        f"[warn] {harness}/{scenario} exited {proc.returncode}: {(proc.stderr or '')[:400]}\n"
                    )
            except subprocess.TimeoutExpired as exc:
                elapsed_s = time.monotonic() - t0
                exit_code = 124
                verify_note = f"timeout ({timeout_s}s)"
                if scenario in ("S4-multi-turn-fix", "S5-compaction-retention"):
                    verified = False
                out_txt_dir = out_dir / "outputs"
                out_txt_dir.mkdir(parents=True, exist_ok=True)
                partial_out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
                (out_txt_dir / f"{harness}__{scenario}.txt").write_text(
                    partial_out, encoding="utf-8"
                )
                sys.stderr.write(f"[warn] {harness}/{scenario} timed out after {elapsed_s:.1f}s\n")
            if scenario == "S4-multi-turn-fix" and not mock and exit_code != 124:
                verified, verify_note = verify_s4_workspace(work_repo, cargo_target_dir)
            elif scenario == "S5-compaction-retention" and not mock and exit_code != 124:
                verified, verify_note = verify_s5_output(harness, stdout_text)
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
        verified=verified,
        verify_note=verify_note,
        exit_code=exit_code,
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
                "pruned_steps": int(item.get("pruned_steps", 0)),
                "compacted_steps": int(item.get("compacted_steps", 0)),
                "verified": item.get("verified"),
                "verify_note": str(item.get("verify_note", "")),
                "exit_code": int(item.get("exit_code", 0)),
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
    parser.add_argument("--max-steps", type=int, default=25, help="Max steps for Entropy runs")
    parser.add_argument("--timeout", type=int, default=480, help="Per-harness timeout in seconds")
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

    context_window = (
        None
        if args.mock
        else detect_model_context_window(args.upstream, args.model, upstream_api_key)
    )

    harnesses = [h.strip() for h in args.harnesses.split(",") if h.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    for s in scenarios:
        if s not in SCENARIOS:
            parser.error(f"Unknown scenario `{s}`. Valid: {', '.join(SCENARIOS.keys())}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    entropy_bin = (
        str(Path(args.entropy_bin).resolve())
        if Path(args.entropy_bin).is_file()
        else args.entropy_bin
    )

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
                entropy_bin=entropy_bin,
                max_steps=args.max_steps,
                mock=args.mock,
                upstream_api_key=upstream_api_key,
                context_window=context_window,
                timeout_s=args.timeout,
            )
            rows.append(row)
            (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
            (args.out / "REPORT.md").write_text(render_markdown_report(rows), encoding="utf-8")

    if args.import_telemetry is not None:
        rows.extend(load_imported_telemetry(args.import_telemetry))

    (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(rows)
    (args.out / "REPORT.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
