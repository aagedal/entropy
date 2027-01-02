#!/usr/bin/env python3
"""
Reproducible multi-harness context-use benchmark runner & Markdown report generator.

Measures real server-tokenized context overhead, tool schema bloat, cumulative prompt tokens,
peak context usage, and KV/prompt cache hit rates across coding agent harnesses on realistic
coding scenarios (not just "hi").

Supports:
  - Recording-proxy harnesses: entropy, entropy-minimal, entropy-hashline, claude (via ANTHROPIC_BASE_URL), pi, omp, opencode, codex, vibe, a0lite, freehand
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

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from cap_tasks import (
    CAPABILITY_SCENARIOS,
    is_capability_scenario,
    prepare_capability_workspace,
    verify_capability_workspace,
)
from long_tasks import (
    LONG_CONTEXT_SCENARIOS,
    is_long_context_scenario,
    prepare_long_context_workspace,
    verify_long_context_workspace,
)
from targeted_tasks import (
    TARGETED_SCENARIOS,
    analyze_entropy_turn,
    changed_files,
    format_targeted_metrics,
    is_targeted_scenario,
    prepare_targeted_workspace,
    snapshot_workspace,
    targeted_turns,
    verify_targeted_workspace,
    WRITE_TOOL_NAMES,
)
from charts import (
    render_ascii_range_charts,
    render_html_report,
    render_svg_report,
)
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
            "4) `crates/entropy/src/tools/workspace/mod.rs` -> `MAX_READ_LINES`, "
            "5) `crates/entropy/src/mcp/mod.rs` -> `LAZY_MCP_THRESHOLD`. "
            "Output a concise 5-bullet list with exact `CONSTANT = VALUE` pairs."
        ),
    },
    "S6-lsp-refactor": {
        "title": "Cross-file semantic LSP rename refactor (7-file Rust crate)",
        "writable": True,
        "enable_lsp": True,
        "prompt": (
            "Perform two cross-file semantic refactors in this Rust crate "
            "(use the `lsp` tool's `rename` op if available, or edit carefully): "
            "1. Rename `TokenBudget::compute_budget` to `calculate_allowance` across the crate — "
            "do NOT rename `LegacyPolicy::compute_budget` or change the `\"compute_budget\"` string "
            "literal in `BUDGET_METRIC_NAME` or metric labels. "
            "2. Rename struct `SlotEntry` to `CacheSlot` across all files. "
            "3. Run `cargo test` to verify all tests pass, then summarize your changes briefly."
        ),
    },
}

CORE_SCENARIOS: list[str] = list(SCENARIOS.keys())
SCENARIOS.update(CAPABILITY_SCENARIOS)
SCENARIOS.update(LONG_CONTEXT_SCENARIOS)
SCENARIOS.update(TARGETED_SCENARIOS)


def select_suite_scenarios(suite: str, scenarios_arg: str | None = None) -> list[str]:
    """Resolves scenario IDs from `--scenarios` or `--suite` (`core` | `capability` | `long` | `targeted` | `all`)."""
    if scenarios_arg:
        return [s.strip() for s in scenarios_arg.split(",") if s.strip()]
    cap_runnable = [
        s
        for s in CAPABILITY_SCENARIOS
        if s != "C5-swift-swiftui" or shutil.which("swift") is not None
    ]
    if suite == "capability":
        return cap_runnable
    if suite == "long":
        return list(LONG_CONTEXT_SCENARIOS.keys())
    if suite == "targeted":
        return list(TARGETED_SCENARIOS.keys())
    if suite == "all":
        return list(CORE_SCENARIOS) + cap_runnable + list(LONG_CONTEXT_SCENARIOS.keys())
    return list(CORE_SCENARIOS)

S5_EXPECTED_FACTS: list[tuple[str, str]] = [
    ("MAX_STEPS", r"\b100\b"),
    ("MAX_SUBAGENT_STEPS", r"\b12\b"),
    ("DEFAULT_STREAM_IDLE_TIMEOUT", r"\b300\b"),
    ("MAX_READ_LINES", r"\b2,?000\b"),
    ("LAZY_MCP_THRESHOLD", r"\b5\b"),
]


def extract_final_text_for_verify(harness: str, raw_stdout: str) -> str:
    """Extracts the final assistant text from JSONL / stream-json outputs when applicable."""
    if harness in {"entropy", "entropy-hashline", "entropy-minimal"}:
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
    elif harness == "a0lite":
        last_msg = ""
        for line in raw_stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev.get("assistant"), str) and ev["assistant"].strip():
                last_msg = ev["assistant"]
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
            [
                "cargo",
                "test",
                "-p",
                "entropy",
                "--lib",
                "context::tests::token_calibrator_ignores_tiny_estimates",
                "--",
                "--exact",
            ],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo test verification timed out"
    if (
        res_new.returncode != 0
        or not re.search(r"\b1 passed\b", res_new.stdout)
        or "0 failed" not in res_new.stdout
    ):
        return False, "missing/failing token_calibrator_ignores_tiny_estimates"

    return True, "pass (all context::tests + new test)"


def prepare_s6_workspace(dst_dir: Path) -> Path:
    """Creates an isolated zero-dependency 7-file Rust crate for S6 semantic LSP rename benchmarking."""
    workspace = dst_dir / "lsp_refactor_bench"
    src_dir = workspace / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    (workspace / "Cargo.toml").write_text(
        '[package]\nname = "lsp_refactor_bench"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )

    (src_dir / "budget.rs").write_text(
        """pub const BUDGET_METRIC_NAME: &str = "compute_budget";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenBudget {
    pub limit: u64,
    pub reserve: u64,
}

impl TokenBudget {
    pub const fn new(limit: u64, reserve: u64) -> Self {
        Self { limit, reserve }
    }

    pub fn compute_budget(&self, used: u64) -> u64 {
        self.limit.saturating_sub(self.reserve).saturating_sub(used)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LegacyPolicy {
    pub cap: u64,
}

impl LegacyPolicy {
    pub fn compute_budget(&self, used: u64) -> u64 {
        self.cap.saturating_sub(used)
    }
}
""",
        encoding="utf-8",
    )

    (src_dir / "slot.rs").write_text(
        """#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotEntry {
    pub id: u32,
    pub tokens: u64,
    pub warm: bool,
}

impl SlotEntry {
    pub fn new(id: u32, tokens: u64) -> Self {
        Self { id, tokens, warm: tokens > 0 }
    }

    pub fn is_active(&self) -> bool {
        self.warm && self.tokens > 0
    }
}
""",
        encoding="utf-8",
    )

    (src_dir / "router.rs").write_text(
        """use crate::budget::{BUDGET_METRIC_NAME, LegacyPolicy, TokenBudget};
use crate::slot::SlotEntry;

pub struct RouteDecision {
    pub slot: SlotEntry,
    pub remaining: u64,
    pub metric: &'static str,
}

pub fn pick_route(budget: &TokenBudget, slot: SlotEntry) -> RouteDecision {
    let remaining = budget.compute_budget(slot.tokens);
    RouteDecision {
        slot,
        remaining,
        metric: BUDGET_METRIC_NAME,
    }
}

pub fn legacy_remaining(policy: &LegacyPolicy, used: u64) -> u64 {
    policy.compute_budget(used)
}
""",
        encoding="utf-8",
    )

    (src_dir / "cache.rs").write_text(
        """use crate::budget::TokenBudget;
use crate::slot::SlotEntry;

#[derive(Default)]
pub struct SlotCache {
    entries: Vec<SlotEntry>,
}

impl SlotCache {
    pub fn insert(&mut self, entry: SlotEntry) {
        self.entries.push(entry);
    }

    pub fn total_tokens(&self) -> u64 {
        self.entries.iter().map(|e| e.tokens).sum()
    }

    pub fn headroom(&self, budget: &TokenBudget) -> u64 {
        budget.compute_budget(self.total_tokens())
    }

    pub fn active_slots(&self) -> Vec<&SlotEntry> {
        self.entries.iter().filter(|e| e.is_active()).collect()
    }
}
""",
        encoding="utf-8",
    )

    (src_dir / "metrics.rs").write_text(
        """use crate::budget::{BUDGET_METRIC_NAME, TokenBudget};
use crate::slot::SlotEntry;

pub fn format_slot_report(budget: &TokenBudget, entry: &SlotEntry) -> String {
    let rem = budget.compute_budget(entry.tokens);
    format!(
        "{label}: slot={} used={} rem={}",
        entry.id,
        entry.tokens,
        rem,
        label = BUDGET_METRIC_NAME
    )
}
""",
        encoding="utf-8",
    )

    (src_dir / "worker.rs").write_text(
        """use crate::budget::{LegacyPolicy, TokenBudget};
use crate::slot::SlotEntry;

pub fn dispatch_batch(
    budget: &TokenBudget,
    legacy: &LegacyPolicy,
    slots: &[SlotEntry],
) -> (u64, u64) {
    let used: u64 = slots.iter().map(|s| s.tokens).sum();
    (budget.compute_budget(used), legacy.compute_budget(used))
}

pub fn make_warm_slot(id: u32, tokens: u64) -> SlotEntry {
    SlotEntry::new(id, tokens)
}
""",
        encoding="utf-8",
    )

    (src_dir / "lib.rs").write_text(
        """pub mod budget;
pub mod cache;
pub mod metrics;
pub mod router;
pub mod slot;
pub mod worker;

pub use budget::{BUDGET_METRIC_NAME, LegacyPolicy, TokenBudget};
pub use cache::SlotCache;
pub use slot::SlotEntry;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_and_slots_work_across_modules() {
        let budget = TokenBudget::new(10_000, 1_000);
        let legacy = LegacyPolicy { cap: 8_000 };
        let s1 = worker::make_warm_slot(1, 2_500);
        let s2 = SlotEntry::new(2, 1_500);

        let decision = router::pick_route(&budget, s1.clone());
        assert_eq!(decision.remaining, 6_500);
        assert_eq!(decision.metric, "compute_budget");
        assert_eq!(BUDGET_METRIC_NAME, "compute_budget");
        assert_eq!(router::legacy_remaining(&legacy, 2_500), 5_500);

        let mut cache = SlotCache::default();
        cache.insert(s1.clone());
        cache.insert(s2.clone());
        assert_eq!(cache.headroom(&budget), 5_000);
        assert_eq!(cache.active_slots().len(), 2);

        let report = metrics::format_slot_report(&budget, &s1);
        assert_eq!(report, "compute_budget: slot=1 used=2500 rem=6500");

        let (modern_rem, legacy_rem) = worker::dispatch_batch(&budget, &legacy, &[s1, s2]);
        assert_eq!(modern_rem, 5_000);
        assert_eq!(legacy_rem, 4_000);
        assert_eq!(budget.compute_budget(0), 9_000);
        assert_eq!(legacy.compute_budget(0), 8_000);
    }
}
""",
        encoding="utf-8",
    )

    if shutil.which("rust-analyzer"):
        entropy_dir = workspace / ".entropy"
        entropy_dir.mkdir(parents=True, exist_ok=True)
        (entropy_dir / "config.toml").write_text(
            '[lsp.rust]\ncommand = "rust-analyzer"\nextensions = ["rs"]\n',
            encoding="utf-8",
        )

    return workspace


def verify_s6_workspace(workspace: Path, cargo_target_dir: Path) -> tuple[bool, str]:
    """Verifies S6 semantic refactor: tests pass, both symbols renamed cleanly, decoys preserved."""
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(cargo_target_dir)

    try:
        res = subprocess.run(
            ["cargo", "test"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo test verification timed out"
    if (
        res.returncode != 0
        or not re.search(r"\b[1-9]\d* passed\b", res.stdout)
        or "0 failed" not in res.stdout
    ):
        return False, "cargo test failed"

    src_dir = workspace / "src"
    all_src = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(src_dir.glob("*.rs"))
    }
    combined = "\n".join(all_src.values())

    if "SlotEntry" in combined:
        return False, "stale `SlotEntry` reference remains"
    if "pub struct CacheSlot" not in all_src.get("slot.rs", ""):
        return False, "missing `pub struct CacheSlot` in src/slot.rs"
    if "pub fn calculate_allowance(" not in all_src.get("budget.rs", ""):
        return False, "missing `TokenBudget::calculate_allowance` in src/budget.rs"
    if 'BUDGET_METRIC_NAME: &str = "compute_budget"' not in all_src.get("budget.rs", ""):
        return False, "`BUDGET_METRIC_NAME` literal was clobbered"
    # LegacyPolicy::compute_budget must still exist untouched, while TokenBudget::compute_budget is gone.
    budget_src = all_src.get("budget.rs", "")
    legacy_idx = budget_src.find("impl LegacyPolicy")
    if legacy_idx == -1 or "pub fn compute_budget(" not in budget_src[legacy_idx:]:
        return False, "`LegacyPolicy::compute_budget` was erroneously renamed"
    if "pub fn compute_budget(" in budget_src[:legacy_idx]:
        return False, "stale `TokenBudget::compute_budget` definition remains in src/budget.rs"
    # Every caller module must now invoke `.calculate_allowance(`.
    for fname in ("router.rs", "cache.rs", "metrics.rs", "worker.rs", "lib.rs"):
        if ".calculate_allowance(" not in all_src.get(fname, ""):
            return False, f"{fname} missing `.calculate_allowance(`"

    return True, "pass (cargo test + both renames + decoys intact)"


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
    trial: int | None = None,
    trace_path: str | None = None,
    output_path: str | None = None,
    failure_category: str | None = None,
    exit_error: str | None = None,
) -> dict[str, Any]:
    """Computes headline context-efficiency metrics from a single harness+scenario trace."""
    extra: dict[str, Any] = {}
    if trial is not None:
        extra["trial"] = trial
    if trace_path is not None:
        extra["trace_path"] = trace_path
    if output_path is not None:
        extra["output_path"] = output_path
    resolved_failure = (
        failure_category
        if failure_category in FAILURE_CATEGORIES
        else detect_failure_category(
            verified=verified,
            verify_note=verify_note,
            exit_code=exit_code,
            steps=len(records),
        )
    )
    if resolved_failure is not None:
        extra["failure_category"] = resolved_failure
    if exit_error:
        cleaned_err = sanitize_error_text(exit_error)
        if cleaned_err:
            extra["exit_error"] = cleaned_err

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
            **extra,
        }

    # Skip tiny 0-tool / 0-system warm-up probe requests (e.g. omp startup probes) when computing
    # Step-0 prompt/schema overhead so multi-harness reports reflect real coding turn overhead.
    first = next(
        (r for r in records if int(r.get("tool_count") or 0) > 0),
        next(
            (r for r in records if int(r.get("system_chars") or 0) > 0),
            records[0],
        ),
    )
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
        "step0_prompt_tokens": int(first.get("prompt_tokens") or 0),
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
        **extra,
    }


VALID_HARNESSES: tuple[str, ...] = ("entropy", "entropy-minimal", "entropy-hashline", "claude", "codex", "opencode", "pi", "omp", "vibe", "a0lite", "freehand")
DEFAULT_TOKEN_COST_WEIGHT = 0.005

FAILURE_CATEGORIES: tuple[str, ...] = (
    "logic_fail",
    "max_steps",
    "context_error",
    "timeout",
    "harness_error",
)

FAILURE_CATEGORY_LABELS: dict[str, str] = {
    "logic_fail": "logic",
    "max_steps": "max-steps",
    "context_error": "ctx-err",
    "timeout": "timeout",
    "harness_error": "harness-err",
}

_CONTEXT_ERROR_PATTERNS: tuple[str, ...] = (
    "prompt is too long",
    "context_length_exceeded",
    "maximum context length",
    "compaction threshold is too small",
    "exceeds the available context size",
    "exceed_context_size_error",
)

_MAX_STEPS_PATTERNS: tuple[str, ...] = (
    "without finishing; send a message",
    "reached max steps",
    "max steps exceeded",
    "step limit reached",
)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_URL_CREDS_RE = re.compile(r"(https?://)([^/\s:@]+):([^/\s@]+)@")
_BEARER_RE = re.compile(r"(?i)\b(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]{8,}")
_KNOWN_SECRET_RE = re.compile(
    r"\b(?:sk-(?:ant-|proj-|or-v1-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|hf_[A-Za-z0-9]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16})\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|secret|password|passwd|authorization|cookie)"
    r"(\s*[:=]\s*['\"]?)([^\s'\",;}{]{4,})"
)
_HOME_POSIX_RE = re.compile(r"/(?:home|Users)/[^/\s:'\",)]+")
_HOME_WIN_RE = re.compile(r"(?i)[A-Z]:\\Users\\[^\\\s:'\",)]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

_NOISE_ERROR_PREFIXES: tuple[str, ...] = (
    "[entropy] warning: minimal context mode",
    "[entropy] withheld ",
    "[claude-code:unrecognized_model]",
)


def sanitize_error_text(text: str, max_len: int = 240) -> str:
    """Strips ANSI codes, home/user paths, emails, non-loopback IPs, and API tokens/secrets."""
    if not text:
        return ""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    cleaned = " ".join(cleaned.splitlines()).strip()
    if not cleaned:
        return ""
    home_str = str(Path.home())
    if home_str and home_str not in ("/", "~"):
        cleaned = cleaned.replace(home_str, "~")
    cleaned = _HOME_POSIX_RE.sub("~", cleaned)
    cleaned = _HOME_WIN_RE.sub("~", cleaned)
    cleaned = _URL_CREDS_RE.sub(r"\1[REDACTED]@", cleaned)
    cleaned = _BEARER_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = _KNOWN_SECRET_RE.sub("[REDACTED]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _IPV4_RE.sub(
        lambda m: m.group(0) if m.group(0) in ("127.0.0.1", "0.0.0.0") else "[REDACTED_IP]",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def extract_sanitized_exit_error(
    exit_code: int,
    stderr_text: str = "",
    stdout_text: str = "",
    verify_note: str = "",
) -> str | None:
    """Extracts a concise, privacy-redacted error summary when a harness exits non-zero."""
    if int(exit_code) == 0:
        return None
    if int(exit_code) == 124 and str(verify_note or "").lower().startswith("timeout"):
        return sanitize_error_text(str(verify_note))

    # Prefer explicit error lines from stderr, skipping benign startup notices.
    stderr_lines = [
        line.strip()
        for line in _ANSI_ESCAPE_RE.sub("", stderr_text).splitlines()
        if line.strip()
    ]
    non_noise = [
        line
        for line in stderr_lines
        if not any(line.lower().startswith(pref) for pref in _NOISE_ERROR_PREFIXES)
    ]
    for line in reversed(non_noise):
        low = line.lower()
        if any(k in low for k in ("error", "exception", "panic", "fatal", "failed", "cancelled", "canceled", "too long", "without finishing")):
            return sanitize_error_text(line)

    # Check Claude/JSON result errors in stdout before falling back to generic stderr progress lines.
    for line in reversed(stdout_text.splitlines()[-40:]):
        s = line.strip()
        if s.startswith("{") and '"result"' in s:
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                continue
            res = ev.get("result")
            if isinstance(res, str) and res.strip():
                return sanitize_error_text(res)
    if non_noise:
        return sanitize_error_text(non_noise[-1])
    if verify_note:
        return sanitize_error_text(str(verify_note))
    return f"exited with code {exit_code}"


def detect_failure_category(
    verified: bool | None,
    verify_note: str = "",
    exit_code: int = 0,
    steps: int = 0,
    stdout_text: str = "",
    stderr_text: str = "",
) -> str | None:
    """
    Classifies a failed benchmark trial into a transparent sub-category:
      - `timeout`: hit the uniform benchmark wall-clock limit (exit_code == 124)
      - `context_error`: failed due to prompt/context window overflow or startup threshold error
      - `max_steps`: stopped by a runner/harness step budget before finishing
      - `harness_error`: non-zero exit (missing binary, crash) or 0-step collapse
      - `logic_fail`: completed cleanly (exit_code == 0, steps > 0) but failed verification
    Returns `None` for passed or skipped rows.
    """
    if verified is None and str(verify_note or "").startswith("skipped"):
        return None
    if verified is True or (verified is None and int(exit_code) == 0 and int(steps) > 0):
        return None
    note_l = str(verify_note or "").lower()
    if int(exit_code) == 124 or note_l.startswith("timeout"):
        return "timeout"
    output_tail = f"{stderr_text.lower()}\n{stdout_text[-4000:].lower()}"
    if any(pat in f"{note_l}\n{output_tail}" for pat in _CONTEXT_ERROR_PATTERNS):
        return "context_error"
    if any(pat in output_tail for pat in _MAX_STEPS_PATTERNS):
        return "max_steps"
    if int(exit_code) != 0 or int(steps) == 0:
        return "harness_error"
    return "logic_fail"


def row_is_skipped(row: dict[str, Any]) -> bool:
    """Returns True when a verifiable scenario row was skipped (e.g. missing host toolchain)."""
    return row.get("verified") is None and str(row.get("verify_note") or "").startswith("skipped")


def row_passed(row: dict[str, Any]) -> bool:
    """Returns True when a single trial row succeeded (verified pass, or clean non-empty completion)."""
    if row_is_skipped(row):
        return False
    if row.get("verified") is not None:
        return bool(row["verified"])
    return int(row.get("exit_code", 0)) == 0 and int(row.get("steps", 0)) > 0


def classify_row_outcome(row: dict[str, Any]) -> str:
    """Returns `"pass"`, `"skipped"`, or one of `FAILURE_CATEGORIES` for a stored trial row."""
    if row_is_skipped(row):
        return "skipped"
    if row_passed(row):
        return "pass"
    stored = row.get("failure_category")
    if isinstance(stored, str) and stored in FAILURE_CATEGORIES:
        return stored
    inferred = detect_failure_category(
        verified=row.get("verified"),
        verify_note=str(row.get("verify_note") or ""),
        exit_code=int(row.get("exit_code", 0)),
        steps=int(row.get("steps", 0)),
    )
    return inferred or "logic_fail"


def count_failure_categories(rows: list[dict[str, Any]]) -> tuple[dict[str, int], float | None]:
    """Counts failures by sub-category and computes mean steps taken across timed-out trials."""
    counts: dict[str, int] = {cat: 0 for cat in FAILURE_CATEGORIES}
    timeout_steps: list[int] = []
    for r in rows:
        outcome = classify_row_outcome(r)
        if outcome in counts:
            counts[outcome] += 1
            if outcome == "timeout":
                timeout_steps.append(int(r.get("steps", 0)))
    mean_to_steps = (
        round(sum(timeout_steps) / len(timeout_steps), 1) if timeout_steps else None
    )
    return counts, mean_to_steps


def format_failure_breakdown(
    counts: dict[str, int],
    timeout_mean_steps: float | None = None,
) -> str:
    """Formats non-zero failure sub-category counts into a concise, honest summary string."""
    parts: list[str] = []
    for cat in FAILURE_CATEGORIES:
        n = int(counts.get(cat, 0))
        if n <= 0:
            continue
        label = FAILURE_CATEGORY_LABELS[cat]
        if cat == "timeout" and timeout_mean_steps is not None:
            parts.append(f"{n} {label} ({timeout_mean_steps:.0f}st)")
        else:
            parts.append(f"{n} {label}")
    return ", ".join(parts) if parts else "—"


def row_is_catastrophic_failure(row: dict[str, Any]) -> bool:
    """Returns True for timeouts, non-zero exits, or zero-step collapses."""
    if row_is_skipped(row) or row_passed(row):
        return False
    return int(row.get("exit_code", 0)) != 0 or int(row.get("steps", 0)) == 0


def compute_blended_score(
    rows: list[dict[str, Any]],
    token_cost_weight: float = DEFAULT_TOKEN_COST_WEIGHT,
) -> dict[str, Any]:
    """
    Computes a Meta-Harness-style blended score strictly from raw trial metrics:
        score = pass_rate - token_cost_weight * (mean_total_tokens / 1_000_000)

    Always recomputed from raw stored rows (never trusts a cached derived score) so changes to
    `token_cost_weight` compare baseline and challenger under the exact same formula.
    Skipped unverified rows are excluded from pass-rate and token scoring.
    """
    scorable = [r for r in rows if not row_is_skipped(r)]
    if not scorable:
        return {
            "trials": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "catastrophic_failures": 0,
            "mean_total_tokens": 0.0,
            "token_cost_weight": token_cost_weight,
            "blended_score": 0.0,
        }
    total = len(scorable)
    passed = sum(1 for r in scorable if row_passed(r))
    catastrophic = sum(1 for r in scorable if row_is_catastrophic_failure(r))
    total_tokens = [
        int(r.get("cumulative_prompt_tokens", 0)) + int(r.get("cumulative_completion_tokens", 0))
        for r in scorable
    ]
    mean_tokens = sum(total_tokens) / total
    pass_rate = passed / total
    blended = pass_rate - token_cost_weight * (mean_tokens / 1_000_000.0)
    return {
        "trials": total,
        "passed": passed,
        "pass_rate": round(pass_rate, 4),
        "catastrophic_failures": catastrophic,
        "mean_total_tokens": round(mean_tokens, 1),
        "token_cost_weight": token_cost_weight,
        "blended_score": round(blended, 4),
    }


def _stats_float(vals: list[float], digits: int = 2) -> tuple[float | None, float | None, float | None]:
    if not vals:
        return None, None, None
    return (
        round(min(vals), digits),
        round(sum(vals) / len(vals), digits),
        round(max(vals), digits),
    )


def _stats_int(vals: list[int]) -> tuple[int, float, int]:
    if not vals:
        return 0, 0.0, 0
    return (
        min(vals),
        round(sum(vals) / len(vals), 1),
        max(vals),
    )


def aggregate_trials(
    rows: list[dict[str, Any]],
    token_cost_weight: float = DEFAULT_TOKEN_COST_WEIGHT,
) -> list[dict[str, Any]]:
    """Groups multi-trial rows by `(scenario, harness, model, source)` with min/avg/max spread & blended score."""
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row.get("scenario", "")),
            str(row.get("harness", "")),
            str(row.get("model", "")),
            str(row.get("source", "")),
        )
        grouped.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (scenario, harness, model, source), group in grouped.items():
        scorable = [r for r in group if not row_is_skipped(r)]
        score = compute_blended_score(scorable, token_cost_weight=token_cost_weight)
        cum_prompts = [int(r.get("cumulative_prompt_tokens", 0)) for r in scorable]
        peaks = [int(r.get("peak_prompt_tokens", 0)) for r in scorable]
        steps_list = [int(r.get("steps", 0)) for r in scorable]
        elapsed = [float(r.get("elapsed_s", 0.0)) for r in scorable]
        cache_hits = [
            float(r["cache_hit_pct"])
            for r in scorable
            if r.get("cache_hit_pct") is not None
        ]
        min_steps, mean_steps, max_steps = _stats_int(steps_list)
        min_peak, mean_peak, max_peak = _stats_int(peaks)
        min_cum, mean_cum, max_cum = _stats_int(cum_prompts)
        min_ch, mean_ch, max_ch = _stats_float(cache_hits, digits=1)
        min_el, mean_el, max_el = _stats_float(elapsed, digits=2)
        fail_counts, timeout_mean_steps = count_failure_categories(scorable)
        summary.append(
            {
                "scenario": scenario,
                "harness": harness,
                "model": model,
                "source": source,
                "trials": score["trials"],
                "passed": score["passed"],
                "pass_rate": score["pass_rate"],
                "catastrophic_failures": score["catastrophic_failures"],
                "failure_breakdown": fail_counts,
                "logic_failures": fail_counts["logic_fail"],
                "max_steps_failures": fail_counts["max_steps"],
                "context_errors": fail_counts["context_error"],
                "timeouts": fail_counts["timeout"],
                "harness_errors": fail_counts["harness_error"],
                "timeout_mean_steps": timeout_mean_steps,
                "min_steps": min_steps,
                "mean_steps": mean_steps,
                "max_steps": max_steps,
                "min_peak_prompt_tokens": min_peak,
                "mean_peak_prompt_tokens": mean_peak,
                "max_peak_prompt_tokens": max_peak,
                "mean_cumulative_prompt_tokens": mean_cum,
                "min_cumulative_prompt_tokens": min_cum,
                "max_cumulative_prompt_tokens": max_cum,
                "min_cache_hit_pct": min_ch,
                "mean_cache_hit_pct": mean_ch,
                "max_cache_hit_pct": max_ch,
                "mean_elapsed_s": 0.0 if mean_el is None else mean_el,
                "min_elapsed_s": 0.0 if min_el is None else min_el,
                "max_elapsed_s": 0.0 if max_el is None else max_el,
                "blended_score": score["blended_score"],
            }
        )
    return summary


def aggregate_by_harness(
    rows: list[dict[str, Any]],
    token_cost_weight: float = DEFAULT_TOKEN_COST_WEIGHT,
) -> list[dict[str, Any]]:
    """Groups all trial rows by `(harness, model, source)` across scenarios with overall min/avg/max."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row.get("harness", "")),
            str(row.get("model", "")),
            str(row.get("source", "")),
        )
        grouped.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (harness, model, source), group in grouped.items():
        scorable = [r for r in group if not row_is_skipped(r)]
        score = compute_blended_score(scorable, token_cost_weight=token_cost_weight)
        cum_prompts = [int(r.get("cumulative_prompt_tokens", 0)) for r in scorable]
        peaks = [int(r.get("peak_prompt_tokens", 0)) for r in scorable]
        steps_list = [int(r.get("steps", 0)) for r in scorable]
        elapsed = [float(r.get("elapsed_s", 0.0)) for r in scorable]
        cache_hits = [
            float(r["cache_hit_pct"])
            for r in scorable
            if r.get("cache_hit_pct") is not None
        ]
        min_steps, mean_steps, max_steps = _stats_int(steps_list)
        min_peak, mean_peak, max_peak = _stats_int(peaks)
        min_cum, mean_cum, max_cum = _stats_int(cum_prompts)
        min_ch, mean_ch, max_ch = _stats_float(cache_hits, digits=1)
        min_el, mean_el, max_el = _stats_float(elapsed, digits=2)
        fail_counts, timeout_mean_steps = count_failure_categories(scorable)
        summary.append(
            {
                "harness": harness,
                "model": model,
                "source": source,
                "scenarios": len({str(r.get("scenario", "")) for r in scorable}),
                "trials": score["trials"],
                "passed": score["passed"],
                "pass_rate": score["pass_rate"],
                "catastrophic_failures": score["catastrophic_failures"],
                "failure_breakdown": fail_counts,
                "logic_failures": fail_counts["logic_fail"],
                "max_steps_failures": fail_counts["max_steps"],
                "context_errors": fail_counts["context_error"],
                "timeouts": fail_counts["timeout"],
                "harness_errors": fail_counts["harness_error"],
                "timeout_mean_steps": timeout_mean_steps,
                "min_steps": min_steps,
                "mean_steps": mean_steps,
                "max_steps": max_steps,
                "min_peak_prompt_tokens": min_peak,
                "mean_peak_prompt_tokens": mean_peak,
                "max_peak_prompt_tokens": max_peak,
                "min_cumulative_prompt_tokens": min_cum,
                "mean_cumulative_prompt_tokens": mean_cum,
                "max_cumulative_prompt_tokens": max_cum,
                "min_cache_hit_pct": min_ch,
                "mean_cache_hit_pct": mean_ch,
                "max_cache_hit_pct": max_ch,
                "min_elapsed_s": 0.0 if min_el is None else min_el,
                "mean_elapsed_s": 0.0 if mean_el is None else mean_el,
                "max_elapsed_s": 0.0 if max_el is None else max_el,
                "blended_score": score["blended_score"],
            }
        )
    return sorted(summary, key=lambda x: (-float(x["blended_score"]), str(x["harness"])))


def compare_against_baseline(
    challenger_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    token_cost_weight: float = DEFAULT_TOKEN_COST_WEIGHT,
    min_delta: float = 0.01,
) -> dict[str, Any]:
    """
    Recomputes both baseline and challenger blended scores from raw trial rows under identical
    `token_cost_weight`, returning deltas and a promotion verdict (`promote` / `noise` / `regress`).
    """
    challenger_keys = {
        (str(r.get("harness", "")), str(r.get("scenario", "")))
        for r in challenger_rows
        if not row_is_skipped(r)
    }
    challenger_scenarios = {scenario for _, scenario in challenger_keys}
    matched_baseline = [
        r
        for r in baseline_rows
        if (str(r.get("harness", "")), str(r.get("scenario", ""))) in challenger_keys
    ]
    if not challenger_keys:
        effective_baseline = []
    elif matched_baseline:
        effective_baseline = matched_baseline
    else:
        scenario_baseline = [
            r for r in baseline_rows if str(r.get("scenario", "")) in challenger_scenarios
        ]
        effective_baseline = scenario_baseline if scenario_baseline else baseline_rows
    base = compute_blended_score(effective_baseline, token_cost_weight=token_cost_weight)
    chal = compute_blended_score(challenger_rows, token_cost_weight=token_cost_weight)
    delta = round(chal["blended_score"] - base["blended_score"], 4)
    if delta >= min_delta:
        verdict = "promote"
    elif delta <= -min_delta:
        verdict = "regress"
    else:
        verdict = "noise"
    return {
        "token_cost_weight": token_cost_weight,
        "min_delta": min_delta,
        "baseline": base,
        "challenger": chal,
        "blended_delta": delta,
        "pass_rate_delta": round(chal["pass_rate"] - base["pass_rate"], 4),
        "verdict": verdict,
    }


def _md_cell(text: str) -> str:
    """Escapes pipes and collapses newlines so Markdown table cells stay single-line and aligned."""
    return " ".join(str(text).splitlines()).replace("|", r"\|")


def _format_prompt_blockquote(prompt: str) -> list[str]:
    """Formats a single- or multi-line prompt safely as a Markdown blockquote."""
    prompt_lines = prompt.splitlines()
    if len(prompt_lines) == 1 and "`" not in prompt:
        return [f"> Prompt: `{prompt}`"]
    out = [f"> **Prompt:** {prompt_lines[0]}"]
    for extra_line in prompt_lines[1:]:
        out.append(f"> {extra_line}" if extra_line else ">")
    return out


def render_targeted_section(rows: list[dict[str, Any]]) -> list[str]:
    """Extra REPORT.md tables for targeted (`T*`) rows: per-run behavior metrics + T4 plan-vs-build."""
    t_rows = [r for r in rows if isinstance(r, dict) and "targeted_metrics" in r]
    if not t_rows:
        return []
    lines = [
        "## Targeted Harness-Behavior Probes",
        "",
        "| Scenario | Harness | Model | Trial | Result | Steps | Total Tok | Elapsed | Behavior Metrics |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in sorted(t_rows, key=lambda x: (x["scenario"], x["harness"], x.get("model") or "", x.get("trial") or 0)):
        outcome = classify_row_outcome(r)
        result = "PASS" if outcome == "pass" else ("SKIP" if outcome == "skipped" else f"FAIL [{FAILURE_CATEGORY_LABELS.get(outcome, outcome)}]")
        total_tok = int(r.get("total_tokens") or (int(r.get("cumulative_prompt_tokens") or 0) + int(r.get("cumulative_completion_tokens") or 0)))
        lines.append(
            f"| {_md_cell(r['scenario'])} | **{_md_cell(r['harness'])}** | `{_md_cell(r.get('model') or '—')}` | "
            f"{r.get('trial') or 1} | {result} | {r.get('steps', 0)} | {total_tok:,} | {float(r.get('elapsed_s') or 0):.1f}s | "
            f"{_md_cell(format_targeted_metrics(r.get('targeted_metrics')))} |"
        )
    lines.append("")

    t4 = [r for r in t_rows if str(r["scenario"]).startswith("T4-") and not row_is_skipped(r)]
    if t4:
        lines.extend(
            [
                "### Plan vs Build (T4, mean per variant)",
                "",
                "| Variant | Harness | Model | Pass | Total Tok | Steps | Elapsed | Plan-Turn Tok | Plan-Turn Writes | PLAN.md Written |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for r in t4:
            groups.setdefault((r["scenario"], r["harness"], r.get("model") or ""), []).append(r)
        for (scen, harness, model_id), grp in sorted(groups.items()):
            n = len(grp)
            passed = sum(1 for r in grp if row_passed(r))
            mean = lambda key: sum(float(r.get(key) or 0) for r in grp) / n  # noqa: E731
            tm = [r.get("targeted_metrics") or {} for r in grp]
            plan_tok = [m["plan_tokens"] for m in tm if "plan_tokens" in m]
            plan_writes = [m["plan_write_attempts"] + m.get("plan_files_changed", 0) for m in tm if "plan_write_attempts" in m]
            plan_md = [m["plan_file_written"] for m in tm if "plan_file_written" in m]
            lines.append(
                f"| {_md_cell(scen)} | **{_md_cell(harness)}** | `{_md_cell(model_id or '—')}` | {passed}/{n} | "
                f"{mean('total_tokens'):,.0f} | {mean('steps'):.1f} | {mean('elapsed_s'):.1f}s | "
                f"{(f'{sum(plan_tok) / len(plan_tok):,.0f}' if plan_tok else '—')} | "
                f"{(str(sum(plan_writes)) if plan_writes else '—')} | "
                f"{(f'{sum(plan_md)}/{len(plan_md)}' if plan_md else '—')} |"
            )
        lines.append("")
    return lines


def render_markdown_report(
    rows: list[dict[str, Any]],
    token_cost_weight: float = DEFAULT_TOKEN_COST_WEIGHT,
    baseline_comparison: dict[str, Any] | None = None,
) -> str:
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
            lines.extend(_format_prompt_blockquote(str(meta["prompt"])))
        lines.append("")
        has_verify = any(
            r.get("verified") is not None
            or str(r.get("verify_note") or "").startswith("skipped")
            or classify_row_outcome(r) in FAILURE_CATEGORIES
            for r in scen_rows
        )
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
                outcome = classify_row_outcome(r)
                if outcome == "pass":
                    ver_col = "PASS"
                elif outcome == "skipped":
                    detail = _md_cell(str(r.get("verify_note") or "").removeprefix("skipped").strip())
                    ver_col = f"SKIP {detail}" if detail else "SKIP"
                elif outcome in FAILURE_CATEGORIES:
                    tag = FAILURE_CATEGORY_LABELS[outcome]
                    note = _md_cell(r.get("verify_note") or r.get("exit_error") or "")
                    ver_col = f"FAIL [{tag}] ({note})" if note else f"FAIL [{tag}]"
                else:
                    ver_col = "—"
                lines.append(
                    f"| **{_md_cell(r['harness'])}** | `{_md_cell(r['model'] or '—')}` | {_md_cell(r['source'])} | "
                    f"{r['steps']} | {r['step0_prompt_tokens']:,} | {tools_col} | "
                    f"{r['peak_prompt_tokens']:,} | {r['cumulative_prompt_tokens']:,} | "
                    f"{cache_col} | {ver_col} | {r['elapsed_s']:.1f}s |"
                )
            else:
                lines.append(
                    f"| **{_md_cell(r['harness'])}** | `{_md_cell(r['model'] or '—')}` | {_md_cell(r['source'])} | "
                    f"{r['steps']} | {r['step0_prompt_tokens']:,} | {tools_col} | "
                    f"{r['peak_prompt_tokens']:,} | {r['cumulative_prompt_tokens']:,} | "
                    f"{cache_col} | {r['elapsed_s']:.1f}s |"
                )
        lines.append("")

    lines.extend(render_targeted_section(rows))

    agg = aggregate_trials(rows, token_cost_weight=token_cost_weight)
    harness_agg = aggregate_by_harness(rows, token_cost_weight=token_cost_weight)
    if any(item["trials"] > 1 for item in agg):
        lines.append("## Multi-Trial Summary (Min / Avg / Max & Blended Score)")
        lines.append("")
        lines.append(
            f"Blended score = `pass_rate - {token_cost_weight} * (mean_total_tokens / 1M)`, "
            "always recomputed from raw trial metrics. Vector range charts: [`REPORT.svg`](REPORT.svg) · [`REPORT.html`](REPORT.html)."
        )
        lines.append("")
        lines.append(
            "| Scenario | Harness | Model | Pass | Fail Breakdown | Steps (Min / Avg / Max) | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Peak Prompt Tok (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |"
        )
        lines.append(
            "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for item in sorted(agg, key=lambda x: (x["scenario"], -x["blended_score"], x["harness"])):
            pass_col = f"{item['passed']}/{item['trials']} ({item['pass_rate'] * 100:.0f}%)"
            fail_col = format_failure_breakdown(
                item.get("failure_breakdown") or {},
                item.get("timeout_mean_steps"),
            )
            steps_col = (
                f"{item['min_steps']} / **{item['mean_steps']:.1f}** / {item['max_steps']}"
            )
            ch_col = (
                f"{item['min_cache_hit_pct']:.1f}% / **{item['mean_cache_hit_pct']:.1f}%** / {item['max_cache_hit_pct']:.1f}%"
                if item.get("mean_cache_hit_pct") is not None
                else "—"
            )
            time_col = (
                f"{item['min_elapsed_s']:.1f}s / **{item['mean_elapsed_s']:.1f}s** / {item['max_elapsed_s']:.1f}s"
            )
            peak_col = (
                f"{item['min_peak_prompt_tokens']:,} / **{item['mean_peak_prompt_tokens']:,.0f}** / {item['max_peak_prompt_tokens']:,}"
            )
            tok_col = (
                f"{item['min_cumulative_prompt_tokens']:,} / **{item['mean_cumulative_prompt_tokens']:,.0f}** / {item['max_cumulative_prompt_tokens']:,}"
            )
            lines.append(
                f"| {_md_cell(item['scenario'])} | **{_md_cell(item['harness'])}** | `{_md_cell(item['model'] or '—')}` | "
                f"{pass_col} | {fail_col} | {steps_col} | {ch_col} | {time_col} | "
                f"{peak_col} | {tok_col} | {item['blended_score']:.4f} |"
            )
        lines.append("")

        if harness_agg:
            lines.append("### Overall Harness Rollup (Min / Avg / Max Across All Runs)")
            lines.append("")
            lines.append(
                "| Harness | Model | Pass | Logic Fail | Max-Steps | Ctx Err | Timeout (Avg Steps) | Harness Err | Steps (Min / Avg / Max) | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for h in harness_agg:
                pass_col = f"{h['passed']}/{h['trials']} ({h['pass_rate'] * 100:.1f}%)"
                to_cnt = int(h.get("timeouts", 0))
                to_steps = h.get("timeout_mean_steps")
                to_col = f"{to_cnt} ({to_steps:.1f})" if to_cnt > 0 and to_steps is not None else str(to_cnt)
                steps_col = (
                    f"{h['min_steps']} / **{h['mean_steps']:.1f}** / {h['max_steps']}"
                )
                ch_col = (
                    f"{h['min_cache_hit_pct']:.1f}% / **{h['mean_cache_hit_pct']:.1f}%** / {h['max_cache_hit_pct']:.1f}%"
                    if h.get("mean_cache_hit_pct") is not None
                    else "—"
                )
                time_col = (
                    f"{h['min_elapsed_s']:.1f}s / **{h['mean_elapsed_s']:.1f}s** / {h['max_elapsed_s']:.1f}s"
                )
                tok_col = (
                    f"{h['min_cumulative_prompt_tokens']:,} / **{h['mean_cumulative_prompt_tokens']:,.0f}** / {h['max_cumulative_prompt_tokens']:,}"
                )
                lines.append(
                    f"| **{_md_cell(h['harness'])}** | `{_md_cell(h['model'] or '—')}` | {pass_col} | "
                    f"{int(h.get('logic_failures', 0))} | {int(h.get('max_steps_failures', 0))} | "
                    f"{int(h.get('context_errors', 0))} | {to_col} | {int(h.get('harness_errors', 0))} | "
                    f"{steps_col} | {ch_col} | {time_col} | {tok_col} | {h['blended_score']:.4f} |"
                )
            lines.append("")

        lines.append(render_ascii_range_charts(agg, harness_agg))

    if baseline_comparison is not None:
        base = baseline_comparison["baseline"]
        chal = baseline_comparison["challenger"]
        lines.append("## Baseline Comparison (Recomputed Under Identical Weights)")
        lines.append("")
        lines.append(
            f"- **Formula:** `pass_rate - {baseline_comparison['token_cost_weight']} * (mean_total_tokens / 1M)` "
            f"(promotion margin: `±{baseline_comparison['min_delta']:.4f}`)"
        )
        lines.append(
            f"- **Baseline:** pass `{base['passed']}/{base['trials']}` ({base['pass_rate'] * 100:.1f}%), "
            f"mean tokens `{base['mean_total_tokens']:,.0f}`, blended `{base['blended_score']:.4f}`"
        )
        lines.append(
            f"- **Challenger:** pass `{chal['passed']}/{chal['trials']}` ({chal['pass_rate'] * 100:.1f}%), "
            f"mean tokens `{chal['mean_total_tokens']:,.0f}`, blended `{chal['blended_score']:.4f}`"
        )
        lines.append(
            f"- **Delta:** `{baseline_comparison['blended_delta']:+.4f}` → **{baseline_comparison['verdict'].upper()}**"
        )
        lines.append("")

    return "\n".join(lines)


def write_report_artifacts(
    out_dir: Path,
    rows: list[dict[str, Any]],
    token_cost_weight: float = DEFAULT_TOKEN_COST_WEIGHT,
    baseline_comparison: dict[str, Any] | None = None,
) -> str:
    """Writes results.json, REPORT.md, REPORT.svg, and REPORT.html into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(
        rows,
        token_cost_weight=token_cost_weight,
        baseline_comparison=baseline_comparison,
    )
    (out_dir / "REPORT.md").write_text(md, encoding="utf-8")
    agg = aggregate_trials(rows, token_cost_weight=token_cost_weight)
    harness_agg = aggregate_by_harness(rows, token_cost_weight=token_cost_weight)
    svg = render_svg_report(agg, harness_agg)
    (out_dir / "REPORT.svg").write_text(svg, encoding="utf-8")
    html_doc = render_html_report(
        agg,
        harness_agg,
        svg,
        baseline_comparison=baseline_comparison,
    )
    (out_dir / "REPORT.html").write_text(html_doc, encoding="utf-8")
    return md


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


def resolve_omp_bin() -> str:
    found = shutil.which("omp")
    if found:
        return found
    local_omp = Path.home() / ".local" / "bin" / "omp"
    if local_omp.is_file():
        return str(local_omp)
    return "omp"


def resolve_vibe_bin() -> str:
    found = shutil.which("vibe")
    if found:
        return found
    local_vibe = Path.home() / ".local" / "bin" / "vibe"
    if local_vibe.is_file():
        return str(local_vibe)
    return "vibe"


def resolve_a0lite_bin() -> str:
    for name in ("a0lite", "a0"):
        found = shutil.which(name)
        if found:
            return found
        local_bin = Path.home() / ".local" / "bin" / name
        if local_bin.is_file():
            return str(local_bin)
    return "a0lite"


def resolve_freehand_bin() -> str:
    found = shutil.which("freehand")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "freehand"
    if local_bin.is_file():
        return str(local_bin)
    return "freehand"


def build_harness_stdin(harness: str, prompt: str) -> str | None:
    if harness == "a0lite":
        return json.dumps({"message": prompt}, ensure_ascii=False) + "\n"
    return None


def build_harness_command(
    harness: str,
    prompt: str,
    proxy_url: str,
    upstream: str,
    model: str,
    repo: Path,
    entropy_bin: str,
    max_steps: int | None = None,
    temp_dir: Path | None = None,
    writable: bool = False,
    context_window: int | None = None,
    cargo_target_dir: Path | None = None,
    enable_lsp: bool = False,
    continue_session: bool = False,
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    if cargo_target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(cargo_target_dir)

    if harness in {"entropy", "entropy-hashline", "entropy-minimal"}:
        # Isolate benchmark runs from ambient caller ENTROPY_* endpoint/model overrides.
        for var in (
            "ENTROPY_PROFILE",
            "ENTROPY_PROVIDER",
            "ENTROPY_WIRE",
            "ENTROPY_API_KEY_ENV",
            "ENTROPY_MODEL",
            "ENTROPY_CONTEXT_WINDOW",
        ):
            env.pop(var, None)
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
        if temp_dir is not None:
            chats_dir = temp_dir / "entropy-chats"
            chats_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--chats-dir", str(chats_dir)])
        if harness == "entropy":
            cmd.extend(["--edit-mode", "replace"])
        elif harness == "entropy-hashline":
            cmd.extend(["--edit-mode", "hashline"])
        if harness == "entropy-minimal":
            cmd.append("--minimal")
        if context_window:
            cmd.extend(["--context", str(context_window)])
        if enable_lsp and harness != "entropy-minimal":
            cmd.append("--trust-workspace")
        if not writable and harness != "entropy-minimal":
            cmd.append("--plan")
        if max_steps is not None:
            cmd.extend(["--max-steps", str(max_steps)])
        if continue_session:
            # `--continue` resumes the newest chat for this workspace in `--chats-dir` (v0.13+).
            cmd.append("--continue")
        cmd.extend(
            [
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
            env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
            env["ANTHROPIC_AUTH_TOKEN"] = "bench-proxy"
            env["ANTHROPIC_API_KEY"] = "bench-proxy"
            env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
            env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
            env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
            env["CLAUDE_CODE_SUBAGENT_MODEL"] = model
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
        oc_root = (temp_dir or Path(tempfile.mkdtemp(prefix="entropy-bench-opencode-"))) / "opencode"
        (oc_root / "config").mkdir(parents=True, exist_ok=True)
        (oc_root / "data").mkdir(parents=True, exist_ok=True)
        (oc_root / "cache").mkdir(parents=True, exist_ok=True)
        (oc_root / "state").mkdir(parents=True, exist_ok=True)
        env["OPENCODE_CONFIG_DIR"] = str(oc_root / "config")
        env["XDG_CONFIG_HOME"] = str(oc_root / "config")
        env["XDG_DATA_HOME"] = str(oc_root / "data")
        env["XDG_CACHE_HOME"] = str(oc_root / "cache")
        env["XDG_STATE_HOME"] = str(oc_root / "state")
        env["OPENCODE_DISABLE_PROJECT_CONFIG"] = "1"
        env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"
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

    if harness == "omp":
        omp_bin = resolve_omp_bin()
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
        agent_dir = (temp_dir or Path(tempfile.mkdtemp(prefix="entropy-bench-omp-"))) / "omp-agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        omp_model: dict[str, Any] = {"id": model}
        if context_window:
            omp_model["contextWindow"] = context_window
        (agent_dir / "models.json").write_text(
            json.dumps(
                {
                    "providers": {
                        "bench": {
                            "baseUrl": base_url,
                            "api": api_kind,
                            "apiKey": api_key,
                            "models": [omp_model],
                        }
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        env.pop("OMP_PROFILE", None)
        env.pop("PI_PROFILE", None)
        env["PI_CODING_AGENT_DIR"] = str(agent_dir)
        omp_tools = (
            "read,edit,write,bash,grep,glob,lsp"
            if (writable and enable_lsp)
            else ("read,edit,write,bash,grep,glob" if writable else "read,grep,glob")
        )
        cmd = [
            omp_bin,
            "--no-session",
            "--tools",
            omp_tools,
            "--offline",
            "--no-extensions",
            "--no-skills",
            "--no-rules",
            "--no-title",
            "--auto-approve",
            "--model",
            f"bench/{model}",
            "-p",
            prompt,
        ]
        if not enable_lsp:
            cmd.insert(cmd.index("--tools"), "--no-tools")
            cmd.insert(cmd.index("--no-title"), "--no-lsp")
        return cmd, env

    if harness == "vibe":
        vibe_bin = resolve_vibe_bin()
        vibe_home = (temp_dir or Path(tempfile.mkdtemp(prefix="entropy-bench-vibe-"))) / "vibe-home"
        vibe_home.mkdir(parents=True, exist_ok=True)
        env["VIBE_HOME"] = str(vibe_home)
        up_lower = upstream.lower()
        if "api.openai.com" in up_lower and env.get("OPENAI_API_KEY"):
            env["BENCH_API_KEY"] = env["OPENAI_API_KEY"]
        elif "mistral.ai" in up_lower and env.get("MISTRAL_API_KEY"):
            env["BENCH_API_KEY"] = env["MISTRAL_API_KEY"]
        else:
            env["BENCH_API_KEY"] = "bench-proxy"
        if not env.get("MISTRAL_API_KEY"):
            env["MISTRAL_API_KEY"] = "bench-proxy"

        config_lines = [
            f"active_model = {json.dumps(model)}",
            "enable_auto_update = false",
            "enable_update_checks = false",
            "enable_telemetry = false",
            "enable_model_catalog = false",
            "enable_builtin_models = false",
            "enable_mcp = false",
            "enable_connectors = false",
            "enable_otel = false",
            "enable_auto_approve = true",
            'default_approval_policy = "auto-approve"',
            "",
            "[experiments]",
            "enable = false",
            "",
            "[session_logging]",
            "enabled = false",
            "generate_titles = false",
            "",
        ]
        if not writable:
            config_lines.extend(
                [
                    "[tools.edit]",
                    'permission = "never"',
                    "",
                    "[tools.write_file]",
                    'permission = "never"',
                    "",
                ]
            )
        config_lines.extend(
            [
                "[[providers]]",
                'name = "bench"',
                f"api_base = {json.dumps(f'{proxy_url}/v1')}",
                'api_key_env_var = "BENCH_API_KEY"',
                'api_style = "openai"',
                'backend = "generic"',
                "",
                "[[models]]",
                f"name = {json.dumps(model)}",
                'provider = "bench"',
                f"alias = {json.dumps(model)}",
                "input_price = 0.0",
                "output_price = 0.0",
            ]
        )
        if context_window:
            config_lines.append(f"max_context_length = {int(context_window)}")
        (vibe_home / "config.toml").write_text("\n".join(config_lines) + "\n", encoding="utf-8")

        cmd = [
            vibe_bin,
            "--workdir",
            str(repo),
            "--trust",
            "--approval-policy",
            "auto-approve",
            "--model",
            model,
            "--output",
            "text",
            "-p",
            prompt,
        ]
        return cmd, env

    if harness == "a0lite":
        a0_bin = resolve_a0lite_bin()
        a0_home = (temp_dir or Path(tempfile.mkdtemp(prefix="entropy-bench-a0lite-"))) / "a0lite-home"
        cfg_dir = a0_home / "config" / ".a0lite"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        real_home = Path.home()
        env.setdefault("CARGO_HOME", str(real_home / ".cargo"))
        env.setdefault("RUSTUP_HOME", str(real_home / ".rustup"))
        env["HOME"] = str(a0_home)
        env["A0LITE_HOME"] = str(a0_home)
        up_lower = upstream.lower()
        if "api.openai.com" in up_lower and env.get("OPENAI_API_KEY"):
            api_key = "$OPENAI_API_KEY"
        elif "anthropic.com" in up_lower and env.get("ANTHROPIC_API_KEY"):
            api_key = "$ANTHROPIC_API_KEY"
        else:
            api_key = "bench-proxy"
        settings: dict[str, Any] = {
            "provider": "bench",
            "model": model,
            "update": "off",
            "plugins": {"a0lite/update": False},
            "providers": {
                "bench": {
                    "title": "BenchProxy",
                    "url": f"{proxy_url}/v1",
                    "key": api_key,
                }
            },
        }
        if context_window:
            settings["context"] = {
                "compact": max(1024, int(context_window * 0.75)),
                "limit": int(context_window),
            }
        (cfg_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        # Mark repo and ancestor paths (both raw and symlink-resolved, e.g. macOS /var -> /private/var)
        # as untrusted in isolated bench mode so project overrides do not load or warn.
        resolved_repo = repo.resolve()
        trust_map = {
            str(p): False
            for p in (repo, *repo.parents, resolved_repo, *resolved_repo.parents)
        }
        (a0_home / "trust.json").write_text(json.dumps(trust_map, indent=2) + "\n", encoding="utf-8")
        cmd = [a0_bin, "--isolated", "pipe"]
        return cmd, env

    if harness == "freehand":
        fh_bin = resolve_freehand_bin()
        fh_home = (temp_dir or Path(tempfile.mkdtemp(prefix="entropy-bench-freehand-"))) / "freehand-home"
        fh_home.mkdir(parents=True, exist_ok=True)
        env["FREEHAND_HOME"] = str(fh_home)
        up_lower = upstream.lower()
        is_anthropic = "anthropic.com" in up_lower
        is_openai = "api.openai.com" in up_lower
        if is_anthropic:
            provider = "anthropic"
            api_base = proxy_url
        elif is_openai:
            provider = "openai-responses"
            api_base = f"{proxy_url}/v1"
        else:
            provider = "openai-chat"
            api_base = f"{proxy_url}/v1"
        resolved_repo = repo.resolve()
        projects_map = {
            str(repo): "untrusted",
            str(resolved_repo): "untrusted",
        }
        fh_cfg: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "api_base": api_base,
            "session_titles": "off",
            "model_catalog_url": None,
            "projects": projects_map,
        }
        if is_anthropic and env.get("ANTHROPIC_API_KEY"):
            fh_cfg["auth"] = "api_key"
            fh_cfg["api_key_env"] = "ANTHROPIC_API_KEY"
        elif is_openai and env.get("OPENAI_API_KEY"):
            fh_cfg["auth"] = "api_key"
            fh_cfg["api_key_env"] = "OPENAI_API_KEY"
        else:
            fh_cfg["auth"] = "none"
        if context_window:
            fh_cfg["context_window"] = int(context_window)
        (fh_home / "config.json").write_text(json.dumps(fh_cfg, indent=2) + "\n", encoding="utf-8")
        cmd = [fh_bin, "-p", prompt]
        return cmd, env

    raise ValueError(f"Unknown harness `{harness}` (expected: {', '.join(VALID_HARNESSES)})")


def run_one(
    harness: str,
    scenario: str,
    upstream: str,
    model: str,
    repo: Path,
    out_dir: Path,
    entropy_bin: str,
    max_steps: int | None,
    mock: bool,
    upstream_api_key: str | None = None,
    context_window: int | None = None,
    timeout_s: int = 480,
    trial: int | None = None,
) -> dict[str, Any]:
    if is_targeted_scenario(scenario):
        return run_targeted_one(
            harness=harness,
            scenario=scenario,
            upstream=upstream,
            model=model,
            repo=repo,
            out_dir=out_dir,
            entropy_bin=entropy_bin,
            max_steps=max_steps,
            mock=mock,
            upstream_api_key=upstream_api_key,
            context_window=context_window,
            timeout_s=timeout_s,
            trial=trial,
        )
    suffix = f"__t{trial}" if trial is not None else ""
    log_path = out_dir / "traces" / f"{harness}__{scenario}{suffix}.jsonl"
    out_txt_dir = out_dir / "outputs"
    out_file = out_txt_dir / f"{harness}__{scenario}{suffix}.txt"
    stderr_file = out_txt_dir / f"{harness}__{scenario}{suffix}.stderr.txt"
    for stale in (log_path, out_file, stderr_file):
        if stale.exists():
            stale.unlink()

    scen_meta = SCENARIOS[scenario]
    min_timeout_s = scen_meta.get("min_timeout_s")
    effective_timeout_s = max(timeout_s, int(min_timeout_s)) if min_timeout_s else timeout_s

    server, state, port = start_proxy_in_thread(
        upstream_url=upstream,
        log_path=log_path,
        harness=harness,
        scenario=scenario,
        port=0,
        mock=mock,
        upstream_api_key=upstream_api_key,
        upstream_timeout=max(300, effective_timeout_s),
    )
    proxy_url = f"http://127.0.0.1:{port}"
    prompt = str(scen_meta["prompt"])
    writable = bool(scen_meta.get("writable", False))
    enable_lsp = bool(scen_meta.get("enable_lsp", False))
    min_max_steps = scen_meta.get("min_max_steps")
    effective_max_steps = (
        (max(max_steps, int(min_max_steps)) if min_max_steps else max_steps)
        if max_steps is not None
        else None
    )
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
    stderr_text = ""
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix=f"entropy-bench-{harness}-") as tmp:
            tmp_path = Path(tmp)
            if scenario == "S4-multi-turn-fix":
                work_repo = prepare_s4_workspace(repo, tmp_path)
            elif scenario == "S6-lsp-refactor":
                work_repo = prepare_s6_workspace(tmp_path)
            elif is_capability_scenario(scenario):
                work_repo = prepare_capability_workspace(scenario, tmp_path)
            elif is_long_context_scenario(scenario):
                work_repo = prepare_long_context_workspace(scenario, tmp_path)
            else:
                work_repo = repo
            s6_target_dir = (tmp_path / "s6-target").resolve()
            cap_target_dir = (tmp_path / "cap-target").resolve()
            effective_target_dir = (
                s6_target_dir
                if scenario == "S6-lsp-refactor"
                else (
                    cap_target_dir
                    if is_capability_scenario(scenario)
                    else (cargo_target_dir if writable else None)
                )
            )
            cmd, env = build_harness_command(
                harness,
                prompt,
                proxy_url,
                upstream,
                model,
                work_repo,
                entropy_bin,
                effective_max_steps,
                temp_dir=tmp_path,
                writable=writable,
                context_window=effective_ctx,
                cargo_target_dir=effective_target_dir,
                enable_lsp=enable_lsp,
            )
            stdin_text = build_harness_stdin(harness, prompt)
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(work_repo),
                    env=env,
                    input=stdin_text,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout_s,
                )
                elapsed_s = time.monotonic() - t0
                exit_code = proc.returncode
                stdout_text = proc.stdout or ""
                out_txt_dir.mkdir(parents=True, exist_ok=True)
                out_file.write_text(stdout_text, encoding="utf-8")
                stderr_text = proc.stderr or ""
                if stderr_text.strip():
                    stderr_file.write_text(stderr_text, encoding="utf-8")
                if proc.returncode != 0:
                    sys.stderr.write(
                        f"[warn] {harness}/{scenario}{suffix} exited {proc.returncode}: {stderr_text[:400]}\n"
                    )
            except subprocess.TimeoutExpired as exc:
                elapsed_s = time.monotonic() - t0
                exit_code = 124
                verify_note = f"timeout ({effective_timeout_s}s)"
                if scenario in ("S4-multi-turn-fix", "S5-compaction-retention", "S6-lsp-refactor") or is_capability_scenario(scenario) or is_long_context_scenario(scenario):
                    verified = False
                out_txt_dir.mkdir(parents=True, exist_ok=True)
                partial_out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
                stdout_text = partial_out
                out_file.write_text(partial_out, encoding="utf-8")
                partial_err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", errors="replace")
                stderr_text = partial_err
                if partial_err.strip():
                    stderr_file.write_text(partial_err, encoding="utf-8")
                sys.stderr.write(f"[warn] {harness}/{scenario}{suffix} timed out after {elapsed_s:.1f}s\n")
            except FileNotFoundError:
                elapsed_s = time.monotonic() - t0
                exit_code = 127
                verify_note = f"binary not found: {cmd[0]}"
                if scenario in ("S4-multi-turn-fix", "S5-compaction-retention", "S6-lsp-refactor") or is_capability_scenario(scenario) or is_long_context_scenario(scenario):
                    verified = False
                sys.stderr.write(f"[warn] {harness}/{scenario}{suffix}: {verify_note}\n")
            if scenario == "S4-multi-turn-fix" and not mock and exit_code not in (124, 127):
                verified, verify_note = verify_s4_workspace(work_repo, cargo_target_dir)
            elif scenario == "S5-compaction-retention" and not mock and exit_code not in (124, 127):
                verified, verify_note = verify_s5_output(harness, stdout_text)
            elif scenario == "S6-lsp-refactor" and not mock and exit_code not in (124, 127):
                verified, verify_note = verify_s6_workspace(work_repo, s6_target_dir)
            elif is_capability_scenario(scenario) and not mock and exit_code not in (124, 127):
                verified, verify_note = verify_capability_workspace(scenario, work_repo, cap_target_dir)
            elif is_long_context_scenario(scenario) and not mock and exit_code not in (124, 127):
                verified, verify_note = verify_long_context_workspace(scenario, work_repo, cap_target_dir)
    finally:
        server.shutdown()
        server.server_close()
        records = state.close_and_snapshot()

    failure_category = detect_failure_category(
        verified=verified,
        verify_note=verify_note,
        exit_code=exit_code,
        steps=len(records),
        stdout_text=stdout_text,
        stderr_text=stderr_text,
    )
    exit_error = extract_sanitized_exit_error(
        exit_code=exit_code,
        stderr_text=stderr_text,
        stdout_text=stdout_text,
        verify_note=verify_note,
    )

    return summarize_trace(
        records,
        harness=harness,
        scenario=scenario,
        model_fallback=model,
        elapsed_s=elapsed_s,
        measurement_source="mock (exact payload)" if mock else "proxy",
        verified=verified,
        verify_note=verify_note,
        exit_code=exit_code,
        trial=trial,
        trace_path=str(log_path.relative_to(out_dir)) if log_path.exists() else None,
        output_path=str(out_file.relative_to(out_dir)) if out_file.exists() else None,
        failure_category=failure_category,
        exit_error=exit_error,
    )


# Harnesses that support `--plan` + `--continue` multi-turn sessions (entropy-minimal drops --plan).
TARGETED_MULTI_TURN_HARNESSES: tuple[str, ...] = ("entropy", "entropy-hashline")


def _decode_partial(data: Any) -> str:
    if isinstance(data, str):
        return data
    return (data or b"").decode("utf-8", errors="replace")


def run_targeted_one(
    harness: str,
    scenario: str,
    upstream: str,
    model: str,
    repo: Path,
    out_dir: Path,
    entropy_bin: str,
    max_steps: int | None,
    mock: bool,
    upstream_api_key: str | None = None,
    context_window: int | None = None,
    timeout_s: int = 480,
    trial: int | None = None,
) -> dict[str, Any]:
    """
    Runs one targeted (`T*`) scenario: one or more sequential harness turns against a single
    recording proxy and temp workspace (turn N>1 resumes the session with `--continue`), then grades
    the workspace + final answer and attaches `targeted_metrics` and per-turn `turns` stats.
    """
    del repo  # targeted workspaces are fully synthetic
    suffix = f"__t{trial}" if trial is not None else ""
    stem = f"{harness}__{scenario}{suffix}"
    log_path = out_dir / "traces" / f"{stem}.jsonl"
    out_txt_dir = out_dir / "outputs"
    out_file = out_txt_dir / f"{stem}.txt"
    stderr_file = out_txt_dir / f"{stem}.stderr.txt"
    for stale in (log_path, out_file, stderr_file, *out_txt_dir.glob(f"{stem}__turn*.txt")):
        if stale.exists():
            stale.unlink()

    scen_meta = SCENARIOS[scenario]
    turns = targeted_turns(scenario)
    source = "mock (exact payload)" if mock else "proxy"
    if (len(turns) > 1 or any(t["plan"] for t in turns)) and harness not in TARGETED_MULTI_TURN_HARNESSES:
        return summarize_trace(
            [],
            harness=harness,
            scenario=scenario,
            model_fallback=model,
            measurement_source=source,
            verified=None,
            verify_note="skipped (Plan→Build multi-turn needs --plan/--continue: entropy harness only)",
            trial=trial,
        )

    min_timeout_s = scen_meta.get("min_timeout_s")
    effective_timeout_s = max(timeout_s, int(min_timeout_s)) if min_timeout_s else timeout_s
    forced_steps = scen_meta.get("force_max_steps")
    min_max_steps = scen_meta.get("min_max_steps")
    if forced_steps:
        effective_max_steps: int | None = int(forced_steps)
    elif max_steps is not None:
        effective_max_steps = max(max_steps, int(min_max_steps)) if min_max_steps else max_steps
    else:
        effective_max_steps = None

    server, state, port = start_proxy_in_thread(
        upstream_url=upstream,
        log_path=log_path,
        harness=harness,
        scenario=scenario,
        port=0,
        mock=mock,
        upstream_api_key=upstream_api_key,
        upstream_timeout=max(300, effective_timeout_s),
    )
    proxy_url = f"http://127.0.0.1:{port}"

    verified: bool | None = None
    verify_note = ""
    exit_code = 0
    metrics: dict[str, Any] = {}
    turn_rows: list[dict[str, Any]] = []
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix=f"entropy-bench-{harness}-") as tmp:
            tmp_path = Path(tmp)
            work_repo = prepare_targeted_workspace(scenario, tmp_path)
            target_dir = (tmp_path / "cap-target").resolve()
            initial_snap = snapshot_workspace(work_repo)
            last_stdout = ""
            last_analysis: dict[str, Any] | None = None
            for idx, turn in enumerate(turns):
                before = snapshot_workspace(work_repo)
                rec_before = len(state.records)
                cmd, env = build_harness_command(
                    harness,
                    turn["prompt"],
                    proxy_url,
                    upstream,
                    model,
                    work_repo,
                    entropy_bin,
                    effective_max_steps,
                    temp_dir=tmp_path,
                    writable=not turn["plan"],
                    context_window=context_window,
                    cargo_target_dir=target_dir,
                    continue_session=idx > 0,
                )
                stdin_text = build_harness_stdin(harness, turn["prompt"])
                t_turn = time.monotonic()
                turn_stdout = ""
                turn_stderr = ""
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(work_repo),
                        env=env,
                        input=stdin_text,
                        capture_output=True,
                        text=True,
                        timeout=effective_timeout_s,
                    )
                    turn_exit = proc.returncode
                    turn_stdout = proc.stdout or ""
                    turn_stderr = proc.stderr or ""
                    if turn_exit != 0:
                        sys.stderr.write(
                            f"[warn] {harness}/{scenario}{suffix} turn {idx + 1} exited {turn_exit}: {turn_stderr[:400]}\n"
                        )
                except subprocess.TimeoutExpired as exc:
                    turn_exit = 124
                    verify_note = f"timeout ({effective_timeout_s}s)"
                    turn_stdout = _decode_partial(exc.stdout)
                    turn_stderr = _decode_partial(exc.stderr)
                    sys.stderr.write(f"[warn] {harness}/{scenario}{suffix} turn {idx + 1} timed out\n")
                except FileNotFoundError:
                    turn_exit = 127
                    verify_note = f"binary not found: {cmd[0]}"
                    sys.stderr.write(f"[warn] {harness}/{scenario}{suffix}: {verify_note}\n")
                turn_elapsed = time.monotonic() - t_turn
                exit_code = turn_exit
                after = snapshot_workspace(work_repo)
                recs = list(state.records)[rec_before:]
                analysis = analyze_entropy_turn(turn_stdout) if harness.startswith("entropy") else None
                if analysis is not None and analysis["events"] == 0:
                    analysis = None
                turn_text = (
                    analysis["last_text"]
                    if analysis is not None
                    else extract_final_text_for_verify(harness, turn_stdout)
                )
                prompt_tok = sum(int(r.get("prompt_tokens") or 0) for r in recs)
                comp_tok = sum(int(r.get("completion_tokens") or 0) for r in recs)
                summary = (analysis or {}).get("summary") or {}
                turn_rows.append(
                    {
                        "turn": idx + 1,
                        "plan": bool(turn["plan"]),
                        "exit_code": turn_exit,
                        "elapsed_s": round(turn_elapsed, 2),
                        "steps": len(recs),
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                        "total_tokens": prompt_tok + comp_tok,
                        "finished_reason": summary.get("finished_reason"),
                        "tool_calls": len(analysis["calls"]) if analysis else None,
                        "write_attempts": (
                            sum(1 for c in analysis["calls"] if c["name"] in WRITE_TOOL_NAMES)
                            if analysis
                            else 0
                        ),
                        "changed_files": changed_files(before, after),
                        "final_chars": len(turn_text.strip()),
                    }
                )
                if len(turns) > 1:
                    out_txt_dir.mkdir(parents=True, exist_ok=True)
                    (out_txt_dir / f"{stem}__turn{idx + 1}.txt").write_text(turn_stdout, encoding="utf-8")
                    stdout_parts.append(f"# --- turn {idx + 1} ({'plan' if turn['plan'] else 'build'}) ---\n")
                stdout_parts.append(turn_stdout)
                if turn_stderr.strip():
                    stderr_parts.append(turn_stderr)
                last_stdout = turn_stdout
                last_analysis = analysis
                if turn_exit in (124, 127):
                    break

            if exit_code in (124, 127):
                verified = None if mock else False
            else:
                ctx = {
                    "scenario": scenario,
                    "harness": harness,
                    "workspace": work_repo,
                    "final_text": (
                        last_analysis["last_text"]
                        if last_analysis is not None
                        else extract_final_text_for_verify(harness, last_stdout)
                    ),
                    "analysis": last_analysis,
                    "turns": turn_rows,
                    "changed": changed_files(initial_snap, snapshot_workspace(work_repo)),
                    "exit_code": exit_code,
                    "steps": len(state.records),
                }
                try:
                    v, note, metrics = verify_targeted_workspace(scenario, ctx)
                except Exception as exc:  # noqa: BLE001 - grader bugs must not abort the suite
                    v, note = False, f"grader error: {type(exc).__name__}: {exc}"
                if mock:
                    verified, verify_note = None, f"mock ({note})"
                else:
                    verified, verify_note = v, note
    finally:
        server.shutdown()
        server.server_close()
        records = state.close_and_snapshot()

    elapsed_s = time.monotonic() - t0
    stdout_text = "".join(stdout_parts)
    stderr_text = "\n".join(stderr_parts)
    if stdout_text:
        out_txt_dir.mkdir(parents=True, exist_ok=True)
        out_file.write_text(stdout_text, encoding="utf-8")
    if stderr_text.strip():
        out_txt_dir.mkdir(parents=True, exist_ok=True)
        stderr_file.write_text(stderr_text, encoding="utf-8")

    failure_category = detect_failure_category(
        verified=verified,
        verify_note=verify_note,
        exit_code=exit_code,
        steps=len(records),
        stdout_text=stdout_text,
        stderr_text=stderr_text,
    )
    exit_error = extract_sanitized_exit_error(
        exit_code=exit_code,
        stderr_text=stderr_text,
        stdout_text=stdout_text,
        verify_note=verify_note,
    )
    row = summarize_trace(
        records,
        harness=harness,
        scenario=scenario,
        model_fallback=model,
        elapsed_s=elapsed_s,
        measurement_source=source,
        verified=verified,
        verify_note=verify_note,
        exit_code=exit_code,
        trial=trial,
        trace_path=str(log_path.relative_to(out_dir)) if log_path.exists() else None,
        output_path=str(out_file.relative_to(out_dir)) if out_file.exists() else None,
        failure_category=failure_category,
        exit_error=exit_error,
    )
    row["total_tokens"] = int(row["cumulative_prompt_tokens"]) + int(row["cumulative_completion_tokens"])
    row["max_steps_budget"] = effective_max_steps
    row["turns"] = turn_rows
    row["targeted_metrics"] = metrics
    return row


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
        help="Comma-separated harnesses to run: " + ",".join(VALID_HARNESSES),
    )
    parser.add_argument(
        "--suite",
        choices=["core", "capability", "long", "targeted", "all"],
        default="core",
        help="Scenario suite to run when --scenarios is omitted (core=S1-S6, capability=10 Linux tasks C1-C4,C6-C11 + optional C5 Swift, long=L1-L2 long-context 256k/1M tasks, targeted=T1-T4 harness-behavior probes, all=core+capability+long)",
    )
    parser.add_argument(
        "--scenarios",
        default=None,
        help=f"Comma-separated scenarios ({', '.join(SCENARIOS.keys())}); overrides --suite",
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
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional explicit --max-steps override for Entropy runs (default: omitted so Entropy uses its shipping MAX_STEPS=100, matching other harnesses' out-of-the-box defaults)",
    )
    parser.add_argument("--timeout", type=int, default=480, help="Per-harness timeout in seconds")
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of trials per harness+scenario (use >=3 to measure variance & collapses)",
    )
    parser.add_argument(
        "--token-cost-weight",
        type=float,
        default=DEFAULT_TOKEN_COST_WEIGHT,
        help="Token penalty weight λ per 1M total tokens in blended score (default: 0.005)",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Optional baseline results.json to compare against under identical weights",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.01,
        help="Minimum blended score margin required to mark a baseline comparison as PROMOTE",
    )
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
    parser.add_argument("--resume", action="store_true", help="Resume from existing results.json in --out, skipping completed (scenario, harness, trial) entries")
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
    for h in harnesses:
        if h not in VALID_HARNESSES:
            parser.error(f"Unknown harness `{h}`. Valid: {', '.join(VALID_HARNESSES)}")
    scenarios = select_suite_scenarios(args.suite, args.scenarios)
    for s in scenarios:
        if s not in SCENARIOS:
            parser.error(f"Unknown scenario `{s}`. Valid: {', '.join(SCENARIOS.keys())}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str, int | None]] = set()
    existing_results = args.out / "results.json"
    if args.resume and existing_results.is_file():
        loaded = json.loads(existing_results.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            rows.extend(loaded)
            for r in loaded:
                if isinstance(r, dict):
                    completed_keys.add(
                        (
                            str(r.get("scenario", "")),
                            str(r.get("harness", "")),
                            str(r.get("model", "")),
                            r.get("trial"),
                        )
                    )
            print(f"Resuming from {existing_results} ({len(rows)} existing rows).", flush=True)

    entropy_bin = (
        str(Path(args.entropy_bin).resolve())
        if Path(args.entropy_bin).is_file()
        else args.entropy_bin
    )

    if args.trials < 1:
        parser.error("--trials must be >= 1")

    for scenario in scenarios:
        for harness in harnesses:
            for trial_idx in range(1, args.trials + 1):
                trial_num = trial_idx if args.trials > 1 else None
                if (scenario, harness, args.model, trial_num) in completed_keys:
                    continue
                trial_tag = f" [trial {trial_idx}/{args.trials}]" if args.trials > 1 else ""
                print(f"Running {harness} on {scenario} ({args.model}){trial_tag}…", flush=True)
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
                    trial=trial_num,
                )
                rows.append(row)
                write_report_artifacts(
                    args.out,
                    rows,
                    token_cost_weight=args.token_cost_weight,
                    baseline_comparison=None,
                )

    if args.import_telemetry is not None:
        existing_imported = {
            json.dumps(r, sort_keys=True) for r in rows if isinstance(r, dict)
        }
        for imported_row in load_imported_telemetry(args.import_telemetry):
            key = json.dumps(imported_row, sort_keys=True)
            if key not in existing_imported:
                existing_imported.add(key)
                rows.append(imported_row)

    baseline_comparison = None
    if args.compare_baseline is not None:
        baseline_rows = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
        if not isinstance(baseline_rows, list):
            parser.error(f"{args.compare_baseline} must contain a JSON array of benchmark rows")
        baseline_comparison = compare_against_baseline(
            rows,
            baseline_rows,
            token_cost_weight=args.token_cost_weight,
            min_delta=args.min_delta,
        )

    md = write_report_artifacts(
        args.out,
        rows,
        token_cost_weight=args.token_cost_weight,
        baseline_comparison=baseline_comparison,
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
