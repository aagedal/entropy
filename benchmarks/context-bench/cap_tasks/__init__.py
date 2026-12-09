"""Contamination-free custom multi-language capability benchmark suite (C1-C5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    c1_rust_bug_hunt,
    c2_python_dag,
    c3_ts_refactor,
    c4_rust_wal,
    c5_swift_swiftui,
)

CAPABILITY_MODULES: dict[str, Any] = {
    "C1-rust-bug-hunt": c1_rust_bug_hunt,
    "C2-python-dag-feature": c2_python_dag,
    "C3-ts-api-refactor": c3_ts_refactor,
    "C4-rust-wal-compaction": c4_rust_wal,
    "C5-swift-swiftui": c5_swift_swiftui,
}

CAPABILITY_SCENARIOS: dict[str, dict[str, Any]] = {
    scen_id: dict(mod.SCENARIO_META)
    for scen_id, mod in CAPABILITY_MODULES.items()
}


def is_capability_scenario(scenario: str) -> bool:
    return scenario in CAPABILITY_MODULES


def prepare_capability_workspace(scenario: str, dst_dir: Path) -> Path:
    return CAPABILITY_MODULES[scenario].prepare(dst_dir)


def verify_capability_workspace(
    scenario: str, workspace: Path, target_dir: Path
) -> tuple[bool | None, str]:
    return CAPABILITY_MODULES[scenario].verify(workspace, target_dir)
