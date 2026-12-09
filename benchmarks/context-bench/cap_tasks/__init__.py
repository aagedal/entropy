"""Contamination-free custom multi-language capability benchmark suite (C1-C11, 10 non-Swift Linux tasks + optional Swift)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    c1_rust_bug_hunt,
    c2_python_dag,
    c3_ts_refactor,
    c4_rust_wal,
    c5_swift_swiftui,
    c6_python_sqlite_migrations,
    c7_ts_async_rate_limiter,
    c8_c_ringbuf_protocol,
    c9_rust_expr_interpreter,
    c10_python_http_router,
    c11_ts_crdt_merge,
)

CAPABILITY_MODULES: dict[str, Any] = {
    "C1-rust-bug-hunt": c1_rust_bug_hunt,
    "C2-python-dag-feature": c2_python_dag,
    "C3-ts-api-refactor": c3_ts_refactor,
    "C4-rust-wal-compaction": c4_rust_wal,
    "C5-swift-swiftui": c5_swift_swiftui,
    "C6-python-sqlite-migrations": c6_python_sqlite_migrations,
    "C7-ts-async-rate-limiter": c7_ts_async_rate_limiter,
    "C8-c-ringbuf-protocol": c8_c_ringbuf_protocol,
    "C9-rust-expr-interpreter": c9_rust_expr_interpreter,
    "C10-python-http-router": c10_python_http_router,
    "C11-ts-crdt-merge": c11_ts_crdt_merge,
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
