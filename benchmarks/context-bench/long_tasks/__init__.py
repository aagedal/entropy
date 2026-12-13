"""Long-context coding benchmark suite (L1 @ 256k ctx, L2 @ 1M ctx) with hidden post-run grading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import l1_256k_ledger_audit, l2_1m_monorepo_migration

LONG_CONTEXT_MODULES: dict[str, Any] = {
    "L1-256k-ledger-audit": l1_256k_ledger_audit,
    "L2-1m-monorepo-migration": l2_1m_monorepo_migration,
}

LONG_CONTEXT_SCENARIOS: dict[str, dict[str, Any]] = {
    scen_id: dict(mod.SCENARIO_META)
    for scen_id, mod in LONG_CONTEXT_MODULES.items()
}


def is_long_context_scenario(scenario: str) -> bool:
    return scenario in LONG_CONTEXT_MODULES


def prepare_long_context_workspace(scenario: str, dst_dir: Path) -> Path:
    return LONG_CONTEXT_MODULES[scenario].prepare(dst_dir)


def verify_long_context_workspace(
    scenario: str, workspace: Path, target_dir: Path
) -> tuple[bool | None, str]:
    return LONG_CONTEXT_MODULES[scenario].verify(workspace, target_dir)
