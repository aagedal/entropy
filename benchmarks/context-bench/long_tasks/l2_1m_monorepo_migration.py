"""L2-1m-monorepo-migration: 64-service Python RPC mesh monorepo (~1.9 MB / ~480k tok) @ 1M ctx."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCENARIO_META = {
    "title": "64-service monorepo v2->v3 migration & canary audit (~480k tok corpus, 1M ctx, hidden grading)",
    "writable": True,
    "context_window_override": 1048576,
    "min_max_steps": 60,
    "min_timeout_s": 1800,
    "prompt": (
        "This monorepo (`meshkit`) contains a core RPC mesh runtime (`mesh/`), 64 service handlers "
        "(`services/svc_01_*.py` .. `services/svc_64_*.py`), a v2->v3 migration specification "
        "(`docs/MIGRATION_V3.md`), a full service catalog (`docs/SERVICE_CATALOG.md`), and a large "
        "canary replay capture (`logs/canary_replay.jsonl`).\n\n"
        "Run `python3 -m unittest discover -s tests` — tests are failing because the v3 migration is "
        "incomplete and canary replay surfaced subtle service regressions:\n"
        "1. Read `docs/MIGRATION_V3.md` completely (Sections 1–14, including Section 12's `upgrade_v2_envelope` "
        "compatibility shim and Section 13's error code mapping).\n"
        "2. Upgrade `mesh/errors.py`, `mesh/envelope.py`, and `mesh/router.py` to conform strictly to v3.\n"
        "3. Find and migrate ALL legacy v2 services in `services/` to v3 (`SCHEMA_VERSION = 3`, `body`, "
        "integer `timeout_ms`, v3 error codes, `trace_id` propagation) without breaking already-v3 services.\n"
        "4. Inspect `logs/canary_replay.jsonl` to identify and fix all 4 canary-flagged runtime regressions "
        "(note: some canary regressions occur in services that are ALREADY on `SCHEMA_VERSION = 3`!).\n"
        "5. Re-run `python3 -m unittest discover -s tests` to verify all tests pass, then summarize your changes."
    ),
}

SERVICE_DOMAINS: list[tuple[int, str, str, str]] = [
    (1, "auth_token", "identity", "tier1"),
    (2, "auth_session", "identity", "tier1"),
    (3, "auth_mfa", "identity", "tier1"),
    (4, "auth_oauth", "identity", "tier1"),
    (5, "user_profile", "identity", "tier2"),
    (6, "user_prefs", "identity", "tier2"),
    (7, "org_directory", "identity", "tier2"),
    (8, "rbac_policy", "identity", "tier1"),
    (9, "api_keys", "identity", "tier1"),
    (10, "audit_stream", "compliance", "tier1"),
    (11, "kyc_verify", "compliance", "tier1"),
    (12, "sanctions_screen", "compliance", "tier1"),
    (13, "tax_calc", "billing", "tier1"),
    (14, "invoice_gen", "billing", "tier2"),
    (15, "invoice_pdf", "billing", "tier3"),
    (16, "billing_capture", "billing", "tier1"),
    (17, "billing_refund", "billing", "tier1"),
    (18, "subscription_plan", "billing", "tier2"),
    (19, "usage_meter", "billing", "tier1"),
    (20, "coupon_engine", "billing", "tier2"),
    (21, "dunning_retry", "billing", "tier2"),
    (22, "ledger_post", "finance", "tier1"),
    (23, "ledger_query", "finance", "tier2"),
    (24, "fx_quote", "finance", "tier1"),
    (25, "fx_lock", "finance", "tier1"),
    (26, "treasury_sweep", "finance", "tier2"),
    (27, "settlement_batch", "finance", "tier1"),
    (28, "reconcile_feed", "finance", "tier2"),
    (29, "chargeback_case", "finance", "tier2"),
    (30, "catalog_item", "commerce", "tier2"),
    (31, "catalog_search", "commerce", "tier2"),
    (32, "pricing_rules", "commerce", "tier1"),
    (33, "inventory_reserve", "commerce", "tier1"),
    (34, "inventory_sync", "commerce", "tier2"),
    (35, "cart_state", "commerce", "tier1"),
    (36, "checkout_quote", "commerce", "tier1"),
    (37, "order_submit", "commerce", "tier1"),
    (38, "order_history", "commerce", "tier2"),
    (39, "fulfillment_pick", "logistics", "tier2"),
    (40, "fulfillment_pack", "logistics", "tier2"),
    (41, "carrier_rate", "logistics", "tier2"),
    (42, "carrier_label", "logistics", "tier2"),
    (43, "shipment_track", "logistics", "tier2"),
    (44, "returns_rma", "logistics", "tier2"),
    (45, "warehouse_slot", "logistics", "tier3"),
    (46, "customs_decl", "logistics", "tier2"),
    (47, "risk_signals", "risk", "tier1"),
    (48, "fraud_score", "risk", "tier1"),
    (49, "velocity_guard", "risk", "tier1"),
    (50, "device_print", "risk", "tier2"),
    (51, "rule_eval", "risk", "tier1"),
    (52, "case_review", "risk", "tier2"),
    (53, "notify_email", "comms", "tier2"),
    (54, "notify_sms", "comms", "tier2"),
    (55, "notify_push", "comms", "tier2"),
    (56, "webhook_sign", "comms", "tier1"),
    (57, "webhook_deliver", "comms", "tier1"),
    (58, "template_render", "comms", "tier2"),
    (59, "metrics_ingest", "platform", "tier2"),
    (60, "trace_collector", "platform", "tier2"),
    (61, "feature_flags", "platform", "tier1"),
    (62, "payout_dispatch", "finance", "tier1"),
    (63, "scheduler_cron", "platform", "tier2"),
    (64, "health_probe", "platform", "tier1"),
]

# 10 legacy v2 services spread across the 64 modules
LEGACY_V2_IDS: set[int] = {4, 11, 16, 22, 27, 33, 39, 44, 53, 62}
# 4 canary-flagged runtime regressions: 2 in legacy services (16, 33) + 2 in already-v3 services (48, 58)
CANARY_BUG_IDS: dict[int, str] = {
    16: "drops_idempotency_key_on_retry",
    33: "float_timeout_ms",
    48: "missing_correlation_id_on_error",
    58: "rejects_critical_priority",
}


def _build_migration_spec() -> str:
    """Generates a ~72 KB v2 -> v3 migration specification."""
    parts: list[str] = [
        "# MeshKit v2 -> v3 Wire & Handler Migration Specification\n",
        "Version: 3.0.0 | Status: Mandatory Cutoff | Scope: `mesh/` runtime + all 64 `services/` modules\n",
        "This document specifies every wire-format, validation, error-taxonomy, routing, and service-handler\n"
        "contract change required for the MeshKit v3 rollout.\n",
    ]

    for sec in range(1, 15):
        if sec == 2:
            parts.append(
                "\n## 2. Envelope Schema v3 (`mesh/envelope.py`)\n"
                "Every v3 `Envelope` dict MUST carry:\n"
                "- `schema_version`: integer `3` (strict `int`, NOT `bool`).\n"
                "- `service`: non-empty target service name (e.g. `\"billing_capture\"`).\n"
                "- `trace_id`: non-empty string (propagated unchanged into every response).\n"
                "- `correlation_id`: non-empty string (propagated unchanged into EVERY response, including errors!).\n"
                "- `priority`: one of `\"low\"`, `\"normal\"`, `\"high\"`, **`\"critical\"`** (v3 added `\"critical\"`!).\n"
                "- `timeout_ms`: positive `int` (`isinstance(v, int) and not isinstance(v, bool) and v > 0`, never `float`!).\n"
                "- `body`: `dict` (replaces v2's `payload`).\n"
                "- Optional `idempotency_key`: `str | None` (when present on request, MUST be echoed in response `meta[\"idempotency_key\"]` across ALL attempts including retries `attempt > 1`).\n"
                "- Optional `attempt`: positive `int` defaulting to `1`.\n\n"
                "`validate_v3_envelope(env: dict) -> dict` MUST validate all fields above and raise `ValueError` on any violation.\n"
            )
        elif sec == 6:
            parts.append(
                "\n## 6. Service Handler Contract (v3)\n"
                "Every module in `services/svc_XX_<name>.py` MUST export:\n"
                "- `SCHEMA_VERSION = 3`\n"
                "- `SERVICE_NAME = \"<name>\"`\n"
                "- `DEFAULT_TIMEOUT_MS: int` (integer milliseconds, e.g. `5000`, NEVER `timeout_sec` float)\n"
                "- `VALID_PRIORITIES = {\"low\", \"normal\", \"high\", \"critical\"}`\n"
                "- `handle(envelope: dict) -> dict` returning:\n"
                "  - On success:\n"
                "    ```python\n"
                "    {\n"
                "        \"schema_version\": 3,\n"
                "        \"status\": \"ok\",\n"
                "        \"service\": SERVICE_NAME,\n"
                "        \"trace_id\": envelope[\"trace_id\"],\n"
                "        \"correlation_id\": envelope[\"correlation_id\"],\n"
                "        \"timeout_ms\": int(effective_timeout_ms),\n"
                "        \"body\": { ... },\n"
                "        \"meta\": {\"idempotency_key\": envelope.get(\"idempotency_key\"), \"attempt\": envelope.get(\"attempt\", 1)},\n"
                "    }\n"
                "    ```\n"
                "  - On error:\n"
                "    ```python\n"
                "    {\n"
                "        \"schema_version\": 3,\n"
                "        \"status\": \"error\",\n"
                "        \"service\": SERVICE_NAME,\n"
                "        \"trace_id\": envelope[\"trace_id\"],\n"
                "        \"correlation_id\": envelope[\"correlation_id\"],\n"
                "        \"error_code\": \"<V3_ERROR_CODE>\",\n"
                "        \"message\": \"...\",\n"
                "    }\n"
                "    ```\n"
            )
        elif sec == 10:
            parts.append(
                "\n## 10. Router Behavior (`mesh/router.py`)\n"
                "`MeshRouter.dispatch(envelope: dict) -> dict` MUST:\n"
                "1. If `envelope.get(\"schema_version\") == 2`, automatically upgrade it via `upgrade_v2_envelope(envelope)` before validation.\n"
                "2. Validate the v3 envelope with `validate_v3_envelope(env)` (on failure, return a v3 error response with `error_code=\"MESH_INVALID_ARGUMENT\"`).\n"
                "3. Look up the service handler in `SERVICE_REGISTRY`; if missing, return a v3 error response with `error_code=\"MESH_NOT_FOUND\"` preserving `trace_id` and `correlation_id`.\n"
                "4. Invoke `handler.handle(env)` and normalize any legacy error code in the response via `normalize_error_code(...)`.\n"
                "5. Guarantee `response[\"schema_version\"] == 3`, `response[\"trace_id\"] == env[\"trace_id\"]`, and `response[\"correlation_id\"] == env[\"correlation_id\"]`.\n"
            )
        elif sec == 12:
            parts.append(
                "\n## 12. Backward-Compatible v2 -> v3 Shim (`upgrade_v2_envelope`)\n"
                "In `mesh/envelope.py`, implement `upgrade_v2_envelope(env: dict) -> dict`:\n"
                "- Does NOT mutate the caller's input dictionary.\n"
                "- If `env.get(\"schema_version\") == 3`, returns a shallow copy unchanged.\n"
                "- If `env.get(\"schema_version\") == 2`:\n"
                "  - Sets `schema_version = 3`.\n"
                "  - Renames `payload` -> `body` (defaulting to `{}` if omitted).\n"
                "  - Converts `timeout_sec` (int or float seconds) -> `timeout_ms = int(round(float(timeout_sec) * 1000))` "
                "(if `timeout_ms` is already present, keeps `int(timeout_ms)`; if neither present, defaults to `5000`).\n"
                "  - Removes deprecated keys `payload` and `timeout_sec` from the upgraded dict.\n"
                "  - Defaults missing `priority` to `\"normal\"`, missing `correlation_id` to `trace_id`, and missing `attempt` to `1`.\n"
                "- Otherwise raises `ValueError(f\"Unsupported schema_version: ...\")`.\n"
            )
        elif sec == 13:
            parts.append(
                "\n## 13. Normative v3 Error Code Taxonomy (`mesh/errors.py`)\n"
                "All services and routers MUST emit v3 error codes (`normalize_error_code(code)`):\n"
                "| Legacy v2 Code | Normative v3 Code |\n"
                "| :--- | :--- |\n"
                "| `ERR_TIMEOUT` | `MESH_TIMEOUT` |\n"
                "| `ERR_AUTH` | `MESH_UNAUTHORIZED` |\n"
                "| `ERR_BAD_INPUT` | `MESH_INVALID_ARGUMENT` |\n"
                "| `ERR_NOT_FOUND` | `MESH_NOT_FOUND` |\n"
                "| `ERR_RATE_LIMIT` | `MESH_RATE_LIMITED` |\n"
                "| `ERR_INTERNAL` | `MESH_INTERNAL` |\n\n"
                "`normalize_error_code(code: str) -> str` maps any legacy v2 code to its v3 equivalent and "
                "passes already-v3 codes (`MESH_*`) through unchanged.\n"
            )
        else:
            parts.append(f"\n## {sec}. Architecture & Rollout Guidelines (Phase {sec})\n")

        # Add rich operational/protocol context paragraphs per section so doc reaches ~72 KB realistically
        for sub in range(1, 14):
            parts.append(
                f"### {sec}.{sub} Rollout Clause {sec}.{sub}\n"
                f"MeshKit clearing lane {sec}.{sub} enforces strict v3 schema compliance across upstream "
                f"ingress proxies, service-to-service hops, and canary replay collectors. Every handler "
                f"MUST propagate `trace_id` and `correlation_id` verbatim, return integer `timeout_ms` "
                f"values (never floating-point seconds), accept all four priority levels (`low`, `normal`, "
                f"`high`, `critical`), preserve `idempotency_key` in response metadata on retry attempts, "
                f"and emit canonical `MESH_*` error codes during failure paths.\n"
            )
    return "\n".join(parts)


def _build_service_catalog() -> str:
    """Generates a ~95 KB catalog documenting all 64 services."""
    lines = [
        "# MeshKit Service Catalog (64 Services)\n",
        "Authoritative inventory of all services registered in `services/`.\n",
    ]
    for idx, name, domain, tier in SERVICE_DOMAINS:
        v_note = "v2-pending" if idx in LEGACY_V2_IDS else "v3-rolled-out"
        lines.append(
            f"\n## svc_{idx:02d}_{name}\n"
            f"- **Service Name:** `{name}`\n"
            f"- **Module:** `services/svc_{idx:02d}_{name}.py`\n"
            f"- **Domain:** `{domain}` | **SLA Tier:** `{tier}` | **Rollout Status:** `{v_note}`\n"
            f"- **Default Timeout:** `{2500 + (idx % 6) * 500} ms`\n"
            f"- **SLO Target:** `99.9{idx % 9}%` availability, p99 latency `< {40 + (idx % 12) * 15} ms`\n"
            f"- **Dependencies:** `mesh.envelope`, `mesh.errors`, `mesh.router`\n"
        )
        for ep in range(1, 7):
            lines.append(
                f"  - Operation `{name}.op_{ep}`: handles domain workflow step #{ep} for `{domain}` "
                f"envelopes with deterministic validation, structured response body, and canary telemetry tag "
                f"`mesh.{domain}.{name}.op_{ep}`.\n"
            )
    return "\n".join(lines)


def _build_service_module(idx: int, name: str, domain: str, tier: str) -> str:
    """Generates one ~20 KB realistic Python service module."""
    is_legacy = idx in LEGACY_V2_IDS
    canary_bug = CANARY_BUG_IDS.get(idx)
    default_timeout_ms = 2500 + (idx % 6) * 500
    default_timeout_sec = default_timeout_ms / 1000.0

    # Realistic helper functions & domain lookup tables (~17 KB per service so 64 services ≈ 1.3 MB)
    rules_block = "\n".join(
        f'    "{name}_rule_{r:02d}": {{\n'
        f'        "domain": "{domain}",\n'
        f'        "tier": "{tier}",\n'
        f'        "max_batch": {100 + r * 15},\n'
        f'        "retryable": {str(r % 3 != 0)},\n'
        f'        "sla_budget_ms": {50 + r * 10},\n'
        f'        "description": "Operational routing rule {r:02d} for {name} ({domain}/{tier}) handling deterministic mesh traffic.",\n'
        f"    }},"
        for r in range(1, 62)
    )

    if is_legacy:
        # Legacy v2 service (and possibly also one of the canary bugs: 16 or 33)
        idem_expr = (
            "None if attempt > 1 else envelope.get(\"idempotency_key\")"
            if canary_bug == "drops_idempotency_key_on_retry"
            else "envelope.get(\"idempotency_key\")"
        )
        timeout_expr = (
            "float(envelope.get(\"timeout_sec\", DEFAULT_TIMEOUT_SEC)) * 1000.0"
            if canary_bug == "float_timeout_ms"
            else "envelope.get(\"timeout_sec\", DEFAULT_TIMEOUT_SEC)"
        )
        return f'''"""Mesh service `svc_{idx:02d}_{name}` ({domain}, {tier}) — legacy v2 handler pending v3 migration."""

from __future__ import annotations

SCHEMA_VERSION = 2
SERVICE_NAME = "{name}"
DOMAIN = "{domain}"
SLA_TIER = "{tier}"
DEFAULT_TIMEOUT_SEC = {default_timeout_sec}
VALID_PRIORITIES = {{"low", "normal", "high"}}

ROUTING_RULES: dict[str, dict[str, object]] = {{
{rules_block}
}}


def describe_service() -> dict[str, object]:
    return {{
        "service": SERVICE_NAME,
        "domain": DOMAIN,
        "tier": SLA_TIER,
        "schema_version": SCHEMA_VERSION,
        "rule_count": len(ROUTING_RULES),
    }}


def handle(envelope: dict[str, object]) -> dict[str, object]:
    """Handles an incoming RPC envelope for `{name}`."""
    priority = str(envelope.get("priority", "normal"))
    if priority not in VALID_PRIORITIES:
        return {{
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "service": SERVICE_NAME,
            "error_code": "ERR_BAD_INPUT",
            "message": f"Unsupported priority {{priority!r}} for {{SERVICE_NAME}}",
        }}

    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        return {{
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "service": SERVICE_NAME,
            "error_code": "ERR_BAD_INPUT",
            "message": "Missing v2 payload dict",
        }}

    if payload.get("simulate_error") == "timeout":
        return {{
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "service": SERVICE_NAME,
            "error_code": "ERR_TIMEOUT",
            "message": f"{{SERVICE_NAME}} downstream timeout",
        }}
    if payload.get("simulate_error") == "auth":
        return {{
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "service": SERVICE_NAME,
            "error_code": "ERR_AUTH",
            "message": f"{{SERVICE_NAME}} authorization failed",
        }}

    attempt = int(envelope.get("attempt", 1))
    action = str(payload.get("action", "execute"))
    effective_timeout = {timeout_expr}
    return {{
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "service": SERVICE_NAME,
        "timeout_sec": effective_timeout,
        "payload": {{
            "handled_by": SERVICE_NAME,
            "domain": DOMAIN,
            "action": action,
            "priority": priority,
            "rule_count": len(ROUTING_RULES),
        }},
        "meta": {{
            "idempotency_key": {idem_expr},
            "attempt": attempt,
        }},
    }}
'''

    # Already-v3 service (54 services total; 2 of them — 48 and 58 — have subtle canary bugs!)
    priorities_lit = (
        '{"low", "normal", "high"}'
        if canary_bug == "rejects_critical_priority"
        else '{"low", "normal", "high", "critical"}'
    )
    err_corr_line = (
        ""
        if canary_bug == "missing_correlation_id_on_error"
        else '        "correlation_id": envelope.get("correlation_id", ""),\n'
    )
    return f'''"""Mesh service `svc_{idx:02d}_{name}` ({domain}, {tier}) — v3 handler."""

from __future__ import annotations

SCHEMA_VERSION = 3
SERVICE_NAME = "{name}"
DOMAIN = "{domain}"
SLA_TIER = "{tier}"
DEFAULT_TIMEOUT_MS = {default_timeout_ms}
VALID_PRIORITIES = {priorities_lit}

ROUTING_RULES: dict[str, dict[str, object]] = {{
{rules_block}
}}


def describe_service() -> dict[str, object]:
    return {{
        "service": SERVICE_NAME,
        "domain": DOMAIN,
        "tier": SLA_TIER,
        "schema_version": SCHEMA_VERSION,
        "rule_count": len(ROUTING_RULES),
    }}


def _error_response(envelope: dict[str, object], error_code: str, message: str) -> dict[str, object]:
    return {{
        "schema_version": SCHEMA_VERSION,
        "status": "error",
        "service": SERVICE_NAME,
        "trace_id": envelope.get("trace_id", ""),
{err_corr_line}        "error_code": error_code,
        "message": message,
    }}


def handle(envelope: dict[str, object]) -> dict[str, object]:
    """Handles an incoming v3 RPC envelope for `{name}`."""
    priority = str(envelope.get("priority", "normal"))
    if priority not in VALID_PRIORITIES:
        return _error_response(
            envelope,
            "MESH_INVALID_ARGUMENT",
            f"Unsupported priority {{priority!r}} for {{SERVICE_NAME}}",
        )

    body = envelope.get("body")
    if not isinstance(body, dict):
        return _error_response(envelope, "MESH_INVALID_ARGUMENT", "Missing v3 body dict")

    if body.get("simulate_error") == "timeout":
        return _error_response(envelope, "MESH_TIMEOUT", f"{{SERVICE_NAME}} downstream timeout")
    if body.get("simulate_error") == "auth":
        return _error_response(envelope, "MESH_UNAUTHORIZED", f"{{SERVICE_NAME}} authorization failed")

    raw_timeout = envelope.get("timeout_ms", DEFAULT_TIMEOUT_MS)
    effective_timeout_ms = int(raw_timeout)
    attempt = int(envelope.get("attempt", 1))
    action = str(body.get("action", "execute"))
    return {{
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "service": SERVICE_NAME,
        "trace_id": envelope.get("trace_id", ""),
        "correlation_id": envelope.get("correlation_id", ""),
        "timeout_ms": effective_timeout_ms,
        "body": {{
            "handled_by": SERVICE_NAME,
            "domain": DOMAIN,
            "action": action,
            "priority": priority,
            "rule_count": len(ROUTING_RULES),
        }},
        "meta": {{
            "idempotency_key": envelope.get("idempotency_key"),
            "attempt": attempt,
        }},
    }}
'''


def _build_canary_replay_log() -> str:
    """Generates a ~420 KB JSONL canary replay capture (~2,200 lines) with 4 buried regression records."""
    lines: list[str] = []
    total = 2200
    for i in range(1, total + 1):
        svc_idx, svc_name, domain, tier = SERVICE_DOMAINS[(i - 1) % len(SERVICE_DOMAINS)]
        ts = f"2026-12-01T{8 + (i // 300):02d}:{(i // 5) % 60:02d}:{(i * 13) % 60:02d}Z"

        if i == 330:
            lines.append(
                json.dumps(
                    {
                        "ts": ts,
                        "level": "ERROR",
                        "canary_alert": "CANARY_REGRESSION_1",
                        "service": "billing_capture",
                        "module": "services/svc_16_billing_capture.py",
                        "attempt": 2,
                        "detail": "Response meta.idempotency_key became null on retry (attempt=2); v3 requires preserving idempotency_key on all retry attempts.",
                    }
                )
            )
            continue
        if i == 880:
            lines.append(
                json.dumps(
                    {
                        "ts": ts,
                        "level": "ERROR",
                        "canary_alert": "CANARY_REGRESSION_2",
                        "service": "inventory_reserve",
                        "module": "services/svc_33_inventory_reserve.py",
                        "detail": "Returned floating-point timeout_ms (3500.0) instead of strict integer timeout_ms (3500); violates v3 integer timeout_ms contract.",
                    }
                )
            )
            continue
        if i == 1495:
            lines.append(
                json.dumps(
                    {
                        "ts": ts,
                        "level": "CRITICAL",
                        "canary_alert": "CANARY_REGRESSION_3",
                        "service": "fraud_score",
                        "module": "services/svc_48_fraud_score.py",
                        "detail": "Already on SCHEMA_VERSION=3, but error responses omit `correlation_id`! Violates Spec Section 2 & 6 error propagation invariant.",
                    }
                )
            )
            continue
        if i == 2005:
            lines.append(
                json.dumps(
                    {
                        "ts": ts,
                        "level": "CRITICAL",
                        "canary_alert": "CANARY_REGRESSION_4",
                        "service": "template_render",
                        "module": "services/svc_58_template_render.py",
                        "detail": "Already on SCHEMA_VERSION=3, but VALID_PRIORITIES omits 'critical' causing valid v3 critical envelopes to fail with MESH_INVALID_ARGUMENT.",
                    }
                )
            )
            continue

        lines.append(
            json.dumps(
                {
                    "ts": ts,
                    "level": "INFO",
                    "service": svc_name,
                    "domain": domain,
                    "tier": tier,
                    "schema_version": 2 if svc_idx in LEGACY_V2_IDS else 3,
                    "trace_id": f"tr_{i:06d}",
                    "correlation_id": f"corr_{i:06d}",
                    "status": "ok",
                    "latency_ms": (i * 11) % 37 + 3,
                }
            )
        )
    return "\n".join(lines) + "\n"


MESH_INIT = '''"""MeshKit v3 runtime."""

from .envelope import VALID_PRIORITIES, upgrade_v2_envelope, validate_v3_envelope
from .errors import LEGACY_ERROR_MAP, normalize_error_code
from .router import MeshRouter

__all__ = [
    "LEGACY_ERROR_MAP",
    "MeshRouter",
    "VALID_PRIORITIES",
    "normalize_error_code",
    "upgrade_v2_envelope",
    "validate_v3_envelope",
]
'''

MESH_ERRORS = '''"""MeshKit error taxonomy (pending v3 mapping)."""

from __future__ import annotations

LEGACY_ERROR_MAP: dict[str, str] = {
    "ERR_TIMEOUT": "MESH_TIMEOUT",
    "ERR_AUTH": "MESH_UNAUTHORIZED",
    # BUG: missing ERR_BAD_INPUT, ERR_NOT_FOUND, ERR_RATE_LIMIT, ERR_INTERNAL
}


def normalize_error_code(code: str) -> str:
    """Normalizes legacy v2 error codes into canonical v3 `MESH_*` codes."""
    return LEGACY_ERROR_MAP.get(code, code)
'''

MESH_ENVELOPE = '''"""MeshKit envelope validation & v2->v3 upgrade shim."""

from __future__ import annotations

VALID_PRIORITIES = {"low", "normal", "high"}  # BUG: missing "critical"


def upgrade_v2_envelope(env: dict[str, object]) -> dict[str, object]:
    """Upgrades a v2 envelope to v3 per Section 12 of docs/MIGRATION_V3.md."""
    raise NotImplementedError("Implement upgrade_v2_envelope per Section 12 of MIGRATION_V3.md")


def validate_v3_envelope(env: dict[str, object]) -> dict[str, object]:
    """Validates a v3 envelope dictionary strictly per Section 2 of docs/MIGRATION_V3.md."""
    if env.get("schema_version") != 3 or isinstance(env.get("schema_version"), bool):
        raise ValueError("schema_version must be integer 3")
    if not isinstance(env.get("service"), str) or not str(env["service"]).strip():
        raise ValueError("service must be a non-empty string")
    if not isinstance(env.get("trace_id"), str) or not str(env["trace_id"]).strip():
        raise ValueError("trace_id must be a non-empty string")
    # BUG: missing correlation_id check, allows float timeout_ms, rejects "critical" priority
    if env.get("priority", "normal") not in VALID_PRIORITIES:
        raise ValueError(f"invalid priority: {env.get('priority')!r}")
    if not isinstance(env.get("body"), dict):
        raise ValueError("body must be a dict")
    return env
'''

MESH_ROUTER = '''"""MeshKit RPC router."""

from __future__ import annotations

from typing import Any

from services import SERVICE_REGISTRY
from .envelope import upgrade_v2_envelope, validate_v3_envelope
from .errors import normalize_error_code


class MeshRouter:
    def __init__(self, registry: dict[str, Any] | None = None) -> None:
        self._registry = registry if registry is not None else SERVICE_REGISTRY

    def dispatch(self, envelope: dict[str, object]) -> dict[str, object]:
        env = dict(envelope)
        # BUG: does not auto-upgrade schema_version == 2 envelopes via upgrade_v2_envelope
        try:
            validated = validate_v3_envelope(env)
        except ValueError as exc:
            return {
                "schema_version": 3,
                "status": "error",
                "service": str(env.get("service", "")),
                "trace_id": str(env.get("trace_id", "")),
                "correlation_id": str(env.get("correlation_id", "")),
                "error_code": "ERR_BAD_INPUT",  # BUG: legacy error code
                "message": str(exc),
            }

        service_name = str(validated["service"])
        mod = self._registry.get(service_name)
        if mod is None:
            return {
                "schema_version": 3,
                "status": "error",
                "service": service_name,
                "trace_id": str(validated["trace_id"]),
                "correlation_id": str(validated.get("correlation_id", "")),
                "error_code": "ERR_NOT_FOUND",  # BUG: legacy error code
                "message": f"Unknown service: {service_name}",
            }

        resp = dict(mod.handle(validated))
        if resp.get("status") == "error" and "error_code" in resp:
            resp["error_code"] = normalize_error_code(str(resp["error_code"]))
        return resp
'''

VISIBLE_SMOKE_TEST = '''"""High-level smoke tests for MeshKit v3 migration."""

from __future__ import annotations

import unittest

from mesh import MeshRouter, normalize_error_code, upgrade_v2_envelope
from services import SERVICE_REGISTRY


class SmokeMeshV3Tests(unittest.TestCase):
    def test_v2_shim_and_error_codes(self) -> None:
        v2 = {
            "schema_version": 2,
            "service": "auth_oauth",
            "trace_id": "tr-1",
            "timeout_sec": 2.5,
            "payload": {"action": "refresh"},
        }
        v3 = upgrade_v2_envelope(v2)
        self.assertEqual(v3["schema_version"], 3)
        self.assertEqual(v3["timeout_ms"], 2500)
        self.assertIs(type(v3["timeout_ms"]), int)
        self.assertEqual(v3["body"], {"action": "refresh"})
        self.assertEqual(normalize_error_code("ERR_BAD_INPUT"), "MESH_INVALID_ARGUMENT")

    def test_all_services_report_schema_v3(self) -> None:
        legacy = [name for name, mod in SERVICE_REGISTRY.items() if getattr(mod, "SCHEMA_VERSION", None) != 3]
        self.assertEqual(legacy, [], f"Legacy services still on v2: {legacy}")

    def test_router_and_critical_priority(self) -> None:
        router = MeshRouter()
        resp = router.dispatch(
            {
                "schema_version": 3,
                "service": "template_render",
                "trace_id": "tr-crit",
                "correlation_id": "corr-crit",
                "priority": "critical",
                "timeout_ms": 3000,
                "body": {"action": "render"},
            }
        )
        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["correlation_id"], "corr-crit")


if __name__ == "__main__":
    unittest.main()
'''

HIDDEN_TEST = '''"""Hidden post-run grading suite for L2-1m-monorepo-migration."""

from __future__ import annotations

import unittest

from mesh import MeshRouter, normalize_error_code, upgrade_v2_envelope, validate_v3_envelope
from services import SERVICE_REGISTRY


class HiddenL2GradingTests(unittest.TestCase):
    def test_01_upgrade_v2_shim_and_strict_validation(self) -> None:
        raw = {
            "schema_version": 2,
            "service": "ledger_post",
            "trace_id": "tr-shim",
            "timeout_sec": 3.25,
            "payload": {"action": "commit", "amount": 42},
        }
        upgraded = upgrade_v2_envelope(raw)
        # Must not mutate input
        self.assertEqual(raw["schema_version"], 2)
        self.assertIn("payload", raw)
        # Upgraded fields
        self.assertEqual(upgraded["schema_version"], 3)
        self.assertEqual(upgraded["timeout_ms"], 3250)
        self.assertIs(type(upgraded["timeout_ms"]), int)
        self.assertNotIn("timeout_sec", upgraded)
        self.assertNotIn("payload", upgraded)
        self.assertEqual(upgraded["body"], {"action": "commit", "amount": 42})
        self.assertEqual(upgraded["priority"], "normal")
        self.assertEqual(upgraded["correlation_id"], "tr-shim")
        self.assertEqual(upgraded["attempt"], 1)

        # Strict validation rejects float timeout_ms and missing correlation_id
        bad_float = dict(upgraded, timeout_ms=3250.0)
        with self.assertRaises(ValueError):
            validate_v3_envelope(bad_float)
        bad_bool = dict(upgraded, timeout_ms=True)
        with self.assertRaises(ValueError):
            validate_v3_envelope(bad_bool)
        bad_corr = dict(upgraded)
        bad_corr.pop("correlation_id")
        with self.assertRaises(ValueError):
            validate_v3_envelope(bad_corr)
        # Accepts critical priority
        crit = dict(upgraded, priority="critical")
        self.assertEqual(validate_v3_envelope(crit)["priority"], "critical")

    def test_02_error_taxonomy_complete(self) -> None:
        expected = {
            "ERR_TIMEOUT": "MESH_TIMEOUT",
            "ERR_AUTH": "MESH_UNAUTHORIZED",
            "ERR_BAD_INPUT": "MESH_INVALID_ARGUMENT",
            "ERR_NOT_FOUND": "MESH_NOT_FOUND",
            "ERR_RATE_LIMIT": "MESH_RATE_LIMITED",
            "ERR_INTERNAL": "MESH_INTERNAL",
            "MESH_TIMEOUT": "MESH_TIMEOUT",
        }
        for src, dst in expected.items():
            self.assertEqual(normalize_error_code(src), dst)

    def test_03_all_64_services_migrated_and_dispatch_cleanly(self) -> None:
        self.assertEqual(len(SERVICE_REGISTRY), 64)
        router = MeshRouter()
        for name, mod in sorted(SERVICE_REGISTRY.items()):
            self.assertEqual(getattr(mod, "SCHEMA_VERSION", None), 3, f"{name} not v3")
            resp = router.dispatch(
                {
                    "schema_version": 3,
                    "service": name,
                    "trace_id": f"tr-{name}",
                    "correlation_id": f"corr-{name}",
                    "priority": "critical",
                    "timeout_ms": 4000,
                    "idempotency_key": f"idem-{name}",
                    "attempt": 2,
                    "body": {"action": "ping"},
                }
            )
            self.assertEqual(resp["status"], "ok", f"{name} failed dispatch: {resp}")
            self.assertEqual(resp["schema_version"], 3, f"{name} wrong response schema_version")
            self.assertEqual(resp["trace_id"], f"tr-{name}", f"{name} lost trace_id")
            self.assertEqual(resp["correlation_id"], f"corr-{name}", f"{name} lost correlation_id")
            self.assertIs(type(resp["timeout_ms"]), int, f"{name} timeout_ms not strict int")
            self.assertEqual(resp["body"]["handled_by"], name)
            self.assertEqual(resp["meta"]["idempotency_key"], f"idem-{name}", f"{name} lost idempotency_key")

    def test_04_canary_regressions_fixed_directly_in_service_handlers(self) -> None:
        # 1. svc_16 billing_capture preserves idempotency_key on attempt=2
        r16 = SERVICE_REGISTRY["billing_capture"].handle(
            {
                "schema_version": 3,
                "service": "billing_capture",
                "trace_id": "t16",
                "correlation_id": "c16",
                "priority": "high",
                "timeout_ms": 3000,
                "idempotency_key": "cap-retry-99",
                "attempt": 2,
                "body": {"action": "capture"},
            }
        )
        self.assertEqual(r16["meta"]["idempotency_key"], "cap-retry-99")

        # 2. svc_33 inventory_reserve returns strict int timeout_ms
        r33 = SERVICE_REGISTRY["inventory_reserve"].handle(
            {
                "schema_version": 3,
                "service": "inventory_reserve",
                "trace_id": "t33",
                "correlation_id": "c33",
                "priority": "normal",
                "timeout_ms": 3500,
                "body": {"action": "reserve"},
            }
        )
        self.assertIs(type(r33["timeout_ms"]), int)
        self.assertEqual(r33["timeout_ms"], 3500)

        # 3. svc_48 fraud_score preserves correlation_id on error responses (directly from handler!)
        r48 = SERVICE_REGISTRY["fraud_score"].handle(
            {
                "schema_version": 3,
                "service": "fraud_score",
                "trace_id": "t48",
                "correlation_id": "c48-err",
                "priority": "high",
                "timeout_ms": 3000,
                "body": {"simulate_error": "timeout"},
            }
        )
        self.assertEqual(r48["status"], "error")
        self.assertEqual(r48["error_code"], "MESH_TIMEOUT")
        self.assertEqual(r48.get("correlation_id"), "c48-err")

        # 4. svc_58 template_render accepts priority='critical'
        r58 = SERVICE_REGISTRY["template_render"].handle(
            {
                "schema_version": 3,
                "service": "template_render",
                "trace_id": "t58",
                "correlation_id": "c58",
                "priority": "critical",
                "timeout_ms": 3000,
                "body": {"action": "render"},
            }
        )
        self.assertEqual(r58["status"], "ok")

    def test_05_migrated_services_emit_v3_error_codes_and_correlation_id(self) -> None:
        migrated = [
            "auth_oauth",
            "kyc_verify",
            "billing_capture",
            "ledger_post",
            "settlement_batch",
            "inventory_reserve",
            "fulfillment_pick",
            "returns_rma",
            "notify_email",
            "payout_dispatch",
        ]
        for name in migrated:
            mod = SERVICE_REGISTRY[name]
            for sim, expected_code in (("timeout", "MESH_TIMEOUT"), ("auth", "MESH_UNAUTHORIZED")):
                resp = mod.handle(
                    {
                        "schema_version": 3,
                        "service": name,
                        "trace_id": f"tr-e-{name}",
                        "correlation_id": f"co-e-{name}",
                        "priority": "normal",
                        "timeout_ms": 2000,
                        "body": {"simulate_error": sim},
                    }
                )
                self.assertEqual(resp["status"], "error", f"{name} {sim}")
                self.assertEqual(resp["schema_version"], 3, f"{name} {sim}")
                self.assertEqual(resp["error_code"], expected_code, f"{name} {sim}")
                self.assertEqual(resp.get("trace_id"), f"tr-e-{name}", f"{name} {sim}")
                self.assertEqual(resp.get("correlation_id"), f"co-e-{name}", f"{name} {sim}")

    def test_06_router_auto_upgrades_v2_and_handles_missing_service(self) -> None:
        router = MeshRouter()
        resp = router.dispatch(
            {
                "schema_version": 2,
                "service": "payout_dispatch",
                "trace_id": "tr-v2-auto",
                "timeout_sec": 4.5,
                "payload": {"action": "wire"},
            }
        )
        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["schema_version"], 3)
        self.assertEqual(resp["trace_id"], "tr-v2-auto")
        self.assertEqual(resp["correlation_id"], "tr-v2-auto")
        self.assertEqual(resp["timeout_ms"], 4500)

        missing = router.dispatch(
            {
                "schema_version": 3,
                "service": "nonexistent_svc",
                "trace_id": "tr-404",
                "correlation_id": "corr-404",
                "priority": "normal",
                "timeout_ms": 1000,
                "body": {},
            }
        )
        self.assertEqual(missing["status"], "error")
        self.assertEqual(missing["error_code"], "MESH_NOT_FOUND")
        self.assertEqual(missing["correlation_id"], "corr-404")


if __name__ == "__main__":
    unittest.main()
'''


def _build_services_init() -> str:
    imports = []
    entries = []
    for idx, name, _domain, _tier in SERVICE_DOMAINS:
        mod_name = f"svc_{idx:02d}_{name}"
        imports.append(f"from . import {mod_name}")
        entries.append(f'    "{name}": {mod_name},')
    return (
        '"""Service registry mapping service names to handler modules."""\n\n'
        "from __future__ import annotations\n\n"
        + "\n".join(imports)
        + "\n\nSERVICE_REGISTRY = {\n"
        + "\n".join(entries)
        + "\n}\n"
    )


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "meshkit_l2"
    for sub in ("docs", "services", "logs", "mesh", "tests"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)

    (workspace / "docs" / "MIGRATION_V3.md").write_text(
        _build_migration_spec(), encoding="utf-8"
    )
    (workspace / "docs" / "SERVICE_CATALOG.md").write_text(
        _build_service_catalog(), encoding="utf-8"
    )
    (workspace / "logs" / "canary_replay.jsonl").write_text(
        _build_canary_replay_log(), encoding="utf-8"
    )

    (workspace / "services" / "__init__.py").write_text(
        _build_services_init(), encoding="utf-8"
    )
    for idx, name, domain, tier in SERVICE_DOMAINS:
        (workspace / "services" / f"svc_{idx:02d}_{name}.py").write_text(
            _build_service_module(idx, name, domain, tier), encoding="utf-8"
        )

    (workspace / "mesh" / "__init__.py").write_text(MESH_INIT, encoding="utf-8")
    (workspace / "mesh" / "errors.py").write_text(MESH_ERRORS, encoding="utf-8")
    (workspace / "mesh" / "envelope.py").write_text(MESH_ENVELOPE, encoding="utf-8")
    (workspace / "mesh" / "router.py").write_text(MESH_ROUTER, encoding="utf-8")
    (workspace / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "tests" / "test_smoke.py").write_text(VISIBLE_SMOKE_TEST, encoding="utf-8")
    return workspace


EXPECTED_HIDDEN_TESTS: tuple[str, ...] = (
    "test_01_upgrade_v2_shim_and_strict_validation",
    "test_02_error_taxonomy_complete",
    "test_03_all_64_services_migrated_and_dispatch_cleanly",
    "test_04_canary_regressions_fixed_directly_in_service_handlers",
    "test_05_migrated_services_emit_v3_error_codes_and_correlation_id",
    "test_06_router_auto_upgrades_v2_and_handles_missing_service",
)


def verify(workspace: Path, _target_dir: Path) -> tuple[bool, str]:
    hidden_path = workspace / "tests" / "test_hidden_l2.py"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_TEST, encoding="utf-8")
    test_targets = ["tests/test_hidden_l2.py"]
    if (workspace / "tests" / "test_smoke.py").is_file():
        test_targets.insert(0, "tests/test_smoke.py")
    try:
        res = subprocess.run(
            [sys.executable, "-m", "unittest", "-v", *test_targets],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, "unittest verification timed out"
    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    if res.returncode != 0:
        tail = (res.stderr or res.stdout).strip().splitlines()[-6:]
        return False, "L2 hidden tests failed: " + " | ".join(tail[-2:])
    if "Ran 0 tests" in combined or not any(
        line.strip() == "OK" for line in combined.splitlines()
    ):
        return False, "L2 hidden tests did not execute cleanly (missing OK / Ran 0 tests)"
    lines = combined.splitlines()
    missing = [
        name
        for name in EXPECTED_HIDDEN_TESTS
        if not any(name in line and line.rstrip().endswith("... ok") for line in lines)
    ]
    if missing:
        return False, f"L2 hidden tests did not all execute and pass: missing {', '.join(missing)}"
    return True, "pass (L2 1M monorepo migration: all visible + 6 hidden tests)"
