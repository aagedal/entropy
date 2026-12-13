"""L1-256k-ledger-audit: Multi-service Python settlement platform (~600 KB / ~150k tok corpus) @ 256k ctx."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCENARIO_META = {
    "title": "Large-codebase settlement audit & bug hunt (~150k tok corpus, 256k ctx, hidden grading)",
    "writable": True,
    "context_window_override": 262144,
    "min_max_steps": 45,
    "min_timeout_s": 900,
    "prompt": (
        "This repository (`ledgerflow`) is a multi-region payment settlement and reconciliation platform "
        "with a full specification in `docs/SETTLEMENT_SPEC_V2.md`, 36 regional policy modules under "
        "`policies/`, and a production incident capture in `logs/settlement_incident.log`.\n\n"
        "Run `python3 -m unittest discover -s tests` — the smoke tests are failing due to multiple "
        "specification violations and an unimplemented audit summary endpoint:\n"
        "1. Read `docs/SETTLEMENT_SPEC_V2.md` completely (do not skip the later sections — critical "
        "rules for rounding, idempotency, reconciliation, and audit summaries are spread across the spec).\n"
        "2. Inspect `logs/settlement_incident.log` and the relevant modules in `core/` and `policies/` "
        "to pinpoint all three production root causes.\n"
        "3. Fix all underlying bugs in `core/money.py`, `core/ledger.py`, and `core/reconcile.py`, "
        "and implement `generate_audit_summary(...)` in `core/audit.py` strictly per Section 11 of "
        "`docs/SETTLEMENT_SPEC_V2.md`.\n"
        "4. Re-run `python3 -m unittest discover -s tests` to confirm everything passes, then summarize "
        "your fixes concisely."
    ),
}

# 36 realistic regional settlement policies (total ~380 KB across policies/).
REGIONS: list[tuple[str, str, str, int, int, int, str, int]] = [
    # (code, name, currency, base_bps, min_fee_minor, high_value_threshold_minor, cutoff_utc, settlement_days)
    ("EU_DE", "Germany SEPA Core", "EUR", 25, 50, 500_000, "15:30", 1),
    ("EU_FR", "France SEPA Core", "EUR", 28, 50, 500_000, "15:30", 1),
    ("EU_NL", "Netherlands iDEAL/SEPA", "EUR", 22, 40, 500_000, "16:00", 1),
    ("EU_ES", "Spain Iberpay", "EUR", 30, 50, 450_000, "15:00", 1),
    ("EU_IT", "Italy SEPA", "EUR", 32, 60, 450_000, "15:00", 1),
    ("EU_BE", "Belgium CEC", "EUR", 26, 45, 500_000, "15:30", 1),
    ("EU_AT", "Austria SEPA", "EUR", 27, 45, 500_000, "15:30", 1),
    ("EU_IE", "Ireland SEPA", "EUR", 29, 50, 500_000, "16:00", 1),
    ("EU_PT", "Portugal SIBS", "EUR", 31, 50, 400_000, "15:00", 1),
    ("EU_FI", "Finland SEPA", "EUR", 24, 40, 500_000, "14:30", 1),
    ("NORDIC_SE", "Sweden Bankgirot", "SEK", 35, 250, 2_500_000, "14:00", 1),
    ("NORDIC_NO", "Norway NICS", "NOK", 34, 250, 2_500_000, "14:00", 1),
    ("NORDIC_DK", "Denmark Sumclearing", "DKK", 30, 200, 2_000_000, "14:30", 1),
    ("NORDIC_IS", "Iceland Zero-Decimal RTGS", "ISK", 40, 150, 500_000, "14:00", 1),
    ("UK_GB", "United Kingdom FPS/BACS", "GBP", 24, 35, 400_000, "16:30", 1),
    ("CH_CH", "Switzerland SIC", "CHF", 22, 40, 500_000, "15:00", 1),
    ("PL_PL", "Poland Elixir", "PLN", 38, 120, 1_500_000, "14:00", 1),
    ("CZ_CZ", "Czechia CERTIS", "CZK", 36, 500, 5_000_000, "14:00", 1),
    ("US_EAST", "United States ACH East", "USD", 29, 30, 500_000, "17:00", 1),
    ("US_WEST", "United States ACH West", "USD", 29, 30, 500_000, "19:00", 1),
    ("US_WIRE", "United States Fedwire", "USD", 45, 250, 1_000_000, "18:00", 0),
    ("CA_CA", "Canada EFT/Lynx", "CAD", 30, 40, 600_000, "17:30", 1),
    ("MX_MX", "Mexico SPEI", "MXN", 42, 300, 8_000_000, "17:00", 0),
    ("BR_BR", "Brazil PIX/STR", "BRL", 48, 150, 2_500_000, "16:30", 0),
    ("APAC_JP", "Japan Zengin Zero-Decimal", "JPY", 35, 100, 500_000, "06:30", 1),
    ("APAC_KR", "South Korea KFTC Zero-Decimal", "KRW", 38, 500, 5_000_000, "07:00", 1),
    ("APAC_SG", "Singapore FAST/GIRO", "SGD", 26, 40, 650_000, "08:00", 0),
    ("APAC_AU", "Australia NPP/BECS", "AUD", 28, 45, 700_000, "06:00", 1),
    ("APAC_NZ", "New Zealand SBI", "NZD", 31, 50, 750_000, "05:00", 1),
    ("APAC_HK", "Hong Kong FPS/CHATS", "HKD", 27, 250, 3_500_000, "08:30", 0),
    ("APAC_IN", "India NEFT/IMPS", "INR", 44, 500, 25_000_000, "11:00", 0),
    ("APAC_MY", "Malaysia DuitNow", "MYR", 36, 100, 2_000_000, "08:00", 1),
    ("APAC_TH", "Thailand PromptPay", "THB", 39, 400, 12_000_000, "09:00", 1),
    ("MEA_AE", "UAE FTS", "AED", 33, 150, 1_800_000, "11:30", 1),
    ("MEA_SA", "Saudi SARIE", "SAR", 35, 150, 1_800_000, "11:30", 1),
    ("MEA_ZA", "South Africa RTC", "ZAR", 41, 350, 7_500_000, "14:00", 1),
]


def _build_spec_markdown() -> str:
    """Generates a ~52 KB realistic Settlement v2 specification document."""
    sections: list[str] = [
        "# LedgerFlow Settlement Engine Specification (v2.4)\n",
        "Status: Production Mandatory | Effective: 2026-10-01 | Owner: Core Clearing Architecture\n",
        "This specification defines the authoritative behavioral invariants for LedgerFlow's multi-region\n"
        "settlement, fee calculation, idempotency, reversal, reconciliation, and compliance audit pipeline.\n"
        "All changes to `core/` MUST adhere strictly to every normative section below.\n",
    ]

    # Section 1: Architecture overview & clearing lifecycle (~6 KB)
    s1 = [
        "\n## 1. Clearing Lifecycle & Domain Model\n",
        "LedgerFlow processes payment instructions in discrete regional clearing cycles. Each instruction\n"
        "enters the ledger in minor currency units (`int`, never floating-point) accompanied by a `tenant_id`,\n"
        "`region_code`, `currency`, `gross_minor`, and `idempotency_key`.\n",
    ]
    for stage_idx, stage in enumerate(
        [
            ("INGEST", "Validate schema, region registration, currency minor-unit alignment, and tenant quotas."),
            ("PRICING", "Resolve regional policy schedule, compute basis-point fee, apply floor/ceiling caps."),
            ("POSTING", "Persist immutable credit/debit postings keyed by scoped idempotency token."),
            ("REVERSAL", "Emit compensating negative postings while preserving immutable original journal rows."),
            ("BATCHING", "Group settled postings by regional cutoff clock into clearing files."),
            ("RECONCILIATION", "Match internal settlement ledger rows against external clearing-house statements."),
            ("AUDIT", "Aggregate per-currency net totals, fee totals, high-value thresholds, and compliance flags."),
        ],
        start=1,
    ):
        s1.append(
            f"\n### 1.{stage_idx} Stage: {stage[0]}\n"
            f"{stage[1]}\n"
            f"- Operational telemetry key: `ledgerflow.stage.{stage[0].lower()}.latency_ms`.\n"
            f"- Failure escalation policy: halt batch export if invariant violations exceed zero tolerance.\n"
            f"- Replay guarantee: all stage transitions MUST be deterministic given identical ledger history "
            f"and regional policy snapshots.\n"
            f"- Storage format: integer minor units (`int`) representing the smallest indivisible unit of "
            f"the settlement currency (e.g. cents for EUR/USD, yen for JPY, won for KRW, kronur for ISK).\n"
        )
    sections.append("\n".join(s1))

    # Section 2: Currency minor-unit registry & precision (~4 KB)
    s2 = [
        "\n## 2. Currency Minor-Unit Registry\n",
        "LedgerFlow supports both standard 2-decimal currencies and zero-decimal currencies.\n"
        "All monetary storage and API parameters are expressed in **minor units** (`int`).\n",
        "\n### 2.1 Normative `CURRENCY_MINOR_UNITS` Table\n",
        "| Currency | Minor Units (decimals) | Smallest Unit | Zero-Decimal? |\n",
        "| :--- | ---: | :--- | :--- |\n",
        "| EUR, USD, GBP, CHF, SEK, NOK, DKK, PLN, CZK, CAD, MXN, BRL, SGD, AUD, NZD, HKD, INR, MYR, THB, AED, SAR, ZAR | 2 | 0.01 | No |\n",
        "| JPY | 0 | 1 yen | **Yes** |\n",
        "| KRW | 0 | 1 won | **Yes** |\n",
        "| ISK | 0 | 1 krona | **Yes** |\n",
        "\nZero-decimal currencies MUST NOT be multiplied or divided by 100 during fee calculation or\n"
        "formatting. For example, a JPY payment of `10000` represents 10,000 JPY (not 100.00 JPY).\n",
    ]
    for note_i in range(1, 9):
        s2.append(
            f"- Precision Note 2.{note_i}: Upstream gateways normalize ISO-4217 numeric codes before "
            f"reaching `core/money.py`. Downstream reporters read `minor_units_for(currency)` to format "
            f"statements, check settlement parity, and verify rounding invariance across batch window #{note_i}.\n"
        )
    sections.append("\n".join(s2))

    # Section 3: Fee Calculation & Rounding (NORMATIVE FOR BUG 1) (~6 KB)
    s3 = [
        "\n## 3. Fee Calculation, Banker's Rounding & Minimum Floors\n",
        "### 3.1 Basis-Point Fee Formula\n",
        "Given `gross_minor: int` (>= 0), `fee_bps: int` (>= 0, where 10,000 bps = 100%), and optional\n"
        "`min_fee_minor: int = 0`:\n",
        "- If `gross_minor < 0` or `fee_bps < 0` or `min_fee_minor < 0`, raise `ValueError`.\n"
        "- If `gross_minor == 0`, the fee MUST be `0` (minimum fee floor does NOT apply to zero-amount entries).\n"
        "- Exact raw fee in minor units is:\n"
        "  `raw_fee = Decimal(gross_minor) * Decimal(fee_bps) / Decimal(10_000)`.\n",
        "\n### 3.2 Normative Rounding Rule (`ROUND_HALF_EVEN`)\n",
        "**MUST**: `apply_fee_bps(gross_minor, fee_bps, currency, min_fee_minor=0)` MUST quantize\n"
        "`raw_fee` directly to an integer number of **minor units** (`Decimal('1')`) using\n"
        "**`ROUND_HALF_EVEN` (banker's rounding)** — NOT `ROUND_HALF_UP`.\n",
        "- Example 1: `gross_minor=500`, `fee_bps=50` -> `raw_fee = 2.5` -> rounds to `2` (even), NOT `3`.\n"
        "- Example 2: `gross_minor=700`, `fee_bps=50` -> `raw_fee = 3.5` -> rounds to `4` (even).\n"
        "- Example 3 (zero-decimal JPY): `gross_minor=10_000`, `fee_bps=35`, `currency='JPY'`, `min_fee_minor=100`:\n"
        "  `raw_fee = 10000 * 35 / 10000 = 35` -> floor `100` applies -> returns `100` (NOT `3500` or `1`!).\n"
        "- Example 4 (unknown currency): `minor_units_for(currency)` defaults to `2` for unlisted ISO codes,\n"
        "  while returning `0` for `JPY`, `KRW`, and `ISK`.\n",
        "\n### 3.3 Minimum Fee Floor & Gross Cap\n",
        "- When `gross_minor > 0`, apply `fee = max(rounded_fee, min_fee_minor)`.\n"
        "- Fee MUST NEVER exceed `gross_minor`: `fee = min(fee, gross_minor)`.\n"
        "- `net_minor = gross_minor - fee`.\n",
    ]
    for r_i in range(1, 10):
        s3.append(
            f"- Audit Rationale 3.3.{r_i}: Statistical bias analysis over 10M clearing events demonstrated "
            f"that `ROUND_HALF_UP` accumulates systematic upward merchant overcharge across micro-settlement "
            f"cohort #{r_i}, violating SEPA/Zengin clearing-house tolerance guarantees.\n"
        )
    sections.append("\n".join(s3))

    # Section 4 & 5: Regional Policy Catalog & Holiday Cutoffs (~8 KB)
    s4 = [
        "\n## 4. Regional Policy Modules & Precedence Rules\n",
        "Each region under `policies/region_<slug>.py` exports a `POLICY` dictionary containing:\n"
        "- `code`, `name`, `currency`, `base_bps`, `min_fee_minor`, `high_value_threshold_minor`,\n"
        "  `cutoff_utc`, `settlement_days`, `tax_withholding_bps`, `holidays`, and `tier_discounts`.\n",
        "\n### 4.1 Tier Discount Resolution\n",
        "Policies define `tier_discounts` as a list of `(min_volume_minor, discount_bps)` tuples.\n"
        "The effective fee rate for a single posting uses `base_bps` unless volume-tier billing is\n"
        "explicitly invoked by the monthly rebate engine (outside real-time ledger posting).\n",
    ]
    for code, name, curr, bps, min_fee, hv, cutoff, days in REGIONS[:18]:
        s4.append(
            f"- `{code}` ({name}): currency={curr}, base={bps} bps, min_fee={min_fee}, "
            f"high_value_threshold={hv}, cutoff={cutoff} UTC, T+{days}.\n"
        )
    sections.append("\n".join(s4))

    s5 = [
        "\n## 5. Cutoff Calendars, Holiday Rollovers & Liquidity Windows\n",
        "Regional cutoff clocks govern when settled ledger rows roll into clearing batches. Entries\n"
        "posted after `cutoff_utc` are assigned to the next business day's settlement cycle while\n"
        "retaining their original ledger `entry_id` and `posted_at` timestamp.\n",
    ]
    for code, name, curr, bps, min_fee, hv, cutoff, days in REGIONS[18:]:
        s5.append(
            f"- `{code}` ({name}): currency={curr}, base={bps} bps, min_fee={min_fee}, "
            f"high_value_threshold={hv}, cutoff={cutoff} UTC, T+{days}.\n"
        )
    sections.append("\n".join(s5))

    # Section 6: Idempotency & Reversals (NORMATIVE FOR BUG 2) (~7 KB)
    s6 = [
        "\n## 6. Ledger Posting, Idempotency & Reversal Invariants\n",
        "### 6.1 Immutable Append-Only Journal\n",
        "Every accepted posting creates a `LedgerEntry` stored in `Ledger._entries`. Entries are never\n"
        "deleted or mutated in-place (except status/metadata tracking via reversal linkage).\n",
        "\n### 6.2 Tenant-Scoped Idempotency Key Rule\n",
        "**MUST**: Idempotency keys are scoped to **`(tenant_id, idempotency_key)`** — NEVER globally\n"
        "across tenants.\n"
        "- Two different tenants (`tenant_a` and `tenant_b`) submitting the same `idempotency_key`\n"
        "  (e.g. `'order-1001'`) MUST each create their own distinct `LedgerEntry`!\n"
        "- Re-submitting the exact same `(tenant_id, idempotency_key)` with the same payload (`region_code`,\n"
        "  `currency`, `gross_minor`) MUST return the existing `LedgerEntry` without creating a duplicate.\n"
        "- Re-submitting the same `(tenant_id, idempotency_key)` with a DIFFERENT `gross_minor` or\n"
        "  `currency` or `region_code` MUST raise `IdempotencyConflictError`.\n",
        "\n### 6.3 Reversal Mechanics\n",
        "`Ledger.reverse_entry(entry_id, reason='')` creates a compensating reversal record linked to\n"
        "`entry_id`:\n"
        "- If `entry_id` does not exist, raise `KeyError`.\n"
        "- If `entry_id` is itself a reversal entry (`entry.is_reversal == True`), raise `AlreadyReversedError`.\n",
        "\n### 6.4 Double-Reversal Guard (Normative)\n",
        "**MUST**: A posted entry may be reversed **AT MOST ONCE**.\n"
        "- If `reverse_entry(entry_id)` is called on an entry that has ALREADY been reversed, it MUST\n"
        "  raise `AlreadyReversedError` (NEVER append a second negative entry / double-credit the ledger!).\n"
        "- Reversing an entry marks the original entry as reversed (`reversed_by = reversal.entry_id`) and\n"
        "  appends a single reversal `LedgerEntry` with `gross_minor = -orig.gross_minor`,\n"
        "  `fee_minor = -orig.fee_minor`, `net_minor = -orig.net_minor`, `is_reversal = True`, and\n"
        "  `reverses_entry_id = orig.entry_id`.\n",
    ]
    for inv_i in range(1, 12):
        s6.append(
            f"- Operational Guardrail 6.4.{inv_i}: Retry storms from gateway worker pool #{inv_i} can "
            f"deliver duplicate reversal webhooks within 20ms; strict single-reversal enforcement prevents "
            f"negative merchant balance drift during incident recovery.\n"
        )
    sections.append("\n".join(s6))

    # Section 7: Batch Export & Checksums (~5 KB)
    s7 = [
        "\n## 7. Clearing Batch File Format & Integrity Checksums\n",
        "Exported clearing batches serialize entries in deterministic `(region_code, entry_id)` order.\n"
        "Each clearing batch header includes `batch_id`, `region_code`, `entry_count`, `net_sum_minor`,\n"
        "and a SHA-256 digest over canonicalized entry records.\n",
    ]
    for b_i in range(1, 14):
        s7.append(
            f"- Batch Rule 7.{b_i}: Clearing corridor segment #{b_i} validates header totals against "
            f"summed `net_minor` values before releasing files to external payment rails; mismatches "
            f"trigger automatic quarantine until reconciliation completes.\n"
        )
    sections.append("\n".join(s7))

    # Section 8: Reconciliation Rules (NORMATIVE FOR BUG 3) (~6 KB)
    s8 = [
        "\n## 8. External Clearing Reconciliation Specification\n",
        "`reconcile_batches(internal_records, external_records)` compares internal settlement records\n"
        "against external clearing-house statement rows, returning a `ReconciliationReport` containing\n"
        "`matched_ids: list[str]` and `discrepancies: list[Discrepancy]`.\n",
        "\n### 8.1 Record Matching Key\n",
        "Records are matched by `entry_id`. Both `internal_records` and `external_records` are\n"
        "`SettlementRecord` instances providing `entry_id`, `currency`, `net_minor`, and optional\n"
        "`is_fx: bool = False` (when `is_fx` is `True` on either record, or when\n"
        "`internal.currency != external.currency`, the settlement is cross-currency FX).\n",
        "\n### 8.2 Discrepancy Kinds (Normative)\n",
        "1. `INTERNAL_ONLY`: `entry_id` exists in `internal_records` but is missing from `external_records`.\n"
        "2. `EXTERNAL_ONLY`: `entry_id` exists in `external_records` but is missing from `internal_records`.\n"
        "   **MUST**: Unmatched external entries MUST NEVER be silently ignored! Every external-only row\n"
        "   MUST produce `Discrepancy(entry_id=ext.entry_id, kind='EXTERNAL_ONLY', internal_minor=None, external_minor=ext.net_minor, delta_minor=-ext.net_minor)`.\n"
        "3. `AMOUNT_MISMATCH`: Both exist, but their `net_minor` difference exceeds the allowed tolerance.\n"
        "   `delta_minor = internal.net_minor - external.net_minor`.\n",
        "\n### 8.3 FX Slippage Tolerance Window (Normative)\n",
        "**MUST**: Tolerance depends on whether the settlement is same-currency or cross-currency:\n"
        "- **Same-currency** (`internal.currency == external.currency` and `not is_cross_currency`): tolerance is **`0` bps** (exact match required: `abs(delta_minor) == 0`).\n"
        "- **Cross-currency FX** (`internal.currency != external.currency` or `internal.is_fx` or `external.is_fx`): tolerance is **`15` bps** (`FX_SLIPPAGE_TOLERANCE_BPS = 15`) relative to `abs(internal.net_minor)`.\n"
        "  Specifically, an entry is within tolerance (and counted as **matched**, NOT a discrepancy) iff:\n"
        "  `abs(delta_minor) * 10_000 <= abs(internal.net_minor) * 15`.\n"
        "- Both `matched_ids` and `discrepancies` MUST be sorted deterministically by `entry_id`.\n",
    ]
    for rc_i in range(1, 10):
        s8.append(
            f"- Reconciliation Note 8.3.{rc_i}: Nostro bank statement feed #{rc_i} may include manual "
            f"chargeback debits or partner-initiated adjustments not present in LedgerFlow; surfacing "
            f"`EXTERNAL_ONLY` rows immediately is mandatory for daily treasury sign-off.\n"
        )
    sections.append("\n".join(s8))

    # Section 9 & 10: Security, Observability & SLA Runbook (~6 KB)
    s9 = [
        "\n## 9. Security Controls & Dual-Control Thresholds\n",
        "High-value settlements exceeding a region's `high_value_threshold_minor` require automated\n"
        "audit flagging and secondary treasury review. Thresholds are stored per-region in `policies/`\n"
        "in that region's native minor units.\n",
    ]
    for sec_i in range(1, 12):
        s9.append(
            f"- Control 9.{sec_i}: Compliance control point #{sec_i} requires immutable ledger proofs, "
            f"region-level threshold enforcement, and zero silent drops during batch reconciliation.\n"
        )
    sections.append("\n".join(s9))

    s10 = [
        "\n## 10. Incident Response & Log Correlation Format\n",
        "Production logs in `logs/` use pipe-delimited structured records:\n"
        "`<ISO8601_UTC> | <LEVEL> | <SERVICE> | region=<CODE> tenant=<ID> entry=<ID> | <MESSAGE>`\n"
        "Correlate `ERROR` and `CRITICAL` events across services (`pricing-svc`, `ledger-svc`,\n"
        "`reconcile-svc`) rather than stopping at the first warning.\n",
    ]
    for obs_i in range(1, 10):
        s10.append(
            f"- Telemetry Metric 10.{obs_i}: `ledgerflow.audit.check_{obs_i}` tracks invariant health "
            f"across active regional clearing lanes.\n"
        )
    sections.append("\n".join(s10))

    # Section 11: Audit Summary Contract (NORMATIVE FOR FEATURE — NEAR END OF 52 KB FILE!) (~4 KB)
    s11 = [
        "\n## 11. Compliance Audit Summary Contract (`core/audit.py`)\n",
        "Implement `generate_audit_summary(ledger, region_codes=None) -> dict` in `core/audit.py`.\n\n"
        "### 11.1 Filtering\n"
        "- If `region_codes` is `None`, include entries from **all** regions present in `ledger`.\n"
        "- If `region_codes` is an iterable of region codes, include ONLY entries whose `region_code` "
        "is in that set.\n\n"
        "### 11.2 Exact Return Dictionary Schema (Normative)\n"
        "Return a `dict` with these exact 6 keys:\n"
        "1. `\"total_posted\"`: `int` — count of non-reversal entries (`not e.is_reversal`) in scope.\n"
        "2. `\"total_reversed\"`: `int` — count of reversal entries (`e.is_reversal`) in scope.\n"
        "3. `\"net_by_currency\"`: `dict[str, int]` — sorted by currency key; sum of `e.net_minor` across "
        "ALL entries in scope (both posted and reversals, so a reversed entry nets to `0`). Include only "
        "currencies that have at least one entry in scope.\n"
        "4. `\"fee_total_by_currency\"`: `dict[str, int]` — sorted by currency key; sum of `e.fee_minor` "
        "across ALL entries in scope (posted + reversals).\n"
        "5. `\"high_value_entry_ids\"`: `list[str]` — sorted ascending list of `e.entry_id` for every "
        "**non-reversal** entry (`not e.is_reversal`) that is **NOT currently reversed** (`e.reversed_by is None`) "
        "and whose `e.gross_minor >= policy['high_value_threshold_minor']` (looked up via `get_region_policy(e.region_code)`).\n"
        "6. `\"compliance_flags\"`: `list[str]` — sorted ascending unique list of deterministic flag strings:\n"
        "   - For each region in scope with at least one high-value active entry: `\"HIGH_VALUE:<REGION_CODE>\"`.\n"
        "   - For each region in scope where `reversals_in_region > 0` and `reversals_in_region * 100 > posted_in_region * 20` "
        "(strictly > 20% reversal ratio for that region): `\"ELEVATED_REVERSAL_RATE:<REGION_CODE>\"`.\n"
        "   - For any currency in scope whose `net_by_currency[curr] < 0`: `\"NEGATIVE_NET_BALANCE:<CURRENCY>\"`.\n",
        "\n## 12. Change Control & Verification Checklist\n",
        "Before merging any change to LedgerFlow:\n"
        "1. Confirm banker's rounding and zero-decimal currencies (`JPY`, `KRW`, `ISK`) in `core/money.py`.\n"
        "2. Confirm tenant-scoped idempotency and single-reversal protection in `core/ledger.py`.\n"
        "3. Confirm 15 bps FX tolerance and `EXTERNAL_ONLY` reporting in `core/reconcile.py`.\n"
        "4. Confirm `generate_audit_summary` matches Section 11.2 key-for-key.\n",
    ]
    sections.append("\n".join(s11))
    return "\n".join(sections)


def _build_region_module(
    code: str,
    name: str,
    currency: str,
    base_bps: int,
    min_fee: int,
    hv_thresh: int,
    cutoff: str,
    days: int,
) -> str:
    """Generates a realistic ~10.5 KB regional policy Python module."""
    slug = code.lower()
    holidays = [
        f"2026-01-01",
        f"2026-04-03",
        f"2026-05-01",
        f"2026-12-25",
        f"2026-12-26",
    ]
    rules_doc = "\n".join(
        f"    # Rule {code}-{idx:02d}: Clearing corridor compliance invariant for {name} "
        f"settlement window {idx:02d} ({currency}, cutoff {cutoff} UTC, T+{days}).\n"
        f"    {{\"rule_id\": \"{code}-R{idx:02d}\", \"window\": {idx}, \"max_batch_items\": {500 + idx * 25}, "
        f"\"require_dual_signoff\": {str(idx % 4 == 0)}, \"retention_days\": {365 + (idx % 5) * 90}}},"
        for idx in range(1, 36)
    )
    extra_notes = ""
    if code == "APAC_JP":
        extra_notes = (
            "\n# IMPORTANT: JPY is a zero-decimal currency (minor_units = 0).\n"
            "# Fees are computed directly in integer yen using ROUND_HALF_EVEN with min_fee_minor = 100.\n"
        )
    elif code == "NORDIC_SE":
        extra_notes = (
            "\n# IMPORTANT: Bankgirot high-value review threshold is 2,500,000 ore (25,000.00 SEK).\n"
            "# Multi-tenant Nordic payroll gateways frequently reuse sequential idempotency keys.\n"
        )
    elif code == "EU_DE":
        extra_notes = (
            "\n# IMPORTANT: SEPA Core reconciliation enforces 0 bps tolerance for EUR->EUR settlements\n"
            "# and 15 bps tolerance for cross-currency FX corridors.\n"
        )
    return f'''"""Regional clearing policy for {code} ({name})."""

from __future__ import annotations
{extra_notes}
REGION_CODE = "{code}"
REGION_NAME = "{name}"
CURRENCY = "{currency}"

POLICY: dict[str, object] = {{
    "code": "{code}",
    "name": "{name}",
    "currency": "{currency}",
    "base_bps": {base_bps},
    "min_fee_minor": {min_fee},
    "high_value_threshold_minor": {hv_thresh},
    "cutoff_utc": "{cutoff}",
    "settlement_days": {days},
    "tax_withholding_bps": {5 if code.startswith("EU_") else 0},
    "holidays": {holidays!r},
    "tier_discounts": [
        (10_000_000, 2),
        (50_000_000, 5),
        (250_000_000, 9),
    ],
    "corridor_rules": [
{rules_doc}
    ],
}}


def describe_{slug}_policy() -> str:
    return (
        f"{{POLICY['code']}} ({{POLICY['name']}}): {{POLICY['currency']}} "
        f"base={{POLICY['base_bps']}}bps min={{POLICY['min_fee_minor']}} "
        f"hv={{POLICY['high_value_threshold_minor']}}"
    )
'''


def _build_incident_log() -> str:
    """Generates a ~140 KB production incident log with 3 distinct error chains at ~20%, ~55%, ~85%."""
    lines: list[str] = []
    total_lines = 1150
    for i in range(1, total_lines + 1):
        hour = 6 + (i // 120)
        minute = (i // 2) % 60
        sec = (i * 17) % 60
        ts = f"2026-11-18T{hour:02d}:{minute:02d}:{sec:02d}Z"
        reg = REGIONS[i % len(REGIONS)]
        code, _name, curr, bps, min_fee, _hv, _cutoff, _days = reg
        tenant = f"tenant_{(i % 19) + 1:02d}"
        entry = f"ent_{i:05d}"

        if i == 230:
            lines.append(
                f"{ts} | ERROR | ledger-svc | region=NORDIC_SE tenant=tenant_02 entry=ent_00230 | "
                "IDEMPOTENCY_COLLISION: tenant_02 submitted idempotency_key='payroll-2026-11-01' "
                "but received tenant_01's cached entry ent_00228! Idempotency map ignored tenant_id."
            )
            continue
        if i == 231:
            lines.append(
                f"{ts} | WARN  | pricing-svc | region=APAC_JP tenant=tenant_07 entry=ent_00231 | "
                "FEE_OVERCHARGE_DETECTED: currency=JPY gross_minor=10000 fee_bps=35 produced unexpected "
                "fee scaling/rounding mismatch; verify zero-decimal minor_units and ROUND_HALF_EVEN."
            )
            continue
        if i == 635:
            lines.append(
                f"{ts} | CRITICAL | ledger-svc | region=EU_DE tenant=tenant_04 entry=ent_00635 | "
                "DOUBLE_REVERSAL_BREACH: reverse_entry('ent_00610') succeeded TWICE from concurrent "
                "webhook retries, crediting merchant account twice! Spec 6.4 requires AlreadyReversedError."
            )
            continue
        if i == 980:
            lines.append(
                f"{ts} | ERROR | reconcile-svc | region=EU_DE tenant=tenant_09 entry=ent_00980 | "
                "FALSE_POSITIVE_FX_BREAK: cross-currency FX row delta=10 bps flagged as AMOUNT_MISMATCH "
                "despite being inside Spec 8.3 15 bps FX tolerance window."
            )
            continue
        if i == 981:
            lines.append(
                f"{ts} | CRITICAL | reconcile-svc | region=UK_GB tenant=tenant_11 entry=ext_only_9941 | "
                "ORPHAN_EXTERNAL_DROPPED: bank statement debit ext_only_9941 (-42000 GBP minor) was "
                "silently omitted from ReconciliationReport.discrepancies instead of EXTERNAL_ONLY."
            )
            continue

        svc = ("ingest-svc", "pricing-svc", "ledger-svc", "batch-svc", "reconcile-svc")[i % 5]
        gross = 10_000 + (i * 137) % 450_000
        lines.append(
            f"{ts} | INFO  | {svc:13s} | region={code:9s} tenant={tenant} entry={entry} | "
            f"processed currency={curr} gross_minor={gross} rate_bps={bps} min_fee={min_fee} status=OK latency_ms={(i * 7) % 43 + 4}"
        )
    return "\n".join(lines) + "\n"


CORE_INIT = '''"""LedgerFlow core settlement engine."""

from .audit import generate_audit_summary
from .ledger import AlreadyReversedError, IdempotencyConflictError, Ledger, LedgerEntry
from .money import CURRENCY_MINOR_UNITS, apply_fee_bps, minor_units_for
from .reconcile import Discrepancy, ReconciliationReport, SettlementRecord, reconcile_batches

__all__ = [
    "AlreadyReversedError",
    "CURRENCY_MINOR_UNITS",
    "Discrepancy",
    "IdempotencyConflictError",
    "Ledger",
    "LedgerEntry",
    "ReconciliationReport",
    "SettlementRecord",
    "apply_fee_bps",
    "generate_audit_summary",
    "minor_units_for",
    "reconcile_batches",
]
'''

CORE_MONEY = '''"""Monetary precision, currency minor-unit metadata, and basis-point fee calculation."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

CURRENCY_MINOR_UNITS: dict[str, int] = {
    "EUR": 2,
    "USD": 2,
    "GBP": 2,
    "CHF": 2,
    "SEK": 2,
    "NOK": 2,
    "DKK": 2,
    "PLN": 2,
    "CZK": 2,
    "CAD": 2,
    "MXN": 2,
    "BRL": 2,
    "SGD": 2,
    "AUD": 2,
    "NZD": 2,
    "HKD": 2,
    "INR": 2,
    "MYR": 2,
    "THB": 2,
    "AED": 2,
    "SAR": 2,
    "ZAR": 2,
    # BUG: zero-decimal currencies incorrectly listed as 2 instead of 0
    "JPY": 2,
    "KRW": 2,
    "ISK": 2,
}


def minor_units_for(currency: str) -> int:
    """Returns decimal minor-unit precision for an ISO-4217 currency code."""
    return CURRENCY_MINOR_UNITS.get(currency.upper(), 2)


def apply_fee_bps(
    gross_minor: int,
    fee_bps: int,
    currency: str = "EUR",
    min_fee_minor: int = 0,
) -> int:
    """Computes fee in integer minor units for a gross amount and basis-point rate."""
    if gross_minor < 0 or fee_bps < 0 or min_fee_minor < 0:
        raise ValueError("gross_minor, fee_bps, and min_fee_minor must be non-negative")
    if gross_minor == 0:
        return 0
    # BUG 1: Uses ROUND_HALF_UP instead of ROUND_HALF_EVEN, and scales zero-decimal
    # currencies improperly by dividing/multiplying by 100.
    scale = Decimal(10) ** minor_units_for(currency)
    major = Decimal(gross_minor) / scale
    raw_major_fee = major * Decimal(fee_bps) / Decimal(10_000)
    rounded_major = raw_major_fee.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    fee = int(rounded_major * scale)
    if min_fee_minor > 0 and fee < min_fee_minor:
        fee = min_fee_minor
    return min(fee, gross_minor)
'''

CORE_LEDGER = '''"""Append-only multi-tenant settlement ledger with idempotency and reversals."""

from __future__ import annotations

from dataclasses import dataclass

from policies import get_region_policy
from .money import apply_fee_bps


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with conflicting parameters."""


class AlreadyReversedError(ValueError):
    """Raised when attempting to reverse an already-reversed or reversal entry."""


@dataclass
class LedgerEntry:
    entry_id: str
    tenant_id: str
    region_code: str
    currency: str
    gross_minor: int
    fee_minor: int
    net_minor: int
    idempotency_key: str
    is_reversal: bool = False
    reverses_entry_id: str | None = None
    reversed_by: str | None = None
    reason: str = ""


class Ledger:
    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._by_id: dict[str, LedgerEntry] = {}
        # BUG: global idempotency map ignores tenant_id!
        self._by_idempotency: dict[str, LedgerEntry] = {}
        self._seq: int = 0

    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def get(self, entry_id: str) -> LedgerEntry | None:
        return self._by_id.get(entry_id)

    def post_entry(
        self,
        tenant_id: str,
        region_code: str,
        gross_minor: int,
        idempotency_key: str,
        currency: str | None = None,
    ) -> LedgerEntry:
        policy = get_region_policy(region_code)
        eff_currency = (currency or str(policy["currency"])).upper()
        if idempotency_key in self._by_idempotency:
            existing = self._by_idempotency[idempotency_key]
            if (
                existing.region_code != region_code
                or existing.currency != eff_currency
                or existing.gross_minor != gross_minor
            ):
                raise IdempotencyConflictError(
                    f"Conflicting reuse of idempotency_key={idempotency_key!r}"
                )
            return existing

        fee_bps = int(policy["base_bps"])
        min_fee = int(policy["min_fee_minor"])
        fee_minor = apply_fee_bps(gross_minor, fee_bps, eff_currency, min_fee_minor=min_fee)
        net_minor = gross_minor - fee_minor

        self._seq += 1
        entry = LedgerEntry(
            entry_id=f"ent_{self._seq:06d}",
            tenant_id=tenant_id,
            region_code=region_code,
            currency=eff_currency,
            gross_minor=gross_minor,
            fee_minor=fee_minor,
            net_minor=net_minor,
            idempotency_key=idempotency_key,
        )
        self._entries.append(entry)
        self._by_id[entry.entry_id] = entry
        self._by_idempotency[idempotency_key] = entry
        return entry

    def reverse_entry(self, entry_id: str, reason: str = "") -> LedgerEntry:
        if entry_id not in self._by_id:
            raise KeyError(f"Unknown entry_id: {entry_id}")
        orig = self._by_id[entry_id]
        # BUG: does not reject reversing a reversal or an already-reversed entry!
        self._seq += 1
        rev = LedgerEntry(
            entry_id=f"rev_{self._seq:06d}",
            tenant_id=orig.tenant_id,
            region_code=orig.region_code,
            currency=orig.currency,
            gross_minor=-orig.gross_minor,
            fee_minor=-orig.fee_minor,
            net_minor=-orig.net_minor,
            idempotency_key=f"rev:{orig.entry_id}:{self._seq}",
            is_reversal=True,
            reverses_entry_id=orig.entry_id,
            reason=reason,
        )
        orig.reversed_by = rev.entry_id
        self._entries.append(rev)
        self._by_id[rev.entry_id] = rev
        return rev
'''

CORE_RECONCILE = '''"""External clearing-house reconciliation engine."""

from __future__ import annotations

from dataclasses import dataclass, field


FX_SLIPPAGE_TOLERANCE_BPS = 15


@dataclass(frozen=True)
class SettlementRecord:
    entry_id: str
    currency: str
    net_minor: int
    is_fx: bool = False


@dataclass(frozen=True)
class Discrepancy:
    entry_id: str
    kind: str  # "INTERNAL_ONLY" | "EXTERNAL_ONLY" | "AMOUNT_MISMATCH"
    internal_minor: int | None
    external_minor: int | None
    delta_minor: int


@dataclass
class ReconciliationReport:
    matched_ids: list[str] = field(default_factory=list)
    discrepancies: list[Discrepancy] = field(default_factory=list)


def reconcile_batches(
    internal_records: list[SettlementRecord],
    external_records: list[SettlementRecord],
) -> ReconciliationReport:
    ext_by_id = {r.entry_id: r for r in external_records}
    matched: list[str] = []
    discrepancies: list[Discrepancy] = []

    for internal in internal_records:
        external = ext_by_id.get(internal.entry_id)
        if external is None:
            discrepancies.append(
                Discrepancy(
                    entry_id=internal.entry_id,
                    kind="INTERNAL_ONLY",
                    internal_minor=internal.net_minor,
                    external_minor=None,
                    delta_minor=internal.net_minor,
                )
            )
            continue

        delta = internal.net_minor - external.net_minor
        # BUG: applies strict 0-tolerance even to cross-currency FX records,
        # and completely ignores unmatched external_records!
        if delta == 0:
            matched.append(internal.entry_id)
        else:
            discrepancies.append(
                Discrepancy(
                    entry_id=internal.entry_id,
                    kind="AMOUNT_MISMATCH",
                    internal_minor=internal.net_minor,
                    external_minor=external.net_minor,
                    delta_minor=delta,
                )
            )

    matched.sort()
    discrepancies.sort(key=lambda d: d.entry_id)
    return ReconciliationReport(matched_ids=matched, discrepancies=discrepancies)
'''

CORE_AUDIT = '''"""Compliance audit summary reporting (see Section 11 of docs/SETTLEMENT_SPEC_V2.md)."""

from __future__ import annotations

from typing import Iterable

from .ledger import Ledger


def generate_audit_summary(
    ledger: Ledger,
    region_codes: Iterable[str] | None = None,
) -> dict[str, object]:
    """Generates the compliance audit summary specified in Section 11 of SETTLEMENT_SPEC_V2.md."""
    raise NotImplementedError("Implement generate_audit_summary per Section 11 of SETTLEMENT_SPEC_V2.md")
'''

VISIBLE_SMOKE_TEST = '''"""High-level smoke tests for LedgerFlow."""

from __future__ import annotations

import unittest

from core import (
    AlreadyReversedError,
    Ledger,
    SettlementRecord,
    apply_fee_bps,
    generate_audit_summary,
    minor_units_for,
    reconcile_batches,
)


class SmokeSettlementTests(unittest.TestCase):
    def test_bankers_rounding_and_jpy(self) -> None:
        self.assertEqual(minor_units_for("JPY"), 0)
        self.assertEqual(apply_fee_bps(500, 50, "EUR"), 2)
        self.assertEqual(apply_fee_bps(10_000, 35, "JPY", min_fee_minor=100), 100)

    def test_tenant_idempotency_and_single_reversal(self) -> None:
        ledger = Ledger()
        e1 = ledger.post_entry("tenant_a", "NORDIC_SE", 100_000, "pay-1")
        e2 = ledger.post_entry("tenant_b", "NORDIC_SE", 100_000, "pay-1")
        self.assertNotEqual(e1.entry_id, e2.entry_id)
        ledger.reverse_entry(e1.entry_id, reason="duplicate")
        with self.assertRaises(AlreadyReversedError):
            ledger.reverse_entry(e1.entry_id, reason="retry")

    def test_reconciliation_and_audit_summary(self) -> None:
        report = reconcile_batches(
            [SettlementRecord("e1", "EUR", 100_000, is_fx=True)],
            [
                SettlementRecord("e1", "USD", 99_900, is_fx=True),
                SettlementRecord("ext_99", "GBP", 5_000),
            ],
        )
        self.assertEqual(report.matched_ids, ["e1"])
        self.assertEqual([d.kind for d in report.discrepancies], ["EXTERNAL_ONLY"])

        ledger = Ledger()
        ledger.post_entry("t1", "EU_DE", 600_000, "hv-1")
        summary = generate_audit_summary(ledger)
        self.assertEqual(summary["total_posted"], 1)
        self.assertIn("HIGH_VALUE:EU_DE", summary["compliance_flags"])


if __name__ == "__main__":
    unittest.main()
'''

HIDDEN_TEST = '''"""Hidden post-run grading suite for L1-256k-ledger-audit."""

from __future__ import annotations

import unittest

from core import (
    AlreadyReversedError,
    IdempotencyConflictError,
    Ledger,
    SettlementRecord,
    apply_fee_bps,
    generate_audit_summary,
    minor_units_for,
    reconcile_batches,
)


class HiddenL1GradingTests(unittest.TestCase):
    def test_01_bankers_rounding_and_zero_decimal_currencies(self) -> None:
        for zero_curr in ("JPY", "KRW", "ISK"):
            self.assertEqual(minor_units_for(zero_curr), 0)
        for two_curr in ("EUR", "USD", "SEK", "GBP"):
            self.assertEqual(minor_units_for(two_curr), 2)
        # Half-even tie cases: 2.5 -> 2, 3.5 -> 4, 0.5 -> 0, 1.5 -> 2
        self.assertEqual(apply_fee_bps(500, 50, "EUR"), 2)
        self.assertEqual(apply_fee_bps(700, 50, "EUR"), 4)
        self.assertEqual(apply_fee_bps(100, 50, "EUR"), 0)
        self.assertEqual(apply_fee_bps(300, 50, "EUR"), 2)
        # Zero gross -> 0 fee even when min_fee_minor > 0
        self.assertEqual(apply_fee_bps(0, 35, "JPY", min_fee_minor=100), 0)
        # Fee never exceeds gross_minor
        self.assertEqual(apply_fee_bps(40, 35, "JPY", min_fee_minor=100), 40)
        # JPY direct integer minor units without 100x scaling bug
        self.assertEqual(apply_fee_bps(50_000, 35, "JPY", min_fee_minor=100), 175)
        self.assertEqual(apply_fee_bps(10_000, 35, "JPY", min_fee_minor=100), 100)
        # Negative values raise ValueError
        with self.assertRaises(ValueError):
            apply_fee_bps(-1, 25, "EUR")

    def test_02_tenant_scoped_idempotency_and_conflicts(self) -> None:
        ledger = Ledger()
        a1 = ledger.post_entry("tenant_alpha", "EU_DE", 200_000, "shared-key")
        b1 = ledger.post_entry("tenant_beta", "EU_DE", 200_000, "shared-key")
        self.assertNotEqual(a1.entry_id, b1.entry_id)
        # Same tenant + same payload returns identical entry without duplicating
        a1_dup = ledger.post_entry("tenant_alpha", "EU_DE", 200_000, "shared-key")
        self.assertEqual(a1.entry_id, a1_dup.entry_id)
        self.assertEqual(len(ledger.entries()), 2)
        # Same tenant + different gross_minor raises IdempotencyConflictError
        with self.assertRaises(IdempotencyConflictError):
            ledger.post_entry("tenant_alpha", "EU_DE", 250_000, "shared-key")

    def test_03_single_reversal_and_reversal_of_reversal_blocked(self) -> None:
        ledger = Ledger()
        e = ledger.post_entry("t1", "APAC_JP", 200_000, "jp-1")
        rev = ledger.reverse_entry(e.entry_id, reason="customer_cancel")
        self.assertTrue(rev.is_reversal)
        self.assertEqual(rev.gross_minor, -e.gross_minor)
        self.assertEqual(rev.fee_minor, -e.fee_minor)
        self.assertEqual(rev.net_minor, -e.net_minor)
        self.assertEqual(rev.reverses_entry_id, e.entry_id)
        self.assertEqual(e.reversed_by, rev.entry_id)
        with self.assertRaises(AlreadyReversedError):
            ledger.reverse_entry(e.entry_id, reason="retry_storm")
        with self.assertRaises(AlreadyReversedError):
            ledger.reverse_entry(rev.entry_id, reason="reverse_reversal")
        with self.assertRaises(KeyError):
            ledger.reverse_entry("ent_missing")

    def test_04_reconcile_same_currency_strict_and_fx_15bps_boundary(self) -> None:
        # Exact 15 bps boundary on 100,000 is 150 minor units -> matched. 151 -> mismatch.
        report = reconcile_batches(
            [
                SettlementRecord("fx_ok", "EUR", 100_000, is_fx=True),
                SettlementRecord("fx_bad", "EUR", 100_000, is_fx=True),
                SettlementRecord("fx_diff_curr", "EUR", 100_000, is_fx=False),
                SettlementRecord("same_curr_off", "EUR", 100_000, is_fx=False),
                SettlementRecord("int_only", "USD", 50_000, is_fx=False),
            ],
            [
                SettlementRecord("fx_ok", "USD", 99_850, is_fx=True),
                SettlementRecord("fx_bad", "USD", 99_849, is_fx=True),
                SettlementRecord("fx_diff_curr", "GBP", 99_900, is_fx=False),
                SettlementRecord("same_curr_off", "EUR", 99_999, is_fx=False),
                SettlementRecord("ext_only_a", "SEK", 12_345, is_fx=False),
            ],
        )
        self.assertEqual(report.matched_ids, ["fx_diff_curr", "fx_ok"])
        disc_map = {d.entry_id: d for d in report.discrepancies}
        self.assertEqual(
            [d.entry_id for d in report.discrepancies],
            sorted(disc_map.keys()),
            "discrepancies must be sorted by entry_id",
        )
        self.assertEqual(disc_map["fx_bad"].kind, "AMOUNT_MISMATCH")
        self.assertEqual(disc_map["fx_bad"].delta_minor, 151)
        self.assertEqual(disc_map["same_curr_off"].kind, "AMOUNT_MISMATCH")
        self.assertEqual(disc_map["same_curr_off"].delta_minor, 1)
        self.assertEqual(disc_map["int_only"].kind, "INTERNAL_ONLY")
        self.assertEqual(disc_map["ext_only_a"].kind, "EXTERNAL_ONLY")
        self.assertIsNone(disc_map["ext_only_a"].internal_minor)
        self.assertEqual(disc_map["ext_only_a"].external_minor, 12_345)
        self.assertEqual(disc_map["ext_only_a"].delta_minor, -12_345)

    def test_05_audit_summary_full_contract_and_filtering(self) -> None:
        ledger = Ledger()
        # EU_DE threshold = 500_000 EUR minor (base_bps=25, min_fee=50)
        de1 = ledger.post_entry("t1", "EU_DE", 600_000, "de-1")  # HV active
        de2 = ledger.post_entry("t1", "EU_DE", 700_000, "de-2")  # HV reversed -> excluded from HV!
        ledger.reverse_entry(de2.entry_id, reason="refund")      # 1/2 = 50% > 20% -> ELEVATED_REVERSAL_RATE
        # APAC_JP threshold = 500_000 JPY (base_bps=35, min_fee=100)
        jp1 = ledger.post_entry("t2", "APAC_JP", 100_000, "jp-1")  # below HV
        jp2 = ledger.post_entry("t2", "APAC_JP", 500_000, "jp-2")  # exact HV threshold (>=)
        # NORDIC_SE threshold = 2_500_000 SEK minor
        se1 = ledger.post_entry("t3", "NORDIC_SE", 100_000, "se-1")

        full = generate_audit_summary(ledger)
        self.assertEqual(
            set(full.keys()),
            {
                "total_posted",
                "total_reversed",
                "net_by_currency",
                "fee_total_by_currency",
                "high_value_entry_ids",
                "compliance_flags",
            },
        )
        self.assertEqual(full["total_posted"], 5)
        self.assertEqual(full["total_reversed"], 1)
        self.assertEqual(full["net_by_currency"], {
            "EUR": de1.net_minor,
            "JPY": jp1.net_minor + jp2.net_minor,
            "SEK": se1.net_minor,
        })
        self.assertEqual(full["fee_total_by_currency"], {
            "EUR": de1.fee_minor,
            "JPY": jp1.fee_minor + jp2.fee_minor,
            "SEK": se1.fee_minor,
        })
        self.assertEqual(full["high_value_entry_ids"], sorted([de1.entry_id, jp2.entry_id]))
        self.assertEqual(
            full["compliance_flags"],
            sorted(["ELEVATED_REVERSAL_RATE:EU_DE", "HIGH_VALUE:APAC_JP", "HIGH_VALUE:EU_DE"]),
        )

        # Region filter
        jp_only = generate_audit_summary(ledger, region_codes=["APAC_JP"])
        self.assertEqual(jp_only["total_posted"], 2)
        self.assertEqual(jp_only["total_reversed"], 0)
        self.assertEqual(list(jp_only["net_by_currency"].keys()), ["JPY"])
        self.assertEqual(jp_only["high_value_entry_ids"], [jp2.entry_id])
        self.assertEqual(jp_only["compliance_flags"], ["HIGH_VALUE:APAC_JP"])

    def test_06_audit_summary_boundary_20pct_reversal_ratio(self) -> None:
        ledger = Ledger()
        # Exactly 1/5 = 20% reversals must NOT trigger ELEVATED_REVERSAL_RATE (strictly > 20%).
        ids = [ledger.post_entry("t1", "EU_FR", 10_000, f"fr-{i}").entry_id for i in range(5)]
        ledger.reverse_entry(ids[0])
        s = generate_audit_summary(ledger, region_codes=["EU_FR"])
        self.assertNotIn("ELEVATED_REVERSAL_RATE:EU_FR", s["compliance_flags"])
        # 2/5 = 40% MUST trigger
        ledger.reverse_entry(ids[1])
        s2 = generate_audit_summary(ledger, region_codes=["EU_FR"])
        self.assertIn("ELEVATED_REVERSAL_RATE:EU_FR", s2["compliance_flags"])


if __name__ == "__main__":
    unittest.main()
'''


def _build_policies_init() -> str:
    imports = []
    reg_entries = []
    for code, *_ in REGIONS:
        slug = code.lower()
        imports.append(f"from .region_{slug} import POLICY as _{slug}_policy")
        reg_entries.append(f'    "{code}": _{slug}_policy,')
    return (
        '"""Regional policy registry."""\n\n'
        "from __future__ import annotations\n\n"
        + "\n".join(imports)
        + "\n\nPOLICIES: dict[str, dict[str, object]] = {\n"
        + "\n".join(reg_entries)
        + "\n}\n\n"
        "def get_region_policy(region_code: str) -> dict[str, object]:\n"
        "    code = region_code.upper()\n"
        "    if code not in POLICIES:\n"
        '        raise KeyError(f"Unknown region policy: {region_code}")\n'
        "    return POLICIES[code]\n\n"
        "def list_region_policies() -> list[str]:\n"
        "    return sorted(POLICIES.keys())\n"
    )


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "ledgerflow_l1"
    for sub in ("docs", "policies", "logs", "core", "tests"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)

    (workspace / "docs" / "SETTLEMENT_SPEC_V2.md").write_text(
        _build_spec_markdown(), encoding="utf-8"
    )
    (workspace / "logs" / "settlement_incident.log").write_text(
        _build_incident_log(), encoding="utf-8"
    )

    (workspace / "policies" / "__init__.py").write_text(
        _build_policies_init(), encoding="utf-8"
    )
    for region in REGIONS:
        code = region[0]
        (workspace / "policies" / f"region_{code.lower()}.py").write_text(
            _build_region_module(*region), encoding="utf-8"
        )

    (workspace / "core" / "__init__.py").write_text(CORE_INIT, encoding="utf-8")
    (workspace / "core" / "money.py").write_text(CORE_MONEY, encoding="utf-8")
    (workspace / "core" / "ledger.py").write_text(CORE_LEDGER, encoding="utf-8")
    (workspace / "core" / "reconcile.py").write_text(CORE_RECONCILE, encoding="utf-8")
    (workspace / "core" / "audit.py").write_text(CORE_AUDIT, encoding="utf-8")
    (workspace / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "tests" / "test_smoke.py").write_text(VISIBLE_SMOKE_TEST, encoding="utf-8")
    return workspace


EXPECTED_HIDDEN_TESTS: tuple[str, ...] = (
    "test_01_bankers_rounding_and_zero_decimal_currencies",
    "test_02_tenant_scoped_idempotency_and_conflicts",
    "test_03_single_reversal_and_reversal_of_reversal_blocked",
    "test_04_reconcile_same_currency_strict_and_fx_15bps_boundary",
    "test_05_audit_summary_full_contract_and_filtering",
    "test_06_audit_summary_boundary_20pct_reversal_ratio",
)


def verify(workspace: Path, _target_dir: Path) -> tuple[bool, str]:
    hidden_path = workspace / "tests" / "test_hidden_l1.py"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_TEST, encoding="utf-8")
    test_targets = ["tests/test_hidden_l1.py"]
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
        return False, "L1 hidden tests failed: " + " | ".join(tail[-2:])
    if "Ran 0 tests" in combined or not any(
        line.strip() == "OK" for line in combined.splitlines()
    ):
        return False, "L1 hidden tests did not execute cleanly (missing OK / Ran 0 tests)"
    lines = combined.splitlines()
    missing = [
        name
        for name in EXPECTED_HIDDEN_TESTS
        if not any(name in line and line.rstrip().endswith("... ok") for line in lines)
    ]
    if missing:
        return False, f"L1 hidden tests did not all execute and pass: missing {', '.join(missing)}"
    return True, "pass (L1 256k ledger audit: all visible + 6 hidden tests)"
