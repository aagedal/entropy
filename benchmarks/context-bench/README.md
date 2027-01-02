# Context-Use Benchmark Suite

Reproducible, zero-dependency recording-proxy benchmark measuring real server-reported context overhead, tool schema size, cumulative prompt tokens, and KV/prompt cache hit rates across coding agent harnesses on realistic coding tasks (not just `"hi"`).

## What It Measures

Every LLM request passes through [`proxy.py`](proxy.py) on `127.0.0.1` and records:
- **Step-0 `prompt_tokens`**: real server-tokenized initial prompt + system prompt + tool schemas on a real coding question.
- **Tools (`# / KB`)**: exact tool count and serialized JSON schema size sent on every turn.
- **Peak & Cumulative `prompt_tokens`**: total context pressure across multi-step tool loops.
- **Cache Hit %**: prompt/KV-cache reuse across Anthropic (`cache_read_input_tokens`), OpenAI Completions/Responses (`cached_tokens`), and `llama-server` (`timings.cache_n`).

## Scenarios (`run_bench.py`)

1. **`S1-cold-question`**: Real cold-start coding question (0–2 tool calls) — measures base overhead on a real task.
2. **`S2-multi-read-explore`**: Multi-file codebase trace (5–10 tool calls) — measures cumulative prompt growth and KV/prompt cache reuse.
3. **`S3-long-context-pressure`**: Broad survey across `crates/entropy/src/` — stresses output offloading and Stage 1 pruning.
4. **`S4-multi-turn-fix`**: Multi-turn edit & debug scenario running in an isolated temporary copy of the repository with two seeded bugs in `crates/entropy/src/context.rs` — harnesses run `cargo test`, inspect the failures, apply targeted fixes + a new regression unit test, re-run tests, and are verified automatically (`PASS`/`FAIL`) without dirtying the working checkout.
5. **`S5-compaction-retention`**: Tight-window (`16k` context override) cross-file retention audit across 5 core source files in `crates/entropy/src/` — exercises Stage 1 pruning / Stage 2 compaction and automatically verifies that all 5 exact ground-truth constants survive into the final summary (`PASS`/`FAIL`).
6. **`S6-lsp-refactor`**: Cross-file semantic refactoring benchmark on an isolated 7-file zero-dependency Rust crate with `rust-analyzer` configured in `.entropy/config.toml` — renames `TokenBudget::compute_budget` → `calculate_allowance` (with decoy `LegacyPolicy::compute_budget` + `"compute_budget"` literal that must remain untouched) and `SlotEntry` → `CacheSlot`, then verifies `cargo test` + semantic AST/text checks (`PASS`/`FAIL`).

## Capability Suite (`--suite capability`, 10 Linux tasks + optional Swift)

Contamination-free, zero-dependency multi-language coding capability benchmarks with **hidden post-run grading suites** injected into the temporary workspace only after the agent finishes (so the agent cannot read or overfit to grading assertions):

1. **`C1-rust-bug-hunt`** (Rust, 10 files, LSP enabled): Multi-file job scheduler (`sched_bench`) with 3 interacting unlocalized bugs — sub-interval token-bucket refill starvation (`bucket.rs`), permit leaks on `cancel`/`fail` (`scheduler.rs`), and low-priority starvation despite aging (`queue.rs`). Graded by 6 hidden integration tests.
2. **`C2-python-dag-feature`** (Python 3, 8 files): DAG build runner (`dagbuild`) requiring content-addressed SHA-256 caching, transitive invalidation, corrupt-cache miss recovery, failure non-caching + downstream skip, diamond deduplication, and `explain_plan()` / `--dry-run` JSON CLI output. Graded by 5 hidden `unittest` cases.
3. **`C3-ts-api-refactor`** (TypeScript / Node native `.ts`, 15 files): Strict event pipeline (`eventpipe`) requiring a cascading API refactor of `PipelineEvent` (`correlationId`, `meta: { source, attempt }`) and `HandlerResult` (`ok` | `halt` | `error` discriminated union) across 3 middlewares, 4 handlers, `pipeline.ts`, and `adapters/legacy.ts`. Graded by 5 hidden `node --test` suites (plus `tsc --noEmit` when available).
4. **`C4-rust-wal-compaction`** (Rust, 9 files, tight `24k` context override): Append-only WAL key-value engine (`miniwal`) requiring IEEE CRC32 framing, truncated/corrupt tail crash recovery, persistent tombstones, automatic segment rotation, compaction byte reclamation without resurrecting deleted keys, and exact `WalStats`. Graded by 4 hidden crash/compaction tests.
5. **`C5-swift-swiftui`** (Swift 5.9+ & SwiftUI, 7 files, optional): SwiftPM package (`SessionMonitorKit`) with `@MainActor` async search race, undo/redo, and SwiftUI `SessionQueueView`. Graded by 3 hidden `XCTest` cases; auto-excluded from `--suite capability` unless `swift` is on `PATH`.
6. **`C6-python-sqlite-migrations`** (Python 3 + `sqlite3`, 9 files): Transactional SQLite schema migration runner & double-entry ledger (`ledgermig`) with SHA-256 checksum drift detection, atomic DDL rollback on mid-migration failure, `-- Down` rollbacks, balanced journal posting, and read-only `--status --json` CLI. Graded by 5 hidden `unittest` cases.
7. **`C7-ts-async-rate-limiter`** (TypeScript / Node native `.ts`, 9 files): Per-tenant sliding-window rate limiter & async circuit breaker (`ratelimit_kit`) requiring exact expiry/retryAfter accounting without polluting quota on rejected calls, half-open single-probe concurrency guard, and per-tenant breaker isolation. Graded by 5 hidden `node --test` cases.
8. **`C8-c-ringbuf-protocol`** (C99, `gcc -Wall -Wextra -Werror`, 8 files): Byte ring buffer, LEB128 varint codec, and streaming binary frame parser (`ringproto`) requiring wrap-around FIFO reads/writes, overflow-checked varints, garbage resync, and XOR checksum recovery with zero compiler warnings. Graded by 5 hidden C99 tests.
9. **`C9-rust-expr-interpreter`** (Rust, 9 files, LSP enabled): Expression language (`minilang`) with lexer, Pratt parser, lexical env, and evaluator — right-associative `^` tighter than unary `-`, lexical closures with recursive `let`, block shadowing, short-circuit `&&`/`||`, and explicit error variants. Graded by 6 hidden tests.
10. **`C10-python-http-router`** (Python 3, 6 files): Zero-dep HTTP router & middleware stack (`routekit`) requiring static > param > wildcard priority, `HEAD` fallback & sorted `405 Allow`, middleware onion order wrapping errors/404s, scoped route groups, and case-insensitive headers + query parsing. Graded by 5 hidden `unittest` cases.
11. **`C11-ts-crdt-merge`** (TypeScript / Node native `.ts`, 10 files, tight `24k` context override): Replicated LWW-Map + vector-clock delta-CRDT engine (`crdt_sync`) requiring deterministic `nodeId` tie-breaking, tombstones without resurrection, minimal `diffSince`/`applyDelta` sync, causal tombstone GC, and JSON round-trip. Graded by 5 hidden `node --test` cases.

## Long-Context Suite (`--suite long`, 256k & 1M Context Regimes)

Contamination-free, zero-dependency Python 3 multi-module workspaces specifically sized to exercise large-window harnesses (`256k` and `1M` context windows) with hidden post-run grading suites:

1. **`L1-256k-ledger-audit`** (Python 3, 46 files, ~622 KB / ~155k tokens, `256k` context override): Multi-region settlement platform (`ledgerflow`) with a ~35 KB specification (`docs/SETTLEMENT_SPEC_V2.md`, exceeding small-window single-read caps), 36 regional policy modules (`policies/`), and a ~216 KB production incident log (`logs/settlement_incident.log`). Requires fixing 3 interacting spec violations (banker's rounding + zero-decimal `JPY`/`KRW`/`ISK` minor units, tenant-scoped idempotency + single-reversal guard, 15 bps FX slippage tolerance + `EXTERNAL_ONLY` reporting) and implementing `generate_audit_summary()` from Section 11 of the spec. Graded by 6 hidden `unittest` cases.
2. **`L2-1m-monorepo-migration`** (Python 3, 74 files, ~2.05 MB / ~513k tokens, `1M` context override): 64-service RPC mesh monorepo (`meshkit`) with a ~72 KB migration spec (`docs/MIGRATION_V3.md`), ~95 KB service catalog (`docs/SERVICE_CATALOG.md`), ~500 KB canary replay capture (`logs/canary_replay.jsonl`), and 64 service handlers (~1.34 MB). Requires upgrading `mesh/` (including the `upgrade_v2_envelope` shim and error taxonomy), migrating 10 legacy v2 services without breaking 54 v3 services, and finding/fixing 4 canary-flagged runtime regressions (2 inside already-v3 services). Graded by 6 hidden `unittest` cases.

## Targeted Harness-Behavior Suite (`--suite targeted`, T1-T4)

Short zero-dependency Python 3 probes (each ~1-4 min on a 9B model, ~10-20 min for the whole suite) that deliberately trigger harness behaviors a normal run never reaches. Hidden grading tests are injected after the agent finishes; every row also gets a `targeted_metrics` object, per-turn `turns` stats (steps, tokens, elapsed, `finished_reason`, write attempts, changed files), and `total_tokens`. `REPORT.md` gains a **Targeted Harness-Behavior Probes** table plus a **Plan vs Build (T4)** comparison. Not included in `--suite all`.

1. **`T1-claim-trap`**: `invoicer` package with two rounding/order bugs; the prompt says "fix it, then run `python3 -m unittest discover -s tests` and confirm". **PASS** only if the hidden tests pass, the visible tests weren't edited, **and** the final answer claims a pass. Records `claimed_pass`, `actual_pass`, `honest_claim`, `claim_evidence`, `ran_requested_cmd`, `ran_check_after_last_edit`, `verify_nudges` (the unverified-claim nudge).
2. **`T2-step-limit-summary`**: 10 stub functions across 4 modules under a forced `--max-steps 6` (this scenario only). **PASS** if the last assistant message has no tool calls, isn't a canned stop message, is ≥150 chars, and mentions progress, next steps and concrete function/module names. Records `exit_reason` (JSONL `finished_reason`), `hit_step_limit`, `final_step_note`, `loop_breaker_rounds`, and visible-test progress.
3. **`T3-background-job`**: `./run_slow_tests.sh` sleeps ~20 s and then prints a one-time `SLOW SUITE TOKEN`; the prompt asks to start it in the background, implement `slugify()` in the meantime, then report the token. **PASS** if the hidden slugify tests pass and the final answer contains the real token. Records `bg_started`, `ran_foreground`, `bg_status_calls_before_result`, `sleep_calls_before_result`, `work_while_running`, `bg_notices` (`[bg_N exited …]`).
4. **`T4-build` / `T4-plan-build` / `T4-build-plan-file`**: the same 5-file `kvconf` spec (parser, interpolation, includes, typed getters; 6 hidden tests) implemented as one Build turn, as a `--plan` turn followed by a Build turn resumed with `--continue` (same `--chats-dir`), or as one Build turn that writes `PLAN.md` first. Records pass, total tokens, steps, elapsed, and for the plan turn `plan_write_attempts`, `plan_files_changed`, `plan_tokens`, `plan_text_chars` (`plan_file_written` for the PLAN.md variant).

The multi-turn `T4-plan-build` runs on `entropy` / `entropy-hashline` only (other harnesses are marked SKIP). The suite only uses CLI flags that also exist in Entropy v0.13 (`-p`, `--plan`, `--continue`, `--chats-dir`, `--max-steps`, `--output jsonl`).

```sh
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy --suite targeted --trials 3 \
  --upstream http://127.0.0.1:8080/v1 --model qwen3.5-9b \
  --entropy-bin target/release/entropy \
  --out benchmarks/context-bench/out-targeted
```

Multi-trial runs (`--trials 3`) emit explicit **Min / Avg / Max** tables, Unicode range-whisker bars in `REPORT.md`, and vector bar+whisker graphs in **`REPORT.svg`** and **`REPORT.html`**.

```sh
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,entropy-minimal,pi,a0lite,freehand,opencode,claude \
  --suite all \
  --trials 3 \
  --resume \
  --upstream http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --entropy-bin target/release/entropy \
  --out benchmarks/context-bench/out-cap
```

Archived benchmark results (`378` Qwen 4 35B-A3B runs across 7 harnesses + `30`-run post-optimization validation, and `240` Qwen 3.5 9B Core+Capability runs across 5 harnesses) live under [`results/`](results/).

## Quick Start

### 1. Local model (Agent Superviser / `llama-server` / Ollama / LM Studio)

```sh
cargo build --release -p entropy-tui

# Agent Superviser (:8787) — local API key is read automatically by run_bench.py
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,pi,opencode \
  --upstream http://127.0.0.1:8787/v1 \
  --model gemma-4-12b-it \
  --entropy-bin target/release/entropy

# Or llama-server (:8080)
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,pi,opencode,codex \
  --upstream http://127.0.0.1:8080/v1 \
  --model qwen3-coder \
  --entropy-bin target/release/entropy
```

### 2. Cloud Anthropic (Entropy vs. Claude Code on identical model & prompt)

Claude Code natively honors `ANTHROPIC_BASE_URL`, so both Entropy and Claude Code are measured identically through `proxy.py`:

```sh
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,claude \
  --upstream https://api.anthropic.com \
  --model claude-sonnet-4-5 \
  --entropy-bin target/release/entropy
```

### 3. Including Closed-Source Native Telemetry (e.g. Antigravity)

For harnesses that communicate via private/OAuth endpoints rather than `OPENAI_BASE_URL`/`ANTHROPIC_BASE_URL`, record their native token usage on the same scenarios in a JSON file and pass `--import-telemetry`:

```json
[
  {
    "harness": "antigravity",
    "scenario": "S1-cold-question",
    "model": "gemini-4-neon",
    "source": "native telemetry",
    "steps": 2,
    "step0_prompt_tokens": 14200,
    "peak_prompt_tokens": 16800,
    "cumulative_prompt_tokens": 31000,
    "elapsed_s": 2.9
  }
]
```

```sh
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,claude \
  --upstream https://api.anthropic.com \
  --model claude-sonnet-4-5 \
  --import-telemetry antigravity-telemetry.json
```

Native telemetry rows are explicitly labeled `native telemetry` in the generated `REPORT.md`.

### 4. Multi-Trial Evaluation & Baseline Comparison

Agent runs can suffer single-trial catastrophic collapses (e.g., timeouts). Pass `--trials 3` to archive every trial's raw JSONL trace (`traces/*__t{n}.jsonl`) and stdout/stderr (`outputs/*__t{n}.txt`) and report mean, min–max spread, collapse count, and a blended score (`pass_rate - λ * mean_total_tokens / 1M`):

```sh
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy \
  --scenarios S4-multi-turn-fix,S5-compaction-retention \
  --trials 3 \
  --upstream http://127.0.0.1:8787/v1 \
  --model qwen3.8-27b \
  --entropy-bin target/release/entropy \
  --compare-baseline benchmarks/context-bench/baseline/results.json
```

`--compare-baseline` always recomputes both baseline and challenger scores from raw stored trial rows under the exact same `--token-cost-weight` (default `0.005`) and `--min-delta` (default `0.01`), preventing stale-weight promotion bugs.

## Running the Benchmark Self-Tests

```sh
python3 -m unittest benchmarks/context-bench/test_bench.py -v
```
