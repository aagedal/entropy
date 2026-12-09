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

## Capability Suite (`--suite capability`, `C1`–`C5`)

Contamination-free, zero-dependency multi-language coding capability benchmarks with **hidden post-run grading suites** injected into the temporary workspace only after the agent finishes (so the agent cannot read or overfit to grading assertions):

1. **`C1-rust-bug-hunt`** (Rust, 10 files, LSP enabled): Multi-file job scheduler (`sched_bench`) with 3 interacting unlocalized bugs — sub-interval token-bucket refill starvation (`bucket.rs`), permit leaks on `cancel`/`fail` (`scheduler.rs`), and low-priority starvation despite aging (`queue.rs`). Graded by 6 hidden integration tests.
2. **`C2-python-dag-feature`** (Python 3, 8 files): DAG build runner (`dagbuild`) requiring content-addressed SHA-256 caching, transitive invalidation, corrupt-cache miss recovery, failure non-caching + downstream skip, diamond deduplication, and `explain_plan()` / `--dry-run` JSON CLI output. Graded by 5 hidden `unittest` cases.
3. **`C3-ts-api-refactor`** (TypeScript / Node native `.ts`, 15 files): Strict event pipeline (`eventpipe`) requiring a cascading API refactor of `PipelineEvent` (`correlationId`, `meta: { source, attempt }`) and `HandlerResult` (`ok` | `halt` | `error` discriminated union) across 3 middlewares, 4 handlers, `pipeline.ts`, and `adapters/legacy.ts`. Graded by 5 hidden `node --test` suites (plus `tsc --noEmit` when available).
4. **`C4-rust-wal-compaction`** (Rust, 9 files, tight `24k` context override): Append-only WAL key-value engine (`miniwal`) requiring IEEE CRC32 framing, truncated/corrupt tail crash recovery, persistent tombstones, automatic segment rotation, compaction byte reclamation without resurrecting deleted keys, and exact `StoreStats`. Graded by 4 hidden crash/compaction tests.
5. **`C5-swift-swiftui`** (Swift 5.9+ & SwiftUI, 7 files): SwiftPM package (`SessionMonitorKit`) with an `@MainActor` async out-of-order search race bug, undo/redo stack & selection-restore bugs, pinned/archived filtering, `archiveCompleted()`, and SwiftUI `SessionQueueView` (`#if canImport(SwiftUI)`). Graded by 3 hidden `XCTest` cases; automatically skipped on hosts without the `swift` toolchain (and auto-excluded from `--suite capability` unless `swift` is on `PATH`).

```sh
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,pi,omp,opencode,codex,claude \
  --suite capability \
  --upstream http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --entropy-bin target/release/entropy \
  --out benchmarks/context-bench/out-cap
```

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
