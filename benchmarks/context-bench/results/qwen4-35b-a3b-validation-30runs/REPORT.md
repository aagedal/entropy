# Coding Agent Harness Context-Use Benchmark

Measured via transparent HTTP/SSE recording proxy (`benchmarks/context-bench/proxy.py`) using real server-reported `prompt_tokens`, `cached_tokens`, and exact request tool-schema sizes.

## C2-python-dag-feature: Multi-file feature build from spec (Python DAG cache + dry-run, hidden grading)
> **Prompt:** This Python package (`dagbuild`) is a zero-dependency build DAG runner (`python3 -m unittest`). Currently it executes tasks in topological order without caching or dry-run planning. Implement the following feature set cleanly across the package:
> 1. **Content-addressed caching** (`hasher.py` + `cache.py` + `executor.py`): Compute a deterministic SHA-256 `cache_key` for each task from its name, command/action tag, actual byte contents of every declared input file (sorted by path — NOT mtime!), sorted `(key, env_value)` pairs for `env_keys`, and the resolved `cache_key` of every upstream dependency (so changing an upstream input transitively invalidates downstream tasks).
> 2. **Safe artifact cache storage & restoration** (`cache.py` + `executor.py`): Store declared output files in `CacheStore` keyed by `cache_key`, and restore them on cache hit without running the task's `fn`. If a cache entry is missing, corrupt JSON, or missing any declared artifact file, treat it as a cache miss and re-run safely (never crash). Failed tasks (raising an exception or returning False) must NEVER be cached, and any downstream dependents of a failed task must be skipped (recorded in `RunReport.skipped`) rather than executed.
> 3. **Diamond DAG deduplication**: In a diamond (`A -> B`, `A -> C`, `B,C -> D`), `A` must execute (or restore) at most once per run.
> 4. **Cycle detection** (`graph.py`): Raise `CycleError` with a clear message naming the cycle.
> 5. **Dry-run explain planner & CLI** (`planner.py` + `cli.py`): Implement `explain_plan(...)` and `--dry-run` in `cli.py` returning a deterministic list of dicts (JSON in CLI stdout) in execution order, each with `task`, `action` (`"hit"` or `"run"`), `cache_key`, and `reason` (`"cached"`, `"uncached"`, `"input_changed"`, or `"dep_changed"`), WITHOUT running any task or mutating cache/output files.
>
> Add unit tests in `tests/test_smoke.py`, ensure `python3 -m unittest -v` passes, and summarize.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 14 | 858 | 1 / 0.3 KB | 28,148 | 247,104 | 97.6% | PASS | 171.6s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 17 | 859 | 1 / 0.3 KB | 30,270 | 307,842 | 96.0% | PASS | 176.3s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 8 | 859 | 1 / 0.3 KB | 14,208 | 65,649 | 94.1% | PASS | 81.2s |
| **entropy** | `qwen4-35b-a3b` | proxy | 15 | 1,685 | 7 / 3.2 KB | 18,257 | 196,389 | 96.7% | PASS | 95.5s |
| **entropy** | `qwen4-35b-a3b` | proxy | 14 | 1,685 | 7 / 3.2 KB | 20,395 | 174,967 | 96.2% | FAIL (tests failed:     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^ \| AssertionError: Items in the second set but not the first: \| 'c' \|  \| ---------------------------------------------------------------------- \| Ran 20 tests in 0.013s \|  ) | 107.5s |
| **entropy** | `qwen4-35b-a3b` | proxy | 15 | 1,685 | 7 / 3.2 KB | 20,419 | 193,796 | 95.8% | PASS | 113.0s |

## C4-rust-wal-compaction: Long-horizon 6-invariant WAL engine under tight 24k ctx (Rust, hidden grading)
> **Prompt:** This Rust crate (`miniwal`) is a skeletal write-ahead log (WAL) key-value store. Implement and wire all six storage invariants cleanly across its modules (`cargo test`):
> 1. **CRC32 framing (`crc.rs` + `record.rs`)**: Encode each record as `[crc32: u32 LE][op: u8 (1=Put, 2=Delete)][key_len: u32 LE][val_len: u32 LE][key bytes][val bytes]`, where `crc32` is standard IEEE CRC32 (`0xEDB88320`) over `[op..end_of_val]`. `decode_next(bytes)` must distinguish `DecodeStatus::Ok(record, consumed)`, `DecodeStatus::Truncated` (partial header or payload), and `DecodeStatus::Corrupt` (invalid op or CRC mismatch).
> 2. **Crash recovery (`segment.rs` + `engine.rs`)**: On `WalEngine::open(dir, max_segment_bytes)`, replay segments in ascending segment ID order (`000001.wal`, `000002.wal`, ...). If a segment ends with a truncated or corrupt tail frame, recover all valid prefix records and truncate that segment file to the last valid byte offset so future appends stay valid.
> 3. **Persistent tombstones (`engine.rs` + `index.rs`)**: `delete(key)` writes a Delete record (op=2, empty val), removes the key from live reads, persists across reopen, and NEVER resurrects older `put` values from earlier segments.
> 4. **Automatic segment rotation (`engine.rs`)**: When appending a record to the active segment would exceed `max_segment_bytes` (and the active segment is non-empty), rotate to `active_id + 1` before writing.
> 5. **Compaction (`compactor.rs` + `engine.rs`)**: `WalEngine::compact()` rewrites all closed (non-active) segments (or all segments if `include_active` is handled safely, keeping reads identical) so overwritten values and obsolete tombstones are dropped and disk bytes are reclaimed without losing any live key or resurrecting any deleted key (including keys deleted in the active segment!).
> 6. **Accurate stats (`stats.rs` + `engine.rs`)**: `engine.stats()` must accurately report `live_keys`, `dead_records`, `segment_count`, and `total_bytes` (and `compact()` returns `reclaimed_bytes`).
>
> Ensure `cargo test` passes and summarize your implementation.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 19 | 912 | 1 / 0.3 KB | 17,961 | 224,462 | 81.4% | PASS | 203.2s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 13 | 914 | 1 / 0.3 KB | 15,030 | 112,298 | 84.9% | PASS | 99.5s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 21 | 914 | 1 / 0.3 KB | 17,960 | 218,181 | 88.1% | PASS | 194.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 18 | 1,740 | 7 / 3.2 KB | 15,612 | 187,051 | 90.8% | PASS | 85.5s |
| **entropy** | `qwen4-35b-a3b` | proxy | 25 | 1,741 | 7 / 3.2 KB | 16,956 | 296,850 | 82.1% | PASS | 137.9s |
| **entropy** | `qwen4-35b-a3b` | proxy | 21 | 1,742 | 7 / 3.2 KB | 15,624 | 235,217 | 92.2% | PASS | 90.6s |

## C8-c-ringbuf-protocol: C99 ring buffer & binary varint framing protocol (gcc -Werror, hidden grading)
> **Prompt:** This C99 library (`ringproto`, built and tested via `make test` with `gcc -std=c99 -Wall -Wextra -Werror`) implements a byte ring buffer, unsigned LEB128 varint codec, and streaming binary frame parser. Implement and fix all four invariants cleanly across the C sources:
> 1. **Wrap-around ring buffer (`src/ringbuf.c`)**: Fix `rb_write`, `rb_read`, `rb_peek`, and `rb_skip` so partial and multi-wrap reads/writes across the end of the backing array preserve exact FIFO byte order, never overflow `cap`, and keep `rb_len` / `rb_free` exact.
> 2. **Unsigned LEB128 varint codec (`src/varint.c`)**: Implement `varint_encode_u32(uint32_t v, uint8_t *out, size_t out_cap)` (returning bytes written, or `0` if buffer too small) and `varint_decode_u32(const uint8_t *in, size_t in_len, uint32_t *out_val)` (returning bytes consumed `> 0`, `0` if truncated/incomplete, or `-1` on invalid/overflow > 5 bytes or 5th byte > `0x0F`).
> 3. **Binary frame encoder & streaming parser (`src/frame.c`)**: Wire format is:
>    `[magic0=0xAA][magic1=0x55][type: u8][payload_len: varint u32][payload bytes][checksum: u8]`
>    where `checksum` is the XOR of `type`, all `payload_len` varint bytes, and all `payload` bytes. Implement `frame_encode(...)` and `frame_pop(RingBuf *rb, Frame *out, FrameStats *stats)`: scan/discard leading garbage bytes until magic `0xAA 0x55` (incrementing `stats->resync_bytes`), return `FRAME_NEED_MORE` without losing valid prefix bytes if truncated, return `FRAME_BAD_CHECKSUM` (and advance past the bad magic byte `0xAA` so resync can recover a subsequent valid frame, incrementing `stats->bad_checksums`) on checksum mismatch, and return `FRAME_OK` (incrementing `stats->frames_ok`) on a valid frame (reject payloads `> FRAME_MAX_PAYLOAD` as `FRAME_TOO_LARGE` and advance past `0xAA`).
> 4. **Zero compiler warnings & stable public headers**: Keep the public types and struct layouts in `include/*.h` unchanged (do not add or rename fields on `RingBuf`, `Frame`, or `FrameStats`), and ensure the library builds cleanly under `gcc -std=c99 -Wall -Wextra -Werror`.
>
> Run `make test` to verify all tests pass, then summarize your changes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 21 | 982 | 1 / 0.3 KB | 38,175 | 482,978 | 98.3% | PASS | 238.8s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 20 | 983 | 1 / 0.3 KB | 48,850 | 667,020 | 95.5% | PASS | 347.2s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 23 | 983 | 1 / 0.3 KB | 36,120 | 544,505 | 98.8% | PASS | 233.7s |
| **entropy** | `qwen4-35b-a3b` | proxy | 30 | 1,808 | 7 / 3.2 KB | 28,246 | 549,360 | 97.9% | PASS | 165.1s |
| **entropy** | `qwen4-35b-a3b` | proxy | 22 | 1,809 | 7 / 3.2 KB | 54,597 | 822,150 | 98.8% | PASS | 381.4s |
| **entropy** | `qwen4-35b-a3b` | proxy | 22 | 1,809 | 7 / 3.2 KB | 46,235 | 678,961 | 95.7% | PASS | 287.2s |

## C9-rust-expr-interpreter: Multi-file Pratt parser & lexical-closure interpreter (Rust + LSP, hidden grading)
> **Prompt:** This Rust crate (`minilang`, run via `cargo test`) is a small expression language with a lexer, Pratt parser, AST, and tree-walk evaluator across 7 modules. Several bugs and unimplemented features exist across the pipeline. Fix and implement all five invariants cleanly:
> 1. **Operator precedence & associativity (`src/parser.rs`)**:
>    - Power `^` must be **right-associative** (`2 ^ 3 ^ 2 == 512`, NOT `64`) and bind tighter than      unary `-` (`-2 ^ 2 == -4`, while `(-2) ^ 2 == 4`).
>    - Precedence from lowest to highest: `||`, `&&`, `==`/`!=`/`<`/`<=`/`>`/`>=`, `+`/`-`, `*`/`/`/`%`,      unary `-`/`!`, `^`, function call `f(a, b)`.
>    - Support chained calls like `make_adder(10)(5)`.
> 2. **Lexical closures & shadowing (`src/env.rs` + `src/eval.rs`)**:
>    - Functions (`fn(x, y) { ... }`) MUST capture their defining lexical environment (`Value::Closure`),      NOT evaluate under dynamic caller scope! Calling a closure returned from an inner scope must see      the captured bindings even if the caller defines same-named variables.
>    - `let x = expr;` inside a block shadows outer `x` without mutating the outer scope.
>    - Support recursive `let f = fn(n) { ... f(n - 1) ... };` cleanly (bind `f` in the closure's captured      environment when binding a `fn` literal with `let`).
> 3. **Short-circuit boolean operators (`src/eval.rs`)**:
>    - `false && (1 / 0 == 0)` MUST return `Value::Bool(false)` without evaluating the RHS.
>    - `true || (1 / 0 == 0)` MUST return `Value::Bool(true)` without evaluating the RHS.
> 4. **Explicit error variants (`src/error.rs` + `src/eval.rs`)**:
>    - Division or modulo by zero returns `EvalError::DivisionByZero`.
>    - Undefined identifier returns `EvalError::UndefinedVar(name)`.
>    - Wrong argument count returns `EvalError::ArityMismatch { expected, got }`.
>    - Type mismatch (e.g. `1 + true`, `!5`, calling non-function) returns `EvalError::TypeError(...)`.
> 5. **Control flow (`src/parser.rs` + `src/eval.rs`)**:
>    - `if cond { a } else { b }` evaluates `a` or `b` and requires `cond` to be `Value::Bool`.
>    - Block `{ stmt1; stmt2; tail_expr }` returns the value of its trailing expression (or `Value::Unit` if empty).
>
> Run `cargo test` to verify all tests pass, then summarize your fixes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 14 | 1,045 | 1 / 0.3 KB | 43,758 | 406,310 | 96.1% | PASS | 245.0s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 17 | 1,046 | 1 / 0.3 KB | 33,807 | 389,761 | 94.0% | PASS | 195.9s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 11 | 1,046 | 1 / 0.3 KB | 35,939 | 261,649 | 96.7% | PASS | 215.8s |
| **entropy** | `qwen4-35b-a3b` | proxy | 19 | 2,088 | 8 / 3.9 KB | 31,842 | 385,758 | 96.6% | PASS | 178.2s |
| **entropy** | `qwen4-35b-a3b` | proxy | 16 | 2,090 | 8 / 3.9 KB | 24,582 | 269,800 | 95.4% | PASS | 125.7s |
| **entropy** | `qwen4-35b-a3b` | proxy | 17 | 2,091 | 8 / 3.9 KB | 42,056 | 438,418 | 95.8% | PASS | 255.3s |

## C11-ts-crdt-merge: Tight-24k-ctx LWW-Map & vector-clock delta-CRDT engine (TypeScript, hidden grading)
> **Prompt:** This TypeScript package (`crdt_sync`, run via `node --test`, tested under a tight 24k context window) implements a replicated Last-Write-Wins (LWW) key-value map with vector clocks, delta-state sync, and causal tombstone garbage collection across 7 modules. Implement and fix all five invariants cleanly:
> 1. **Hybrid/Logical Timestamp Ordering (`src/clock.ts`)**: `compareStamp(a, b)` orders `{ ts, nodeId }` by numeric `ts` ascending, breaking ties deterministically by lexicographical `nodeId` (`a.nodeId < b.nodeId ? -1 : 1`). `VectorClock` tracks `{ [nodeId]: seq }` with `increment(nodeId)`, `merge(other)` (pointwise max), `dominates(other)`, and `snapshot()`.
> 2. **LWW-Map CRDT semantics (`src/lww_map.ts`)**: `set(key, value)` and `delete(key)` advance this replica's logical clock (`ts = max(localTs, maxSeenTs) + 1`), increment this replica's entry in the vector clock, and store an entry `{ key, value, deleted, stamp: { ts, nodeId }, originSeq }` (tombstone when `deleted: true`). `merge(other)` MUST be **commutative, associative, and idempotent**: for every key, keep the entry with the higher `compareStamp` (if equal stamp, keep existing; NEVER resurrect a key whose tombstone has a higher stamp!), and merge vector clocks + update `localTs = max(localTs, maxEntryTs)`.
> 3. **Delta-state synchronization (`src/sync.ts` + `src/lww_map.ts`)**: `diffSince(remoteClock)` returns a `DeltaPayload` containing ONLY entries whose `originSeq > (remoteClock[entry.stamp.nodeId] ?? 0)` (plus the sender's current vector clock), and `applyDelta(delta)` merges those entries and vector clock so partial network sync converges identically to full-state `merge()` while transmitting minimal entries.
> 4. **Causal tombstone GC (`src/gc.ts` + `src/lww_map.ts`)**: `compactTombstones(stableClock)` permanently removes `deleted: true` entries ONLY when `entry.originSeq <= (stableClock[entry.stamp.nodeId] ?? 0)` (never drop tombstones that some replica has not yet observed, and never drop live entries!), returning the count of tombstones removed.
> 5. **JSON Serialization Round-Trip (`src/codec.ts`)**: `serializeReplica(map)` and `deserializeReplica(json, nodeId)` preserve all live keys, tombstones, stamps, `originSeq`, and vector clock faithfully.
>
> Ensure `node --test` passes and summarize your implementation.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 972 | 1 / 0.3 KB | 12,041 | 73,735 | 94.0% | PASS | 61.8s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 21 | 972 | 1 / 0.3 KB | 16,728 | 250,905 | 83.1% | PASS | 167.1s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 14 | 973 | 1 / 0.3 KB | 15,730 | 131,099 | 91.4% | PASS | 106.9s |
| **entropy** | `qwen4-35b-a3b` | proxy | 14 | 1,797 | 7 / 3.2 KB | 10,883 | 101,809 | 94.4% | FAIL (hidden/smoke tests failed:       at startSubtestAfterBootstrap (node:internal/test_runner/harness:387:17) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 1, \|     expected: 0, \|     operator: 'strictEqual', \|     diff: ') | 45.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 19 | 1,798 | 7 / 3.2 KB | 15,781 | 186,160 | 91.5% | PASS | 91.8s |
| **entropy** | `qwen4-35b-a3b` | proxy | 16 | 1,798 | 7 / 3.2 KB | 15,029 | 157,918 | 95.0% | PASS | 63.6s |

## Multi-Trial Summary (Min / Avg / Max & Blended Score)

Blended score = `pass_rate - 0.005 * (mean_total_tokens / 1M)`, always recomputed from raw trial metrics. Vector range charts: [`REPORT.svg`](REPORT.svg) · [`REPORT.html`](REPORT.html).

| Scenario | Harness | Model | Pass | Collapses | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Peak Prompt Tok (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C11-ts-crdt-merge | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 83.1% / **89.5%** / 94.0% | 61.8s / **111.9s** / 167.1s | 12,041 / **14,833** / 16,728 | 73,735 / **151,913** / 250,905 | 0.9992 |
| C11-ts-crdt-merge | **entropy** | `qwen4-35b-a3b` | 2/3 (67%) | 0 | 91.5% / **93.6%** / 95.0% | 45.0s / **66.8s** / 91.8s | 10,883 / **13,898** / 15,781 | 101,809 / **148,629** / 186,160 | 0.6659 |
| C2-python-dag-feature | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 94.1% / **95.9%** / 97.6% | 81.2s / **143.1s** / 176.3s | 14,208 / **24,209** / 30,270 | 65,649 / **206,865** / 307,842 | 0.9989 |
| C2-python-dag-feature | **entropy** | `qwen4-35b-a3b` | 2/3 (67%) | 0 | 95.8% / **96.2%** / 96.7% | 95.5s / **105.3s** / 113.0s | 18,257 / **19,690** / 20,419 | 174,967 / **188,384** / 196,389 | 0.6657 |
| C4-rust-wal-compaction | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 81.4% / **84.8%** / 88.1% | 99.5s / **165.6s** / 203.2s | 15,030 / **16,984** / 17,961 | 112,298 / **184,980** / 224,462 | 0.9990 |
| C4-rust-wal-compaction | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 82.1% / **88.4%** / 92.2% | 85.5s / **104.7s** / 137.9s | 15,612 / **16,064** / 16,956 | 187,051 / **239,706** / 296,850 | 0.9987 |
| C8-c-ringbuf-protocol | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 95.5% / **97.5%** / 98.8% | 233.7s / **273.2s** / 347.2s | 36,120 / **41,048** / 48,850 | 482,978 / **564,834** / 667,020 | 0.9970 |
| C8-c-ringbuf-protocol | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 95.7% / **97.5%** / 98.8% | 165.1s / **277.9s** / 381.4s | 28,246 / **43,026** / 54,597 | 549,360 / **683,490** / 822,150 | 0.9964 |
| C9-rust-expr-interpreter | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 95.4% / **95.9%** / 96.6% | 125.7s / **186.4s** / 255.3s | 24,582 / **32,827** / 42,056 | 269,800 / **364,659** / 438,418 | 0.9981 |
| C9-rust-expr-interpreter | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | 0 | 94.0% / **95.6%** / 96.7% | 195.9s / **218.9s** / 245.0s | 33,807 / **37,835** / 43,758 | 261,649 / **352,573** / 406,310 | 0.9981 |

### Overall Harness Rollup (Min / Avg / Max Across All Runs)

| Harness | Model | Pass | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | 15/15 (100.0%) | 81.4% / **92.7%** / 98.8% | 61.8s / **182.5s** / 347.2s | 65,649 / **292,233** / 667,020 | 0.9984 |
| **entropy** | `qwen4-35b-a3b` | 13/15 (86.7%) | 82.1% / **94.3%** / 98.8% | 45.0s / **148.2s** / 381.4s | 101,809 / **324,974** / 822,150 | 0.8649 |

## Visual Range Charts (Avg Bar + Thin Min–Max Whisker)

Legend: `█` = average (mean), `├────┼────┤` = thin line spanning `min` to `max` (`┼` = average).

### Overall Across Scenarios
```text
Cache Hit %:
  entropy-minimal  [███████████████████████████├═══┼─┤]  min 81.4% | avg 92.7% | max 98.8%
  entropy          [███████████████████████████├═══┼─┤]  min 82.1% | avg 94.3% | max 98.8%

Elapsed Time (s):
  entropy-minimal  [█████├══════════┼─────────────┤   ]  min 61.8s | avg 182.5s | max 347.2s
  entropy          [████├════════┼───────────────────┤]  min 45.0s | avg 148.2s | max 381.4s

Cumulative Prompt Tokens:
  entropy-minimal  [███├════════┼──────────────┤      ]  min 65.6k | avg 292.2k | max 667.0k
  entropy          [████├════════┼───────────────────┤]  min 101.8k | avg 325.0k | max 822.1k

```

### Per-Scenario Min / Avg / Max Breakdown
```text
[C2-python-dag-feature]
  entropy         (2/3)  time [███████████├═┼        ] 95.5/105.3/113.0s  cache 95.8%/96.2%/96.7%  tok 175.0k/188.4k/196.4k
  entropy-minimal (3/3)  time [██████████├══════┼───┤] 81.2/143.1/176.3s  cache 94.1%/95.9%/97.6%  tok 65.6k/206.9k/307.8k

[C4-rust-wal-compaction]
  entropy         (3/3)  time [█████████├═┼──┤       ] 85.5/104.7/137.9s  cache 82.1%/88.4%/92.2%  tok 187.1k/239.7k/296.9k
  entropy-minimal (3/3)  time [██████████├══════┼───┤] 99.5/165.6/203.2s  cache 81.4%/84.8%/88.1%  tok 112.3k/185.0k/224.5k

[C8-c-ringbuf-protocol]
  entropy         (3/3)  time [█████████├═════┼─────┤] 165.1/277.9/381.4s  cache 95.7%/97.5%/98.8%  tok 549.4k/683.5k/822.1k
  entropy-minimal (3/3)  time [█████████████├═┼───┤  ] 233.7/273.2/347.2s  cache 95.5%/97.5%/98.8%  tok 483.0k/564.8k/667.0k

[C9-rust-expr-interpreter]
  entropy         (3/3)  time [██████████├════┼─────┤] 125.7/186.4/255.3s  cache 95.4%/95.9%/96.6%  tok 269.8k/364.7k/438.4k
  entropy-minimal (3/3)  time [████████████████├═┼─┤ ] 195.9/218.9/245.0s  cache 94.0%/95.6%/96.7%  tok 261.6k/352.6k/406.3k

[C11-ts-crdt-merge]
  entropy         (2/3)  time [██████├═┼───┤         ] 45.0/66.8/91.8s  cache 91.5%/93.6%/95.0%  tok 101.8k/148.6k/186.2k
  entropy-minimal (3/3)  time [████████├═════┼──────┤] 61.8/111.9/167.1s  cache 83.1%/89.5%/94.0%  tok 73.7k/151.9k/250.9k

```

## Baseline Comparison (Recomputed Under Identical Weights)

- **Formula:** `pass_rate - 0.005 * (mean_total_tokens / 1M)` (promotion margin: `±0.0100`)
- **Baseline:** pass `25/30` (83.3%), mean tokens `288,380`, blended `0.8319`
- **Challenger:** pass `28/30` (93.3%), mean tokens `330,042`, blended `0.9317`
- **Delta:** `+0.0998` → **PROMOTE**
