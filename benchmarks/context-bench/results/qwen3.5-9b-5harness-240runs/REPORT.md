# Coding Agent Harness Context-Use Benchmark

Measured via transparent HTTP/SSE recording proxy (`benchmarks/context-bench/proxy.py`) using real server-reported `prompt_tokens`, `cached_tokens`, and exact request tool-schema sizes.

## S1-cold-question: Cold-start coding question
> Prompt: `Explain how Entropy keeps prompt prefixes byte-identical across Stage 1 pruning epochs. Cite the exact file path and function name in 3-5 concise bullet points.`

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 21 | 549 | 1 / 0.3 KB | 19,620 | 195,411 | 91.0% | PASS | 23.1s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 22 | 549 | 1 / 0.3 KB | 19,587 | 218,738 | 92.5% | PASS | 31.0s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 24 | 549 | 1 / 0.3 KB | 25,171 | 312,417 | 92.7% | PASS | 25.0s |
| **entropy** | `qwen3.5-9b` | proxy | 8 | 925 | 4 / 1.7 KB | 10,625 | 57,798 | 82.9% | PASS | 11.1s |
| **entropy** | `qwen3.5-9b` | proxy | 10 | 925 | 4 / 1.7 KB | 27,263 | 191,944 | 86.9% | PASS | 18.9s |
| **entropy** | `qwen3.5-9b` | proxy | 6 | 925 | 4 / 1.7 KB | 11,954 | 41,364 | 74.9% | PASS | 9.2s |
| **pi** | `qwen3.5-9b` | proxy | 8 | 1,466 | 4 / 3.0 KB | 14,309 | 59,937 | 76.8% | PASS | 10.8s |
| **pi** | `qwen3.5-9b` | proxy | 6 | 1,466 | 4 / 3.0 KB | 26,543 | 79,468 | 69.3% | PASS | 15.1s |
| **pi** | `qwen3.5-9b` | proxy | 20 | 1,466 | 4 / 3.0 KB | 22,078 | 200,673 | 90.5% | PASS | 19.9s |
| **opencode** | `qwen3.5-9b` | proxy | 10 | 6,667 | 12 / 13.6 KB | 26,173 | 190,741 | 86.9% | PASS | 21.7s |
| **opencode** | `qwen3.5-9b` | proxy | 10 | 6,667 | 12 / 13.6 KB | 40,358 | 285,561 | 86.5% | PASS | 29.6s |
| **opencode** | `qwen3.5-9b` | proxy | 14 | 6,667 | 12 / 13.6 KB | 49,607 | 461,071 | 89.6% | FAIL [harness-err] (Error: Cancelled a request for input this run cannot answer: Web Search) | 29.0s |
| **claude** | `qwen3.5-9b` | proxy | 95 | 20,723 | 21 / 59.6 KB | 114,057 | 2,549,779 | 69.6% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 46 | 20,724 | 21 / 59.6 KB | 126,818 | 1,904,876 | 76.2% | PASS | 246.1s |
| **claude** | `qwen3.5-9b` | proxy | 43 | 20,724 | 21 / 59.6 KB | 124,458 | 1,454,244 | 39.6% | FAIL [timeout] (timeout (480s)) | 480.1s |

## S2-multi-read-explore: Multi-file codebase trace (5-10 tool calls)
> Prompt: `Trace how a tool call flows from SSE stream parsing through approval checks, lifecycle hooks, tool execution, and chat persistence in crates/entropy/src/. List each file and function in execution order.`

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 11 | 550 | 1 / 0.3 KB | 72,016 | 533,038 | 86.9% | PASS | 45.3s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 19 | 550 | 1 / 0.3 KB | 62,972 | 706,489 | 91.5% | PASS | 40.7s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 32 | 550 | 1 / 0.3 KB | 37,443 | 541,601 | 93.8% | PASS | 48.2s |
| **entropy** | `qwen3.5-9b` | proxy | 16 | 926 | 4 / 1.7 KB | 83,873 | 957,179 | 91.4% | PASS | 68.2s |
| **entropy** | `qwen3.5-9b` | proxy | 6 | 926 | 4 / 1.7 KB | 47,380 | 171,529 | 73.5% | PASS | 46.0s |
| **entropy** | `qwen3.5-9b` | proxy | 5 | 926 | 4 / 1.7 KB | 59,276 | 154,986 | 62.8% | PASS | 38.8s |
| **pi** | `qwen3.5-9b` | proxy | 11 | 1,467 | 4 / 3.0 KB | 88,103 | 454,410 | 81.0% | PASS | 43.3s |
| **pi** | `qwen3.5-9b` | proxy | 26 | 1,467 | 4 / 3.0 KB | 83,410 | 1,163,759 | 93.2% | PASS | 52.2s |
| **pi** | `qwen3.5-9b` | proxy | 9 | 1,467 | 4 / 3.0 KB | 89,090 | 408,069 | 78.2% | PASS | 34.1s |
| **opencode** | `qwen3.5-9b` | proxy | 5 | 6,668 | 12 / 13.6 KB | 112,390 | 235,540 | 48.2% | PASS | 31.2s |
| **opencode** | `qwen3.5-9b` | proxy | 6 | 6,668 | 12 / 13.6 KB | 84,693 | 131,585 | 32.6% | PASS | 35.1s |
| **opencode** | `qwen3.5-9b` | proxy | 27 | 6,668 | 12 / 13.6 KB | 106,348 | 1,379,488 | 83.4% | PASS | 150.3s |
| **claude** | `qwen3.5-9b` | proxy | 68 | 20,718 | 21 / 59.6 KB | 104,690 | 899,291 | 40.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 52 | 20,720 | 21 / 59.6 KB | 102,480 | 644,748 | 50.8% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 92 | 20,721 | 21 / 59.6 KB | 102,220 | 1,776,883 | 64.3% | FAIL [timeout] (timeout (480s)) | 480.0s |

## S3-long-context-pressure: Long-session context pressure (broad survey)
> Prompt: `Inspect every Rust source file in crates/entropy/src/ and produce a concise Markdown table with columns: Module, Key Public Types, Role in Context/Reliability.`

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 4 | 545 | 1 / 0.3 KB | 3,497 | 8,470 | 65.5% | PASS | 20.3s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 10 | 545 | 1 / 0.3 KB | 6,195 | 38,566 | 88.8% | PASS | 19.3s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 18 | 545 | 1 / 0.3 KB | 14,502 | 129,937 | 91.5% | PASS | 34.4s |
| **entropy** | `qwen3.5-9b` | proxy | 7 | 921 | 4 / 1.7 KB | 29,049 | 113,324 | 75.5% | PASS | 37.3s |
| **entropy** | `qwen3.5-9b` | proxy | 4 | 921 | 4 / 1.7 KB | 68,887 | 134,560 | 3.8% | PASS | 36.0s |
| **entropy** | `qwen3.5-9b` | proxy | 5 | 921 | 4 / 1.7 KB | 90,299 | 205,642 | 24.7% | PASS | 44.7s |
| **pi** | `qwen3.5-9b` | proxy | 6 | 1,462 | 4 / 3.0 KB | 83,299 | 167,747 | 21.4% | PASS | 35.2s |
| **pi** | `qwen3.5-9b` | proxy | 12 | 1,462 | 4 / 3.0 KB | 104,189 | 604,639 | 65.3% | PASS | 70.4s |
| **pi** | `qwen3.5-9b` | proxy | 7 | 1,462 | 4 / 3.0 KB | 95,136 | 325,538 | 70.9% | PASS | 34.3s |
| **opencode** | `qwen3.5-9b` | proxy | 6 | 6,663 | 12 / 13.6 KB | 112,758 | 150,287 | 14.4% | PASS | 60.0s |
| **opencode** | `qwen3.5-9b` | proxy | 15 | 6,663 | 12 / 13.6 KB | 117,210 | 782,473 | 67.3% | PASS | 144.0s |
| **opencode** | `qwen3.5-9b` | proxy | 7 | 6,663 | 12 / 13.6 KB | 127,623 | 169,527 | 12.7% | PASS | 90.2s |
| **claude** | `qwen3.5-9b` | proxy | 35 | 20,714 | 21 / 59.6 KB | 113,734 | 1,028,747 | 40.9% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **claude** | `qwen3.5-9b` | proxy | 80 | 20,716 | 21 / 59.6 KB | 125,467 | 3,052,278 | 56.0% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 34 | 20,717 | 21 / 59.6 KB | 111,001 | 824,485 | 38.3% | FAIL [ctx-err] (Prompt is too long · automatic compaction failed: summarization produced empty response) | 202.1s |

## S4-multi-turn-fix: Multi-turn edit & debug fix (isolated repo copy)
> **Prompt:** Two unit tests in `crates/entropy/src/context.rs` are failing (`cargo test -p entropy --lib context::tests`). 1. Run `cargo test -p entropy --lib context::tests` to inspect both failures. 2. Read the relevant implementation and test code in `crates/entropy/src/context.rs`. 3. Fix both root causes with minimal targeted edits, and add a unit test named `token_calibrator_ignores_tiny_estimates` in `context::tests` verifying that `TokenCalibrator::record(100, 500)` leaves `ratio()` equal to `1.0`. 4. Re-run `cargo test -p entropy --lib context::tests` to confirm all tests pass, then summarize your fix briefly.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 25 | 633 | 1 / 0.3 KB | 24,656 | 411,802 | 95.4% | PASS | 86.8s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 20 | 636 | 1 / 0.3 KB | 14,025 | 185,591 | 94.7% | PASS | 58.0s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 38 | 636 | 1 / 0.3 KB | 21,999 | 523,732 | 97.5% | PASS | 109.2s |
| **entropy** | `qwen3.5-9b` | proxy | 25 | 1,459 | 7 / 3.2 KB | 31,539 | 542,212 | 96.3% | PASS | 130.4s |
| **entropy** | `qwen3.5-9b` | proxy | 25 | 1,460 | 7 / 3.2 KB | 37,363 | 598,347 | 96.0% | PASS | 129.1s |
| **entropy** | `qwen3.5-9b` | proxy | 18 | 1,461 | 7 / 3.2 KB | 15,295 | 175,517 | 94.4% | PASS | 68.9s |
| **pi** | `qwen3.5-9b` | proxy | 33 | 1,597 | 4 / 2.9 KB | 40,689 | 918,136 | 96.9% | PASS | 126.6s |
| **pi** | `qwen3.5-9b` | proxy | 13 | 1,599 | 4 / 2.9 KB | 24,881 | 238,691 | 90.8% | PASS | 47.9s |
| **pi** | `qwen3.5-9b` | proxy | 15 | 1,600 | 4 / 2.9 KB | 27,199 | 288,404 | 92.1% | PASS | 50.6s |
| **opencode** | `qwen3.5-9b` | proxy | 23 | 6,649 | 12 / 13.6 KB | 43,814 | 764,826 | 94.9% | PASS | 84.7s |
| **opencode** | `qwen3.5-9b` | proxy | 18 | 6,651 | 12 / 13.6 KB | 28,908 | 330,573 | 92.8% | PASS | 78.0s |
| **opencode** | `qwen3.5-9b` | proxy | 59 | 6,653 | 12 / 13.6 KB | 97,464 | 3,547,545 | 97.1% | PASS | 450.8s |
| **claude** | `qwen3.5-9b` | proxy | 13 | 19,376 | 21 / 59.6 KB | 62,644 | 661,271 | 90.4% | PASS | 73.4s |
| **claude** | `qwen3.5-9b` | proxy | 14 | 19,378 | 21 / 59.6 KB | 69,744 | 800,451 | 91.2% | PASS | 56.1s |
| **claude** | `qwen3.5-9b` | proxy | 15 | 19,380 | 21 / 59.6 KB | 72,148 | 889,321 | 91.9% | PASS | 70.3s |

## S5-compaction-retention: Tight-window compaction & fact retention audit (16k ctx)
> **Prompt:** Read these five files in `crates/entropy/src/` and verify the exact numeric value of each constant plus a 1-sentence role summary of the file: 1) `crates/entropy/src/engine/mod.rs` -> `MAX_STEPS`, 2) `crates/entropy/src/subagent/mod.rs` -> `MAX_SUBAGENT_STEPS`, 3) `crates/entropy/src/wire/mod.rs` -> `DEFAULT_STREAM_IDLE_TIMEOUT` (seconds), 4) `crates/entropy/src/tools/workspace.rs` -> `MAX_READ_LINES`, 5) `crates/entropy/src/mcp/mod.rs` -> `LAZY_MCP_THRESHOLD`. Output a concise 5-bullet list with exact `CONSTANT = VALUE` pairs.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 2 | 670 | 1 / 0.3 KB | 2,044 | 2,714 | 36.9% | PASS | 4.1s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 12 | 670 | 1 / 0.3 KB | 4,903 | 38,549 | 92.5% | PASS | 13.5s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 2 | 670 | 1 / 0.3 KB | 1,938 | 2,608 | 72.3% | PASS | 6.4s |
| **entropy** | `qwen3.5-9b` | proxy | 2 | 1,046 | 4 / 1.7 KB | 8,229 | 9,275 | 13.4% | PASS | 6.5s |
| **entropy** | `qwen3.5-9b` | proxy | 2 | 1,046 | 4 / 1.7 KB | 8,228 | 9,274 | 24.6% | PASS | 5.3s |
| **entropy** | `qwen3.5-9b` | proxy | 3 | 1,046 | 4 / 1.7 KB | 3,515 | 7,279 | 73.0% | PASS | 7.8s |
| **pi** | `qwen3.5-9b` | proxy | 3 | 1,587 | 4 / 3.0 KB | 66,045 | 67,997 | 2.1% | FAIL [logic] (missing/wrong: MAX_STEPS, MAX_SUBAGENT_STEPS, DEFAULT_STREAM_IDLE_TIMEOUT, MAX_READ_LINES, LAZY_MCP_THRESHOLD) | 34.3s |
| **pi** | `qwen3.5-9b` | proxy | 3 | 1,587 | 4 / 3.0 KB | 66,100 | 68,052 | 4.2% | FAIL [logic] (missing/wrong: MAX_STEPS, MAX_SUBAGENT_STEPS, DEFAULT_STREAM_IDLE_TIMEOUT, MAX_READ_LINES, LAZY_MCP_THRESHOLD) | 21.0s |
| **pi** | `qwen3.5-9b` | proxy | 4 | 1,587 | 4 / 3.0 KB | 66,226 | 71,471 | 6.9% | FAIL [logic] (missing/wrong: MAX_STEPS, MAX_SUBAGENT_STEPS, DEFAULT_STREAM_IDLE_TIMEOUT, MAX_READ_LINES, LAZY_MCP_THRESHOLD) | 26.3s |
| **opencode** | `qwen3.5-9b` | proxy | 7 | 6,788 | 12 / 13.6 KB | 8,993 | 56,022 | 67.2% | PASS | 26.8s |
| **opencode** | `qwen3.5-9b` | proxy | 4 | 6,788 | 12 / 13.6 KB | 8,295 | 29,646 | 81.5% | PASS | 15.0s |
| **opencode** | `qwen3.5-9b` | proxy | 7 | 6,788 | 12 / 13.6 KB | 13,713 | 61,391 | 83.3% | PASS | 33.4s |
| **claude** | `qwen3.5-9b` | proxy | 4 | 20,839 | 21 / 59.6 KB | 20,839 | 20,839 | — | FAIL [ctx-err] (missing/wrong: MAX_STEPS, MAX_SUBAGENT_STEPS, DEFAULT_STREAM_IDLE_TIMEOUT, MAX_READ_LINES, LAZY_MCP_THRESHOLD) | 5.5s |
| **claude** | `qwen3.5-9b` | proxy | 4 | 20,839 | 21 / 59.6 KB | 20,839 | 20,839 | — | FAIL [ctx-err] (missing/wrong: MAX_STEPS, MAX_SUBAGENT_STEPS, DEFAULT_STREAM_IDLE_TIMEOUT, MAX_READ_LINES, LAZY_MCP_THRESHOLD) | 5.5s |
| **claude** | `qwen3.5-9b` | proxy | 4 | 20,840 | 21 / 59.6 KB | 20,840 | 20,840 | — | FAIL [ctx-err] (missing/wrong: MAX_STEPS, MAX_SUBAGENT_STEPS, DEFAULT_STREAM_IDLE_TIMEOUT, MAX_READ_LINES, LAZY_MCP_THRESHOLD) | 5.4s |

## S6-lsp-refactor: Cross-file semantic LSP rename refactor (7-file Rust crate)
> **Prompt:** Perform two cross-file semantic refactors in this Rust crate (use the `lsp` tool's `rename` op if available, or edit carefully): 1. Rename `TokenBudget::compute_budget` to `calculate_allowance` across the crate — do NOT rename `LegacyPolicy::compute_budget` or change the `"compute_budget"` string literal in `BUDGET_METRIC_NAME` or metric labels. 2. Rename struct `SlotEntry` to `CacheSlot` across all files. 3. Run `cargo test` to verify all tests pass, then summarize your changes briefly.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 21 | 601 | 1 / 0.3 KB | 9,623 | 112,953 | 95.5% | PASS | 35.8s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 15 | 602 | 1 / 0.3 KB | 8,749 | 72,380 | 93.1% | PASS | 30.4s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 20 | 605 | 1 / 0.3 KB | 10,587 | 114,483 | 94.7% | PASS | 37.2s |
| **pi** | `qwen3.5-9b` | proxy | 23 | 1,562 | 4 / 2.9 KB | 7,823 | 115,918 | 96.2% | PASS | 29.4s |
| **pi** | `qwen3.5-9b` | proxy | 16 | 1,562 | 4 / 2.9 KB | 7,310 | 84,711 | 96.0% | PASS | 25.9s |
| **pi** | `qwen3.5-9b` | proxy | 13 | 1,563 | 4 / 2.9 KB | 6,790 | 58,859 | 95.8% | PASS | 27.4s |
| **entropy** | `qwen3.5-9b` | proxy | 22 | 1,647 | 8 / 3.9 KB | 11,708 | 171,889 | 97.0% | PASS | 44.0s |
| **entropy** | `qwen3.5-9b` | proxy | 10 | 1,648 | 8 / 3.9 KB | 8,634 | 52,307 | 88.6% | PASS | 30.5s |
| **entropy** | `qwen3.5-9b` | proxy | 18 | 1,650 | 8 / 3.9 KB | 11,288 | 126,344 | 95.2% | PASS | 35.4s |
| **opencode** | `qwen3.5-9b` | proxy | 27 | 6,619 | 12 / 13.6 KB | 16,369 | 356,575 | 98.3% | PASS | 44.7s |
| **opencode** | `qwen3.5-9b` | proxy | 13 | 6,619 | 12 / 13.6 KB | 14,491 | 151,459 | 97.1% | PASS | 39.2s |
| **opencode** | `qwen3.5-9b` | proxy | 21 | 6,621 | 12 / 13.6 KB | 20,697 | 320,448 | 94.9% | PASS | 47.6s |
| **claude** | `qwen3.5-9b` | proxy | 27 | 19,343 | 21 / 59.6 KB | 31,522 | 724,748 | 95.8% | PASS | 59.6s |
| **claude** | `qwen3.5-9b` | proxy | 18 | 19,345 | 21 / 59.6 KB | 31,343 | 432,800 | 83.9% | PASS | 74.7s |
| **claude** | `qwen3.5-9b` | proxy | 24 | 19,345 | 21 / 59.6 KB | 38,940 | 773,518 | 95.4% | PASS | 79.8s |

## C1-rust-bug-hunt: Unlocalized cross-module bug hunt (Rust scheduler, hidden grading)
> **Prompt:** This Rust crate (`sched_bench`) implements a priority job scheduler with a token-bucket rate limiter, concurrency permits, anti-starvation aging, and retry handling. Run `cargo test` — two high-level integration tests are failing due to interacting bugs across the codebase:
> 1. Frequent polling under sub-interval ticks causes permanent token starvation instead of accumulating elapsed refill time cleanly.
> 2. Cancelled or retried running jobs leak concurrency permits, eventually stalling dispatch.
> 3. Under continuous High-priority traffic, Low-priority jobs that exceed `max_wait_ms` remain starved instead of being promoted ahead of fresh High-priority arrivals.
>
> Investigate the crate, fix all underlying root causes cleanly (without weakening or hardcoding around the tests), ensure `cargo test` passes, and summarize your root-cause fixes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 23 | 646 | 1 / 0.3 KB | 24,025 | 275,921 | 96.4% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 4 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-entropy-minimal-5vcsqogh/sched_bench) \|     Finished `test` pr) | 111.2s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 15 | 648 | 1 / 0.3 KB | 18,235 | 120,981 | 94.2% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 5 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-entropy-minimal-5t3a2ofp/sched_bench) \|     Finished `test` pr) | 87.5s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 42 | 649 | 1 / 0.3 KB | 57,094 | 1,117,736 | 98.1% | PASS | 310.5s |
| **pi** | `qwen3.5-9b` | proxy | 32 | 1,607 | 4 / 2.9 KB | 34,824 | 511,954 | 97.3% | PASS | 164.9s |
| **pi** | `qwen3.5-9b` | proxy | 53 | 1,609 | 4 / 2.9 KB | 64,564 | 1,441,502 | 98.3% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 5 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-pi-xkz8hw2b/sched_bench) \|     Finished `test` profile [unopti) | 368.8s |
| **pi** | `qwen3.5-9b` | proxy | 47 | 1,609 | 4 / 2.9 KB | 49,449 | 1,132,472 | 98.3% | PASS | 278.8s |
| **entropy** | `qwen3.5-9b` | proxy | 39 | 1,690 | 8 / 3.9 KB | 45,553 | 944,434 | 97.8% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 4 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-entropy-aukshlzr/sched_bench) \|     Finished `test` profile [u) | 209.2s |
| **entropy** | `qwen3.5-9b` | proxy | 36 | 1,692 | 8 / 3.9 KB | 44,726 | 846,568 | 98.3% | PASS | 254.8s |
| **entropy** | `qwen3.5-9b` | proxy | 22 | 1,694 | 8 / 3.9 KB | 35,284 | 380,389 | 96.7% | PASS | 187.9s |
| **opencode** | `qwen3.5-9b` | proxy | 104 | 6,659 | 12 / 13.6 KB | 91,687 | 5,650,424 | 98.6% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 26 | 6,661 | 12 / 13.6 KB | 40,544 | 637,120 | 96.8% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 4 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-opencode-h3ku6wf0/sched_bench) \|     Finished `test` profile [) | 175.0s |
| **opencode** | `qwen3.5-9b` | proxy | 52 | 6,661 | 12 / 13.6 KB | 60,064 | 1,848,680 | 95.8% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 5 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-opencode-l6e8edfk/sched_bench) \|     Finished `test` profile [) | 300.8s |
| **claude** | `qwen3.5-9b` | proxy | 74 | 19,388 | 21 / 59.6 KB | 77,864 | 3,769,769 | 98.1% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 5 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-claude-desuh925/sched_bench) \|     Finished `test` profile [un) | 296.7s |
| **claude** | `qwen3.5-9b` | proxy | 27 | 19,390 | 21 / 59.6 KB | 46,072 | 961,518 | 95.3% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 5 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-claude-tddr4yo5/sched_bench) \|     Finished `test` profile [un) | 107.0s |
| **claude** | `qwen3.5-9b` | proxy | 83 | 19,392 | 21 / 59.6 KB | 96,764 | 5,267,237 | 98.3% | PASS | 407.9s |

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
| **entropy-minimal** | `qwen3.5-9b` | proxy | 44 | 951 | 1 / 0.3 KB | 31,021 | 728,953 | 98.5% | FAIL [logic] (tests failed: - uncached \| + input_changed \|  \|  \| ---------------------------------------------------------------------- \| Ran 18 tests in 0.008s \|  \| FAILED (failures=1)) | 155.1s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 100 | 954 | 1 / 0.3 KB | 73,502 | 4,083,420 | 99.3% | FAIL [max-steps] (tests failed: - run \| + hit \|  \|  \| ---------------------------------------------------------------------- \| Ran 16 tests in 0.004s \|  \| FAILED (failures=9)) | 379.3s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 64 | 956 | 1 / 0.3 KB | 85,911 | 2,424,087 | 98.8% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy** | `qwen3.5-9b` | proxy | 100 | 1,779 | 7 / 3.2 KB | 71,297 | 4,009,920 | 99.3% | FAIL [max-steps] (tests failed: + [('a', 'hit', 'cached'), ('b', 'hit', 'cached')] \| ?                                 ^^^ \|  \|  \| ---------------------------------------------------------------------- \| Ran 17 tests in 0.036s \|  \| FAILED (failures=3)) | 364.0s |
| **entropy** | `qwen3.5-9b` | proxy | 63 | 1,779 | 7 / 3.2 KB | 60,038 | 2,071,690 | 98.8% | PASS | 293.9s |
| **entropy** | `qwen3.5-9b` | proxy | 100 | 1,780 | 7 / 3.2 KB | 73,988 | 4,126,572 | 99.3% | FAIL [max-steps] (tests failed:  \| - ['c', 'c'] \| + ['c'] \|  \| ---------------------------------------------------------------------- \| Ran 16 tests in 0.008s \|  \| FAILED (failures=6)) | 364.9s |
| **pi** | `qwen3.5-9b` | proxy | 72 | 1,913 | 4 / 2.9 KB | 48,937 | 2,277,969 | 98.9% | FAIL [logic] (tests failed: - uncached \| + input_changed \|  \|  \| ---------------------------------------------------------------------- \| Ran 54 tests in 0.013s \|  \| FAILED (failures=1)) | 256.0s |
| **pi** | `qwen3.5-9b` | proxy | 45 | 1,915 | 4 / 2.9 KB | 79,550 | 1,899,170 | 98.7% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 71 | 1,917 | 4 / 2.9 KB | 44,223 | 1,897,987 | 99.0% | FAIL [logic] (tests failed: - uncached \| + input_changed \|  \|  \| ---------------------------------------------------------------------- \| Ran 39 tests in 0.063s \|  \| FAILED (failures=1)) | 193.5s |
| **opencode** | `qwen3.5-9b` | proxy | 46 | 6,968 | 12 / 13.6 KB | 38,462 | 1,148,619 | 98.2% | FAIL [logic] (tests failed: - uncached \| + input_changed \|  \|  \| ---------------------------------------------------------------------- \| Ran 6 tests in 0.005s \|  \| FAILED (failures=1, errors=1)) | 166.2s |
| **opencode** | `qwen3.5-9b` | proxy | 107 | 6,968 | 12 / 13.6 KB | 91,750 | 5,745,924 | 98.4% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 90 | 6,970 | 12 / 13.6 KB | 90,220 | 4,775,191 | 98.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 113 | 19,692 | 21 / 59.6 KB | 98,798 | 7,202,187 | 99.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 98 | 19,700 | 21 / 59.6 KB | 93,945 | 6,392,753 | 98.9% | FAIL [logic] (tests failed: - uncached \| + input_changed \|  \|  \| ---------------------------------------------------------------------- \| Ran 32 tests in 0.007s \|  \| FAILED (failures=1, errors=4)) | 371.5s |
| **claude** | `qwen3.5-9b` | proxy | 120 | 19,700 | 21 / 59.6 KB | 67,443 | 4,151,428 | 86.7% | FAIL [timeout] (timeout (480s)) | 480.0s |

## C3-ts-api-refactor: Cascading 15-file API refactor (TypeScript event pipeline, hidden grading)
> **Prompt:** This TypeScript package (`eventpipe`, run via `node --test`) implements an event pipeline with middleware, handlers, a registry, and a legacy wire adapter across 15 files. Perform the following cascading API refactor across the entire package:
> 1. **Evolve `PipelineEvent` (`src/types.ts` + all callers)**:
>    - Replace top-level `source: string` with `meta: { source: string; attempt: number }`.
>    - Add required `correlationId: string`.
> 2. **Evolve `HandlerResult` (`src/types.ts` + all middleware/handlers/pipeline)**:
>    - Replace `{ ok: boolean; output?: unknown; error?: string }` with a strict discriminated union:
>      - `{ kind: "ok"; correlationId: string; output: unknown; tags: string[] }`
>      - `{ kind: "halt"; correlationId: string; reason: string; code: number }`
>      - `{ kind: "error"; correlationId: string; code: string; message: string; retryable: boolean }`
> 3. **Pipeline & middleware semantics (`src/pipeline.ts`, `src/middleware/*`, `src/handlers/*`)**:
>    - `authMiddleware`: unauthorized events return `{ kind: "halt", correlationId: event.correlationId, reason: "unauthorized", code: 401 }`.
>    - `rateLimitMiddleware`: exceeded limits return `{ kind: "halt", correlationId: event.correlationId, reason: "rate_limited", code: 429 }`.
>    - `auditMiddleware`: records `{ id, correlationId, source: event.meta.source, attempt: event.meta.attempt, kind: result.kind }` and appends `"audited"` to `result.tags` when `result.kind === "ok"`.
>    - `EventPipeline.dispatch(event)`: unknown event type returns `{ kind: "error", correlationId: event.correlationId, code: "UNKNOWN_TYPE", message: ..., retryable: false }`; any thrown exception from middleware/handler is caught and returned as `{ kind: "error", correlationId: event.correlationId, code: "UNHANDLED", message: ..., retryable: false }`; a `"halt"` result short-circuits immediately without invoking downstream handlers.
> 4. **Backwards-compatible legacy adapter (`src/adapters/legacy.ts`)**:
>    - `fromLegacyEvent(legacy)` maps `{ id, type, source, payload, correlationId? }` -> new `PipelineEvent` with `correlationId: legacy.correlationId ?? "legacy-" + legacy.id` and `meta: { source: legacy.source, attempt: 1 }`.
>    - `toLegacyResult(result)` maps all three `HandlerResult` variants back to `{ ok: boolean; output?: unknown; error?: string }` (`ok` -> `{ ok: true, output }`; `halt` -> `{ ok: false, error: `${code}:${reason}` }`; `error` -> `{ ok: false, error: `${code}:${message}` }`).
>
> Update `test/smoke.test.ts` to match the new API, run `node --test` to confirm all tests pass, and summarize your changes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 15 | 1,161 | 1 / 0.3 KB | 18,448 | 143,822 | 95.0% | PASS | 97.9s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 25 | 1,162 | 1 / 0.3 KB | 11,930 | 156,830 | 96.6% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 54.3s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 23 | 1,162 | 1 / 0.3 KB | 11,926 | 130,299 | 96.1% | PASS | 56.4s |
| **entropy** | `qwen3.5-9b` | proxy | 18 | 1,988 | 7 / 3.2 KB | 12,509 | 139,435 | 95.6% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 53.4s |
| **entropy** | `qwen3.5-9b` | proxy | 13 | 1,988 | 7 / 3.2 KB | 14,332 | 112,699 | 94.6% | PASS | 67.0s |
| **entropy** | `qwen3.5-9b` | proxy | 19 | 1,990 | 7 / 3.2 KB | 20,898 | 232,012 | 95.5% | PASS | 92.8s |
| **pi** | `qwen3.5-9b` | proxy | 17 | 2,123 | 4 / 2.9 KB | 13,890 | 126,487 | 95.9% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 71.0s |
| **pi** | `qwen3.5-9b` | proxy | 18 | 2,125 | 4 / 2.9 KB | 11,850 | 133,423 | 95.2% | FAIL [logic] (node --test failed:       at TestContext.<anonymous> (file:///tmp/entropy-bench-pi-qgb2hvyw/eventpipe/test/hidden_grading.test.ts:138:10) \|       at async Test.run (node:internal/test_runner/test:1409:7) \|       at async Test.processPending) | 52.2s |
| **pi** | `qwen3.5-9b` | proxy | 21 | 2,127 | 4 / 2.9 KB | 12,524 | 156,127 | 96.3% | PASS | 56.6s |
| **opencode** | `qwen3.5-9b` | proxy | 19 | 7,176 | 12 / 13.6 KB | 17,930 | 243,124 | 95.1% | PASS | 57.9s |
| **opencode** | `qwen3.5-9b` | proxy | 19 | 7,178 | 12 / 13.6 KB | 18,159 | 255,564 | 95.3% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 64.0s |
| **opencode** | `qwen3.5-9b` | proxy | 22 | 7,178 | 12 / 13.6 KB | 18,856 | 307,020 | 96.0% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 66.7s |
| **claude** | `qwen3.5-9b` | proxy | 24 | 19,901 | 21 / 59.6 KB | 39,696 | 723,027 | 95.8% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 101.1s |
| **claude** | `qwen3.5-9b` | proxy | 23 | 19,901 | 21 / 59.6 KB | 32,410 | 540,005 | 87.2% | PASS | 67.1s |
| **claude** | `qwen3.5-9b` | proxy | 16 | 19,907 | 21 / 59.6 KB | 29,450 | 407,451 | 94.1% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 50.9s |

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
| **entropy-minimal** | `qwen3.5-9b` | proxy | 40 | 1,009 | 1 / 0.3 KB | 18,880 | 430,852 | 85.8% | FAIL [logic] (hidden/smoke tests failed: warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-entropy-minimal-dwh4c5px/miniwal) \|     Finished `tes) | 195.2s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 34 | 1,009 | 1 / 0.3 KB | 19,517 | 343,061 | 78.1% | FAIL [logic] (hidden/smoke tests failed:  \| warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-entropy-minimal-_apqa7jz/miniwal) \|     Finished `) | 143.3s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 61 | 1,009 | 1 / 0.3 KB | 19,349 | 718,350 | 83.3% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-entropy-minimal-nqn05mpq/miniwal) \|     Finished `test` profile [u) | 195.4s |
| **entropy** | `qwen3.5-9b` | proxy | 53 | 1,835 | 7 / 3.2 KB | 19,169 | 654,054 | 89.4% | FAIL [logic] (hidden/smoke tests failed:     \|           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ expected `Option<Vec<u8>>`, found `Option<&[u8]>` \|     \| \|     = note: expected enum `Option<Vec<u8>>` \|                found enum `Option<&[u8]>` \|  ) | 151.4s |
| **entropy** | `qwen3.5-9b` | proxy | 46 | 1,836 | 7 / 3.2 KB | 19,666 | 626,311 | 90.0% | FAIL [logic] (hidden/smoke tests failed:  \| warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-entropy-svqm9e1x/miniwal) \|     Finished `test` pr) | 192.4s |
| **entropy** | `qwen3.5-9b` | proxy | 34 | 1,836 | 7 / 3.2 KB | 19,348 | 443,654 | 85.7% | FAIL [logic] (hidden/smoke tests failed:  \| warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-entropy-bk5sfk51/miniwal) \|     Finished `test` pr) | 134.2s |
| **pi** | `qwen3.5-9b` | proxy | 20 | 1,972 | 4 / 2.9 KB | 20,596 | 249,645 | 95.7% | FAIL [logic] (hidden/smoke tests failed:     \|                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^ \|     \| \|     = note: `#[warn(unused_comparisons)]` on by default \|  \| warning: `miniwal` (lib test) generated 3 warnings (2 duplicates) \|     Finished `test` profile [un) | 82.8s |
| **pi** | `qwen3.5-9b` | proxy | 26 | 1,972 | 4 / 2.9 KB | 20,550 | 337,220 | 96.7% | FAIL [logic] (hidden/smoke tests failed:    \| \| 45 \|                         index.total_records += 1; \|    \|                               ^^^^^^^^^^^^^ private field \|  \| For more information about this error, try `rustc --explain E0616`. \| error: could not c) | 76.8s |
| **pi** | `qwen3.5-9b` | proxy | 18 | 1,974 | 4 / 2.9 KB | 19,554 | 221,948 | 95.7% | FAIL [logic] (hidden/smoke tests failed:     \| \| 111 \|     for rec in &new_records { \|     \|                + \|  \| For more information about this error, try `rustc --explain E0382`. \| error: could not compile `miniwal` (lib) due to 1 previous error \| warning: ) | 85.4s |
| **opencode** | `qwen3.5-9b` | proxy | 55 | 7,020 | 12 / 13.6 KB | 21,097 | 863,736 | 92.0% | FAIL [logic] (hidden/smoke tests failed:  \| warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-opencode-mzor3tb_/miniwal) \|     Finished `test` p) | 141.3s |
| **opencode** | `qwen3.5-9b` | proxy | 79 | 7,024 | 12 / 13.6 KB | 20,854 | 1,228,134 | 89.6% | FAIL [logic] (hidden/smoke tests failed:     = note: `#[warn(unused_mut)]` (part of `#[warn(unused)]`) on by default \|  \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-opencode-x1in1rtz/miniwal) \| warning: `miniwal` (test "invariants") generated 1 warning (ru) | 229.6s |
| **opencode** | `qwen3.5-9b` | proxy | 31 | 7,028 | 12 / 13.6 KB | 20,730 | 480,300 | 90.0% | FAIL [logic] (hidden/smoke tests failed:  \| warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-opencode-80x62or4/miniwal) \|     Finished `test` p) | 103.4s |
| **claude** | `qwen3.5-9b` | proxy | 131 | 19,873 | 21 / 59.6 KB | 106,478 | 8,764,778 | 98.9% | FAIL [logic] (hidden/smoke tests failed:  \| warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling miniwal v0.1.0 (/tmp/entropy-bench-claude-vkqxgwyf/miniwal) \|     Finished `test` pro) | 410.1s |
| **claude** | `qwen3.5-9b` | proxy | 80 | 19,873 | 21 / 59.6 KB | 97,057 | 5,014,228 | 98.5% | FAIL [logic] (hidden/smoke tests failed:    = note: `#[warn(unused_mut)]` (part of `#[warn(unused)]`) on by default \|  \| warning: `miniwal` (test "invariants") generated 1 warning (run `cargo fix --test "invariants" -p miniwal` to apply 1 suggestion) \|    Compi) | 374.8s |
| **claude** | `qwen3.5-9b` | proxy | 79 | 19,874 | 21 / 59.6 KB | 83,644 | 4,126,653 | 98.4% | FAIL [timeout] (timeout (480s)) | 480.0s |

## C6-python-sqlite-migrations: Transactional SQLite migration & ledger engine (Python 3, hidden grading)
> **Prompt:** This Python 3 package (`ledgermig`, zero external deps, run via `python3 -m unittest`) implements a SQLite schema migration runner and double-entry accounting ledger. Implement and fix all five invariants cleanly across the package:
> 1. **Ordered transactional migrations (`migrator.py`)**: Discover SQL migration files named `NNNN_name.sql` sorted by numeric version (`int(prefix)`), compute each file's SHA-256 hex checksum, and apply pending migrations in ascending order. Each migration must execute atomically inside a transaction (`BEGIN` / `COMMIT`, `ROLLBACK` on any SQL error so a failed migration leaves zero partial tables/rows and is NOT recorded in `schema_migrations`).
> 2. **Idempotency & checksum drift detection (`migrator.py`)**: Re-running `apply_all()` on an up-to-date DB applies 0 migrations. If an already-applied migration's file content on disk has changed (checksum mismatch), raise `ChecksumMismatchError` naming the version WITHOUT applying any further migrations.
> 3. **Double-entry ledger (`ledger.py`)**: `Ledger.post_entry(reference, lines)` accepts `lines: list[tuple[str, int]]` of `(account_code, amount_cents)` (positive = debit, negative = credit). Reject empty lines, fewer than 2 lines, zero-amount lines, non-zero sum (must sum to exactly `0`), duplicate `reference`, or unknown `account_code` with `LedgerError` atomically (rolling back any partial inserts). Implement `balance(account_code)` and `trial_balance()` returning `{account_code: balance_cents}` for all accounts.
> 4. **Rollback to target version (`migrator.py`)**: Support optional `-- Down` section inside migration `.sql` files (delimited by a line `-- Down` separating up-SQL and down-SQL). `rollback_to(target_version)` rolls back applied migrations with `version > target_version` in descending version order atomically, removing their rows from `schema_migrations`. Raise `MigrationError` if a required migration lacks a `-- Down` section.
> 5. **Dry-run status & CLI (`cli.py` + `migrator.py`)**: Implement `status()` returning `{"applied": [...], "pending": [...], "drifted": [...]}` (sorted version ints) and `cli.py` supporting `--db PATH --migrations DIR --status --json` printing valid JSON to stdout without mutating the database.
>
> Ensure `python3 -m unittest -v` passes and summarize your changes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 49 | 1,014 | 1 / 0.3 KB | 37,911 | 823,497 | 98.8% | FAIL [logic] (hidden/smoke tests failed:     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ \| AssertionError: {'applied': [], 'pending': [2], 'drifted': [1]} != {'applied': [1], 'pending': [2], 'drifted': [1]} \| - {'applied': [], 'dri) | 223.1s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 61 | 1,014 | 1 / 0.3 KB | 42,986 | 1,270,597 | 99.0% | FAIL [logic] (hidden/smoke tests failed: First list contains 2 additional elements. \| First extra element 0: \| 1 \| - [1, 2] \| + [] \| ---------------------------------------------------------------------- \| Ran 6 tests in 0.062s \| FAILED (failures=1)) | 251.4s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 68 | 1,014 | 1 / 0.3 KB | 54,527 | 1,783,839 | 98.7% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-entropy-minimal-6hoa1ft0/ledgermig/tests/test_hidden_grading.py", line 68, in test_hidden_2_atomic_rollback_on_mid_migration_failure \|     self.assertNotIn() | 256.1s |
| **entropy** | `qwen3.5-9b` | proxy | 100 | 1,839 | 7 / 3.2 KB | 60,967 | 3,374,377 | 99.3% | FAIL [max-steps] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-entropy-sgl1_mbp/ledgermig/tests/test_hidden_grading.py", line 68, in test_hidden_2_atomic_rollback_on_mid_migration_failure \|     self.assertNotIn("should_) | 313.9s |
| **entropy** | `qwen3.5-9b` | proxy | 89 | 1,839 | 7 / 3.2 KB | 82,797 | 4,357,950 | 99.3% | FAIL [logic] (hidden/smoke tests failed:     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ \| AssertionError: {'applied': [], 'pending': [2], 'drifted': [1]} != {'applied': [1], 'pending': [2], 'drifted': [1]} \| - {'applied': [], 'dri) | 442.1s |
| **entropy** | `qwen3.5-9b` | proxy | 18 | 1,840 | 7 / 3.2 KB | 30,891 | 265,708 | 93.0% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-entropy-0rklt1_d/ledgermig/tests/test_hidden_grading.py", line 127, in test_hidden_4_double_entry_invariants_and_trial_balance \|     with self.assertRaises() | 119.0s |
| **pi** | `qwen3.5-9b` | proxy | 71 | 1,977 | 4 / 2.9 KB | 63,401 | 2,210,743 | 98.8% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 92 | 1,978 | 4 / 2.9 KB | 92,296 | 4,194,977 | 99.0% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 96 | 1,978 | 4 / 2.9 KB | 97,654 | 4,380,676 | 98.9% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 64 | 7,027 | 12 / 13.6 KB | 45,105 | 1,916,021 | 98.9% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-opencode-j9ayutck/ledgermig/tests/test_hidden_grading.py", line 127, in test_hidden_4_double_entry_invariants_and_trial_balance \|     with self.assertRaises) | 205.3s |
| **opencode** | `qwen3.5-9b` | proxy | 46 | 7,029 | 12 / 13.6 KB | 44,137 | 1,137,901 | 97.9% | FAIL [logic] (hidden/smoke tests failed: AssertionError: {'applied': [], 'pending': [1, 2], 'drifted': [1]} != {'applied': [1], 'pending': [2], 'drifted': [1]} \| - {'applied': [], 'drifted': [1], 'pending': [1, 2]} \| ?                                           ) | 180.8s |
| **opencode** | `qwen3.5-9b` | proxy | 41 | 7,031 | 12 / 13.6 KB | 42,809 | 987,428 | 97.7% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-opencode-a82kwe0c/ledgermig/tests/test_hidden_grading.py", line 127, in test_hidden_4_double_entry_invariants_and_trial_balance \|     with self.assertRaises) | 178.7s |
| **claude** | `qwen3.5-9b` | proxy | 81 | 19,879 | 21 / 59.6 KB | 73,876 | 4,064,549 | 98.5% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-claude-ya_bs8a2/ledgermig/tests/test_hidden_grading.py", line 68, in test_hidden_2_atomic_rollback_on_mid_migration_failure \|     self.assertNotIn("should_n) | 258.2s |
| **claude** | `qwen3.5-9b` | proxy | 112 | 19,879 | 21 / 59.6 KB | 106,188 | 7,517,317 | 99.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 136 | 19,880 | 21 / 59.6 KB | 102,896 | 8,850,507 | 99.2% | FAIL [timeout] (timeout (480s)) | 480.0s |

## C7-ts-async-rate-limiter: Async rate limiter & circuit breaker bug hunt (TypeScript, hidden grading)
> **Prompt:** This TypeScript package (`ratelimit_kit`, run via `node --test`) provides a per-tenant sliding-window rate limiter, an async circuit breaker, and a guarded gateway client using a deterministic `Clock`. Several subtle concurrency and boundary bugs exist across the codebase. Diagnose and fix all four invariants cleanly:
> 1. **Exact sliding-window accounting (`src/window.ts`)**: `SlidingWindowLimiter` enforces `maxRequests` within a rolling `windowMs` per `tenantId`. Requests at timestamp `t` expire all entries with `entryTs <= t - windowMs`. Rejected requests MUST NOT consume quota or push timestamps into the window! `check(tenantId, cost?)` returns `{ allowed, remaining, retryAfterMs }` where `retryAfterMs` is `0` when allowed, or the exact milliseconds until enough oldest entries expire to admit `cost` (with `cost` defaulting to `1`; if `cost > maxRequests`, return `{ allowed: false, remaining, retryAfterMs }` without throwing).
> 2. **Circuit breaker state machine & half-open single-probe race (`src/breaker.ts`)**: States are `"closed" | "open" | "half-open"`. After `failureThreshold` consecutive failures in `closed`, transition to `open` for `cooldownMs` (fast-failing calls with `CircuitOpenError` without invoking `fn`). Once `clock.now() >= openedAt + cooldownMs`, transition to `half-open` and allow **at most ONE in-flight probe** concurrently (`halfOpenInFlight` guard): concurrent callers arriving while a probe is in-flight must immediately reject with `CircuitOpenError`! A successful probe resets failures and transitions to `closed`; a failed probe immediately re-opens the circuit for a fresh `cooldownMs` from `clock.now()`.
> 3. **Per-tenant isolation & gateway composition (`src/gateway.ts`)**: `TenantGateway.execute(tenantId, fn)` checks the tenant's rate limit FIRST (returning/throwing `RateLimitError(retryAfterMs)` without tripping the circuit breaker!), then runs `fn` through that tenant's isolated `CircuitBreaker` (a failing tenant must NOT open another tenant's circuit!).
> 4. **Metrics accuracy (`src/metrics.ts` + `src/gateway.ts`)**: Track `allowed`, `rateLimited`, `circuitRejected`, `succeeded`, and `failed` counts per tenant cleanly without double-counting.
>
> Ensure `node --test` passes and summarize your fixes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 37 | 1,015 | 1 / 0.3 KB | 42,299 | 620,108 | 97.6% | FAIL [logic] (hidden/smoke tests failed:       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 'half-open', \|     expected: 'open', \|     operator: 'strictEqu) | 216.0s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 39 | 1,016 | 1 / 0.3 KB | 38,854 | 684,214 | 98.2% | FAIL [logic] (hidden/smoke tests failed:       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 'half-open', \|     expected: 'open', \|     operator: 'strictEqu) | 210.8s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 55 | 1,016 | 1 / 0.3 KB | 98,548 | 2,415,593 | 98.0% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy** | `qwen3.5-9b` | proxy | 40 | 1,840 | 7 / 3.2 KB | 60,824 | 1,157,857 | 98.5% | FAIL [logic] (hidden/smoke tests failed:       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 'half-open', \|     expected: 'open', \|     operator: 'strictEqu) | 354.3s |
| **entropy** | `qwen3.5-9b` | proxy | 38 | 1,842 | 7 / 3.2 KB | 42,620 | 854,257 | 98.2% | FAIL [logic] (hidden/smoke tests failed:       at async Test.run (node:internal/test_runner/test:1409:7) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: false, \|     code: 'ERR_ASSERTION', \|     actu) | 221.2s |
| **entropy** | `qwen3.5-9b` | proxy | 75 | 1,843 | 7 / 3.2 KB | 87,274 | 3,597,431 | 99.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **pi** | `qwen3.5-9b` | proxy | 57 | 1,975 | 4 / 2.9 KB | 71,692 | 2,207,055 | 99.2% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 19 | 1,975 | 4 / 2.9 KB | 15,267 | 172,287 | 95.8% | FAIL [logic] (hidden/smoke tests failed:       at async Test.run (node:internal/test_runner/test:1409:7) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: false, \|     code: 'ERR_ASSERTION', \|     actu) | 65.4s |
| **pi** | `qwen3.5-9b` | proxy | 16 | 1,977 | 4 / 2.9 KB | 13,926 | 132,371 | 94.2% | FAIL [logic] (hidden/smoke tests failed:       at async Test.run (node:internal/test_runner/test:1409:7) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: false, \|     code: 'ERR_ASSERTION', \|     actu) | 52.8s |
| **opencode** | `qwen3.5-9b` | proxy | 47 | 7,031 | 12 / 13.6 KB | 78,354 | 2,035,238 | 97.2% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 59 | 7,031 | 12 / 13.6 KB | 92,816 | 3,137,613 | 97.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 53 | 7,033 | 12 / 13.6 KB | 72,539 | 2,130,492 | 96.0% | FAIL [logic] (hidden/smoke tests failed:       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: { allowed: 1, rateLimited: 1, circuitRejected: 2, succeeded: 1,) | 395.3s |
| **claude** | `qwen3.5-9b` | proxy | 58 | 19,878 | 21 / 59.6 KB | 73,009 | 2,852,282 | 97.9% | FAIL [logic] (hidden/smoke tests failed:       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 'half-open', \|     expected: 'open', \|     operator: 'strictEqu) | 268.7s |
| **claude** | `qwen3.5-9b` | proxy | 41 | 19,878 | 21 / 59.6 KB | 35,375 | 1,174,981 | 97.3% | FAIL [logic] (hidden/smoke tests failed:       at async Test.run (node:internal/test_runner/test:1409:7) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: false, \|     code: 'ERR_ASSERTION', \|     actu) | 68.5s |
| **claude** | `qwen3.5-9b` | proxy | 125 | 19,878 | 21 / 59.6 KB | 110,815 | 8,032,131 | 98.8% | FAIL [timeout] (timeout (480s)) | 480.0s |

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
| **entropy-minimal** | `qwen3.5-9b` | proxy | 86 | 1,077 | 1 / 0.3 KB | 72,527 | 3,201,010 | 99.5% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 78 | 1,077 | 1 / 0.3 KB | 71,546 | 2,433,979 | 99.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 81 | 1,078 | 1 / 0.3 KB | 66,664 | 2,382,075 | 99.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy** | `qwen3.5-9b` | proxy | 41 | 1,902 | 7 / 3.2 KB | 65,106 | 1,270,189 | 99.2% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy** | `qwen3.5-9b` | proxy | 48 | 1,904 | 7 / 3.2 KB | 70,174 | 1,559,809 | 99.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy** | `qwen3.5-9b` | proxy | 67 | 1,904 | 7 / 3.2 KB | 74,163 | 2,348,410 | 99.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **pi** | `qwen3.5-9b` | proxy | 59 | 2,040 | 4 / 2.9 KB | 68,393 | 2,364,241 | 99.0% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 60 | 2,040 | 4 / 2.9 KB | 63,434 | 1,839,228 | 99.2% | FAIL [logic] (hidden C tests failed: test_hidden_grading: tests/test_hidden_grading.c:56: test_hidden_2_varint_roundtrip_and_overflow: Assertion `varint_decode_u32(bad_5th, sizeof(bad_5th), &out) == -1' failed.) | 410.7s |
| **pi** | `qwen3.5-9b` | proxy | 49 | 2,041 | 4 / 2.9 KB | 69,014 | 1,928,371 | 99.3% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **opencode** | `qwen3.5-9b` | proxy | 65 | 7,092 | 12 / 13.6 KB | 77,165 | 2,758,345 | 97.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 87 | 7,094 | 12 / 13.6 KB | 91,515 | 5,013,238 | 98.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 85 | 7,096 | 12 / 13.6 KB | 75,434 | 3,940,939 | 98.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 98 | 19,942 | 21 / 59.6 KB | 86,524 | 5,802,934 | 97.9% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 61 | 19,942 | 21 / 59.6 KB | 85,055 | 3,272,561 | 98.7% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 71 | 19,945 | 21 / 59.6 KB | 85,854 | 3,778,943 | 98.3% | FAIL [timeout] (timeout (480s)) | 480.0s |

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
| **entropy-minimal** | `qwen3.5-9b` | proxy | 33 | 1,140 | 1 / 0.3 KB | 37,382 | 599,235 | 97.4% | FAIL [logic] (hidden/smoke tests failed: warning: /tmp/Cargo.toml: unused manifest key: bin.0.crc32fast \| warning: `test_crc2` (manifest) generated 1 warning \|    Compiling minilang v0.1.0 (/tmp/entropy-bench-entropy-minimal-b8zzq9xr/minilang) \|     Finished `t) | 185.6s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 51 | 1,140 | 1 / 0.3 KB | 64,493 | 1,589,129 | 98.6% | FAIL [logic] (hidden/smoke tests failed:  \|  \|    Compiling minilang v0.1.0 (/tmp/entropy-bench-entropy-minimal-dxjuijez/minilang) \|     Finished `test` profile [unoptimized + debuginfo] target(s) in 0.17s \|      Running unittests src/lib.rs (/tmp/entropy-bench) | 376.7s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 44 | 1,142 | 1 / 0.3 KB | 50,294 | 1,215,724 | 95.2% | PASS | 448.1s |
| **pi** | `qwen3.5-9b` | proxy | 108 | 2,102 | 4 / 2.9 KB | 89,068 | 6,243,162 | 99.4% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 29 | 2,103 | 4 / 2.9 KB | 45,966 | 645,158 | 96.6% | PASS | 240.1s |
| **pi** | `qwen3.5-9b` | proxy | 38 | 2,103 | 4 / 2.9 KB | 43,703 | 942,490 | 97.1% | PASS | 158.2s |
| **entropy** | `qwen3.5-9b` | proxy | 6 | 2,186 | 8 / 3.9 KB | 9,046 | 23,243 | 64.7% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **entropy** | `qwen3.5-9b` | proxy | 60 | 2,186 | 8 / 3.9 KB | 86,225 | 2,818,079 | 98.4% | PASS | 369.8s |
| **entropy** | `qwen3.5-9b` | proxy | 66 | 2,188 | 8 / 3.9 KB | 78,001 | 3,056,899 | 98.9% | PASS | 433.7s |
| **opencode** | `qwen3.5-9b` | proxy | 76 | 7,154 | 12 / 13.6 KB | 78,680 | 3,214,397 | 97.3% | FAIL [logic] (hidden/smoke tests failed: warning: `minilang` (lib) generated 1 warning \|    Compiling minilang v0.1.0 (/tmp/entropy-bench-opencode-c28sk8he/minilang) \| warning: `minilang` (lib test) generated 1 warning (1 duplicate) \|     Finished `test` profil) | 355.5s |
| **opencode** | `qwen3.5-9b` | proxy | 71 | 7,154 | 12 / 13.6 KB | 85,819 | 3,774,762 | 98.2% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 76 | 7,156 | 12 / 13.6 KB | 76,329 | 3,503,841 | 98.1% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 46 | 20,003 | 21 / 59.6 KB | 63,647 | 2,150,786 | 97.1% | PASS | 188.7s |
| **claude** | `qwen3.5-9b` | proxy | 53 | 20,004 | 21 / 59.6 KB | 64,333 | 2,508,911 | 97.5% | PASS | 204.6s |
| **claude** | `qwen3.5-9b` | proxy | 72 | 20,005 | 21 / 59.6 KB | 111,821 | 4,414,584 | 97.8% | FAIL [timeout] (timeout (480s)) | 480.0s |

## C10-python-http-router: Radix HTTP router & middleware onion stack (Python 3, hidden grading)
> **Prompt:** This zero-dependency Python 3 package (`routekit`, run via `python3 -m unittest`) implements a structured HTTP request/response router with path parameters, wildcards, route groups, and composable middleware. Implement and fix all five invariants cleanly across the package:
> 1. **Route matching & strict priority (`router.py`)**: Support static segments (`/users/me`), named parameters (`/users/:id/posts/:post_id`), and trailing wildcards (`/files/*filepath`, matching one or more remaining segments joined by `/`, URL-decoded). When multiple patterns could match the same path, ALWAYS prefer **static > param > wildcard** at each segment regardless of registration order! Normalize trailing slashes consistently (`/users/` matches `/users`, except `/`).
> 2. **Method dispatch, `HEAD` fallback, and `405 Method Not Allowed` (`router.py`)**: If a path matches one or more routes for OTHER HTTP methods, return status `405` with an `Allow` header listing all allowed methods sorted alphabetically and comma+space separated (e.g. `DELETE, GET, HEAD, POST`). Registering a `GET` handler automatically supports `HEAD` (unless an explicit `HEAD` route is registered), returning the same status/headers with an empty body (`""`). Unmatched paths return `404`.
> 3. **Composable middleware onion order (`middleware.py` + `router.py`)**: `router.use(mw)` registers middleware `(req, next_fn) -> Response` executed in registration order on the way in and reverse order on the way out (outermost registered first). Middleware MUST also wrap `404`/`405` responses and be able to catch exceptions raised by downstream middleware/handlers (uncaught handler exceptions outside middleware convert to `500` Response).
> 4. **Route groups / prefixes (`router.py`)**: `router.group(prefix, middlewares=[...])` mounts sub-routes with joined prefix paths and group-scoped middleware that runs ONLY for routes in that group (after global middleware, before the route handler).
> 5. **Case-insensitive headers & query parsing (`http_types.py`)**: `Request.header(name)` and `Response.header(name)` lookups must be case-insensitive, and `Request.from_raw(method, full_path, headers, body)` must parse URL-encoded query strings into `req.query: dict[str, list[str]]` while separating the clean path.
>
> Ensure `python3 -m unittest -v` passes and summarize your changes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 56 | 1,011 | 1 / 0.3 KB | 64,138 | 1,620,605 | 98.8% | FAIL [logic] (hidden/smoke tests failed: AssertionError: {'q': ['hello+world'], 'tag': ['rust', 'kv cache']} != {'q': ['hello world'], 'tag': ['rust', 'kv cache']} \| - {'q': ['hello+world'], 'tag': ['rust', 'kv cache']} \| ?              ^ \| + {'q': ['hello worl) | 377.4s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 18 | 1,011 | 1 / 0.3 KB | 16,079 | 129,674 | 96.6% | FAIL [harness-err] (unittest verification timed out) | 178.6s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 69 | 1,011 | 1 / 0.3 KB | 66,485 | 1,954,244 | 99.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy** | `qwen3.5-9b` | proxy | 84 | 1,838 | 7 / 3.2 KB | 71,702 | 3,397,848 | 99.1% | FAIL [logic] (hidden/smoke tests failed:     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^ \| AssertionError: '/search/' != '/search' \| - /search/ \| ?        - \| + /search \| ---------------------------------------------------------------------- \| Ran 42 tests in 0.002s ) | 358.6s |
| **entropy** | `qwen3.5-9b` | proxy | 100 | 1,838 | 7 / 3.2 KB | 66,732 | 3,636,944 | 99.0% | FAIL [max-steps] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-entropy-1ysjfk2q/routekit/tests/test_hidden_grading.py", line 34, in test_hidden_2_head_fallback_and_405_allow_header \|     self.assertEqual(head_res.status) | 301.4s |
| **entropy** | `qwen3.5-9b` | proxy | 70 | 1,838 | 7 / 3.2 KB | 85,006 | 3,636,990 | 99.0% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **pi** | `qwen3.5-9b` | proxy | 81 | 1,972 | 4 / 2.9 KB | 86,131 | 4,177,824 | 99.3% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 14 | 1,973 | 4 / 2.9 KB | 15,379 | 107,501 | 92.7% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **pi** | `qwen3.5-9b` | proxy | 48 | 1,973 | 4 / 2.9 KB | 78,246 | 2,063,219 | 98.9% | FAIL [timeout] (timeout (480s)) | 480.1s |
| **opencode** | `qwen3.5-9b` | proxy | 114 | 7,021 | 12 / 13.6 KB | 93,832 | 6,847,775 | 98.6% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 87 | 7,025 | 12 / 13.6 KB | 80,767 | 4,270,276 | 98.1% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-opencode-wod8h9nv/routekit/tests/test_hidden_grading.py", line 112, in test_hidden_4_route_groups_scope_middleware_and_prefix \|     self.assertEqual(r_pub.s) | 396.2s |
| **opencode** | `qwen3.5-9b` | proxy | 78 | 7,025 | 12 / 13.6 KB | 74,124 | 3,539,059 | 97.8% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-opencode-1en9lpwa/routekit/tests/test_hidden_grading.py", line 112, in test_hidden_4_route_groups_scope_middleware_and_prefix \|     self.assertEqual(r_pub.s) | 434.8s |
| **claude** | `qwen3.5-9b` | proxy | 81 | 19,872 | 21 / 59.6 KB | 79,316 | 4,573,353 | 98.7% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-claude-_nahsi7f/routekit/tests/test_hidden_grading.py", line 112, in test_hidden_4_route_groups_scope_middleware_and_prefix \|     self.assertEqual(r_pub.sta) | 294.0s |
| **claude** | `qwen3.5-9b` | proxy | 123 | 19,873 | 21 / 59.6 KB | 105,330 | 7,064,060 | 99.0% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 110 | 19,875 | 21 / 59.6 KB | 109,404 | 8,177,080 | 99.0% | FAIL [timeout] (timeout (480s)) | 480.0s |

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
| **entropy-minimal** | `qwen3.5-9b` | proxy | 34 | 1,065 | 1 / 0.3 KB | 17,598 | 283,582 | 83.8% | PASS | 160.8s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 23 | 1,066 | 1 / 0.3 KB | 17,284 | 195,711 | 85.6% | PASS | 204.7s |
| **entropy-minimal** | `qwen3.5-9b` | proxy | 46 | 1,068 | 1 / 0.3 KB | 19,547 | 519,865 | 85.9% | PASS | 201.1s |
| **entropy** | `qwen3.5-9b` | proxy | 46 | 1,891 | 7 / 3.2 KB | 19,503 | 590,000 | 90.2% | PASS | 148.7s |
| **entropy** | `qwen3.5-9b` | proxy | 43 | 1,893 | 7 / 3.2 KB | 19,545 | 509,652 | 68.5% | PASS | 353.9s |
| **entropy** | `qwen3.5-9b` | proxy | 46 | 1,893 | 7 / 3.2 KB | 19,679 | 573,234 | 77.2% | FAIL [logic] (hidden/smoke tests failed:       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: true, \|     expected: false, \|     operator: 'strictEqual', \|  ) | 300.4s |
| **pi** | `qwen3.5-9b` | proxy | 16 | 2,029 | 4 / 2.9 KB | 20,340 | 125,513 | 90.8% | PASS | 102.4s |
| **pi** | `qwen3.5-9b` | proxy | 25 | 2,030 | 4 / 2.9 KB | 20,568 | 251,982 | 96.7% | PASS | 95.8s |
| **pi** | `qwen3.5-9b` | proxy | 13 | 2,030 | 4 / 2.9 KB | 8,148 | 72,420 | 93.7% | PASS | 122.3s |
| **opencode** | `qwen3.5-9b` | proxy | 167 | 7,082 | 12 / 13.6 KB | 21,448 | 2,581,310 | 90.1% | FAIL [logic] (hidden/smoke tests failed:       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 0, \|     expected: 1, \|     operator: 'strictEqual', \|     diff) | 470.1s |
| **opencode** | `qwen3.5-9b` | proxy | 158 | 7,084 | 12 / 13.6 KB | 20,877 | 2,449,234 | 90.2% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **opencode** | `qwen3.5-9b` | proxy | 142 | 7,084 | 12 / 13.6 KB | 21,207 | 2,143,120 | 86.4% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen3.5-9b` | proxy | 81 | 19,931 | 21 / 59.6 KB | 87,504 | 4,620,270 | 98.4% | PASS | 310.0s |
| **claude** | `qwen3.5-9b` | proxy | 60 | 19,932 | 21 / 59.6 KB | 66,620 | 2,601,964 | 98.0% | PASS | 221.5s |
| **claude** | `qwen3.5-9b` | proxy | 61 | 19,932 | 21 / 59.6 KB | 57,775 | 2,598,085 | 98.2% | PASS | 189.5s |

## Multi-Trial Summary (Min / Avg / Max & Blended Score)

Blended score = `pass_rate - 0.005 * (mean_total_tokens / 1M)`, always recomputed from raw trial metrics. Vector range charts: [`REPORT.svg`](REPORT.svg) · [`REPORT.html`](REPORT.html).

| Scenario | Harness | Model | Pass | Fail Breakdown | Steps (Min / Avg / Max) | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Peak Prompt Tok (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1-rust-bug-hunt | **entropy** | `qwen3.5-9b` | 2/3 (67%) | 1 logic | 22 / **32.3** / 39 | 96.7% / **97.6%** / 98.3% | 187.9s / **217.3s** / 254.8s | 35,284 / **41,854** / 45,553 | 380,389 / **723,797** / 944,434 | 0.6629 |
| C1-rust-bug-hunt | **pi** | `qwen3.5-9b` | 2/3 (67%) | 1 logic | 32 / **44.0** / 53 | 97.3% / **98.0%** / 98.3% | 164.9s / **270.9s** / 368.8s | 34,824 / **49,612** / 64,564 | 511,954 / **1,028,643** / 1,441,502 | 0.6614 |
| C1-rust-bug-hunt | **entropy-minimal** | `qwen3.5-9b` | 1/3 (33%) | 2 logic | 15 / **26.7** / 42 | 94.2% / **96.2%** / 98.1% | 87.5s / **169.7s** / 310.5s | 18,235 / **33,118** / 57,094 | 120,981 / **504,879** / 1,117,736 | 0.3307 |
| C1-rust-bug-hunt | **claude** | `qwen3.5-9b` | 1/3 (33%) | 2 logic | 27 / **61.3** / 83 | 95.3% / **97.2%** / 98.3% | 107.0s / **270.5s** / 407.9s | 46,072 / **73,567** / 96,764 | 961,518 / **3,332,841** / 5,267,237 | 0.3165 |
| C1-rust-bug-hunt | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (104st) | 26 / **60.7** / 104 | 95.8% / **97.1%** / 98.6% | 175.0s / **318.6s** / 480.0s | 40,544 / **64,098** / 91,687 | 637,120 / **2,712,075** / 5,650,424 | -0.0138 |
| C10-python-http-router | **entropy-minimal** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 1 timeout (69st), 1 harness-err | 18 / **47.7** / 69 | 96.6% / **98.2%** / 99.3% | 178.6s / **345.3s** / 480.0s | 16,079 / **48,901** / 66,485 | 129,674 / **1,234,841** / 1,954,244 | -0.0064 |
| C10-python-http-router | **pi** | `qwen3.5-9b` | 0/3 (0%) | 3 timeout (48st) | 14 / **47.7** / 81 | 92.7% / **97.0%** / 99.3% | 480.1s / **480.1s** / 480.1s | 15,379 / **59,919** / 86,131 | 107,501 / **2,116,181** / 4,177,824 | -0.0108 |
| C10-python-http-router | **entropy** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 1 max-steps, 1 timeout (70st) | 70 / **84.7** / 100 | 99.0% / **99.0%** / 99.1% | 301.4s / **380.0s** / 480.0s | 66,732 / **74,480** / 85,006 | 3,397,848 / **3,557,261** / 3,636,990 | -0.0180 |
| C10-python-http-router | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (114st) | 78 / **93.0** / 114 | 97.8% / **98.2%** / 98.6% | 396.2s / **437.0s** / 480.0s | 74,124 / **82,908** / 93,832 | 3,539,059 / **4,885,703** / 6,847,775 | -0.0247 |
| C10-python-http-router | **claude** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (116st) | 81 / **104.7** / 123 | 98.7% / **98.9%** / 99.0% | 294.0s / **418.0s** / 480.0s | 79,316 / **98,017** / 109,404 | 4,573,353 / **6,604,831** / 8,177,080 | -0.0333 |
| C11-ts-crdt-merge | **pi** | `qwen3.5-9b` | 3/3 (100%) | — | 13 / **18.0** / 25 | 90.8% / **93.7%** / 96.7% | 95.8s / **106.8s** / 122.3s | 8,148 / **16,352** / 20,568 | 72,420 / **149,972** / 251,982 | 0.9992 |
| C11-ts-crdt-merge | **entropy-minimal** | `qwen3.5-9b` | 3/3 (100%) | — | 23 / **34.3** / 46 | 83.8% / **85.1%** / 85.9% | 160.8s / **188.9s** / 204.7s | 17,284 / **18,143** / 19,547 | 195,711 / **333,053** / 519,865 | 0.9982 |
| C11-ts-crdt-merge | **claude** | `qwen3.5-9b` | 3/3 (100%) | — | 60 / **67.3** / 81 | 98.0% / **98.2%** / 98.4% | 189.5s / **240.3s** / 310.0s | 57,775 / **70,633** / 87,504 | 2,598,085 / **3,273,440** / 4,620,270 | 0.9835 |
| C11-ts-crdt-merge | **entropy** | `qwen3.5-9b` | 2/3 (67%) | 1 logic | 43 / **45.0** / 46 | 68.5% / **78.6%** / 90.2% | 148.7s / **267.7s** / 353.9s | 19,503 / **19,576** / 19,679 | 509,652 / **557,629** / 590,000 | 0.6637 |
| C11-ts-crdt-merge | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (150st) | 142 / **155.7** / 167 | 86.4% / **88.9%** / 90.2% | 470.1s / **476.7s** / 480.0s | 20,877 / **21,177** / 21,448 | 2,143,120 / **2,391,221** / 2,581,310 | -0.0123 |
| C2-python-dag-feature | **entropy** | `qwen3.5-9b` | 1/3 (33%) | 2 max-steps | 63 / **87.7** / 100 | 98.8% / **99.1%** / 99.3% | 293.9s / **341.0s** / 364.9s | 60,038 / **68,441** / 73,988 | 2,071,690 / **3,402,727** / 4,126,572 | 0.3161 |
| C2-python-dag-feature | **pi** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (45st) | 45 / **62.7** / 72 | 98.7% / **98.9%** / 99.0% | 193.5s / **309.9s** / 480.1s | 44,223 / **57,570** / 79,550 | 1,897,987 / **2,025,042** / 2,277,969 | -0.0103 |
| C2-python-dag-feature | **entropy-minimal** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 1 max-steps, 1 timeout (64st) | 44 / **69.3** / 100 | 98.5% / **98.9%** / 99.3% | 155.1s / **338.1s** / 480.0s | 31,021 / **63,478** / 85,911 | 728,953 / **2,412,153** / 4,083,420 | -0.0123 |
| C2-python-dag-feature | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (98st) | 46 / **81.0** / 107 | 98.1% / **98.2%** / 98.4% | 166.2s / **375.4s** / 480.0s | 38,462 / **73,477** / 91,750 | 1,148,619 / **3,889,911** / 5,745,924 | -0.0197 |
| C2-python-dag-feature | **claude** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (116st) | 98 / **110.3** / 120 | 86.7% / **94.9%** / 99.1% | 371.5s / **443.8s** / 480.0s | 67,443 / **86,729** / 98,798 | 4,151,428 / **5,915,456** / 7,202,187 | -0.0298 |
| C3-ts-api-refactor | **entropy-minimal** | `qwen3.5-9b` | 2/3 (67%) | 1 logic | 15 / **21.0** / 25 | 95.0% / **95.9%** / 96.6% | 54.3s / **69.5s** / 97.9s | 11,926 / **14,101** / 18,448 | 130,299 / **143,650** / 156,830 | 0.6659 |
| C3-ts-api-refactor | **entropy** | `qwen3.5-9b` | 2/3 (67%) | 1 logic | 13 / **16.7** / 19 | 94.6% / **95.2%** / 95.6% | 53.4s / **71.0s** / 92.8s | 12,509 / **15,913** / 20,898 | 112,699 / **161,382** / 232,012 | 0.6658 |
| C3-ts-api-refactor | **pi** | `qwen3.5-9b` | 1/3 (33%) | 2 logic | 17 / **18.7** / 21 | 95.2% / **95.8%** / 96.3% | 52.2s / **59.9s** / 71.0s | 11,850 / **12,755** / 13,890 | 126,487 / **138,679** / 156,127 | 0.3326 |
| C3-ts-api-refactor | **opencode** | `qwen3.5-9b` | 1/3 (33%) | 2 logic | 19 / **20.0** / 22 | 95.1% / **95.5%** / 96.0% | 57.9s / **62.9s** / 66.7s | 17,930 / **18,315** / 18,856 | 243,124 / **268,569** / 307,020 | 0.3319 |
| C3-ts-api-refactor | **claude** | `qwen3.5-9b` | 1/3 (33%) | 2 logic | 16 / **21.0** / 24 | 87.2% / **92.4%** / 95.8% | 50.9s / **73.0s** / 101.1s | 29,450 / **33,852** / 39,696 | 407,451 / **556,828** / 723,027 | 0.3305 |
| C4-rust-wal-compaction | **pi** | `qwen3.5-9b` | 0/3 (0%) | 3 logic | 18 / **21.3** / 26 | 95.7% / **96.0%** / 96.7% | 76.8s / **81.7s** / 85.4s | 19,554 / **20,233** / 20,596 | 221,948 / **269,604** / 337,220 | -0.0014 |
| C4-rust-wal-compaction | **entropy-minimal** | `qwen3.5-9b` | 0/3 (0%) | 3 logic | 34 / **45.0** / 61 | 78.1% / **82.4%** / 85.8% | 143.3s / **178.0s** / 195.4s | 18,880 / **19,249** / 19,517 | 343,061 / **497,421** / 718,350 | -0.0026 |
| C4-rust-wal-compaction | **entropy** | `qwen3.5-9b` | 0/3 (0%) | 3 logic | 34 / **44.3** / 53 | 85.7% / **88.4%** / 90.0% | 134.2s / **159.3s** / 192.4s | 19,169 / **19,394** / 19,666 | 443,654 / **574,673** / 654,054 | -0.0030 |
| C4-rust-wal-compaction | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 3 logic | 31 / **55.0** / 79 | 89.6% / **90.5%** / 92.0% | 103.4s / **158.1s** / 229.6s | 20,730 / **20,894** / 21,097 | 480,300 / **857,390** / 1,228,134 | -0.0044 |
| C4-rust-wal-compaction | **claude** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (79st) | 79 / **96.7** / 131 | 98.4% / **98.6%** / 98.9% | 374.8s / **421.6s** / 480.0s | 83,644 / **95,726** / 106,478 | 4,126,653 / **5,968,553** / 8,764,778 | -0.0300 |
| C6-python-sqlite-migrations | **entropy-minimal** | `qwen3.5-9b` | 0/3 (0%) | 3 logic | 49 / **59.3** / 68 | 98.7% / **98.8%** / 99.0% | 223.1s / **243.5s** / 256.1s | 37,911 / **45,141** / 54,527 | 823,497 / **1,292,644** / 1,783,839 | -0.0066 |
| C6-python-sqlite-migrations | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 3 logic | 41 / **50.3** / 64 | 97.7% / **98.2%** / 98.9% | 178.7s / **188.3s** / 205.3s | 42,809 / **44,017** / 45,105 | 987,428 / **1,347,117** / 1,916,021 | -0.0069 |
| C6-python-sqlite-migrations | **entropy** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 max-steps | 18 / **69.0** / 100 | 93.0% / **97.2%** / 99.3% | 119.0s / **291.7s** / 442.1s | 30,891 / **58,218** / 82,797 | 265,708 / **2,666,012** / 4,357,950 | -0.0135 |
| C6-python-sqlite-migrations | **pi** | `qwen3.5-9b` | 0/3 (0%) | 3 timeout (86st) | 71 / **86.3** / 96 | 98.8% / **98.9%** / 99.0% | 480.0s / **480.1s** / 480.1s | 63,401 / **84,450** / 97,654 | 2,210,743 / **3,595,465** / 4,380,676 | -0.0183 |
| C6-python-sqlite-migrations | **claude** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (124st) | 81 / **109.7** / 136 | 98.5% / **98.9%** / 99.2% | 258.2s / **406.1s** / 480.0s | 73,876 / **94,320** / 106,188 | 4,064,549 / **6,810,791** / 8,850,507 | -0.0343 |
| C7-ts-async-rate-limiter | **pi** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (57st) | 16 / **30.7** / 57 | 94.2% / **96.4%** / 99.2% | 52.8s / **199.4s** / 480.1s | 13,926 / **33,628** / 71,692 | 132,371 / **837,238** / 2,207,055 | -0.0043 |
| C7-ts-async-rate-limiter | **entropy-minimal** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (55st) | 37 / **43.7** / 55 | 97.6% / **97.9%** / 98.2% | 210.8s / **302.3s** / 480.0s | 38,854 / **59,900** / 98,548 | 620,108 / **1,239,972** / 2,415,593 | -0.0064 |
| C7-ts-async-rate-limiter | **entropy** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (75st) | 38 / **51.0** / 75 | 98.2% / **98.6%** / 99.1% | 221.2s / **351.8s** / 480.0s | 42,620 / **63,573** / 87,274 | 854,257 / **1,869,848** / 3,597,431 | -0.0096 |
| C7-ts-async-rate-limiter | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (53st) | 47 / **53.0** / 59 | 96.0% / **96.8%** / 97.3% | 395.3s / **451.8s** / 480.0s | 72,539 / **81,236** / 92,816 | 2,035,238 / **2,434,448** / 3,137,613 | -0.0125 |
| C7-ts-async-rate-limiter | **claude** | `qwen3.5-9b` | 0/3 (0%) | 2 logic, 1 timeout (125st) | 41 / **74.7** / 125 | 97.3% / **98.0%** / 98.8% | 68.5s / **272.4s** / 480.0s | 35,375 / **73,066** / 110,815 | 1,174,981 / **4,019,798** / 8,032,131 | -0.0202 |
| C8-c-ringbuf-protocol | **entropy** | `qwen3.5-9b` | 0/3 (0%) | 3 timeout (52st) | 41 / **52.0** / 67 | 99.1% / **99.2%** / 99.3% | 480.0s / **480.0s** / 480.0s | 65,106 / **69,814** / 74,163 | 1,270,189 / **1,726,136** / 2,348,410 | -0.0089 |
| C8-c-ringbuf-protocol | **pi** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (54st) | 49 / **56.0** / 60 | 99.0% / **99.2%** / 99.3% | 410.7s / **457.0s** / 480.1s | 63,434 / **66,947** / 69,014 | 1,839,228 / **2,043,947** / 2,364,241 | -0.0105 |
| C8-c-ringbuf-protocol | **entropy-minimal** | `qwen3.5-9b` | 0/3 (0%) | 3 timeout (82st) | 78 / **81.7** / 86 | 99.3% / **99.4%** / 99.5% | 480.0s / **480.0s** / 480.0s | 66,664 / **70,246** / 72,527 | 2,382,075 / **2,672,355** / 3,201,010 | -0.0136 |
| C8-c-ringbuf-protocol | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 3 timeout (79st) | 65 / **79.0** / 87 | 97.3% / **97.9%** / 98.3% | 480.0s / **480.0s** / 480.0s | 75,434 / **81,371** / 91,515 | 2,758,345 / **3,904,174** / 5,013,238 | -0.0198 |
| C8-c-ringbuf-protocol | **claude** | `qwen3.5-9b` | 0/3 (0%) | 3 timeout (77st) | 61 / **76.7** / 98 | 97.9% / **98.3%** / 98.7% | 480.0s / **480.0s** / 480.0s | 85,055 / **85,811** / 86,524 | 3,272,561 / **4,284,813** / 5,802,934 | -0.0217 |
| C9-rust-expr-interpreter | **entropy** | `qwen3.5-9b` | 2/3 (67%) | 1 timeout (6st) | 6 / **44.0** / 66 | 64.7% / **87.3%** / 98.9% | 369.8s / **427.9s** / 480.1s | 9,046 / **57,757** / 86,225 | 23,243 / **1,966,074** / 3,056,899 | 0.6567 |
| C9-rust-expr-interpreter | **pi** | `qwen3.5-9b` | 2/3 (67%) | 1 timeout (108st) | 29 / **58.3** / 108 | 96.6% / **97.7%** / 99.4% | 158.2s / **292.8s** / 480.1s | 43,703 / **59,579** / 89,068 | 645,158 / **2,610,270** / 6,243,162 | 0.6534 |
| C9-rust-expr-interpreter | **claude** | `qwen3.5-9b` | 2/3 (67%) | 1 timeout (72st) | 46 / **57.0** / 72 | 97.1% / **97.5%** / 97.8% | 188.7s / **291.1s** / 480.0s | 63,647 / **79,934** / 111,821 | 2,150,786 / **3,024,760** / 4,414,584 | 0.6514 |
| C9-rust-expr-interpreter | **entropy-minimal** | `qwen3.5-9b` | 1/3 (33%) | 2 logic | 33 / **42.7** / 51 | 95.2% / **97.1%** / 98.6% | 185.6s / **336.8s** / 448.1s | 37,382 / **50,723** / 64,493 | 599,235 / **1,134,696** / 1,589,129 | 0.3275 |
| C9-rust-expr-interpreter | **opencode** | `qwen3.5-9b` | 0/3 (0%) | 1 logic, 2 timeout (74st) | 71 / **74.3** / 76 | 97.3% / **97.9%** / 98.2% | 355.5s / **438.5s** / 480.0s | 76,329 / **80,276** / 85,819 | 3,214,397 / **3,497,667** / 3,774,762 | -0.0178 |
| S1-cold-question | **entropy** | `qwen3.5-9b` | 3/3 (100%) | — | 6 / **8.0** / 10 | 74.9% / **81.6%** / 86.9% | 9.2s / **13.1s** / 18.9s | 10,625 / **16,614** / 27,263 | 41,364 / **97,035** / 191,944 | 0.9995 |
| S1-cold-question | **pi** | `qwen3.5-9b` | 3/3 (100%) | — | 6 / **11.3** / 20 | 69.3% / **78.9%** / 90.5% | 10.8s / **15.3s** / 19.9s | 14,309 / **20,977** / 26,543 | 59,937 / **113,359** / 200,673 | 0.9994 |
| S1-cold-question | **entropy-minimal** | `qwen3.5-9b` | 3/3 (100%) | — | 21 / **22.3** / 24 | 91.0% / **92.1%** / 92.7% | 23.1s / **26.4s** / 31.0s | 19,587 / **21,459** / 25,171 | 195,411 / **242,189** / 312,417 | 0.9988 |
| S1-cold-question | **opencode** | `qwen3.5-9b` | 2/3 (67%) | 1 harness-err | 10 / **11.3** / 14 | 86.5% / **87.7%** / 89.6% | 21.7s / **26.8s** / 29.6s | 26,173 / **38,713** / 49,607 | 190,741 / **312,458** / 461,071 | 0.6651 |
| S1-cold-question | **claude** | `qwen3.5-9b` | 1/3 (33%) | 2 timeout (69st) | 43 / **61.3** / 95 | 39.6% / **61.8%** / 76.2% | 246.1s / **402.1s** / 480.1s | 114,057 / **121,778** / 126,818 | 1,454,244 / **1,969,633** / 2,549,779 | 0.3234 |
| S2-multi-read-explore | **entropy** | `qwen3.5-9b` | 3/3 (100%) | — | 5 / **9.0** / 16 | 62.8% / **75.9%** / 91.4% | 38.8s / **51.0s** / 68.2s | 47,380 / **63,510** / 83,873 | 154,986 / **427,898** / 957,179 | 0.9978 |
| S2-multi-read-explore | **opencode** | `qwen3.5-9b` | 3/3 (100%) | — | 5 / **12.7** / 27 | 32.6% / **54.7%** / 83.4% | 31.2s / **72.2s** / 150.3s | 84,693 / **101,144** / 112,390 | 131,585 / **582,204** / 1,379,488 | 0.9971 |
| S2-multi-read-explore | **entropy-minimal** | `qwen3.5-9b` | 3/3 (100%) | — | 11 / **20.7** / 32 | 86.9% / **90.7%** / 93.8% | 40.7s / **44.8s** / 48.2s | 37,443 / **57,477** / 72,016 | 533,038 / **593,709** / 706,489 | 0.9970 |
| S2-multi-read-explore | **pi** | `qwen3.5-9b` | 3/3 (100%) | — | 9 / **15.3** / 26 | 78.2% / **84.1%** / 93.2% | 34.1s / **43.2s** / 52.2s | 83,410 / **86,868** / 89,090 | 408,069 / **675,413** / 1,163,759 | 0.9966 |
| S2-multi-read-explore | **claude** | `qwen3.5-9b` | 0/3 (0%) | 3 timeout (71st) | 52 / **70.7** / 92 | 40.1% / **51.7%** / 64.3% | 480.0s / **480.0s** / 480.0s | 102,220 / **103,130** / 104,690 | 644,748 / **1,106,974** / 1,776,883 | -0.0056 |
| S3-long-context-pressure | **entropy-minimal** | `qwen3.5-9b` | 3/3 (100%) | — | 4 / **10.7** / 18 | 65.5% / **81.9%** / 91.5% | 19.3s / **24.7s** / 34.4s | 3,497 / **8,065** / 14,502 | 8,470 / **58,991** / 129,937 | 0.9997 |
| S3-long-context-pressure | **entropy** | `qwen3.5-9b` | 3/3 (100%) | — | 4 / **5.3** / 7 | 3.8% / **34.7%** / 75.5% | 36.0s / **39.3s** / 44.7s | 29,049 / **62,745** / 90,299 | 113,324 / **151,175** / 205,642 | 0.9992 |
| S3-long-context-pressure | **pi** | `qwen3.5-9b` | 3/3 (100%) | — | 6 / **8.3** / 12 | 21.4% / **52.5%** / 70.9% | 34.3s / **46.6s** / 70.4s | 83,299 / **94,208** / 104,189 | 167,747 / **365,975** / 604,639 | 0.9982 |
| S3-long-context-pressure | **opencode** | `qwen3.5-9b` | 3/3 (100%) | — | 6 / **9.3** / 15 | 12.7% / **31.5%** / 67.3% | 60.0s / **98.1s** / 144.0s | 112,758 / **119,197** / 127,623 | 150,287 / **367,429** / 782,473 | 0.9981 |
| S3-long-context-pressure | **claude** | `qwen3.5-9b` | 0/3 (0%) | 1 ctx-err, 2 timeout (58st) | 34 / **49.7** / 80 | 38.3% / **45.1%** / 56.0% | 202.1s / **387.4s** / 480.1s | 111,001 / **116,734** / 125,467 | 824,485 / **1,635,170** / 3,052,278 | -0.0082 |
| S4-multi-turn-fix | **entropy-minimal** | `qwen3.5-9b` | 3/3 (100%) | — | 20 / **27.7** / 38 | 94.7% / **95.9%** / 97.5% | 58.0s / **84.7s** / 109.2s | 14,025 / **20,227** / 24,656 | 185,591 / **373,708** / 523,732 | 0.9981 |
| S4-multi-turn-fix | **entropy** | `qwen3.5-9b` | 3/3 (100%) | — | 18 / **22.7** / 25 | 94.4% / **95.6%** / 96.3% | 68.9s / **109.5s** / 130.4s | 15,295 / **28,066** / 37,363 | 175,517 / **438,692** / 598,347 | 0.9978 |
| S4-multi-turn-fix | **pi** | `qwen3.5-9b` | 3/3 (100%) | — | 13 / **20.3** / 33 | 90.8% / **93.3%** / 96.9% | 47.9s / **75.0s** / 126.6s | 24,881 / **30,923** / 40,689 | 238,691 / **481,744** / 918,136 | 0.9976 |
| S4-multi-turn-fix | **claude** | `qwen3.5-9b` | 3/3 (100%) | — | 13 / **14.0** / 15 | 90.4% / **91.2%** / 91.9% | 56.1s / **66.6s** / 73.4s | 62,644 / **68,179** / 72,148 | 661,271 / **783,681** / 889,321 | 0.9961 |
| S4-multi-turn-fix | **opencode** | `qwen3.5-9b` | 3/3 (100%) | — | 18 / **33.3** / 59 | 92.8% / **94.9%** / 97.1% | 78.0s / **204.5s** / 450.8s | 28,908 / **56,729** / 97,464 | 330,573 / **1,547,648** / 3,547,545 | 0.9921 |
| S5-compaction-retention | **entropy** | `qwen3.5-9b` | 3/3 (100%) | — | 2 / **2.3** / 3 | 13.4% / **37.0%** / 73.0% | 5.3s / **6.6s** / 7.8s | 3,515 / **6,657** / 8,229 | 7,279 / **8,609** / 9,275 | 1.0000 |
| S5-compaction-retention | **entropy-minimal** | `qwen3.5-9b` | 3/3 (100%) | — | 2 / **5.3** / 12 | 36.9% / **67.2%** / 92.5% | 4.1s / **8.0s** / 13.5s | 1,938 / **2,962** / 4,903 | 2,608 / **14,624** / 38,549 | 0.9999 |
| S5-compaction-retention | **opencode** | `qwen3.5-9b` | 3/3 (100%) | — | 4 / **6.0** / 7 | 67.2% / **77.3%** / 83.3% | 15.0s / **25.1s** / 33.4s | 8,295 / **10,334** / 13,713 | 29,646 / **49,020** / 61,391 | 0.9997 |
| S5-compaction-retention | **claude** | `qwen3.5-9b` | 0/3 (0%) | 3 ctx-err | 4 / **4.0** / 4 | — | 5.4s / **5.5s** / 5.5s | 20,839 / **20,839** / 20,840 | 20,839 / **20,839** / 20,840 | -0.0001 |
| S5-compaction-retention | **pi** | `qwen3.5-9b` | 0/3 (0%) | 3 logic | 3 / **3.3** / 4 | 2.1% / **4.4%** / 6.9% | 21.0s / **27.2s** / 34.3s | 66,045 / **66,124** / 66,226 | 67,997 / **69,173** / 71,471 | -0.0004 |
| S6-lsp-refactor | **entropy-minimal** | `qwen3.5-9b` | 3/3 (100%) | — | 15 / **18.7** / 21 | 93.1% / **94.4%** / 95.5% | 30.4s / **34.5s** / 37.2s | 8,749 / **9,653** / 10,587 | 72,380 / **99,939** / 114,483 | 0.9995 |
| S6-lsp-refactor | **pi** | `qwen3.5-9b` | 3/3 (100%) | — | 13 / **17.3** / 23 | 95.8% / **96.0%** / 96.2% | 25.9s / **27.6s** / 29.4s | 6,790 / **7,308** / 7,823 | 58,859 / **86,496** / 115,918 | 0.9995 |
| S6-lsp-refactor | **entropy** | `qwen3.5-9b` | 3/3 (100%) | — | 10 / **16.7** / 22 | 88.6% / **93.6%** / 97.0% | 30.5s / **36.6s** / 44.0s | 8,634 / **10,543** / 11,708 | 52,307 / **116,847** / 171,889 | 0.9994 |
| S6-lsp-refactor | **opencode** | `qwen3.5-9b` | 3/3 (100%) | — | 13 / **20.3** / 27 | 94.9% / **96.8%** / 98.3% | 39.2s / **43.8s** / 47.6s | 14,491 / **17,186** / 20,697 | 151,459 / **276,161** / 356,575 | 0.9986 |
| S6-lsp-refactor | **claude** | `qwen3.5-9b` | 3/3 (100%) | — | 18 / **23.0** / 27 | 83.9% / **91.7%** / 95.8% | 59.6s / **71.4s** / 79.8s | 31,343 / **33,935** / 38,940 | 432,800 / **643,689** / 773,518 | 0.9967 |

### Overall Harness Rollup (Min / Avg / Max Across All Runs)

| Harness | Model | Pass | Logic Fail | Max-Steps | Ctx Err | Timeout (Avg Steps) | Harness Err | Steps (Min / Avg / Max) | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **entropy** | `qwen3.5-9b` | 27/48 (56.2%) | 11 | 4 | 0 | 6 (51.2) | 0 | 2 / **36.9** / 100 | 3.8% / **84.9%** / 99.3% | 5.3s / **202.7s** / 480.1s | 7,279 / **1,152,862** / 4,357,950 | 0.5566 |
| **entropy-minimal** | `qwen3.5-9b` | 25/48 (52.1%) | 15 | 1 | 0 | 6 (72.2) | 1 | 2 / **36.0** / 100 | 36.9% / **92.0%** / 99.5% | 4.1s / **179.7s** / 480.0s | 2,608 / **803,052** / 4,083,420 | 0.5167 |
| **pi** | `qwen3.5-9b` | 23/48 (47.9%) | 14 | 0 | 0 | 11 (65.5) | 0 | 3 / **32.5** / 108 | 2.1% / **86.3%** / 99.4% | 10.8s / **185.8s** / 480.1s | 58,859 / **1,037,950** / 6,243,162 | 0.4739 |
| **opencode** | `qwen3.5-9b` | 18/48 (37.5%) | 16 | 0 | 0 | 13 (92.7) | 1 | 4 / **50.9** / 167 | 12.7% / **87.6%** / 98.9% | 15.0s / **241.1s** / 480.0s | 29,646 / **1,832,700** / 6,847,775 | 0.3657 |
| **claude** | `qwen3.5-9b` | 14/48 (29.2%) | 11 | 0 | 4 | 19 (88.7) | 0 | 4 / **62.6** / 136 | 38.3% / **87.6%** / 99.2% | 5.4s / **295.6s** / 480.1s | 20,839 / **3,122,006** / 8,850,507 | 0.2759 |

## Visual Range Charts (Avg Bar + Thin Min–Max Whisker)

Legend: `█` = average (mean), `├────┼────┤` = thin line spanning `min` to `max` (`┼` = average).

### Overall Across Scenarios
```text
Cache Hit %:
  entropy          [█├══════════════════════════┼────┤]  min 3.8% | avg 84.9% | max 99.3%
  entropy-minimal  [████████████├═════════════════┼──┤]  min 36.9% | avg 92.0% | max 99.5%
  pi               [█├══════════════════════════┼────┤]  min 2.1% | avg 86.3% | max 99.4%
  opencode         [████├════════════════════════┼───┤]  min 12.7% | avg 87.6% | max 98.9%
  claude           [█████████████├═══════════════┼───┤]  min 38.3% | avg 87.6% | max 99.2%

Elapsed Time (s):
  entropy          [├═════════════┼──────────────────┤]  min 5.3s | avg 202.7s | max 480.1s
  entropy-minimal  [├═══════════┼────────────────────┤]  min 4.1s | avg 179.7s | max 480.0s
  pi               [█├═══════════┼───────────────────┤]  min 10.8s | avg 185.8s | max 480.1s
  opencode         [█├═══════════════┼───────────────┤]  min 15.0s | avg 241.1s | max 480.0s
  claude           [├═══════════════════┼────────────┤]  min 5.4s | avg 295.6s | max 480.1s

Cumulative Prompt Tokens:
  entropy          [├═══┼───────────┤                 ]  min 7.3k | avg 1.15M | max 4.36M
  entropy-minimal  [├══┼───────────┤                  ]  min 2.6k | avg 803.1k | max 4.08M
  pi               [├═══┼──────────────────┤          ]  min 58.9k | avg 1.04M | max 6.24M
  opencode         [├══════┼──────────────────┤       ]  min 29.6k | avg 1.83M | max 6.85M
  claude           [├═══════════┼────────────────────┤]  min 20.8k | avg 3.12M | max 8.85M

```

### Per-Scenario Min / Avg / Max Breakdown
```text
[S1-cold-question]
  entropy         (3/3)  time [├┼                    ] 9.2/13.1/18.9s  cache 74.9%/81.6%/86.9%  tok 41.4k/97.0k/191.9k
  entropy-minimal (3/3)  time [█                     ] 23.1/26.4/31.0s  cache 91.0%/92.1%/92.7%  tok 195.4k/242.2k/312.4k
  pi              (3/3)  time [├┼                    ] 10.8/15.3/19.9s  cache 69.3%/78.9%/90.5%  tok 59.9k/113.4k/200.7k
  opencode        (2/3)  time [█                     ] 21.7/26.8/29.6s  cache 86.5%/87.7%/89.6%  tok 190.7k/312.5k/461.1k
  claude          (1/3)  time [███████████├══════┼──┤] 246.1/402.1/480.1s  cache 39.6%/61.8%/76.2%  tok 1.45M/1.97M/2.55M

[S2-multi-read-explore]
  entropy         (3/3)  time [██┼┤                  ] 38.8/51.0/68.2s  cache 62.8%/75.9%/91.4%  tok 155.0k/427.9k/957.2k
  entropy-minimal (3/3)  time [██                    ] 40.7/44.8/48.2s  cache 86.9%/90.7%/93.8%  tok 533.0k/593.7k/706.5k
  pi              (3/3)  time [█├┼                   ] 34.1/43.2/52.2s  cache 78.2%/84.1%/93.2%  tok 408.1k/675.4k/1.16M
  opencode        (3/3)  time [█├═┼───┤              ] 31.2/72.2/150.3s  cache 32.6%/54.7%/83.4%  tok 131.6k/582.2k/1.38M
  claude          (0/3)  time [██████████████████████] 480.0/480.0/480.0s  cache 40.1%/51.7%/64.3%  tok 644.7k/1.11M/1.78M

[S3-long-context-pressure]
  entropy         (3/3)  time [██                    ] 36.0/39.3/44.7s  cache  3.8%/34.7%/75.5%  tok 113.3k/151.2k/205.6k
  entropy-minimal (3/3)  time [█┼┤                   ] 19.3/24.7/34.4s  cache 65.5%/81.9%/91.5%  tok 8.5k/59.0k/129.9k
  pi              (3/3)  time [██┼┤                  ] 34.3/46.6/70.4s  cache 21.4%/52.5%/70.9%  tok 167.7k/366.0k/604.6k
  opencode        (3/3)  time [███├┼─┤               ] 60.0/98.1/144.0s  cache 12.7%/31.5%/67.3%  tok 150.3k/367.4k/782.5k
  claude          (0/3)  time [█████████├═══════┼───┤] 202.1/387.4/480.1s  cache 38.3%/45.1%/56.0%  tok 824.5k/1.64M/3.05M

[S4-multi-turn-fix]
  entropy         (3/3)  time [███├═┼┤               ] 68.9/109.5/130.4s  cache 94.4%/95.6%/96.3%  tok 175.5k/438.7k/598.3k
  entropy-minimal (3/3)  time [███├┼┤                ] 58.0/84.7/109.2s  cache 94.7%/95.9%/97.5%  tok 185.6k/373.7k/523.7k
  pi              (3/3)  time [██├┼──┤               ] 47.9/75.0/126.6s  cache 90.8%/93.3%/96.9%  tok 238.7k/481.7k/918.1k
  opencode        (3/3)  time [████├═════┼──────────┤] 78.0/204.5/450.8s  cache 92.8%/94.9%/97.1%  tok 330.6k/1.55M/3.55M
  claude          (3/3)  time [███                   ] 56.1/66.6/73.4s  cache 90.4%/91.2%/91.9%  tok 661.3k/783.7k/889.3k

[S5-compaction-retention]
  entropy         (3/3)  time [███├┼┤                ] 5.3/6.6/7.8s  cache 13.4%/37.0%/73.0%  tok 7.3k/8.6k/9.3k
  entropy-minimal (3/3)  time [███├═┼──┤             ] 4.1/8.0/13.5s  cache 36.9%/67.2%/92.5%  tok 2.6k/14.6k/38.5k
  pi              (0/3)  time [█████████████├═══┼───┤] 21.0/27.2/34.3s  cache  2.1%/ 4.4%/ 6.9%  tok 68.0k/69.2k/71.5k
  opencode        (3/3)  time [█████████├═════┼────┤ ] 15.0/25.1/33.4s  cache 67.2%/77.3%/83.3%  tok 29.6k/49.0k/61.4k
  claude          (0/3)  time [████                  ] 5.4/5.5/5.5s  cache —  tok 20.8k/20.8k/20.8k

[S6-lsp-refactor]
  entropy         (3/3)  time [████████├═┼─┤         ] 30.5/36.6/44.0s  cache 88.6%/93.6%/97.0%  tok 52.3k/116.8k/171.9k
  entropy-minimal (3/3)  time [████████├┼┤           ] 30.4/34.5/37.2s  cache 93.1%/94.4%/95.5%  tok 72.4k/99.9k/114.5k
  pi              (3/3)  time [███████┼┤             ] 25.9/27.6/29.4s  cache 95.8%/96.0%/96.2%  tok 58.9k/86.5k/115.9k
  opencode        (3/3)  time [██████████├═┼┤        ] 39.2/43.8/47.6s  cache 94.9%/96.8%/98.3%  tok 151.5k/276.2k/356.6k
  claude          (3/3)  time [████████████████├══┼─┤] 59.6/71.4/79.8s  cache 83.9%/91.7%/95.8%  tok 432.8k/643.7k/773.5k

[C1-rust-bug-hunt]
  entropy         (2/3)  time [████████├═┼┤          ] 187.9/217.3/254.8s  cache 96.7%/97.6%/98.3%  tok 380.4k/723.8k/944.4k
  entropy-minimal (1/3)  time [████├══┼──────┤       ] 87.5/169.7/310.5s  cache 94.2%/96.2%/98.1%  tok 121.0k/504.9k/1.12M
  pi              (2/3)  time [███████├════┼───┤     ] 164.9/270.9/368.8s  cache 97.3%/98.0%/98.3%  tok 512.0k/1.03M/1.44M
  opencode        (0/3)  time [████████├═════┼──────┤] 175.0/318.6/480.0s  cache 95.8%/97.1%/98.6%  tok 637.1k/2.71M/5.65M
  claude          (1/3)  time [█████├══════┼─────┤   ] 107.0/270.5/407.9s  cache 95.3%/97.2%/98.3%  tok 961.5k/3.33M/5.27M

[C2-python-dag-feature]
  pi              (0/3)  time [████████├═════┼──────┤] 193.5/309.9/480.1s  cache 98.7%/98.9%/99.0%  tok 1.90M/2.03M/2.28M
  opencode        (0/3)  time [███████├════════┼────┤] 166.2/375.4/480.0s  cache 98.1%/98.2%/98.4%  tok 1.15M/3.89M/5.75M
  claude          (0/3)  time [████████████████├══┼─┤] 371.5/443.8/480.0s  cache 86.7%/94.9%/99.1%  tok 4.15M/5.92M/7.20M
  entropy         (1/3)  time [█████████████├═┼┤     ] 293.9/341.0/364.9s  cache 98.8%/99.1%/99.3%  tok 2.07M/3.40M/4.13M
  entropy-minimal (0/3)  time [███████├═══════┼─────┤] 155.1/338.1/480.0s  cache 98.5%/98.9%/99.3%  tok 729.0k/2.41M/4.08M

[C3-ts-api-refactor]
  entropy         (2/3)  time [███████████├═══┼───┤  ] 53.4/71.0/92.8s  cache 94.6%/95.2%/95.6%  tok 112.7k/161.4k/232.0k
  entropy-minimal (2/3)  time [███████████├══┼─────┤ ] 54.3/69.5/97.9s  cache 95.0%/95.9%/96.6%  tok 130.3k/143.7k/156.8k
  pi              (1/3)  time [███████████├┼──┤      ] 52.2/59.9/71.0s  cache 95.2%/95.8%/96.3%  tok 126.5k/138.7k/156.1k
  opencode        (1/3)  time [████████████├┼┤       ] 57.9/62.9/66.7s  cache 95.1%/95.5%/96.0%  tok 243.1k/268.6k/307.0k
  claude          (1/3)  time [███████████├═══┼─────┤] 50.9/73.0/101.1s  cache 87.2%/92.4%/95.8%  tok 407.5k/556.8k/723.0k

[C4-rust-wal-compaction]
  entropy         (0/3)  time [██████├┼┤             ] 134.2/159.3/192.4s  cache 85.7%/88.4%/90.0%  tok 443.7k/574.7k/654.1k
  entropy-minimal (0/3)  time [██████├═┼┤            ] 143.3/178.0/195.4s  cache 78.1%/82.4%/85.8%  tok 343.1k/497.4k/718.4k
  pi              (0/3)  time [███├┼                 ] 76.8/81.7/85.4s  cache 95.7%/96.0%/96.7%  tok 221.9k/269.6k/337.2k
  opencode        (0/3)  time [█████├═┼──┤           ] 103.4/158.1/229.6s  cache 89.6%/90.5%/92.0%  tok 480.3k/857.4k/1.23M
  claude          (0/3)  time [████████████████├═┼──┤] 374.8/421.6/480.0s  cache 98.4%/98.6%/98.9%  tok 4.13M/5.97M/8.76M

[C6-python-sqlite-migrations]
  entropy         (0/3)  time [█████├═══════┼─────┤  ] 119.0/291.7/442.1s  cache 93.0%/97.2%/99.3%  tok 265.7k/2.67M/4.36M
  pi              (0/3)  time [██████████████████████] 480.0/480.1/480.1s  cache 98.8%/98.9%/99.0%  tok 2.21M/3.60M/4.38M
  opencode        (0/3)  time [████████┼┤            ] 178.7/188.3/205.3s  cache 97.7%/98.2%/98.9%  tok 987.4k/1.35M/1.92M
  claude          (0/3)  time [███████████├══════┼──┤] 258.2/406.1/480.0s  cache 98.5%/98.9%/99.2%  tok 4.06M/6.81M/8.85M
  entropy-minimal (0/3)  time [██████████├┼          ] 223.1/243.5/256.1s  cache 98.7%/98.8%/99.0%  tok 823.5k/1.29M/1.78M

[C7-ts-async-rate-limiter]
  entropy         (0/3)  time [██████████├════┼─────┤] 221.2/351.8/480.0s  cache 98.2%/98.6%/99.1%  tok 854.3k/1.87M/3.60M
  entropy-minimal (0/3)  time [█████████├═══┼───────┤] 210.8/302.3/480.0s  cache 97.6%/97.9%/98.2%  tok 620.1k/1.24M/2.42M
  pi              (0/3)  time [██├══════┼───────────┤] 52.8/199.4/480.1s  cache 94.2%/96.4%/99.2%  tok 132.4k/837.2k/2.21M
  opencode        (0/3)  time [█████████████████├══┼┤] 395.3/451.8/480.0s  cache 96.0%/96.8%/97.3%  tok 2.04M/2.43M/3.14M
  claude          (0/3)  time [███├════════┼────────┤] 68.5/272.4/480.0s  cache 97.3%/98.0%/98.8%  tok 1.17M/4.02M/8.03M

[C8-c-ringbuf-protocol]
  entropy         (0/3)  time [██████████████████████] 480.0/480.0/480.0s  cache 99.1%/99.2%/99.3%  tok 1.27M/1.73M/2.35M
  pi              (0/3)  time [██████████████████├═┼┤] 410.7/457.0/480.1s  cache 99.0%/99.2%/99.3%  tok 1.84M/2.04M/2.36M
  opencode        (0/3)  time [██████████████████████] 480.0/480.0/480.0s  cache 97.3%/97.9%/98.3%  tok 2.76M/3.90M/5.01M
  claude          (0/3)  time [██████████████████████] 480.0/480.0/480.0s  cache 97.9%/98.3%/98.7%  tok 3.27M/4.28M/5.80M
  entropy-minimal (0/3)  time [██████████████████████] 480.0/480.0/480.0s  cache 99.3%/99.4%/99.5%  tok 2.38M/2.67M/3.20M

[C9-rust-expr-interpreter]
  entropy         (2/3)  time [████████████████├══┼─┤] 369.8/427.9/480.1s  cache 64.7%/87.3%/98.9%  tok 23.2k/1.97M/3.06M
  entropy-minimal (1/3)  time [████████├══════┼────┤ ] 185.6/336.8/448.1s  cache 95.2%/97.1%/98.6%  tok 599.2k/1.13M/1.59M
  pi              (2/3)  time [███████├═════┼───────┤] 158.2/292.8/480.1s  cache 96.6%/97.7%/99.4%  tok 645.2k/2.61M/6.24M
  opencode        (0/3)  time [████████████████├══┼─┤] 355.5/438.5/480.0s  cache 97.3%/97.9%/98.2%  tok 3.21M/3.50M/3.77M
  claude          (2/3)  time [████████├════┼───────┤] 188.7/291.1/480.0s  cache 97.1%/97.5%/97.8%  tok 2.15M/3.02M/4.41M

[C10-python-http-router]
  pi              (0/3)  time [██████████████████████] 480.1/480.1/480.1s  cache 92.7%/97.0%/99.3%  tok 107.5k/2.12M/4.18M
  opencode        (0/3)  time [█████████████████├═┼─┤] 396.2/437.0/480.0s  cache 97.8%/98.2%/98.6%  tok 3.54M/4.89M/6.85M
  claude          (0/3)  time [█████████████├════┼──┤] 294.0/418.0/480.0s  cache 98.7%/98.9%/99.0%  tok 4.57M/6.60M/8.18M
  entropy         (0/3)  time [█████████████├═══┼───┤] 301.4/380.0/480.0s  cache 99.0%/99.0%/99.1%  tok 3.40M/3.56M/3.64M
  entropy-minimal (0/3)  time [████████├══════┼─────┤] 178.6/345.3/480.0s  cache 96.6%/98.2%/99.3%  tok 129.7k/1.23M/1.95M

[C11-ts-crdt-merge]
  entropy         (2/3)  time [███████├════┼──┤      ] 148.7/267.7/353.9s  cache 68.5%/78.6%/90.2%  tok 509.7k/557.6k/590.0k
  entropy-minimal (3/3)  time [███████├┼┤            ] 160.8/188.9/204.7s  cache 83.8%/85.1%/85.9%  tok 195.7k/333.1k/519.9k
  pi              (3/3)  time [████├┼                ] 95.8/106.8/122.3s  cache 90.8%/93.7%/96.7%  tok 72.4k/150.0k/252.0k
  opencode        (0/3)  time [██████████████████████] 470.1/476.7/480.0s  cache 86.4%/88.9%/90.2%  tok 2.14M/2.39M/2.58M
  claude          (3/3)  time [████████├══┼──┤       ] 189.5/240.3/310.0s  cache 98.0%/98.2%/98.4%  tok 2.60M/3.27M/4.62M

```
