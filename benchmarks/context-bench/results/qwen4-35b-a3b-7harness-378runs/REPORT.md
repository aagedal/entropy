# Coding Agent Harness Context-Use Benchmark

Measured via transparent HTTP/SSE recording proxy (`benchmarks/context-bench/proxy.py`) using real server-reported `prompt_tokens`, `cached_tokens`, and exact request tool-schema sizes.

## S1-cold-question: Cold-start coding question
> Prompt: `Explain how Entropy keeps prompt prefixes byte-identical across Stage 1 pruning epochs. Cite the exact file path and function name in 3-5 concise bullet points.`

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 11 | 393 | 1 / 0.3 KB | 13,006 | 71,159 | 84.2% | 22.8s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 7 | 393 | 1 / 0.3 KB | 13,215 | 50,117 | 76.8% | 18.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 393 | 1 / 0.3 KB | 16,017 | 92,051 | 84.3% | 17.1s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 8 | 810 | 1 / 1.0 KB | 9,688 | 40,325 | 76.5% | 12.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 9 | 810 | 1 / 1.0 KB | 8,008 | 39,141 | 82.5% | 10.4s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 8 | 810 | 1 / 1.0 KB | 10,144 | 38,003 | 76.4% | 9.9s |
| **entropy** | `qwen4-35b-a3b` | proxy | 4 | 912 | 4 / 1.8 KB | 16,452 | 39,360 | 60.2% | 15.9s |
| **entropy** | `qwen4-35b-a3b` | proxy | 4 | 912 | 4 / 1.8 KB | 17,373 | 47,176 | 66.1% | 13.7s |
| **entropy** | `qwen4-35b-a3b` | proxy | 4 | 912 | 4 / 1.8 KB | 11,612 | 26,225 | 61.5% | 12.5s |
| **freehand** | `qwen4-35b-a3b` | proxy | 8 | 1,020 | 1 / 1.6 KB | 16,849 | 73,186 | 80.2% | 24.8s |
| **freehand** | `qwen4-35b-a3b` | proxy | 11 | 1,022 | 1 / 1.6 KB | 23,001 | 131,450 | 85.4% | 34.7s |
| **freehand** | `qwen4-35b-a3b` | proxy | 9 | 1,022 | 1 / 1.6 KB | 20,916 | 104,105 | 82.1% | 26.6s |
| **pi** | `qwen4-35b-a3b` | proxy | 5 | 1,372 | 4 / 3.0 KB | 10,869 | 34,811 | 70.0% | 8.7s |
| **pi** | `qwen4-35b-a3b` | proxy | 4 | 1,372 | 4 / 3.0 KB | 12,804 | 35,531 | 68.6% | 8.1s |
| **pi** | `qwen4-35b-a3b` | proxy | 5 | 1,372 | 4 / 3.0 KB | 12,656 | 41,031 | 73.2% | 8.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 9 | 6,581 | 12 / 13.6 KB | 26,380 | 137,674 | 81.0% | 28.5s |
| **opencode** | `qwen4-35b-a3b` | proxy | 8 | 6,581 | 12 / 13.6 KB | 30,230 | 129,470 | 77.5% | 25.4s |
| **opencode** | `qwen4-35b-a3b` | proxy | 6 | 6,581 | 12 / 13.6 KB | 23,648 | 90,248 | 74.5% | 15.5s |
| **claude** | `qwen4-35b-a3b` | proxy | 11 | 20,670 | 21 / 59.6 KB | 39,271 | 336,267 | 80.1% | 60.6s |
| **claude** | `qwen4-35b-a3b` | proxy | 13 | 20,670 | 21 / 59.6 KB | 45,975 | 452,431 | 90.9% | 71.6s |
| **claude** | `qwen4-35b-a3b` | proxy | 42 | 20,672 | 21 / 59.6 KB | 59,133 | 1,454,821 | 89.7% | 207.9s |

## S2-multi-read-explore: Multi-file codebase trace (5-10 tool calls)
> Prompt: `Trace how a tool call flows from SSE stream parsing through approval checks, lifecycle hooks, tool execution, and chat persistence in crates/entropy/src/. List each file and function in execution order.`

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 21 | 394 | 1 / 0.3 KB | 35,660 | 347,841 | 91.2% | PASS | 62.3s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 11 | 394 | 1 / 0.3 KB | 19,285 | 101,309 | 83.0% | PASS | 28.1s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 17 | 394 | 1 / 0.3 KB | 25,730 | 214,712 | 89.1% | PASS | 31.9s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 18 | 811 | 1 / 1.0 KB | 30,291 | 280,943 | 89.7% | PASS | 45.0s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 17 | 811 | 1 / 1.0 KB | 29,421 | 240,103 | 88.1% | PASS | 39.0s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 13 | 811 | 1 / 1.0 KB | 20,104 | 127,688 | 85.0% | PASS | 32.8s |
| **entropy** | `qwen4-35b-a3b` | proxy | 13 | 913 | 4 / 1.8 KB | 44,923 | 306,602 | 86.7% | PASS | 73.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 17 | 913 | 4 / 1.8 KB | 47,848 | 435,700 | 90.3% | PASS | 80.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 11 | 913 | 4 / 1.8 KB | 36,412 | 231,229 | 85.8% | PASS | 58.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 33 | 1,021 | 1 / 1.6 KB | 49,371 | 819,835 | 95.5% | PASS | 158.9s |
| **freehand** | `qwen4-35b-a3b` | proxy | 19 | 1,025 | 1 / 1.6 KB | 42,406 | 502,892 | 92.6% | PASS | 85.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 14 | 1,025 | 1 / 1.6 KB | 26,585 | 182,653 | 87.4% | PASS | 56.4s |
| **pi** | `qwen4-35b-a3b` | proxy | 14 | 1,373 | 4 / 3.0 KB | 49,963 | 419,511 | 88.3% | PASS | 39.4s |
| **pi** | `qwen4-35b-a3b` | proxy | 12 | 1,373 | 4 / 3.0 KB | 48,066 | 357,122 | 87.3% | PASS | 42.4s |
| **pi** | `qwen4-35b-a3b` | proxy | 11 | 1,373 | 4 / 3.0 KB | 53,143 | 379,873 | 86.7% | PASS | 36.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 22 | 6,582 | 12 / 13.6 KB | 58,512 | 603,687 | 90.7% | PASS | 66.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 22 | 6,582 | 12 / 13.6 KB | 73,753 | 794,536 | 91.1% | PASS | 81.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 20 | 6,582 | 12 / 13.6 KB | 93,571 | 1,208,415 | 92.7% | PASS | 90.2s |
| **claude** | `qwen4-35b-a3b` | proxy | 81 | 20,667 | 21 / 59.6 KB | 101,860 | 4,133,589 | 90.2% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 91 | 20,668 | 21 / 59.6 KB | 82,176 | 4,177,118 | 91.2% | PASS | 423.7s |
| **claude** | `qwen4-35b-a3b` | proxy | 29 | 20,670 | 21 / 59.6 KB | 124,560 | 2,565,627 | 88.7% | PASS | 277.4s |

## S3-long-context-pressure: Long-session context pressure (broad survey)
> Prompt: `Inspect every Rust source file in crates/entropy/src/ and produce a concise Markdown table with columns: Module, Key Public Types, Role in Context/Reliability.`

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 4 | 389 | 1 / 0.3 KB | 11,039 | 20,774 | 48.7% | PASS | 20.1s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 7 | 389 | 1 / 0.3 KB | 16,707 | 59,164 | 73.4% | PASS | 22.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 6 | 389 | 1 / 0.3 KB | 16,968 | 47,182 | 71.1% | PASS | 44.0s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 5 | 806 | 1 / 1.0 KB | 10,052 | 26,638 | 62.2% | PASS | 34.3s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 7 | 806 | 1 / 1.0 KB | 13,207 | 38,448 | 68.4% | PASS | 22.7s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 5 | 806 | 1 / 1.0 KB | 7,468 | 22,772 | 71.3% | PASS | 18.4s |
| **entropy** | `qwen4-35b-a3b` | proxy | 2 | 908 | 4 / 1.8 KB | 6,456 | 7,364 | 13.4% | PASS | 20.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 7 | 908 | 4 / 1.8 KB | 29,158 | 96,609 | 74.1% | PASS | 50.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 14 | 908 | 4 / 1.8 KB | 35,164 | 158,586 | 64.7% | PASS | 79.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 7 | 1,018 | 1 / 1.6 KB | 24,997 | 84,523 | 75.9% | PASS | 63.4s |
| **freehand** | `qwen4-35b-a3b` | proxy | 19 | 1,020 | 1 / 1.6 KB | 20,792 | 184,942 | 92.8% | PASS | 74.5s |
| **freehand** | `qwen4-35b-a3b` | proxy | 7 | 1,022 | 1 / 1.6 KB | 12,584 | 52,104 | 79.5% | PASS | 35.3s |
| **pi** | `qwen4-35b-a3b` | proxy | 7 | 1,368 | 4 / 3.0 KB | 25,864 | 92,645 | 73.1% | PASS | 29.4s |
| **pi** | `qwen4-35b-a3b` | proxy | 7 | 1,368 | 4 / 3.0 KB | 22,665 | 101,445 | 82.1% | PASS | 47.9s |
| **pi** | `qwen4-35b-a3b` | proxy | 6 | 1,368 | 4 / 3.0 KB | 15,384 | 60,330 | 78.0% | PASS | 25.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 7 | 6,577 | 12 / 13.6 KB | 34,933 | 123,682 | 72.8% | PASS | 68.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 7 | 6,577 | 12 / 13.6 KB | 30,186 | 110,656 | 75.4% | PASS | 52.6s |
| **opencode** | `qwen4-35b-a3b` | proxy | 7 | 6,577 | 12 / 13.6 KB | 20,174 | 82,073 | 76.6% | PASS | 34.5s |
| **claude** | `qwen4-35b-a3b` | proxy | 67 | 20,662 | 21 / 59.6 KB | 58,411 | 2,091,328 | 86.9% | PASS | 350.8s |
| **claude** | `qwen4-35b-a3b` | proxy | 16 | 20,664 | 21 / 59.6 KB | 51,470 | 562,687 | 87.6% | PASS | 171.6s |
| **claude** | `qwen4-35b-a3b` | proxy | 69 | 20,664 | 21 / 59.6 KB | 100,228 | 2,790,213 | 88.1% | FAIL [timeout] (timeout (480s)) | 480.0s |

## S4-multi-turn-fix: Multi-turn edit & debug fix (isolated repo copy)
> **Prompt:** Two unit tests in `crates/entropy/src/context.rs` are failing (`cargo test -p entropy --lib context::tests`). 1. Run `cargo test -p entropy --lib context::tests` to inspect both failures. 2. Read the relevant implementation and test code in `crates/entropy/src/context.rs`. 3. Fix both root causes with minimal targeted edits, and add a unit test named `token_calibrator_ignores_tiny_estimates` in `context::tests` verifying that `TokenCalibrator::record(100, 500)` leaves `ratio()` equal to `1.0`. 4. Re-run `cargo test -p entropy --lib context::tests` to confirm all tests pass, then summarize your fix briefly.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 9 | 469 | 1 / 0.3 KB | 8,434 | 44,310 | 85.8% | PASS | 41.9s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 7 | 471 | 1 / 0.3 KB | 6,519 | 26,413 | 81.3% | PASS | 39.6s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 13 | 471 | 1 / 0.3 KB | 9,561 | 74,397 | 90.5% | PASS | 51.3s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 10 | 910 | 1 / 1.0 KB | 8,056 | 52,230 | 87.2% | PASS | 34.0s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 11 | 911 | 1 / 1.0 KB | 8,034 | 59,900 | 87.9% | PASS | 38.3s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 9 | 913 | 1 / 1.0 KB | 8,554 | 53,169 | 86.1% | PASS | 34.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 14 | 1,077 | 1 / 1.6 KB | 22,710 | 192,502 | 92.4% | PASS | 85.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 13 | 1,080 | 1 / 1.6 KB | 17,343 | 150,389 | 91.1% | PASS | 54.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 10 | 1,082 | 1 / 1.6 KB | 12,309 | 78,917 | 90.8% | PASS | 57.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 9 | 1,413 | 7 / 3.3 KB | 11,395 | 67,597 | 87.7% | PASS | 47.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 7 | 1,414 | 7 / 3.3 KB | 26,244 | 134,872 | 82.3% | PASS | 51.1s |
| **entropy** | `qwen4-35b-a3b` | proxy | 11 | 1,415 | 7 / 3.3 KB | 14,974 | 106,869 | 91.9% | PASS | 71.1s |
| **pi** | `qwen4-35b-a3b` | proxy | 10 | 1,499 | 4 / 2.9 KB | 9,857 | 62,246 | 87.7% | PASS | 33.6s |
| **pi** | `qwen4-35b-a3b` | proxy | 9 | 1,500 | 4 / 2.9 KB | 22,614 | 164,182 | 87.5% | PASS | 40.0s |
| **pi** | `qwen4-35b-a3b` | proxy | 9 | 1,500 | 4 / 2.9 KB | 8,035 | 52,467 | 88.9% | PASS | 31.7s |
| **opencode** | `qwen4-35b-a3b` | proxy | 11 | 6,555 | 12 / 13.6 KB | 19,978 | 146,392 | 88.3% | PASS | 50.4s |
| **opencode** | `qwen4-35b-a3b` | proxy | 16 | 6,557 | 12 / 13.6 KB | 25,263 | 271,142 | 94.0% | PASS | 58.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 13 | 6,561 | 12 / 13.6 KB | 29,653 | 225,927 | 90.7% | PASS | 105.3s |
| **claude** | `qwen4-35b-a3b` | proxy | 12 | 19,282 | 21 / 59.6 KB | 36,595 | 351,033 | 90.8% | PASS | 70.8s |
| **claude** | `qwen4-35b-a3b` | proxy | 15 | 19,282 | 21 / 59.6 KB | 42,039 | 485,749 | 93.2% | PASS | 120.1s |
| **claude** | `qwen4-35b-a3b` | proxy | 13 | 19,288 | 21 / 59.6 KB | 37,190 | 385,653 | 91.8% | PASS | 83.8s |

## S5-compaction-retention: Tight-window compaction & fact retention audit (16k ctx)
> **Prompt:** Read these five files in `crates/entropy/src/` and verify the exact numeric value of each constant plus a 1-sentence role summary of the file: 1) `crates/entropy/src/engine/mod.rs` -> `MAX_STEPS`, 2) `crates/entropy/src/subagent/mod.rs` -> `MAX_SUBAGENT_STEPS`, 3) `crates/entropy/src/wire/mod.rs` -> `DEFAULT_STREAM_IDLE_TIMEOUT` (seconds), 4) `crates/entropy/src/tools/workspace.rs` -> `MAX_READ_LINES`, 5) `crates/entropy/src/mcp/mod.rs` -> `LAZY_MCP_THRESHOLD`. Output a concise 5-bullet list with exact `CONSTANT = VALUE` pairs.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 3 | 514 | 1 / 0.3 KB | 3,000 | 5,488 | 49.3% | PASS | 6.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 3 | 514 | 1 / 0.3 KB | 1,863 | 3,383 | 68.9% | PASS | 4.3s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 4 | 514 | 1 / 0.3 KB | 2,286 | 5,515 | 73.5% | PASS | 4.8s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 4 | 931 | 1 / 1.0 KB | 4,075 | 9,972 | 61.1% | PASS | 5.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 5 | 931 | 1 / 1.0 KB | 3,757 | 13,375 | 80.2% | PASS | 15.4s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 3 | 931 | 1 / 1.0 KB | 2,678 | 5,092 | 68.1% | PASS | 4.9s |
| **entropy** | `qwen4-35b-a3b` | proxy | 3 | 1,033 | 4 / 1.8 KB | 4,717 | 9,116 | 55.5% | PASS | 8.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 2 | 1,033 | 4 / 1.8 KB | 8,097 | 9,130 | 24.4% | PASS | 6.7s |
| **entropy** | `qwen4-35b-a3b` | proxy | 3 | 1,033 | 4 / 1.8 KB | 5,572 | 11,751 | 64.1% | PASS | 4.9s |
| **freehand** | `qwen4-35b-a3b` | proxy | 2 | 1,141 | 1 / 1.6 KB | 3,597 | 4,738 | 42.1% | PASS | 7.3s |
| **freehand** | `qwen4-35b-a3b` | proxy | 2 | 1,143 | 1 / 1.6 KB | 2,302 | 3,445 | 52.9% | PASS | 4.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 3 | 1,143 | 1 / 1.6 KB | 2,741 | 5,640 | 67.7% | PASS | 6.2s |
| **pi** | `qwen4-35b-a3b` | proxy | 3 | 1,493 | 4 / 3.0 KB | 3,126 | 6,735 | 60.6% | PASS | 5.7s |
| **pi** | `qwen4-35b-a3b` | proxy | 3 | 1,493 | 4 / 3.0 KB | 5,463 | 10,177 | 64.4% | PASS | 5.7s |
| **pi** | `qwen4-35b-a3b` | proxy | 3 | 1,493 | 4 / 3.0 KB | 6,106 | 9,511 | 56.8% | PASS | 6.5s |
| **opencode** | `qwen4-35b-a3b` | proxy | 4 | 6,702 | 12 / 13.6 KB | 12,639 | 27,638 | 25.3% | PASS | 13.6s |
| **opencode** | `qwen4-35b-a3b` | proxy | 4 | 6,702 | 12 / 13.6 KB | 9,604 | 24,594 | 89.8% | PASS | 8.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 4 | 6,702 | 12 / 13.6 KB | 11,969 | 26,588 | 77.9% | PASS | 12.6s |
| **claude** | `qwen4-35b-a3b` | proxy | 3 | 20,788 | 21 / 59.6 KB | 28,216 | 75,800 | 66.5% | PASS | 35.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 3 | 20,788 | 21 / 59.6 KB | 23,422 | 65,707 | 65.5% | PASS | 16.3s |
| **claude** | `qwen4-35b-a3b` | proxy | 2 | 20,789 | 21 / 59.6 KB | 162,579 | 183,368 | — | PASS | 63.9s |

## S6-lsp-refactor: Cross-file semantic LSP rename refactor (7-file Rust crate)
> **Prompt:** Perform two cross-file semantic refactors in this Rust crate (use the `lsp` tool's `rename` op if available, or edit carefully): 1. Rename `TokenBudget::compute_budget` to `calculate_allowance` across the crate — do NOT rename `LegacyPolicy::compute_budget` or change the `"compute_budget"` string literal in `BUDGET_METRIC_NAME` or metric labels. 2. Rename struct `SlotEntry` to `CacheSlot` across all files. 3. Run `cargo test` to verify all tests pass, then summarize your changes briefly.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 6 | 437 | 1 / 0.3 KB | 4,019 | 12,984 | 80.5% | PASS | 13.3s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 6 | 439 | 1 / 0.3 KB | 5,324 | 17,198 | 79.9% | PASS | 16.2s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 6 | 440 | 1 / 0.3 KB | 5,063 | 15,168 | 76.3% | PASS | 13.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 5 | 875 | 1 / 1.0 KB | 4,275 | 14,459 | 73.9% | PASS | 9.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 7 | 876 | 1 / 1.0 KB | 3,635 | 16,087 | 82.8% | PASS | 7.7s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 6 | 877 | 1 / 1.0 KB | 3,496 | 12,505 | 73.1% | PASS | 9.1s |
| **freehand** | `qwen4-35b-a3b` | proxy | 6 | 1,043 | 1 / 1.6 KB | 6,131 | 22,290 | 82.3% | PASS | 16.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 8 | 1,043 | 1 / 1.6 KB | 8,480 | 35,707 | 85.7% | PASS | 24.7s |
| **freehand** | `qwen4-35b-a3b` | proxy | 6 | 1,048 | 1 / 1.6 KB | 6,240 | 21,553 | 81.7% | PASS | 16.5s |
| **pi** | `qwen4-35b-a3b` | proxy | 5 | 1,463 | 4 / 2.9 KB | 5,317 | 17,061 | 78.5% | PASS | 14.9s |
| **pi** | `qwen4-35b-a3b` | proxy | 5 | 1,463 | 4 / 2.9 KB | 4,717 | 15,439 | 85.2% | PASS | 13.0s |
| **pi** | `qwen4-35b-a3b` | proxy | 6 | 1,466 | 4 / 2.9 KB | 5,223 | 21,124 | 83.4% | PASS | 8.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 5 | 1,601 | 8 / 4.0 KB | 6,340 | 20,431 | 83.3% | PASS | 17.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 10 | 1,601 | 8 / 4.0 KB | 6,297 | 44,203 | 92.3% | PASS | 21.2s |
| **entropy** | `qwen4-35b-a3b` | proxy | 8 | 1,602 | 8 / 4.0 KB | 6,488 | 33,886 | 88.0% | PASS | 27.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 11 | 6,521 | 12 / 13.6 KB | 15,789 | 117,671 | 95.7% | PASS | 41.1s |
| **opencode** | `qwen4-35b-a3b` | proxy | 9 | 6,523 | 12 / 13.6 KB | 14,923 | 84,520 | 86.3% | PASS | 35.0s |
| **opencode** | `qwen4-35b-a3b` | proxy | 8 | 6,523 | 12 / 13.6 KB | 14,148 | 71,938 | 94.3% | PASS | 35.9s |
| **claude** | `qwen4-35b-a3b` | proxy | 7 | 19,249 | 21 / 59.6 KB | 26,396 | 159,183 | 84.1% | PASS | 38.7s |
| **claude** | `qwen4-35b-a3b` | proxy | 7 | 19,249 | 21 / 59.6 KB | 30,101 | 175,292 | 84.2% | PASS | 55.8s |
| **claude** | `qwen4-35b-a3b` | proxy | 9 | 19,253 | 21 / 59.6 KB | 30,622 | 221,632 | 87.7% | PASS | 57.9s |

## C1-rust-bug-hunt: Unlocalized cross-module bug hunt (Rust scheduler, hidden grading)
> **Prompt:** This Rust crate (`sched_bench`) implements a priority job scheduler with a token-bucket rate limiter, concurrency permits, anti-starvation aging, and retry handling. Run `cargo test` — two high-level integration tests are failing due to interacting bugs across the codebase:
> 1. Frequent polling under sub-interval ticks causes permanent token starvation instead of accumulating elapsed refill time cleanly.
> 2. Cancelled or retried running jobs leak concurrency permits, eventually stalling dispatch.
> 3. Under continuous High-priority traffic, Low-priority jobs that exceed `max_wait_ms` remain starved instead of being promoted ahead of fresh High-priority arrivals.
>
> Investigate the crate, fix all underlying root causes cleanly (without weakening or hardcoding around the tests), ensure `cargo test` passes, and summarize your root-cause fixes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 11 | 482 | 1 / 0.3 KB | 22,316 | 110,878 | 93.5% | PASS | 118.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 17 | 482 | 1 / 0.3 KB | 26,897 | 297,788 | 95.1% | PASS | 102.5s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 483 | 1 / 0.3 KB | 14,128 | 78,225 | 91.1% | PASS | 58.4s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 9 | 922 | 1 / 1.0 KB | 9,220 | 49,291 | 83.0% | PASS | 99.8s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 127 | 922 | 1 / 1.0 KB | 58,512 | 3,852,492 | 99.1% | PASS | 253.3s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 7 | 922 | 1 / 1.0 KB | 8,681 | 35,825 | 79.0% | PASS | 16.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 16 | 1,087 | 1 / 1.6 KB | 23,684 | 255,510 | 94.5% | PASS | 78.7s |
| **freehand** | `qwen4-35b-a3b` | proxy | 17 | 1,089 | 1 / 1.6 KB | 49,921 | 477,575 | 97.1% | PASS | 298.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 26 | 1,097 | 1 / 1.6 KB | 59,692 | 968,056 | 98.1% | PASS | 338.4s |
| **pi** | `qwen4-35b-a3b` | proxy | 11 | 1,510 | 4 / 2.9 KB | 16,090 | 87,722 | 86.1% | PASS | 69.9s |
| **pi** | `qwen4-35b-a3b` | proxy | 18 | 1,510 | 4 / 2.9 KB | 22,587 | 233,409 | 96.8% | PASS | 112.2s |
| **pi** | `qwen4-35b-a3b` | proxy | 10 | 1,511 | 4 / 2.9 KB | 10,093 | 70,597 | 90.6% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 5 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling sched_bench v0.1.0 (/tmp/entropy-bench-pi-5qjrrpob/sched_bench) \|     Finished `test` profile [unopti) | 23.2s |
| **entropy** | `qwen4-35b-a3b` | proxy | 14 | 1,642 | 8 / 4.0 KB | 19,591 | 162,215 | 94.5% | PASS | 90.2s |
| **entropy** | `qwen4-35b-a3b` | proxy | 12 | 1,644 | 8 / 4.0 KB | 22,441 | 145,409 | 89.3% | PASS | 116.1s |
| **entropy** | `qwen4-35b-a3b` | proxy | 11 | 1,645 | 8 / 4.0 KB | 23,855 | 150,032 | 95.5% | PASS | 128.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 15 | 6,565 | 12 / 13.6 KB | 31,959 | 298,445 | 94.7% | PASS | 138.4s |
| **opencode** | `qwen4-35b-a3b` | proxy | 16 | 6,565 | 12 / 13.6 KB | 36,793 | 345,414 | 95.6% | PASS | 179.2s |
| **opencode** | `qwen4-35b-a3b` | proxy | 23 | 6,567 | 12 / 13.6 KB | 67,043 | 628,381 | 96.2% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 12 | 19,290 | 21 / 59.6 KB | 49,934 | 425,563 | 92.9% | PASS | 197.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 13 | 19,296 | 21 / 59.6 KB | 63,886 | 485,097 | 90.9% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 9 | 19,298 | 21 / 59.6 KB | 69,608 | 331,269 | 88.0% | FAIL [timeout] (timeout (480s)) | 480.0s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 14 | 787 | 1 / 0.3 KB | 20,568 | 182,706 | 97.0% | PASS | 117.5s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 13 | 788 | 1 / 0.3 KB | 44,482 | 374,653 | 98.1% | PASS | 299.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 14 | 789 | 1 / 0.3 KB | 18,181 | 165,316 | 96.7% | PASS | 99.9s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 17 | 1,230 | 1 / 1.0 KB | 14,146 | 165,854 | 92.6% | PASS | 105.2s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 16 | 1,230 | 1 / 1.0 KB | 16,957 | 163,567 | 94.2% | PASS | 103.0s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 13 | 1,232 | 1 / 1.0 KB | 13,919 | 116,476 | 88.3% | PASS | 92.8s |
| **freehand** | `qwen4-35b-a3b` | proxy | 9 | 1,395 | 1 / 1.6 KB | 15,855 | 82,040 | 93.8% | PASS | 81.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 15 | 1,400 | 1 / 1.6 KB | 25,029 | 231,586 | 96.3% | PASS | 127.1s |
| **freehand** | `qwen4-35b-a3b` | proxy | 10 | 1,403 | 1 / 1.6 KB | 18,004 | 103,137 | 94.5% | PASS | 93.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 17 | 1,732 | 7 / 3.3 KB | 21,127 | 250,535 | 97.5% | FAIL [logic] (tests failed:   File "/tmp/entropy-bench-entropy-yv97yyuo/dagbuild/tests/test_hidden_grading.py", line 30, in run_b \|     raise RuntimeError("boom in b") \| RuntimeError: boom in b \|  \| -------------------------------------------------) | 120.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 13 | 1,733 | 7 / 3.3 KB | 15,569 | 132,819 | 96.4% | PASS | 85.2s |
| **entropy** | `qwen4-35b-a3b` | proxy | 11 | 1,734 | 7 / 3.3 KB | 16,922 | 122,125 | 95.9% | PASS | 93.5s |
| **pi** | `qwen4-35b-a3b` | proxy | 15 | 1,818 | 4 / 2.9 KB | 17,716 | 180,145 | 97.7% | FAIL [logic] (tests failed:     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^ \| AssertionError: Items in the second set but not the first: \| 'c' \|  \| ---------------------------------------------------------------------- \| Ran 20 tests in 0.011s \|  ) | 97.5s |
| **pi** | `qwen4-35b-a3b` | proxy | 15 | 1,819 | 4 / 2.9 KB | 16,686 | 177,953 | 96.6% | PASS | 84.8s |
| **pi** | `qwen4-35b-a3b` | proxy | 24 | 1,819 | 4 / 2.9 KB | 26,002 | 421,345 | 98.6% | PASS | 147.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 19 | 6,872 | 12 / 13.6 KB | 30,917 | 418,254 | 96.8% | PASS | 150.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 33 | 6,876 | 12 / 13.6 KB | 49,270 | 1,057,877 | 98.7% | PASS | 297.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 27 | 6,876 | 12 / 13.6 KB | 36,040 | 677,549 | 98.2% | PASS | 192.9s |
| **claude** | `qwen4-35b-a3b` | proxy | 12 | 19,598 | 21 / 59.6 KB | 36,934 | 350,976 | 90.5% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 28 | 19,600 | 21 / 59.6 KB | 68,205 | 1,384,991 | 97.5% | PASS | 334.5s |
| **claude** | `qwen4-35b-a3b` | proxy | 18 | 19,600 | 21 / 59.6 KB | 67,765 | 993,592 | 97.4% | PASS | 375.4s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 17 | 998 | 1 / 0.3 KB | 14,444 | 181,932 | 97.6% | PASS | 83.6s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 9 | 999 | 1 / 0.3 KB | 11,872 | 69,238 | 94.0% | PASS | 63.8s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 1,001 | 1 / 0.3 KB | 10,778 | 63,396 | 93.2% | PASS | 56.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 8 | 1,439 | 1 / 1.0 KB | 7,951 | 44,353 | 82.6% | PASS | 65.9s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 8 | 1,440 | 1 / 1.0 KB | 8,262 | 42,695 | 84.2% | PASS | 46.5s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 11 | 1,440 | 1 / 1.0 KB | 8,758 | 58,167 | 87.9% | PASS | 79.7s |
| **freehand** | `qwen4-35b-a3b` | proxy | 16 | 1,604 | 1 / 1.6 KB | 19,261 | 195,908 | 96.0% | PASS | 94.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 13 | 1,605 | 1 / 1.6 KB | 17,295 | 152,093 | 95.1% | PASS | 81.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 10 | 1,606 | 1 / 1.6 KB | 11,032 | 70,862 | 92.9% | PASS | 47.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 13 | 1,940 | 7 / 3.3 KB | 11,199 | 103,903 | 94.2% | PASS | 45.9s |
| **entropy** | `qwen4-35b-a3b` | proxy | 12 | 1,943 | 7 / 3.3 KB | 12,221 | 88,568 | 94.1% | PASS | 58.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 9 | 1,944 | 7 / 3.3 KB | 10,910 | 64,007 | 91.8% | PASS | 48.4s |
| **pi** | `qwen4-35b-a3b` | proxy | 11 | 2,027 | 4 / 2.9 KB | 11,406 | 81,930 | 93.0% | PASS | 49.1s |
| **pi** | `qwen4-35b-a3b` | proxy | 9 | 2,028 | 4 / 2.9 KB | 10,904 | 63,952 | 92.0% | PASS | 50.1s |
| **pi** | `qwen4-35b-a3b` | proxy | 10 | 2,028 | 4 / 2.9 KB | 9,966 | 63,948 | 92.2% | PASS | 42.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 16 | 7,082 | 12 / 13.6 KB | 25,927 | 262,742 | 95.1% | PASS | 119.7s |
| **opencode** | `qwen4-35b-a3b` | proxy | 20 | 7,082 | 12 / 13.6 KB | 27,080 | 382,612 | 96.9% | PASS | 127.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 8 | 7,084 | 12 / 13.6 KB | 18,719 | 75,024 | 84.9% | FAIL [logic] (node --test failed:       at Test.postRun (node:internal/test_runner/test:1542:19) \|       at Test.run (node:internal/test_runner/test:1467:12) \|       at async Test.processPendingSubtests (node:internal/test_runner/test:974:7) { \|     gene) | 67.5s |
| **claude** | `qwen4-35b-a3b` | proxy | 17 | 19,809 | 21 / 59.6 KB | 50,660 | 681,904 | 94.1% | PASS | 221.9s |
| **claude** | `qwen4-35b-a3b` | proxy | 17 | 19,809 | 21 / 59.6 KB | 40,606 | 544,637 | 95.4% | PASS | 145.4s |
| **claude** | `qwen4-35b-a3b` | proxy | 16 | 19,811 | 21 / 59.6 KB | 45,067 | 562,826 | 94.8% | PASS | 154.1s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 18 | 845 | 1 / 0.3 KB | 15,747 | 187,449 | 91.1% | PASS | 73.8s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 13 | 845 | 1 / 0.3 KB | 15,850 | 134,080 | 78.5% | PASS | 120.0s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 16 | 845 | 1 / 0.3 KB | 13,460 | 131,322 | 88.6% | PASS | 100.8s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 11 | 1,285 | 1 / 1.0 KB | 11,682 | 77,147 | 86.8% | PASS | 111.1s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 14 | 1,286 | 1 / 1.0 KB | 13,993 | 116,626 | 92.9% | PASS | 134.4s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 35 | 1,288 | 1 / 1.0 KB | 18,320 | 386,908 | 90.6% | PASS | 150.7s |
| **freehand** | `qwen4-35b-a3b` | proxy | 12 | 1,450 | 1 / 1.6 KB | 21,888 | 170,217 | 95.6% | PASS | 111.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 12 | 1,450 | 1 / 1.6 KB | 27,349 | 160,569 | 94.3% | PASS | 172.8s |
| **freehand** | `qwen4-35b-a3b` | proxy | 42 | 1,451 | 1 / 1.6 KB | 35,474 | 747,434 | 72.4% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 44 | 1,788 | 7 / 3.3 KB | 19,341 | 621,965 | 87.5% | PASS | 183.1s |
| **entropy** | `qwen4-35b-a3b` | proxy | 27 | 1,788 | 7 / 3.3 KB | 15,848 | 330,419 | 88.0% | PASS | 143.4s |
| **entropy** | `qwen4-35b-a3b` | proxy | 32 | 1,789 | 7 / 3.3 KB | 19,289 | 384,118 | 77.3% | PASS | 360.2s |
| **pi** | `qwen4-35b-a3b` | proxy | 16 | 1,873 | 4 / 2.9 KB | 17,262 | 176,199 | 95.6% | FAIL [logic] (hidden/smoke tests failed:    = note: `#[warn(unused_mut)]` (part of `#[warn(unused)]`) on by default \|  \| warning: `miniwal` (test "invariants") generated 1 warning (run `cargo fix --test "invariants" -p miniwal` to apply 1 suggestion) \|    Compi) | 83.8s |
| **pi** | `qwen4-35b-a3b` | proxy | 13 | 1,874 | 4 / 2.9 KB | 20,513 | 173,242 | 96.3% | FAIL [logic] (hidden/smoke tests failed:     \|                                                         ^^^^^^^^ \|     \| \|     = note: see issue #130366 <https://github.com/rust-lang/rust/issues/130366> for more information \|  \| Some errors have detailed explana) | 106.0s |
| **pi** | `qwen4-35b-a3b` | proxy | 18 | 1,875 | 4 / 2.9 KB | 17,971 | 229,592 | 97.0% | PASS | 89.7s |
| **opencode** | `qwen4-35b-a3b` | proxy | 32 | 6,928 | 12 / 13.6 KB | 20,891 | 459,794 | 83.2% | PASS | 260.2s |
| **opencode** | `qwen4-35b-a3b` | proxy | 9 | 6,930 | 12 / 13.6 KB | 21,617 | 102,724 | 66.2% | FAIL [harness-err] (hidden/smoke tests failed:    = note: `#[warn(dead_code)]` (part of `#[warn(unused)]`) on by default \|  \| warning: `miniwal` (lib test) generated 2 warnings (1 duplicate) (run `cargo fix --lib -p miniwal --tests` to apply 1 suggestion) \| warning: ) | 126.7s |
| **opencode** | `qwen4-35b-a3b` | proxy | 38 | 6,930 | 12 / 13.6 KB | 20,867 | 521,570 | 81.7% | PASS | 398.3s |
| **claude** | `qwen4-35b-a3b` | proxy | 3 | 19,653 | 21 / 59.6 KB | 23,709 | 63,405 | 63.0% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 15 | 19,657 | 21 / 59.6 KB | 76,348 | 745,650 | 92.8% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 4 | 19,657 | 21 / 59.6 KB | 23,824 | 87,199 | 73.0% | FAIL [timeout] (timeout (480s)) | 480.0s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 22 | 851 | 1 / 0.3 KB | 24,147 | 388,201 | 98.5% | PASS | 145.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 18 | 851 | 1 / 0.3 KB | 20,073 | 228,820 | 97.8% | PASS | 118.0s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 15 | 852 | 1 / 0.3 KB | 23,559 | 230,425 | 97.3% | PASS | 150.7s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 8 | 1,290 | 1 / 1.0 KB | 11,146 | 51,788 | 80.5% | PASS | 70.5s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 6 | 1,291 | 1 / 1.0 KB | 7,898 | 26,490 | 70.3% | PASS | 50.7s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 11 | 1,292 | 1 / 1.0 KB | 14,966 | 101,169 | 85.6% | PASS | 108.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 16 | 1,456 | 1 / 1.6 KB | 30,667 | 291,984 | 96.9% | PASS | 172.4s |
| **freehand** | `qwen4-35b-a3b` | proxy | 20 | 1,457 | 1 / 1.6 KB | 26,916 | 320,147 | 97.5% | PASS | 149.8s |
| **freehand** | `qwen4-35b-a3b` | proxy | 19 | 1,457 | 1 / 1.6 KB | 37,964 | 444,081 | 98.0% | PASS | 232.7s |
| **entropy** | `qwen4-35b-a3b` | proxy | 30 | 1,792 | 7 / 3.3 KB | 34,841 | 580,543 | 98.3% | PASS | 203.8s |
| **entropy** | `qwen4-35b-a3b` | proxy | 18 | 1,792 | 7 / 3.3 KB | 14,647 | 172,577 | 96.4% | PASS | 69.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 15 | 1,794 | 7 / 3.3 KB | 17,136 | 166,303 | 96.2% | PASS | 94.6s |
| **pi** | `qwen4-35b-a3b` | proxy | 10 | 1,879 | 4 / 2.9 KB | 10,569 | 64,689 | 93.1% | FAIL [logic] (hidden/smoke tests failed:     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ \| AssertionError: {'applied': [], 'pending': [2], 'drifted': [1]} != {'applied': [1], 'pending': [2], 'drifted': [1]} \| - {'applied': [], 'dri) | 50.5s |
| **pi** | `qwen4-35b-a3b` | proxy | 19 | 1,880 | 4 / 2.9 KB | 17,146 | 224,093 | 97.3% | PASS | 89.1s |
| **pi** | `qwen4-35b-a3b` | proxy | 17 | 1,881 | 4 / 2.9 KB | 19,096 | 207,411 | 95.8% | PASS | 106.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 16 | 6,933 | 12 / 13.6 KB | 28,748 | 314,051 | 96.3% | PASS | 140.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 15 | 6,935 | 12 / 13.6 KB | 29,849 | 291,223 | 95.7% | PASS | 148.0s |
| **opencode** | `qwen4-35b-a3b` | proxy | 21 | 6,935 | 12 / 13.6 KB | 39,561 | 530,712 | 96.1% | PASS | 222.8s |
| **claude** | `qwen4-35b-a3b` | proxy | 15 | 19,660 | 21 / 59.6 KB | 66,129 | 738,771 | 96.5% | PASS | 362.4s |
| **claude** | `qwen4-35b-a3b` | proxy | 29 | 19,662 | 21 / 59.6 KB | 79,772 | 1,605,087 | 94.7% | PASS | 449.8s |
| **claude** | `qwen4-35b-a3b` | proxy | 21 | 19,664 | 21 / 59.6 KB | 66,293 | 1,099,270 | 90.0% | PASS | 377.1s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 14 | 850 | 1 / 0.3 KB | 27,153 | 227,018 | 97.9% | PASS | 174.9s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 850 | 1 / 0.3 KB | 20,894 | 111,304 | 96.5% | PASS | 133.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 11 | 851 | 1 / 0.3 KB | 25,498 | 155,452 | 96.8% | PASS | 161.9s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 13 | 1,289 | 1 / 1.0 KB | 11,344 | 93,869 | 92.7% | PASS | 63.7s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 13 | 1,290 | 1 / 1.0 KB | 10,066 | 85,822 | 89.4% | FAIL [logic] (hidden/smoke tests failed:       at startSubtestAfterBootstrap (node:internal/test_runner/harness:387:17) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 900, \|     expected: 500, \|     operator: 'strictEqual', \|     dif) | 77.8s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 18 | 1,290 | 1 / 1.0 KB | 11,709 | 131,012 | 92.9% | PASS | 99.8s |
| **freehand** | `qwen4-35b-a3b` | proxy | 14 | 1,456 | 1 / 1.6 KB | 24,535 | 211,932 | 95.5% | PASS | 122.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 21 | 1,458 | 1 / 1.6 KB | 31,958 | 383,368 | 96.4% | PASS | 163.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 23 | 1,459 | 1 / 1.6 KB | 44,563 | 621,894 | 98.1% | PASS | 273.1s |
| **entropy** | `qwen4-35b-a3b` | proxy | 12 | 1,793 | 7 / 3.3 KB | 12,969 | 106,666 | 95.0% | PASS | 61.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 20 | 1,795 | 7 / 3.3 KB | 14,276 | 195,670 | 96.3% | PASS | 72.1s |
| **entropy** | `qwen4-35b-a3b` | proxy | 10 | 1,795 | 7 / 3.3 KB | 44,476 | 266,975 | 98.1% | PASS | 315.6s |
| **pi** | `qwen4-35b-a3b` | proxy | 8 | 1,875 | 4 / 2.9 KB | 9,826 | 52,420 | 84.2% | PASS | 43.3s |
| **pi** | `qwen4-35b-a3b` | proxy | 10 | 1,877 | 4 / 2.9 KB | 11,206 | 70,543 | 93.2% | PASS | 53.4s |
| **pi** | `qwen4-35b-a3b` | proxy | 28 | 1,878 | 4 / 2.9 KB | 19,105 | 347,420 | 97.7% | PASS | 93.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 16 | 6,933 | 12 / 13.6 KB | 29,393 | 331,553 | 96.6% | PASS | 149.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 13 | 6,935 | 12 / 13.6 KB | 27,667 | 236,257 | 95.2% | PASS | 135.6s |
| **opencode** | `qwen4-35b-a3b` | proxy | 18 | 6,937 | 12 / 13.6 KB | 26,117 | 298,881 | 95.5% | PASS | 117.1s |
| **claude** | `qwen4-35b-a3b` | proxy | 3 | 19,663 | 21 / 59.6 KB | 23,287 | 62,970 | 64.0% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 14 | 19,663 | 21 / 59.6 KB | 55,502 | 593,492 | 95.4% | PASS | 278.1s |
| **claude** | `qwen4-35b-a3b` | proxy | 16 | 19,665 | 21 / 59.6 KB | 66,120 | 715,253 | 96.6% | PASS | 362.8s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 30 | 913 | 1 / 0.3 KB | 35,547 | 667,580 | 98.7% | PASS | 217.8s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 17 | 913 | 1 / 0.3 KB | 24,947 | 268,518 | 97.8% | PASS | 149.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 29 | 914 | 1 / 0.3 KB | 41,761 | 650,398 | 98.6% | PASS | 259.4s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 20 | 1,353 | 1 / 1.0 KB | 14,545 | 193,269 | 94.7% | PASS | 91.4s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 34 | 1,355 | 1 / 1.0 KB | 40,836 | 772,337 | 98.1% | FAIL [logic] (hidden C tests failed: test_hidden_grading: tests/test_hidden_grading.c:44: test_hidden_2_varint_roundtrip_and_overflow: Assertion `consumed == (int)n' failed.) | 320.8s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 70 | 1,355 | 1 / 1.0 KB | 47,369 | 1,882,591 | 98.8% | PASS | 249.4s |
| **freehand** | `qwen4-35b-a3b` | proxy | 26 | 1,517 | 1 / 1.6 KB | 73,385 | 1,078,733 | 96.4% | PASS | 420.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 31 | 1,523 | 1 / 1.6 KB | 32,472 | 566,016 | 98.1% | PASS | 178.1s |
| **freehand** | `qwen4-35b-a3b` | proxy | 28 | 1,524 | 1 / 1.6 KB | 66,650 | 1,031,635 | 98.9% | PASS | 451.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 34 | 1,856 | 7 / 3.3 KB | 36,161 | 735,347 | 98.7% | PASS | 217.8s |
| **entropy** | `qwen4-35b-a3b` | proxy | 21 | 1,856 | 7 / 3.3 KB | 18,057 | 216,818 | 97.5% | PASS | 101.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 20 | 1,857 | 7 / 3.3 KB | 22,253 | 323,909 | 98.1% | FAIL [logic] (hidden C tests failed: test_hidden_grading: tests/test_hidden_grading.c:121: test_hidden_4_garbage_resync_and_bad_checksum_recovery: Assertion `frame_pop(&rb, &fr, &stats) == FRAME_OK' failed.) | 126.9s |
| **pi** | `qwen4-35b-a3b` | proxy | 42 | 1,942 | 4 / 2.9 KB | 27,795 | 698,624 | 98.7% | PASS | 150.6s |
| **pi** | `qwen4-35b-a3b` | proxy | 23 | 1,943 | 4 / 2.9 KB | 22,375 | 319,469 | 98.0% | PASS | 126.5s |
| **pi** | `qwen4-35b-a3b` | proxy | 26 | 1,943 | 4 / 2.9 KB | 24,388 | 428,885 | 97.5% | PASS | 140.7s |
| **opencode** | `qwen4-35b-a3b` | proxy | 30 | 6,998 | 12 / 13.6 KB | 44,733 | 865,801 | 98.2% | PASS | 248.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 45 | 6,998 | 12 / 13.6 KB | 46,658 | 1,379,715 | 98.9% | PASS | 270.2s |
| **opencode** | `qwen4-35b-a3b` | proxy | 19 | 7,002 | 12 / 13.6 KB | 39,075 | 438,384 | 97.7% | PASS | 236.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 8 | 19,722 | 21 / 59.6 KB | 46,122 | 235,746 | 89.8% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 26 | 19,726 | 21 / 59.6 KB | 73,777 | 1,423,622 | 95.3% | PASS | 439.8s |
| **claude** | `qwen4-35b-a3b` | proxy | 7 | 19,728 | 21 / 59.6 KB | 45,964 | 198,698 | 88.6% | FAIL [timeout] (timeout (480s)) | 480.0s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 25 | 976 | 1 / 0.3 KB | 33,996 | 560,556 | 97.6% | PASS | 166.2s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 16 | 977 | 1 / 0.3 KB | 35,952 | 318,583 | 97.2% | PASS | 212.8s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 977 | 1 / 0.3 KB | 22,611 | 122,905 | 93.2% | PASS | 114.3s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 7 | 1,415 | 1 / 1.0 KB | 10,487 | 55,093 | 80.9% | PASS | 53.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 15 | 1,415 | 1 / 1.0 KB | 13,495 | 140,043 | 90.9% | PASS | 75.2s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 10 | 1,417 | 1 / 1.0 KB | 11,912 | 80,295 | 85.3% | PASS | 55.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 15 | 1,579 | 1 / 1.6 KB | 35,665 | 337,394 | 95.6% | PASS | 170.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 24 | 1,583 | 1 / 1.6 KB | 54,334 | 824,909 | 97.7% | PASS | 289.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 12 | 1,586 | 1 / 1.6 KB | 31,440 | 191,984 | 95.2% | PASS | 180.2s |
| **pi** | `qwen4-35b-a3b` | proxy | 8 | 2,004 | 4 / 2.9 KB | 14,213 | 74,554 | 89.3% | PASS | 52.9s |
| **pi** | `qwen4-35b-a3b` | proxy | 19 | 2,004 | 4 / 2.9 KB | 20,967 | 292,328 | 96.7% | PASS | 93.7s |
| **pi** | `qwen4-35b-a3b` | proxy | 17 | 2,005 | 4 / 2.9 KB | 16,818 | 217,460 | 95.7% | PASS | 62.9s |
| **entropy** | `qwen4-35b-a3b` | proxy | 14 | 2,137 | 8 / 4.0 KB | 19,458 | 194,376 | 93.9% | PASS | 82.3s |
| **entropy** | `qwen4-35b-a3b` | proxy | 12 | 2,138 | 8 / 4.0 KB | 16,392 | 141,251 | 94.0% | FAIL [logic] (hidden/smoke tests failed: test result: FAILED. 5 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s \|  \|  \|    Compiling minilang v0.1.0 (/tmp/entropy-bench-entropy-hg9ftfw7/minilang) \|     Finished `test` profile [unoptim) | 68.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 17 | 2,139 | 8 / 4.0 KB | 25,799 | 289,156 | 93.3% | PASS | 131.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 21 | 7,058 | 12 / 13.6 KB | 38,653 | 500,377 | 96.3% | PASS | 175.8s |
| **opencode** | `qwen4-35b-a3b` | proxy | 19 | 7,060 | 12 / 13.6 KB | 31,487 | 397,468 | 96.1% | PASS | 132.7s |
| **opencode** | `qwen4-35b-a3b` | proxy | 33 | 7,062 | 12 / 13.6 KB | 55,571 | 1,087,008 | 98.0% | PASS | 308.5s |
| **claude** | `qwen4-35b-a3b` | proxy | 24 | 19,784 | 21 / 59.6 KB | 79,251 | 1,347,563 | 96.3% | PASS | 417.4s |
| **claude** | `qwen4-35b-a3b` | proxy | 4 | 19,786 | 21 / 59.6 KB | 27,658 | 89,900 | 70.0% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 17 | 19,788 | 21 / 59.6 KB | 54,523 | 680,567 | 92.5% | FAIL [timeout] (timeout (480s)) | 480.0s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 11 | 847 | 1 / 0.3 KB | 22,155 | 152,482 | 98.1% | PASS | 148.0s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 848 | 1 / 0.3 KB | 23,965 | 143,486 | 97.8% | PASS | 160.2s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 9 | 849 | 1 / 0.3 KB | 13,976 | 65,852 | 96.0% | PASS | 88.3s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 8 | 1,286 | 1 / 1.0 KB | 6,585 | 30,240 | 82.6% | PASS | 85.8s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 16 | 1,287 | 1 / 1.0 KB | 15,447 | 144,989 | 95.3% | PASS | 118.7s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 21 | 1,288 | 1 / 1.0 KB | 15,335 | 205,754 | 94.0% | FAIL [logic] (hidden/smoke tests failed:     self.assertEqual(router.handle(Request.from_raw("GET", "/users/me")).body, "static:me") \|     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ \| AssertionError: 'param:me' != 's) | 121.5s |
| **freehand** | `qwen4-35b-a3b` | proxy | 8 | 1,447 | 1 / 1.6 KB | 23,841 | 103,020 | 95.7% | PASS | 151.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 31 | 1,453 | 1 / 1.6 KB | 50,700 | 900,413 | 98.3% | PASS | 289.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 9 | 1,458 | 1 / 1.6 KB | 14,492 | 73,938 | 94.3% | PASS | 81.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 13 | 1,789 | 7 / 3.3 KB | 15,596 | 123,439 | 95.6% | PASS | 90.4s |
| **entropy** | `qwen4-35b-a3b` | proxy | 10 | 1,789 | 7 / 3.3 KB | 28,689 | 193,257 | 98.0% | PASS | 193.6s |
| **entropy** | `qwen4-35b-a3b` | proxy | 12 | 1,790 | 7 / 3.3 KB | 17,224 | 128,676 | 97.1% | PASS | 104.1s |
| **pi** | `qwen4-35b-a3b` | proxy | 8 | 1,873 | 4 / 2.9 KB | 12,515 | 62,590 | 94.2% | PASS | 69.8s |
| **pi** | `qwen4-35b-a3b` | proxy | 10 | 1,874 | 4 / 2.9 KB | 11,700 | 70,492 | 94.9% | FAIL [logic] (hidden/smoke tests failed: Traceback (most recent call last): \|   File "/tmp/entropy-bench-pi-_dk0dn7e/routekit/tests/test_hidden_grading.py", line 90, in test_hidden_3_middleware_onion_order_wraps_errors_and_404 \|     self.assertEqual(r4.header(") | 64.5s |
| **pi** | `qwen4-35b-a3b` | proxy | 12 | 1,875 | 4 / 2.9 KB | 14,288 | 106,771 | 96.6% | PASS | 83.5s |
| **opencode** | `qwen4-35b-a3b` | proxy | 19 | 6,931 | 12 / 13.6 KB | 27,834 | 350,469 | 96.7% | PASS | 140.0s |
| **opencode** | `qwen4-35b-a3b` | proxy | 18 | 6,931 | 12 / 13.6 KB | 38,023 | 447,113 | 97.6% | PASS | 221.3s |
| **opencode** | `qwen4-35b-a3b` | proxy | 16 | 6,933 | 12 / 13.6 KB | 31,962 | 328,062 | 96.8% | PASS | 172.7s |
| **claude** | `qwen4-35b-a3b` | proxy | 3 | 19,657 | 21 / 59.6 KB | 22,007 | 61,723 | 64.9% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 18 | 19,659 | 21 / 59.6 KB | 41,449 | 566,734 | 94.7% | PASS | 419.8s |
| **claude** | `qwen4-35b-a3b` | proxy | 25 | 19,661 | 21 / 59.6 KB | 64,672 | 1,254,837 | 97.5% | PASS | 319.6s |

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
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 8 | 902 | 1 / 0.3 KB | 9,753 | 40,701 | 91.3% | PASS | 50.6s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 10 | 903 | 1 / 0.3 KB | 10,439 | 63,268 | 93.3% | PASS | 50.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 14 | 905 | 1 / 0.3 KB | 10,906 | 106,248 | 96.0% | PASS | 59.8s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 25 | 1,343 | 1 / 1.0 KB | 17,577 | 261,557 | 95.5% | PASS | 87.0s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 27 | 1,343 | 1 / 1.0 KB | 14,743 | 281,454 | 96.4% | PASS | 105.2s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 8 | 1,345 | 1 / 1.0 KB | 7,558 | 40,215 | 82.2% | FAIL [logic] (hidden/smoke tests failed:       at startSubtestAfterBootstrap (node:internal/test_runner/harness:387:17) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 1, \|     expected: 0, \|     operator: 'strictEqual', \|     diff: ') | 40.7s |
| **freehand** | `qwen4-35b-a3b` | proxy | 15 | 1,504 | 1 / 1.6 KB | 30,059 | 199,370 | 80.9% | PASS | 253.4s |
| **freehand** | `qwen4-35b-a3b` | proxy | 22 | 1,511 | 1 / 1.6 KB | 33,681 | 398,954 | 82.2% | PASS | 246.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 11 | 1,514 | 1 / 1.6 KB | 22,794 | 165,042 | 96.5% | PASS | 135.1s |
| **entropy** | `qwen4-35b-a3b` | proxy | 16 | 1,846 | 7 / 3.3 KB | 12,298 | 133,477 | 95.7% | PASS | 58.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 23 | 1,847 | 7 / 3.3 KB | 14,595 | 242,355 | 97.2% | FAIL [logic] (hidden/smoke tests failed:       at startSubtestAfterBootstrap (node:internal/test_runner/harness:387:17) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 1, \|     expected: 0, \|     operator: 'strictEqual', \|     diff: ') | 70.5s |
| **entropy** | `qwen4-35b-a3b` | proxy | 9 | 1,847 | 7 / 3.3 KB | 8,110 | 45,410 | 87.8% | FAIL [logic] (hidden/smoke tests failed:       at startSubtestAfterBootstrap (node:internal/test_runner/harness:387:17) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 1, \|     expected: 0, \|     operator: 'strictEqual', \|     diff: ') | 29.9s |
| **pi** | `qwen4-35b-a3b` | proxy | 8 | 1,931 | 4 / 2.9 KB | 9,274 | 48,934 | 89.9% | PASS | 38.2s |
| **pi** | `qwen4-35b-a3b` | proxy | 14 | 1,932 | 4 / 2.9 KB | 11,433 | 109,079 | 95.5% | PASS | 53.9s |
| **pi** | `qwen4-35b-a3b` | proxy | 9 | 1,932 | 4 / 2.9 KB | 7,997 | 47,597 | 90.0% | PASS | 29.4s |
| **opencode** | `qwen4-35b-a3b` | proxy | 14 | 6,988 | 12 / 13.6 KB | 20,008 | 179,166 | 84.4% | PASS | 105.1s |
| **opencode** | `qwen4-35b-a3b` | proxy | 21 | 6,988 | 12 / 13.6 KB | 20,576 | 287,646 | 84.6% | PASS | 137.0s |
| **opencode** | `qwen4-35b-a3b` | proxy | 29 | 6,988 | 12 / 13.6 KB | 20,686 | 384,020 | 88.3% | PASS | 186.1s |
| **claude** | `qwen4-35b-a3b` | proxy | 20 | 19,715 | 21 / 59.6 KB | 65,170 | 943,715 | 95.4% | FAIL [logic] (hidden/smoke tests failed:       at startSubtestAfterBootstrap (node:internal/test_runner/harness:387:17) { \|     generatedMessage: true, \|     code: 'ERR_ASSERTION', \|     actual: 1, \|     expected: 0, \|     operator: 'strictEqual', \|     diff: ') | 431.4s |
| **claude** | `qwen4-35b-a3b` | proxy | 12 | 19,717 | 21 / 59.6 KB | 82,821 | 602,859 | 88.3% | FAIL [timeout] (timeout (480s)) | 480.0s |
| **claude** | `qwen4-35b-a3b` | proxy | 13 | 19,717 | 21 / 59.6 KB | 65,863 | 574,013 | 95.8% | PASS | 369.3s |

## L1-256k-ledger-audit: Large-codebase settlement audit & bug hunt (~150k tok corpus, 256k ctx, hidden grading)
> **Prompt:** This repository (`ledgerflow`) is a multi-region payment settlement and reconciliation platform with a full specification in `docs/SETTLEMENT_SPEC_V2.md`, 36 regional policy modules under `policies/`, and a production incident capture in `logs/settlement_incident.log`.
>
> Run `python3 -m unittest discover -s tests` — the smoke tests are failing due to multiple specification violations and an unimplemented audit summary endpoint:
> 1. Read `docs/SETTLEMENT_SPEC_V2.md` completely (do not skip the later sections — critical rules for rounding, idempotency, reconciliation, and audit summaries are spread across the spec).
> 2. Inspect `logs/settlement_incident.log` and the relevant modules in `core/` and `policies/` to pinpoint all three production root causes.
> 3. Fix all underlying bugs in `core/money.py`, `core/ledger.py`, and `core/reconcile.py`, and implement `generate_audit_summary(...)` in `core/audit.py` strictly per Section 11 of `docs/SETTLEMENT_SPEC_V2.md`.
> 4. Re-run `python3 -m unittest discover -s tests` to confirm everything passes, then summarize your fixes concisely.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 11 | 573 | 1 / 0.3 KB | 49,198 | 334,467 | 88.0% | PASS | 87.2s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 13 | 574 | 1 / 0.3 KB | 44,409 | 413,773 | 91.9% | PASS | 101.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 15 | 574 | 1 / 0.3 KB | 27,634 | 248,093 | 92.4% | PASS | 75.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 11 | 1,012 | 1 / 1.0 KB | 24,545 | 181,660 | 88.2% | PASS | 51.0s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 12 | 1,013 | 1 / 1.0 KB | 21,119 | 180,948 | 89.5% | PASS | 51.4s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 9 | 1,014 | 1 / 1.0 KB | 26,473 | 155,865 | 83.5% | PASS | 40.3s |
| **freehand** | `qwen4-35b-a3b` | proxy | 7 | 1,182 | 1 / 1.6 KB | 42,239 | 204,122 | 82.1% | PASS | 57.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 18 | 1,185 | 1 / 1.6 KB | 47,247 | 603,011 | 94.7% | PASS | 138.4s |
| **freehand** | `qwen4-35b-a3b` | proxy | 13 | 1,185 | 1 / 1.6 KB | 44,559 | 403,361 | 91.6% | PASS | 101.4s |
| **entropy** | `qwen4-35b-a3b` | proxy | 10 | 1,516 | 7 / 3.3 KB | 41,408 | 321,749 | 87.9% | PASS | 50.7s |
| **entropy** | `qwen4-35b-a3b` | proxy | 14 | 1,518 | 7 / 3.3 KB | 60,956 | 569,159 | 91.6% | PASS | 126.2s |
| **entropy** | `qwen4-35b-a3b` | proxy | 16 | 1,519 | 7 / 3.3 KB | 50,034 | 610,595 | 93.7% | PASS | 98.2s |
| **pi** | `qwen4-35b-a3b` | proxy | 9 | 1,600 | 4 / 2.9 KB | 40,922 | 250,779 | 85.4% | PASS | 37.3s |
| **pi** | `qwen4-35b-a3b` | proxy | 9 | 1,601 | 4 / 2.9 KB | 40,835 | 250,170 | 84.8% | PASS | 34.0s |
| **pi** | `qwen4-35b-a3b` | proxy | 8 | 1,602 | 4 / 2.9 KB | 41,938 | 192,881 | 80.4% | PASS | 37.0s |
| **opencode** | `qwen4-35b-a3b` | proxy | 16 | 6,659 | 12 / 13.6 KB | 96,590 | 1,103,851 | 92.3% | PASS | 139.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 19 | 6,659 | 12 / 13.6 KB | 72,425 | 984,559 | 94.6% | PASS | 189.5s |
| **opencode** | `qwen4-35b-a3b` | proxy | 15 | 6,661 | 12 / 13.6 KB | 96,195 | 1,031,048 | 92.2% | PASS | 170.1s |
| **claude** | `qwen4-35b-a3b` | proxy | 20 | 19,382 | 21 / 59.6 KB | 95,666 | 1,394,858 | 93.7% | PASS | 283.6s |
| **claude** | `qwen4-35b-a3b` | proxy | 13 | 19,388 | 21 / 59.6 KB | 82,264 | 865,628 | 90.3% | PASS | 153.9s |
| **claude** | `qwen4-35b-a3b` | proxy | 17 | 19,388 | 21 / 59.6 KB | 73,709 | 873,166 | 93.6% | PASS | 204.8s |

## L2-1m-monorepo-migration: 64-service monorepo v2->v3 migration & canary audit (~480k tok corpus, 1M ctx, hidden grading)
> **Prompt:** This monorepo (`meshkit`) contains a core RPC mesh runtime (`mesh/`), 64 service handlers (`services/svc_01_*.py` .. `services/svc_64_*.py`), a v2->v3 migration specification (`docs/MIGRATION_V3.md`), a full service catalog (`docs/SERVICE_CATALOG.md`), and a large canary replay capture (`logs/canary_replay.jsonl`).
>
> Run `python3 -m unittest discover -s tests` — tests are failing because the v3 migration is incomplete and canary replay surfaced subtle service regressions:
> 1. Read `docs/MIGRATION_V3.md` completely (Sections 1–14, including Section 12's `upgrade_v2_envelope` compatibility shim and Section 13's error code mapping).
> 2. Upgrade `mesh/errors.py`, `mesh/envelope.py`, and `mesh/router.py` to conform strictly to v3.
> 3. Find and migrate ALL legacy v2 services in `services/` to v3 (`SCHEMA_VERSION = 3`, `body`, integer `timeout_ms`, v3 error codes, `trace_id` propagation) without breaking already-v3 services.
> 4. Inspect `logs/canary_replay.jsonl` to identify and fix all 4 canary-flagged runtime regressions (note: some canary regressions occur in services that are ALREADY on `SCHEMA_VERSION = 3`!).
> 5. Re-run `python3 -m unittest discover -s tests` to verify all tests pass, then summarize your changes.

| Harness | Model | Source | Steps | Step-0 Prompt Tok | Tools (# / KB) | Peak Prompt Tok | Cumulative Prompt Tok | Cache Hit % | Verified | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 20 | 652 | 1 / 0.3 KB | 55,541 | 659,845 | 94.1% | PASS | 156.2s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 21 | 653 | 1 / 0.3 KB | 46,053 | 678,641 | 95.3% | PASS | 127.7s |
| **entropy-minimal** | `qwen4-35b-a3b` | proxy | 16 | 653 | 1 / 0.3 KB | 46,143 | 482,806 | 93.0% | PASS | 112.2s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 21 | 1,091 | 1 / 1.0 KB | 27,346 | 390,093 | 94.7% | FAIL [logic] (L2 hidden tests failed:  \| FAILED (failures=1)) | 66.6s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 19 | 1,092 | 1 / 1.0 KB | 38,034 | 417,566 | 92.1% | PASS | 68.2s |
| **a0lite** | `qwen4-35b-a3b` | proxy | 15 | 1,092 | 1 / 1.0 KB | 39,894 | 396,722 | 91.1% | PASS | 61.0s |
| **freehand** | `qwen4-35b-a3b` | proxy | 22 | 1,258 | 1 / 1.6 KB | 55,877 | 829,280 | 95.2% | PASS | 164.6s |
| **freehand** | `qwen4-35b-a3b` | proxy | 27 | 1,259 | 1 / 1.6 KB | 68,414 | 1,169,410 | 95.4% | PASS | 153.2s |
| **freehand** | `qwen4-35b-a3b` | proxy | 29 | 1,265 | 1 / 1.6 KB | 84,501 | 1,694,663 | 96.3% | PASS | 215.8s |
| **entropy** | `qwen4-35b-a3b` | proxy | 18 | 1,595 | 7 / 3.3 KB | 52,880 | 672,434 | 93.5% | PASS | 91.5s |
| **entropy** | `qwen4-35b-a3b` | proxy | 18 | 1,597 | 7 / 3.3 KB | 49,496 | 610,246 | 93.6% | PASS | 90.0s |
| **entropy** | `qwen4-35b-a3b` | proxy | 19 | 1,598 | 7 / 3.3 KB | 51,661 | 750,988 | 94.6% | PASS | 100.3s |
| **pi** | `qwen4-35b-a3b` | proxy | 26 | 1,678 | 4 / 2.9 KB | 53,718 | 1,025,976 | 95.9% | PASS | 108.5s |
| **pi** | `qwen4-35b-a3b` | proxy | 19 | 1,680 | 4 / 2.9 KB | 51,223 | 688,377 | 94.0% | PASS | 92.6s |
| **pi** | `qwen4-35b-a3b` | proxy | 20 | 1,681 | 4 / 2.9 KB | 50,199 | 706,345 | 94.4% | PASS | 103.6s |
| **opencode** | `qwen4-35b-a3b` | proxy | 41 | 6,736 | 12 / 13.6 KB | 103,840 | 2,966,492 | 97.4% | PASS | 296.9s |
| **opencode** | `qwen4-35b-a3b` | proxy | 24 | 6,738 | 12 / 13.6 KB | 89,722 | 1,477,884 | 95.7% | PASS | 266.2s |
| **opencode** | `qwen4-35b-a3b` | proxy | 27 | 6,740 | 12 / 13.6 KB | 86,216 | 1,603,630 | 95.7% | PASS | 192.5s |
| **claude** | `qwen4-35b-a3b` | proxy | 29 | 19,465 | 21 / 59.6 KB | 113,308 | 2,431,826 | 96.5% | PASS | 339.5s |
| **claude** | `qwen4-35b-a3b` | proxy | 26 | 19,465 | 21 / 59.6 KB | 103,827 | 1,959,052 | 96.2% | PASS | 316.1s |
| **claude** | `qwen4-35b-a3b` | proxy | 25 | 19,467 | 21 / 59.6 KB | 99,126 | 1,820,647 | 96.0% | PASS | 287.5s |

## Multi-Trial Summary (Min / Avg / Max & Blended Score)

Blended score = `pass_rate - 0.005 * (mean_total_tokens / 1M)`, always recomputed from raw trial metrics. Vector range charts: [`REPORT.svg`](REPORT.svg) · [`REPORT.html`](REPORT.html).

| Scenario | Harness | Model | Pass | Fail Breakdown | Steps (Min / Avg / Max) | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Peak Prompt Tok (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1-rust-bug-hunt | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **12.3** / 14 | 89.3% / **93.1%** / 95.5% | 90.2s / **111.7s** / 128.9s | 19,591 / **21,962** / 23,855 | 145,409 / **152,552** / 162,215 | 0.9992 |
| C1-rust-bug-hunt | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **12.7** / 17 | 91.1% / **93.2%** / 95.1% | 58.4s / **93.2s** / 118.7s | 14,128 / **21,114** / 26,897 | 78,225 / **162,297** / 297,788 | 0.9991 |
| C1-rust-bug-hunt | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 16 / **19.7** / 26 | 94.5% / **96.6%** / 98.1% | 78.7s / **238.4s** / 338.4s | 23,684 / **44,432** / 59,692 | 255,510 / **567,047** / 968,056 | 0.9970 |
| C1-rust-bug-hunt | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **47.7** / 127 | 79.0% / **87.0%** / 99.1% | 16.6s / **123.3s** / 253.3s | 8,681 / **25,471** / 58,512 | 35,825 / **1,312,536** / 3,852,492 | 0.9934 |
| C1-rust-bug-hunt | **pi** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 10 / **13.0** / 18 | 86.1% / **91.2%** / 96.8% | 23.2s / **68.4s** / 112.2s | 10,093 / **16,257** / 22,587 | 70,597 / **130,576** / 233,409 | 0.6660 |
| C1-rust-bug-hunt | **opencode** | `qwen4-35b-a3b` | 2/3 (67%) | 1 timeout (23st) | 15 / **18.0** / 23 | 94.7% / **95.5%** / 96.2% | 138.4s / **265.9s** / 480.0s | 31,959 / **45,265** / 67,043 | 298,445 / **424,080** / 628,381 | 0.6644 |
| C1-rust-bug-hunt | **claude** | `qwen4-35b-a3b` | 1/3 (33%) | 2 timeout (11st) | 9 / **11.3** / 13 | 88.0% / **90.6%** / 92.9% | 197.0s / **385.7s** / 480.0s | 49,934 / **61,143** / 69,608 | 331,269 / **413,976** / 485,097 | 0.3311 |
| C10-python-http-router | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **10.0** / 11 | 96.0% / **97.3%** / 98.1% | 88.3s / **132.1s** / 160.2s | 13,976 / **20,032** / 23,965 | 65,852 / **120,607** / 152,482 | 0.9993 |
| C10-python-http-router | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **11.7** / 13 | 95.6% / **96.9%** / 98.0% | 90.4s / **129.4s** / 193.6s | 15,596 / **20,503** / 28,689 | 123,439 / **148,457** / 193,257 | 0.9992 |
| C10-python-http-router | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **16.0** / 31 | 94.3% / **96.1%** / 98.3% | 81.0s / **173.9s** / 289.6s | 14,492 / **29,678** / 50,700 | 73,938 / **359,124** / 900,413 | 0.9981 |
| C10-python-http-router | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 16 / **17.7** / 19 | 96.7% / **97.0%** / 97.6% | 140.0s / **178.0s** / 221.3s | 27,834 / **32,606** / 38,023 | 328,062 / **375,215** / 447,113 | 0.9980 |
| C10-python-http-router | **pi** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 8 / **10.0** / 12 | 94.2% / **95.2%** / 96.6% | 64.5s / **72.6s** / 83.5s | 11,700 / **12,834** / 14,288 | 62,590 / **79,951** / 106,771 | 0.6662 |
| C10-python-http-router | **a0lite** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 8 / **15.0** / 21 | 82.6% / **90.6%** / 95.3% | 85.8s / **108.7s** / 121.5s | 6,585 / **12,456** / 15,447 | 30,240 / **126,994** / 205,754 | 0.6660 |
| C10-python-http-router | **claude** | `qwen4-35b-a3b` | 2/3 (67%) | 1 timeout (3st) | 3 / **15.3** / 25 | 64.9% / **85.7%** / 97.5% | 319.6s / **406.4s** / 480.0s | 22,007 / **42,709** / 64,672 | 61,723 / **627,765** / 1,254,837 | 0.6633 |
| C11-ts-crdt-merge | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **10.7** / 14 | 91.3% / **93.5%** / 96.0% | 50.6s / **53.7s** / 59.8s | 9,753 / **10,366** / 10,906 | 40,701 / **70,072** / 106,248 | 0.9996 |
| C11-ts-crdt-merge | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **10.3** / 14 | 89.9% / **91.8%** / 95.5% | 29.4s / **40.5s** / 53.9s | 7,997 / **9,568** / 11,433 | 47,597 / **68,537** / 109,079 | 0.9996 |
| C11-ts-crdt-merge | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **16.0** / 22 | 80.9% / **86.5%** / 96.5% | 135.1s / **211.7s** / 253.4s | 22,794 / **28,845** / 33,681 | 165,042 / **254,455** / 398,954 | 0.9986 |
| C11-ts-crdt-merge | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 14 / **21.3** / 29 | 84.4% / **85.8%** / 88.3% | 105.1s / **142.8s** / 186.1s | 20,008 / **20,423** / 20,686 | 179,166 / **283,611** / 384,020 | 0.9985 |
| C11-ts-crdt-merge | **a0lite** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 8 / **20.0** / 27 | 82.2% / **91.4%** / 96.4% | 40.7s / **77.7s** / 105.2s | 7,558 / **13,293** / 17,577 | 40,215 / **194,409** / 281,454 | 0.6657 |
| C11-ts-crdt-merge | **entropy** | `qwen4-35b-a3b` | 1/3 (33%) | 2 logic | 9 / **16.0** / 23 | 87.8% / **93.6%** / 97.2% | 29.9s / **52.8s** / 70.5s | 8,110 / **11,668** / 14,595 | 45,410 / **140,414** / 242,355 | 0.3326 |
| C11-ts-crdt-merge | **claude** | `qwen4-35b-a3b` | 1/3 (33%) | 1 logic, 1 timeout (12st) | 12 / **15.0** / 20 | 88.3% / **93.2%** / 95.8% | 369.3s / **426.9s** / 480.0s | 65,170 / **71,285** / 82,821 | 574,013 / **706,862** / 943,715 | 0.3296 |
| C2-python-dag-feature | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 13 / **15.3** / 17 | 88.3% / **91.7%** / 94.2% | 92.8s / **100.3s** / 105.2s | 13,919 / **15,007** / 16,957 | 116,476 / **148,632** / 165,854 | 0.9992 |
| C2-python-dag-feature | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **11.3** / 15 | 93.8% / **94.9%** / 96.3% | 81.2s / **100.5s** / 127.1s | 15,855 / **19,629** / 25,029 | 82,040 / **138,921** / 231,586 | 0.9992 |
| C2-python-dag-feature | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 13 / **13.7** / 14 | 96.7% / **97.3%** / 98.1% | 99.9s / **172.3s** / 299.7s | 18,181 / **27,744** / 44,482 | 165,316 / **240,892** / 374,653 | 0.9987 |
| C2-python-dag-feature | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 19 / **26.3** / 33 | 96.8% / **97.9%** / 98.7% | 150.3s / **213.7s** / 297.8s | 30,917 / **38,742** / 49,270 | 418,254 / **717,893** / 1,057,877 | 0.9963 |
| C2-python-dag-feature | **entropy** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 11 / **13.7** / 17 | 95.9% / **96.6%** / 97.5% | 85.2s / **99.6s** / 120.0s | 15,569 / **17,873** / 21,127 | 122,125 / **168,493** / 250,535 | 0.6658 |
| C2-python-dag-feature | **pi** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 15 / **18.0** / 24 | 96.6% / **97.6%** / 98.6% | 84.8s / **110.0s** / 147.8s | 16,686 / **20,135** / 26,002 | 177,953 / **259,814** / 421,345 | 0.6653 |
| C2-python-dag-feature | **claude** | `qwen4-35b-a3b` | 2/3 (67%) | 1 timeout (12st) | 12 / **19.3** / 28 | 90.5% / **95.1%** / 97.5% | 334.5s / **396.6s** / 480.0s | 36,934 / **57,635** / 68,205 | 350,976 / **909,853** / 1,384,991 | 0.6619 |
| C3-ts-api-refactor | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **9.0** / 11 | 82.6% / **84.9%** / 87.9% | 46.5s / **64.0s** / 79.7s | 7,951 / **8,324** / 8,758 | 42,695 / **48,405** / 58,167 | 0.9997 |
| C3-ts-api-refactor | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **10.0** / 11 | 92.0% / **92.4%** / 93.0% | 42.8s / **47.3s** / 50.1s | 9,966 / **10,759** / 11,406 | 63,948 / **69,943** / 81,930 | 0.9996 |
| C3-ts-api-refactor | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **11.3** / 13 | 91.8% / **93.4%** / 94.2% | 45.9s / **51.0s** / 58.6s | 10,910 / **11,443** / 12,221 | 64,007 / **85,493** / 103,903 | 0.9995 |
| C3-ts-api-refactor | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **12.0** / 17 | 93.2% / **94.9%** / 97.6% | 56.6s / **68.0s** / 83.6s | 10,778 / **12,365** / 14,444 | 63,396 / **104,855** / 181,932 | 0.9994 |
| C3-ts-api-refactor | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **13.0** / 16 | 92.9% / **94.7%** / 96.0% | 47.6s / **74.3s** / 94.2s | 11,032 / **15,863** / 19,261 | 70,862 / **139,621** / 195,908 | 0.9993 |
| C3-ts-api-refactor | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 16 / **16.7** / 17 | 94.1% / **94.8%** / 95.4% | 145.4s / **173.8s** / 221.9s | 40,606 / **45,444** / 50,660 | 544,637 / **596,456** / 681,904 | 0.9969 |
| C3-ts-api-refactor | **opencode** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 8 / **14.7** / 20 | 84.9% / **92.3%** / 96.9% | 67.5s / **104.8s** / 127.3s | 18,719 / **23,909** / 27,080 | 75,024 / **240,126** / 382,612 | 0.6654 |
| C4-rust-wal-compaction | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 13 / **15.7** / 18 | 78.5% / **86.1%** / 91.1% | 73.8s / **98.2s** / 120.0s | 13,460 / **15,019** / 15,850 | 131,322 / **150,950** / 187,449 | 0.9992 |
| C4-rust-wal-compaction | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **20.0** / 35 | 86.8% / **90.1%** / 92.9% | 111.1s / **132.1s** / 150.7s | 11,682 / **14,665** / 18,320 | 77,147 / **193,560** / 386,908 | 0.9989 |
| C4-rust-wal-compaction | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 27 / **34.3** / 44 | 77.3% / **84.3%** / 88.0% | 143.4s / **228.9s** / 360.2s | 15,848 / **18,159** / 19,341 | 330,419 / **445,501** / 621,965 | 0.9976 |
| C4-rust-wal-compaction | **freehand** | `qwen4-35b-a3b` | 2/3 (67%) | 1 timeout (42st) | 12 / **22.0** / 42 | 72.4% / **87.4%** / 95.6% | 111.6s / **254.8s** / 480.0s | 21,888 / **28,237** / 35,474 | 160,569 / **359,407** / 747,434 | 0.6647 |
| C4-rust-wal-compaction | **opencode** | `qwen4-35b-a3b` | 2/3 (67%) | 1 harness-err | 9 / **26.3** / 38 | 66.2% / **77.0%** / 83.2% | 126.7s / **261.7s** / 398.3s | 20,867 / **21,125** / 21,617 | 102,724 / **361,363** / 521,570 | 0.6647 |
| C4-rust-wal-compaction | **pi** | `qwen4-35b-a3b` | 1/3 (33%) | 2 logic | 13 / **15.7** / 18 | 95.6% / **96.3%** / 97.0% | 83.8s / **93.2s** / 106.0s | 17,262 / **18,582** / 20,513 | 173,242 / **193,011** / 229,592 | 0.3323 |
| C4-rust-wal-compaction | **claude** | `qwen4-35b-a3b` | 0/3 (0%) | 3 timeout (7st) | 3 / **7.3** / 15 | 63.0% / **76.3%** / 92.8% | 480.0s / **480.0s** / 480.0s | 23,709 / **41,294** / 76,348 | 63,405 / **298,751** / 745,650 | -0.0017 |
| C6-python-sqlite-migrations | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 6 / **8.3** / 11 | 70.3% / **78.8%** / 85.6% | 50.7s / **76.5s** / 108.2s | 7,898 / **11,337** / 14,966 | 26,490 / **59,816** / 101,169 | 0.9996 |
| C6-python-sqlite-migrations | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 15 / **18.3** / 22 | 97.3% / **97.9%** / 98.5% | 118.0s / **138.2s** / 150.7s | 20,073 / **22,593** / 24,147 | 228,820 / **282,482** / 388,201 | 0.9985 |
| C6-python-sqlite-migrations | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 15 / **21.0** / 30 | 96.2% / **97.0%** / 98.3% | 69.6s / **122.7s** / 203.8s | 14,647 / **22,208** / 34,841 | 166,303 / **306,474** / 580,543 | 0.9984 |
| C6-python-sqlite-migrations | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 16 / **18.3** / 20 | 96.9% / **97.5%** / 98.0% | 149.8s / **185.0s** / 232.7s | 26,916 / **31,849** / 37,964 | 291,984 / **352,071** / 444,081 | 0.9981 |
| C6-python-sqlite-migrations | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 15 / **17.3** / 21 | 95.7% / **96.0%** / 96.3% | 140.9s / **170.6s** / 222.8s | 28,748 / **32,719** / 39,561 | 291,223 / **378,662** / 530,712 | 0.9980 |
| C6-python-sqlite-migrations | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 15 / **21.7** / 29 | 90.0% / **93.7%** / 96.5% | 362.4s / **396.4s** / 449.8s | 66,129 / **70,731** / 79,772 | 738,771 / **1,147,709** / 1,605,087 | 0.9940 |
| C6-python-sqlite-migrations | **pi** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 10 / **15.3** / 19 | 93.1% / **95.4%** / 97.3% | 50.5s / **82.2s** / 106.9s | 10,569 / **15,604** / 19,096 | 64,689 / **165,398** / 224,093 | 0.6658 |
| C7-ts-async-rate-limiter | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **15.3** / 28 | 84.2% / **91.7%** / 97.7% | 43.3s / **63.5s** / 93.9s | 9,826 / **13,379** / 19,105 | 52,420 / **156,794** / 347,420 | 0.9992 |
| C7-ts-async-rate-limiter | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **11.7** / 14 | 96.5% / **97.1%** / 97.9% | 133.7s / **156.8s** / 174.9s | 20,894 / **24,515** / 27,153 | 111,304 / **164,591** / 227,018 | 0.9991 |
| C7-ts-async-rate-limiter | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **14.0** / 20 | 95.0% / **96.5%** / 98.1% | 61.6s / **149.8s** / 315.6s | 12,969 / **23,907** / 44,476 | 106,666 / **189,770** / 266,975 | 0.9990 |
| C7-ts-async-rate-limiter | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 13 / **15.7** / 18 | 95.2% / **95.8%** / 96.6% | 117.1s / **134.0s** / 149.3s | 26,117 / **27,726** / 29,393 | 236,257 / **288,897** / 331,553 | 0.9985 |
| C7-ts-async-rate-limiter | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 14 / **19.3** / 23 | 95.5% / **96.7%** / 98.1% | 122.0s / **186.2s** / 273.1s | 24,535 / **33,685** / 44,563 | 211,932 / **405,731** / 621,894 | 0.9979 |
| C7-ts-async-rate-limiter | **a0lite** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 13 / **14.7** / 18 | 89.4% / **91.7%** / 92.9% | 63.7s / **80.4s** / 99.8s | 10,066 / **11,040** / 11,709 | 85,822 / **103,568** / 131,012 | 0.6661 |
| C7-ts-async-rate-limiter | **claude** | `qwen4-35b-a3b` | 2/3 (67%) | 1 timeout (3st) | 3 / **11.0** / 16 | 64.0% / **85.3%** / 96.6% | 278.1s / **373.6s** / 480.0s | 23,287 / **48,303** / 66,120 | 62,970 / **457,238** / 715,253 | 0.6642 |
| C8-c-ringbuf-protocol | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 23 / **30.3** / 42 | 97.5% / **98.1%** / 98.7% | 126.5s / **139.3s** / 150.6s | 22,375 / **24,853** / 27,795 | 319,469 / **482,326** / 698,624 | 0.9975 |
| C8-c-ringbuf-protocol | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 17 / **25.3** / 30 | 97.8% / **98.4%** / 98.7% | 149.7s / **208.9s** / 259.4s | 24,947 / **34,085** / 41,761 | 268,518 / **528,832** / 667,580 | 0.9972 |
| C8-c-ringbuf-protocol | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 19 / **31.3** / 45 | 97.7% / **98.3%** / 98.9% | 236.0s / **251.7s** / 270.2s | 39,075 / **43,489** / 46,658 | 438,384 / **894,633** / 1,379,715 | 0.9954 |
| C8-c-ringbuf-protocol | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 26 / **28.3** / 31 | 96.4% / **97.8%** / 98.9% | 178.1s / **349.8s** / 451.3s | 32,472 / **57,502** / 73,385 | 566,016 / **892,128** / 1,078,733 | 0.9953 |
| C8-c-ringbuf-protocol | **entropy** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 20 / **25.0** / 34 | 97.5% / **98.1%** / 98.7% | 101.3s / **148.7s** / 217.8s | 18,057 / **25,490** / 36,161 | 216,818 / **425,358** / 735,347 | 0.6644 |
| C8-c-ringbuf-protocol | **a0lite** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 20 / **41.3** / 70 | 94.7% / **97.2%** / 98.8% | 91.4s / **220.5s** / 320.8s | 14,545 / **34,250** / 47,369 | 193,269 / **949,399** / 1,882,591 | 0.6618 |
| C8-c-ringbuf-protocol | **claude** | `qwen4-35b-a3b` | 1/3 (33%) | 2 timeout (8st) | 7 / **13.7** / 26 | 88.6% / **91.2%** / 95.3% | 439.8s / **466.6s** / 480.0s | 45,964 / **55,288** / 73,777 | 198,698 / **619,355** / 1,423,622 | 0.3300 |
| C9-rust-expr-interpreter | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **10.7** / 15 | 80.9% / **85.7%** / 90.9% | 53.6s / **61.5s** / 75.2s | 10,487 / **11,965** / 13,495 | 55,093 / **91,810** / 140,043 | 0.9995 |
| C9-rust-expr-interpreter | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **14.7** / 19 | 89.3% / **93.9%** / 96.7% | 52.9s / **69.8s** / 93.7s | 14,213 / **17,333** / 20,967 | 74,554 / **194,781** / 292,328 | 0.9990 |
| C9-rust-expr-interpreter | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **17.0** / 25 | 93.2% / **96.0%** / 97.6% | 114.3s / **164.4s** / 212.8s | 22,611 / **30,853** / 35,952 | 122,905 / **334,015** / 560,556 | 0.9982 |
| C9-rust-expr-interpreter | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 12 / **17.0** / 24 | 95.2% / **96.2%** / 97.7% | 170.6s / **213.5s** / 289.6s | 31,440 / **40,480** / 54,334 | 191,984 / **451,429** / 824,909 | 0.9976 |
| C9-rust-expr-interpreter | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 19 / **24.3** / 33 | 96.1% / **96.8%** / 98.0% | 132.7s / **205.6s** / 308.5s | 31,487 / **41,904** / 55,571 | 397,468 / **661,618** / 1,087,008 | 0.9966 |
| C9-rust-expr-interpreter | **entropy** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 12 / **14.3** / 17 | 93.3% / **93.7%** / 94.0% | 68.6s / **94.2s** / 131.9s | 16,392 / **20,550** / 25,799 | 141,251 / **208,261** / 289,156 | 0.6656 |
| C9-rust-expr-interpreter | **claude** | `qwen4-35b-a3b` | 1/3 (33%) | 2 timeout (10st) | 4 / **15.0** / 24 | 70.0% / **86.3%** / 96.3% | 417.4s / **459.1s** / 480.0s | 27,658 / **53,811** / 79,251 | 89,900 / **706,010** / 1,347,563 | 0.3296 |
| L1-256k-ledger-audit | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **10.7** / 12 | 83.5% / **87.1%** / 89.5% | 40.3s / **47.6s** / 51.4s | 21,119 / **24,046** / 26,473 | 155,865 / **172,824** / 181,660 | 0.9991 |
| L1-256k-ledger-audit | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **8.7** / 9 | 80.4% / **83.5%** / 85.4% | 34.0s / **36.1s** / 37.3s | 40,835 / **41,232** / 41,938 | 192,881 / **231,277** / 250,779 | 0.9988 |
| L1-256k-ledger-audit | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **13.0** / 15 | 88.0% / **90.8%** / 92.4% | 75.6s / **88.1s** / 101.7s | 27,634 / **40,414** / 49,198 | 248,093 / **332,111** / 413,773 | 0.9983 |
| L1-256k-ledger-audit | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **12.7** / 18 | 82.1% / **89.5%** / 94.7% | 57.6s / **99.1s** / 138.4s | 42,239 / **44,682** / 47,247 | 204,122 / **403,498** / 603,011 | 0.9979 |
| L1-256k-ledger-audit | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **13.3** / 16 | 87.9% / **91.1%** / 93.7% | 50.7s / **91.7s** / 126.2s | 41,408 / **50,799** / 60,956 | 321,749 / **500,501** / 610,595 | 0.9974 |
| L1-256k-ledger-audit | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 13 / **16.7** / 20 | 90.3% / **92.5%** / 93.7% | 153.9s / **214.1s** / 283.6s | 73,709 / **83,880** / 95,666 | 865,628 / **1,044,551** / 1,394,858 | 0.9947 |
| L1-256k-ledger-audit | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 15 / **16.7** / 19 | 92.2% / **93.0%** / 94.6% | 139.9s / **166.5s** / 189.5s | 72,425 / **88,403** / 96,590 | 984,559 / **1,039,819** / 1,103,851 | 0.9947 |
| L2-1m-monorepo-migration | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 16 / **19.0** / 21 | 93.0% / **94.1%** / 95.3% | 112.2s / **132.1s** / 156.2s | 46,053 / **49,246** / 55,541 | 482,806 / **607,097** / 678,641 | 0.9969 |
| L2-1m-monorepo-migration | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 18 / **18.3** / 19 | 93.5% / **93.9%** / 94.6% | 90.0s / **93.9s** / 100.3s | 49,496 / **51,346** / 52,880 | 610,246 / **677,889** / 750,988 | 0.9966 |
| L2-1m-monorepo-migration | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 19 / **21.7** / 26 | 94.0% / **94.8%** / 95.9% | 92.6s / **101.6s** / 108.5s | 50,199 / **51,713** / 53,718 | 688,377 / **806,899** / 1,025,976 | 0.9959 |
| L2-1m-monorepo-migration | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 22 / **26.0** / 29 | 95.2% / **95.6%** / 96.3% | 153.2s / **177.8s** / 215.8s | 55,877 / **69,597** / 84,501 | 829,280 / **1,231,118** / 1,694,663 | 0.9937 |
| L2-1m-monorepo-migration | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 24 / **30.7** / 41 | 95.7% / **96.3%** / 97.4% | 192.5s / **251.9s** / 296.9s | 86,216 / **93,259** / 103,840 | 1,477,884 / **2,016,002** / 2,966,492 | 0.9898 |
| L2-1m-monorepo-migration | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 25 / **26.7** / 29 | 96.0% / **96.2%** / 96.5% | 287.5s / **314.3s** / 339.5s | 99,126 / **105,420** / 113,308 | 1,820,647 / **2,070,508** / 2,431,826 | 0.9895 |
| L2-1m-monorepo-migration | **a0lite** | `qwen4-35b-a3b` | 2/3 (67%) | 1 logic | 15 / **18.3** / 21 | 91.1% / **92.6%** / 94.7% | 61.0s / **65.2s** / 68.2s | 27,346 / **35,091** / 39,894 | 390,093 / **401,460** / 417,566 | 0.6646 |
| S1-cold-question | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **8.3** / 9 | 76.4% / **78.5%** / 82.5% | 9.9s / **10.9s** / 12.6s | 8,008 / **9,280** / 10,144 | 38,003 / **39,156** / 40,325 | 0.9998 |
| S1-cold-question | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 4 / **4.0** / 4 | 60.2% / **62.6%** / 66.1% | 12.5s / **14.0s** / 15.9s | 11,612 / **15,146** / 17,373 | 26,225 / **37,587** / 47,176 | 0.9998 |
| S1-cold-question | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 4 / **4.7** / 5 | 68.6% / **70.6%** / 73.2% | 8.1s / **8.6s** / 8.9s | 10,869 / **12,110** / 12,804 | 34,811 / **37,124** / 41,031 | 0.9998 |
| S1-cold-question | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **9.3** / 11 | 76.8% / **81.8%** / 84.3% | 17.1s / **19.6s** / 22.8s | 13,006 / **14,079** / 16,017 | 50,117 / **71,109** / 92,051 | 0.9996 |
| S1-cold-question | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **9.3** / 11 | 80.2% / **82.6%** / 85.4% | 24.8s / **28.7s** / 34.7s | 16,849 / **20,255** / 23,001 | 73,186 / **102,914** / 131,450 | 0.9995 |
| S1-cold-question | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 6 / **7.7** / 9 | 74.5% / **77.7%** / 81.0% | 15.5s / **23.1s** / 28.5s | 23,648 / **26,753** / 30,230 | 90,248 / **119,131** / 137,674 | 0.9994 |
| S1-cold-question | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **22.0** / 42 | 80.1% / **86.9%** / 90.9% | 60.6s / **113.4s** / 207.9s | 39,271 / **48,126** / 59,133 | 336,267 / **747,840** / 1,454,821 | 0.9962 |
| S2-multi-read-explore | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 13 / **16.0** / 18 | 85.0% / **87.6%** / 89.7% | 32.8s / **38.9s** / 45.0s | 20,104 / **26,605** / 30,291 | 127,688 / **216,245** / 280,943 | 0.9989 |
| S2-multi-read-explore | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **16.3** / 21 | 83.0% / **87.8%** / 91.2% | 28.1s / **40.8s** / 62.3s | 19,285 / **26,892** / 35,660 | 101,309 / **221,287** / 347,841 | 0.9989 |
| S2-multi-read-explore | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **13.7** / 17 | 85.8% / **87.6%** / 90.3% | 58.0s / **70.6s** / 80.6s | 36,412 / **43,061** / 47,848 | 231,229 / **324,510** / 435,700 | 0.9983 |
| S2-multi-read-explore | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **12.3** / 14 | 86.7% / **87.4%** / 88.3% | 36.8s / **39.5s** / 42.4s | 48,066 / **50,391** / 53,143 | 357,122 / **385,502** / 419,511 | 0.9981 |
| S2-multi-read-explore | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 14 / **22.0** / 33 | 87.4% / **91.8%** / 95.5% | 56.4s / **100.2s** / 158.9s | 26,585 / **39,454** / 49,371 | 182,653 / **501,793** / 819,835 | 0.9974 |
| S2-multi-read-explore | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 20 / **21.3** / 22 | 90.7% / **91.5%** / 92.7% | 66.3s / **79.5s** / 90.2s | 58,512 / **75,279** / 93,571 | 603,687 / **868,879** / 1,208,415 | 0.9956 |
| S2-multi-read-explore | **claude** | `qwen4-35b-a3b` | 2/3 (67%) | 1 timeout (81st) | 29 / **67.0** / 91 | 88.7% / **90.0%** / 91.2% | 277.4s / **393.7s** / 480.0s | 82,176 / **102,865** / 124,560 | 2,565,627 / **3,625,445** / 4,177,118 | 0.6483 |
| S3-long-context-pressure | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 5 / **5.7** / 7 | 62.2% / **67.3%** / 71.3% | 18.4s / **25.1s** / 34.3s | 7,468 / **10,242** / 13,207 | 22,772 / **29,286** / 38,448 | 0.9998 |
| S3-long-context-pressure | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 4 / **5.7** / 7 | 48.7% / **64.4%** / 73.4% | 20.1s / **28.9s** / 44.0s | 11,039 / **14,905** / 16,968 | 20,774 / **42,373** / 59,164 | 0.9998 |
| S3-long-context-pressure | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 6 / **6.7** / 7 | 73.1% / **77.7%** / 82.1% | 25.3s / **34.2s** / 47.9s | 15,384 / **21,304** / 25,864 | 60,330 / **84,807** / 101,445 | 0.9996 |
| S3-long-context-pressure | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 2 / **7.7** / 14 | 13.4% / **50.7%** / 74.1% | 20.3s / **50.0s** / 79.2s | 6,456 / **23,593** / 35,164 | 7,364 / **87,520** / 158,586 | 0.9995 |
| S3-long-context-pressure | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **11.0** / 19 | 75.9% / **82.7%** / 92.8% | 35.3s / **57.7s** / 74.5s | 12,584 / **19,458** / 24,997 | 52,104 / **107,190** / 184,942 | 0.9994 |
| S3-long-context-pressure | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **7.0** / 7 | 72.8% / **74.9%** / 76.6% | 34.5s / **51.8s** / 68.3s | 20,174 / **28,431** / 34,933 | 82,073 / **105,470** / 123,682 | 0.9994 |
| S3-long-context-pressure | **claude** | `qwen4-35b-a3b` | 2/3 (67%) | 1 timeout (69st) | 16 / **50.7** / 69 | 86.9% / **87.5%** / 88.1% | 171.6s / **334.1s** / 480.0s | 51,470 / **70,036** / 100,228 | 562,687 / **1,814,743** / 2,790,213 | 0.6574 |
| S4-multi-turn-fix | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **10.0** / 11 | 86.1% / **87.1%** / 87.9% | 34.0s / **35.6s** / 38.3s | 8,034 / **8,215** / 8,554 | 52,230 / **55,100** / 59,900 | 0.9997 |
| S4-multi-turn-fix | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **9.7** / 13 | 81.3% / **85.9%** / 90.5% | 39.6s / **44.3s** / 51.3s | 6,519 / **8,171** / 9,561 | 26,413 / **48,373** / 74,397 | 0.9997 |
| S4-multi-turn-fix | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **9.0** / 11 | 82.3% / **87.3%** / 91.9% | 47.3s / **56.5s** / 71.1s | 11,395 / **17,538** / 26,244 | 67,597 / **103,113** / 134,872 | 0.9995 |
| S4-multi-turn-fix | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 9 / **9.3** / 10 | 87.5% / **88.0%** / 88.9% | 31.7s / **35.1s** / 40.0s | 8,035 / **13,502** / 22,614 | 52,467 / **92,965** / 164,182 | 0.9995 |
| S4-multi-turn-fix | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 10 / **12.3** / 14 | 90.8% / **91.4%** / 92.4% | 54.0s / **65.3s** / 85.0s | 12,309 / **17,454** / 22,710 | 78,917 / **140,603** / 192,502 | 0.9993 |
| S4-multi-turn-fix | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 11 / **13.3** / 16 | 88.3% / **91.0%** / 94.0% | 50.4s / **71.5s** / 105.3s | 19,978 / **24,965** / 29,653 | 146,392 / **214,487** / 271,142 | 0.9989 |
| S4-multi-turn-fix | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 12 / **13.3** / 15 | 90.8% / **91.9%** / 93.2% | 70.8s / **91.5s** / 120.1s | 36,595 / **38,608** / 42,039 | 351,033 / **407,478** / 485,749 | 0.9979 |
| S5-compaction-retention | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 3 / **3.3** / 4 | 49.3% / **63.9%** / 73.5% | 4.3s / **5.3s** / 6.7s | 1,863 / **2,383** / 3,000 | 3,383 / **4,795** / 5,515 | 1.0000 |
| S5-compaction-retention | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 2 / **2.3** / 3 | 42.1% / **54.2%** / 67.7% | 4.2s / **5.9s** / 7.3s | 2,302 / **2,880** / 3,597 | 3,445 / **4,608** / 5,640 | 1.0000 |
| S5-compaction-retention | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 3 / **3.0** / 3 | 56.8% / **60.6%** / 64.4% | 5.7s / **6.0s** / 6.5s | 3,126 / **4,898** / 6,106 | 6,735 / **8,808** / 10,177 | 1.0000 |
| S5-compaction-retention | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 3 / **4.0** / 5 | 61.1% / **69.8%** / 80.2% | 4.9s / **8.7s** / 15.4s | 2,678 / **3,503** / 4,075 | 5,092 / **9,480** / 13,375 | 0.9999 |
| S5-compaction-retention | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 2 / **2.7** / 3 | 24.4% / **48.0%** / 64.1% | 4.9s / **6.7s** / 8.3s | 4,717 / **6,129** / 8,097 | 9,116 / **9,999** / 11,751 | 0.9999 |
| S5-compaction-retention | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 4 / **4.0** / 4 | 25.3% / **64.3%** / 89.8% | 8.3s / **11.5s** / 13.6s | 9,604 / **11,404** / 12,639 | 24,594 / **26,273** / 27,638 | 0.9999 |
| S5-compaction-retention | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 2 / **2.7** / 3 | 65.5% / **66.0%** / 66.5% | 16.3s / **38.4s** / 63.9s | 23,422 / **71,406** / 162,579 | 65,707 / **108,292** / 183,368 | 0.9994 |
| S6-lsp-refactor | **a0lite** | `qwen4-35b-a3b` | 3/3 (100%) | — | 5 / **6.0** / 7 | 73.1% / **76.6%** / 82.8% | 7.7s / **8.8s** / 9.6s | 3,496 / **3,802** / 4,275 | 12,505 / **14,350** / 16,087 | 0.9999 |
| S6-lsp-refactor | **entropy-minimal** | `qwen4-35b-a3b` | 3/3 (100%) | — | 6 / **6.0** / 6 | 76.3% / **78.9%** / 80.5% | 13.3s / **14.4s** / 16.2s | 4,019 / **4,802** / 5,324 | 12,984 / **15,117** / 17,198 | 0.9999 |
| S6-lsp-refactor | **freehand** | `qwen4-35b-a3b` | 3/3 (100%) | — | 6 / **6.7** / 8 | 81.7% / **83.2%** / 85.7% | 16.0s / **19.1s** / 24.7s | 6,131 / **6,950** / 8,480 | 21,553 / **26,517** / 35,707 | 0.9999 |
| S6-lsp-refactor | **pi** | `qwen4-35b-a3b` | 3/3 (100%) | — | 5 / **5.3** / 6 | 78.5% / **82.4%** / 85.2% | 8.6s / **12.2s** / 14.9s | 4,717 / **5,086** / 5,317 | 15,439 / **17,875** / 21,124 | 0.9999 |
| S6-lsp-refactor | **entropy** | `qwen4-35b-a3b` | 3/3 (100%) | — | 5 / **7.7** / 10 | 83.3% / **87.9%** / 92.3% | 17.0s / **22.0s** / 27.8s | 6,297 / **6,375** / 6,488 | 20,431 / **32,840** / 44,203 | 0.9998 |
| S6-lsp-refactor | **opencode** | `qwen4-35b-a3b` | 3/3 (100%) | — | 8 / **9.3** / 11 | 86.3% / **92.1%** / 95.7% | 35.0s / **37.4s** / 41.1s | 14,148 / **14,953** / 15,789 | 71,938 / **91,376** / 117,671 | 0.9995 |
| S6-lsp-refactor | **claude** | `qwen4-35b-a3b` | 3/3 (100%) | — | 7 / **7.7** / 9 | 84.1% / **85.3%** / 87.7% | 38.7s / **50.8s** / 57.9s | 26,396 / **29,040** / 30,622 | 159,183 / **185,369** / 221,632 | 0.9990 |

### Overall Harness Rollup (Min / Avg / Max Across All Runs)

| Harness | Model | Pass | Logic Fail | Max-Steps | Ctx Err | Timeout (Avg Steps) | Harness Err | Steps (Min / Avg / Max) | Cache Hit % (Min / Avg / Max) | Elapsed (Min / Avg / Max) | Cum. Prompt Tok (Min / Avg / Max) | Blended Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **entropy-minimal** | `qwen4-35b-a3b` | 54/54 (100.0%) | 0 | 0 | 0 | 0 | 0 | 3 / **12.7** / 30 | 48.7% / **88.8%** / 98.7% | 4.3s / **92.2s** / 299.7s | 3,383 / **194,548** / 678,641 | 0.9990 |
| **freehand** | `qwen4-35b-a3b` | 53/54 (98.2%) | 0 | 0 | 0 | 1 (42.0) | 0 | 2 / **15.7** / 42 | 42.1% / **89.7%** / 98.9% | 4.2s / **141.2s** / 480.0s | 3,445 / **357,676** / 1,694,663 | 0.9796 |
| **opencode** | `qwen4-35b-a3b` | 51/54 (94.4%) | 1 | 0 | 0 | 1 (23.0) | 1 | 4 / **17.9** / 45 | 25.3% / **89.6%** / 98.9% | 8.3s / **145.7s** / 480.0s | 24,594 / **505,974** / 2,966,492 | 0.9418 |
| **a0lite** | `qwen4-35b-a3b` | 49/54 (90.7%) | 5 | 0 | 0 | 0 | 0 | 3 / **15.6** / 127 | 61.1% / **85.3%** / 99.1% | 4.9s / **71.4s** / 320.8s | 5,092 / **231,502** / 3,852,492 | 0.9062 |
| **entropy** | `qwen4-35b-a3b` | 49/54 (90.7%) | 5 | 0 | 0 | 0 | 0 | 2 / **13.9** / 44 | 13.4% / **86.2%** / 98.7% | 4.9s / **88.6s** / 360.2s | 7,364 / **224,707** / 750,988 | 0.9062 |
| **pi** | `qwen4-35b-a3b` | 48/54 (88.9%) | 6 | 0 | 0 | 0 | 0 | 3 / **12.5** / 42 | 56.8% / **88.3%** / 98.7% | 5.7s / **58.9s** / 150.6s | 6,735 / **192,577** / 1,025,976 | 0.8879 |
| **claude** | `qwen4-35b-a3b` | 38/54 (70.4%) | 1 | 0 | 0 | 15 (17.3) | 0 | 2 / **19.6** / 91 | 63.0% / **88.7%** / 97.5% | 16.3s / **306.4s** / 480.0s | 61,723 / **916,011** / 4,177,118 | 0.6990 |

## Visual Range Charts (Avg Bar + Thin Min–Max Whisker)

Legend: `█` = average (mean), `├────┼────┤` = thin line spanning `min` to `max` (`┼` = average).

### Overall Across Scenarios
```text
Cache Hit %:
  entropy-minimal  [████████████████├════════════┼───┤]  min 48.7% | avg 88.8% | max 98.7%
  freehand         [██████████████├═══════════════┼──┤]  min 42.1% | avg 89.7% | max 98.9%
  opencode         [████████├═════════════════════┼──┤]  min 25.3% | avg 89.6% | max 98.9%
  a0lite           [████████████████████├═══════┼────┤]  min 61.1% | avg 85.3% | max 99.1%
  entropy          [████├═══════════════════════┼────┤]  min 13.4% | avg 86.2% | max 98.7%
  pi               [███████████████████├═════════┼───┤]  min 56.8% | avg 88.3% | max 98.7%
  claude           [█████████████████████├═══════┼──┤ ]  min 63.0% | avg 88.7% | max 97.5%

Elapsed Time (s):
  entropy-minimal  [├═════┼──────────────┤            ]  min 4.3s | avg 92.2s | max 299.7s
  freehand         [├═════════┼──────────────────────┤]  min 4.2s | avg 141.2s | max 480.0s
  opencode         [█├════════┼──────────────────────┤]  min 8.3s | avg 145.7s | max 480.0s
  a0lite           [├════┼────────────────┤           ]  min 4.9s | avg 71.4s | max 320.8s
  entropy          [├═════┼──────────────────┤        ]  min 4.9s | avg 88.6s | max 360.2s
  pi               [├═══┼─────┤                       ]  min 5.7s | avg 58.9s | max 150.6s
  claude           [█├═══════════════════┼───────────┤]  min 16.3s | avg 306.4s | max 480.0s

Cumulative Prompt Tokens:
  entropy-minimal  [├═┼──┤                            ]  min 3.4k | avg 194.5k | max 678.6k
  freehand         [├══┼─────────┤                    ]  min 3.4k | avg 357.7k | max 1.69M
  opencode         [├═══┼──────────────────┤          ]  min 24.6k | avg 506.0k | max 2.97M
  a0lite           [├═┼───────────────────────────┤   ]  min 5.1k | avg 231.5k | max 3.85M
  entropy          [├═┼───┤                           ]  min 7.4k | avg 224.7k | max 751.0k
  pi               [├═┼─────┤                         ]  min 6.7k | avg 192.6k | max 1.03M
  claude           [├══════┼─────────────────────────┤]  min 61.7k | avg 916.0k | max 4.18M

```

### Per-Scenario Min / Avg / Max Breakdown
```text
[S1-cold-question]
  entropy         (3/3)  time [█┼┤                   ] 12.5/14.0/15.9s  cache 60.2%/62.6%/66.1%  tok 26.2k/37.6k/47.2k
  entropy-minimal (3/3)  time [██                    ] 17.1/19.6/22.8s  cache 76.8%/81.8%/84.3%  tok 50.1k/71.1k/92.1k
  pi              (3/3)  time [█                     ] 8.1/8.6/8.9s  cache 68.6%/70.6%/73.2%  tok 34.8k/37.1k/41.0k
  a0lite          (3/3)  time [█                     ] 9.9/10.9/12.6s  cache 76.4%/78.5%/82.5%  tok 38.0k/39.2k/40.3k
  opencode        (3/3)  time [██┼┤                  ] 15.5/23.1/28.5s  cache 74.5%/77.7%/81.0%  tok 90.2k/119.1k/137.7k
  claude          (3/3)  time [██████├════┼─────────┤] 60.6/113.4/207.9s  cache 80.1%/86.9%/90.9%  tok 336.3k/747.8k/1.45M
  freehand        (3/3)  time [███┼┤                 ] 24.8/28.7/34.7s  cache 80.2%/82.6%/85.4%  tok 73.2k/102.9k/131.4k

[S2-multi-read-explore]
  entropy         (3/3)  time [███┼┤                 ] 58.0/70.6/80.6s  cache 85.8%/87.6%/90.3%  tok 231.2k/324.5k/435.7k
  entropy-minimal (3/3)  time [█├┼┤                  ] 28.1/40.8/62.3s  cache 83.0%/87.8%/91.2%  tok 101.3k/221.3k/347.8k
  pi              (3/3)  time [██                    ] 36.8/39.5/42.4s  cache 86.7%/87.4%/88.3%  tok 357.1k/385.5k/419.5k
  a0lite          (3/3)  time [█├┼                   ] 32.8/38.9/45.0s  cache 85.0%/87.6%/89.7%  tok 127.7k/216.2k/280.9k
  opencode        (3/3)  time [███┼┤                 ] 66.3/79.5/90.2s  cache 90.7%/91.5%/92.7%  tok 603.7k/868.9k/1.21M
  claude          (2/3)  time [████████████├════┼───┤] 277.4/393.7/480.0s  cache 88.7%/90.0%/91.2%  tok 2.57M/3.63M/4.18M
  freehand        (3/3)  time [██├═┼──┤              ] 56.4/100.2/158.9s  cache 87.4%/91.8%/95.5%  tok 182.7k/501.8k/819.8k

[S3-long-context-pressure]
  entropy         (3/3)  time [█├┼┤                  ] 20.3/50.0/79.2s  cache 13.4%/50.7%/74.1%  tok 7.4k/87.5k/158.6k
  entropy-minimal (3/3)  time [█┼┤                   ] 20.1/28.9/44.0s  cache 48.7%/64.4%/73.4%  tok 20.8k/42.4k/59.2k
  pi              (3/3)  time [█┼┤                   ] 25.3/34.2/47.9s  cache 73.1%/77.7%/82.1%  tok 60.3k/84.8k/101.4k
  a0lite          (3/3)  time [█                     ] 18.4/25.1/34.3s  cache 62.2%/67.3%/71.3%  tok 22.8k/29.3k/38.4k
  opencode        (3/3)  time [██┼┤                  ] 34.5/51.8/68.3s  cache 72.8%/74.9%/76.6%  tok 82.1k/105.5k/123.7k
  claude          (2/3)  time [████████├══════┼─────┤] 171.6/334.1/480.0s  cache 86.9%/87.5%/88.1%  tok 562.7k/1.81M/2.79M
  freehand        (3/3)  time [██├┼                  ] 35.3/57.7/74.5s  cache 75.9%/82.7%/92.8%  tok 52.1k/107.2k/184.9k

[S4-multi-turn-fix]
  entropy         (3/3)  time [████████├═┼─┤         ] 47.3/56.5/71.1s  cache 82.3%/87.3%/91.9%  tok 67.6k/103.1k/134.9k
  entropy-minimal (3/3)  time [███████├┼┤            ] 39.6/44.3/51.3s  cache 81.3%/85.9%/90.5%  tok 26.4k/48.4k/74.4k
  pi              (3/3)  time [██████┼┤              ] 31.7/35.1/40.0s  cache 87.5%/88.0%/88.9%  tok 52.5k/93.0k/164.2k
  a0lite          (3/3)  time [██████┼┤              ] 34.0/35.6/38.3s  cache 86.1%/87.1%/87.9%  tok 52.2k/55.1k/59.9k
  opencode        (3/3)  time [█████████├═══┼────┤   ] 50.4/71.5/105.3s  cache 88.3%/91.0%/94.0%  tok 146.4k/214.5k/271.1k
  claude          (3/3)  time [████████████├═══┼────┤] 70.8/91.5/120.1s  cache 90.8%/91.9%/93.2%  tok 351.0k/407.5k/485.7k
  freehand        (3/3)  time [█████████├═┼───┤      ] 54.0/65.3/85.0s  cache 90.8%/91.4%/92.4%  tok 78.9k/140.6k/192.5k

[S5-compaction-retention]
  entropy         (3/3)  time [██┼┤                  ] 4.9/6.7/8.3s  cache 24.4%/48.0%/64.1%  tok 9.1k/10.0k/11.8k
  entropy-minimal (3/3)  time [█├┼                   ] 4.3/5.3/6.7s  cache 49.3%/63.9%/73.5%  tok 3.4k/4.8k/5.5k
  pi              (3/3)  time [██                    ] 5.7/6.0/6.5s  cache 56.8%/60.6%/64.4%  tok 6.7k/8.8k/10.2k
  a0lite          (3/3)  time [██├┼─┤                ] 4.9/8.7/15.4s  cache 61.1%/69.8%/80.2%  tok 5.1k/9.5k/13.4k
  opencode        (3/3)  time [███├┼                 ] 8.3/11.5/13.6s  cache 25.3%/64.3%/89.8%  tok 24.6k/26.3k/27.6k
  claude          (3/3)  time [█████├═══════┼───────┤] 16.3/38.4/63.9s  cache 65.5%/66.0%/66.5%  tok 65.7k/108.3k/183.4k
  freehand        (3/3)  time [█├┼                   ] 4.2/5.9/7.3s  cache 42.1%/54.2%/67.7%  tok 3.4k/4.6k/5.6k

[S6-lsp-refactor]
  entropy         (3/3)  time [██████├═┼─┤           ] 17.0/22.0/27.8s  cache 83.3%/87.9%/92.3%  tok 20.4k/32.8k/44.2k
  entropy-minimal (3/3)  time [█████┼┤               ] 13.3/14.4/16.2s  cache 76.3%/78.9%/80.5%  tok 13.0k/15.1k/17.2k
  pi              (3/3)  time [███├┼┤                ] 8.6/12.2/14.9s  cache 78.5%/82.4%/85.2%  tok 15.4k/17.9k/21.1k
  a0lite          (3/3)  time [███                   ] 7.7/8.8/9.6s  cache 73.1%/76.6%/82.8%  tok 12.5k/14.4k/16.1k
  opencode        (3/3)  time [█████████████├┼┤      ] 35.0/37.4/41.1s  cache 86.3%/92.1%/95.7%  tok 71.9k/91.4k/117.7k
  claude          (3/3)  time [██████████████├═══┼──┤] 38.7/50.8/57.9s  cache 84.1%/85.3%/87.7%  tok 159.2k/185.4k/221.6k
  freehand        (3/3)  time [██████├┼─┤            ] 16.0/19.1/24.7s  cache 81.7%/83.2%/85.7%  tok 21.6k/26.5k/35.7k

[C1-rust-bug-hunt]
  entropy         (3/3)  time [████├┼┤               ] 90.2/111.7/128.9s  cache 89.3%/93.1%/95.5%  tok 145.4k/152.6k/162.2k
  entropy-minimal (3/3)  time [███├┼┤                ] 58.4/93.2/118.7s  cache 91.1%/93.2%/95.1%  tok 78.2k/162.3k/297.8k
  pi              (2/3)  time [█├═┼─┤                ] 23.2/68.4/112.2s  cache 86.1%/91.2%/96.8%  tok 70.6k/130.6k/233.4k
  a0lite          (3/3)  time [█├═══┼─────┤          ] 16.6/123.3/253.3s  cache 79.0%/87.0%/99.1%  tok 35.8k/1.31M/3.85M
  opencode        (2/3)  time [██████├═════┼────────┤] 138.4/265.9/480.0s  cache 94.7%/95.5%/96.2%  tok 298.4k/424.1k/628.4k
  claude          (1/3)  time [█████████├═══════┼───┤] 197.0/385.7/480.0s  cache 88.0%/90.6%/92.9%  tok 331.3k/414.0k/485.1k
  freehand        (3/3)  time [███├══════┼────┤      ] 78.7/238.4/338.4s  cache 94.5%/96.6%/98.1%  tok 255.5k/567.0k/968.1k

[C2-python-dag-feature]
  entropy         (2/3)  time [████┼┤                ] 85.2/99.6/120.0s  cache 95.9%/96.6%/97.5%  tok 122.1k/168.5k/250.5k
  entropy-minimal (3/3)  time [████├═══┼────┤        ] 99.9/172.3/299.7s  cache 96.7%/97.3%/98.1%  tok 165.3k/240.9k/374.7k
  pi              (2/3)  time [████├┼┤               ] 84.8/110.0/147.8s  cache 96.6%/97.6%/98.6%  tok 178.0k/259.8k/421.3k
  a0lite          (3/3)  time [████┼┤                ] 92.8/100.3/105.2s  cache 88.3%/91.7%/94.2%  tok 116.5k/148.6k/165.9k
  opencode        (3/3)  time [███████├═┼───┤        ] 150.3/213.7/297.8s  cache 96.8%/97.9%/98.7%  tok 418.3k/717.9k/1.06M
  claude          (2/3)  time [███████████████├═┼───┤] 334.5/396.6/480.0s  cache 90.5%/95.1%/97.5%  tok 351.0k/909.9k/1.38M
  freehand        (3/3)  time [████┼─┤               ] 81.2/100.5/127.1s  cache 93.8%/94.9%/96.3%  tok 82.0k/138.9k/231.6k

[C3-ts-api-refactor]
  entropy         (3/3)  time [████├┼┤               ] 45.9/51.0/58.6s  cache 91.8%/93.4%/94.2%  tok 64.0k/85.5k/103.9k
  entropy-minimal (3/3)  time [█████├┼─┤             ] 56.6/68.0/83.6s  cache 93.2%/94.9%/97.6%  tok 63.4k/104.9k/181.9k
  pi              (3/3)  time [████┼┤                ] 42.8/47.3/50.1s  cache 92.0%/92.4%/93.0%  tok 63.9k/69.9k/81.9k
  a0lite          (3/3)  time [████├═┼─┤             ] 46.5/64.0/79.7s  cache 82.6%/84.9%/87.9%  tok 42.7k/48.4k/58.2k
  opencode        (2/3)  time [██████├═══┼─┤         ] 67.5/104.8/127.3s  cache 84.9%/92.3%/96.9%  tok 75.0k/240.1k/382.6k
  claude          (3/3)  time [██████████████├═┼────┤] 145.4/173.8/221.9s  cache 94.1%/94.8%/95.4%  tok 544.6k/596.5k/681.9k
  freehand        (3/3)  time [█████├═┼─┤            ] 47.6/74.3/94.2s  cache 92.9%/94.7%/96.0%  tok 70.9k/139.6k/195.9k

[C4-rust-wal-compaction]
  entropy         (3/3)  time [██████├═══┼─────┤     ] 143.4/228.9/360.2s  cache 77.3%/84.3%/88.0%  tok 330.4k/445.5k/622.0k
  entropy-minimal (3/3)  time [███├┼┤                ] 73.8/98.2/120.0s  cache 78.5%/86.1%/91.1%  tok 131.3k/151.0k/187.4k
  pi              (1/3)  time [████┼┤                ] 83.8/93.2/106.0s  cache 95.6%/96.3%/97.0%  tok 173.2k/193.0k/229.6k
  a0lite          (3/3)  time [█████├┼┤              ] 111.1/132.1/150.7s  cache 86.8%/90.1%/92.9%  tok 77.1k/193.6k/386.9k
  opencode        (2/3)  time [██████├════┼─────┤    ] 126.7/261.7/398.3s  cache 66.2%/77.0%/83.2%  tok 102.7k/361.4k/521.6k
  claude          (0/3)  time [██████████████████████] 480.0/480.0/480.0s  cache 63.0%/76.3%/92.8%  tok 63.4k/298.8k/745.6k
  freehand        (2/3)  time [█████├═════┼─────────┤] 111.6/254.8/480.0s  cache 72.4%/87.4%/95.6%  tok 160.6k/359.4k/747.4k

[C6-python-sqlite-migrations]
  entropy         (3/3)  time [███├══┼───┤           ] 69.6/122.7/203.8s  cache 96.2%/97.0%/98.3%  tok 166.3k/306.5k/580.5k
  entropy-minimal (3/3)  time [██████┼┤              ] 118.0/138.2/150.7s  cache 97.3%/97.9%/98.5%  tok 228.8k/282.5k/388.2k
  pi              (2/3)  time [██├═┼┤                ] 50.5/82.2/106.9s  cache 93.1%/95.4%/97.3%  tok 64.7k/165.4k/224.1k
  a0lite          (3/3)  time [██├═┼┤                ] 50.7/76.5/108.2s  cache 70.3%/78.8%/85.6%  tok 26.5k/59.8k/101.2k
  opencode        (3/3)  time [███████├┼─┤           ] 140.9/170.6/222.8s  cache 95.7%/96.0%/96.3%  tok 291.2k/378.7k/530.7k
  claude          (3/3)  time [█████████████████├═┼─┤] 362.4/396.4/449.8s  cache 90.0%/93.7%/96.5%  tok 738.8k/1.15M/1.61M
  freehand        (3/3)  time [███████├═┼─┤          ] 149.8/185.0/232.7s  cache 96.9%/97.5%/98.0%  tok 292.0k/352.1k/444.1k

[C7-ts-async-rate-limiter]
  entropy         (3/3)  time [███├═══┼──────┤       ] 61.6/149.8/315.6s  cache 95.0%/96.5%/98.1%  tok 106.7k/189.8k/267.0k
  entropy-minimal (3/3)  time [██████├┼┤             ] 133.7/156.8/174.9s  cache 96.5%/97.1%/97.9%  tok 111.3k/164.6k/227.0k
  pi              (3/3)  time [██├┼┤                 ] 43.3/63.5/93.9s  cache 84.2%/91.7%/97.7%  tok 52.4k/156.8k/347.4k
  a0lite          (2/3)  time [███├┼                 ] 63.7/80.4/99.8s  cache 89.4%/91.7%/92.9%  tok 85.8k/103.6k/131.0k
  opencode        (3/3)  time [█████├┼┤              ] 117.1/134.0/149.3s  cache 95.2%/95.8%/96.6%  tok 236.3k/288.9k/331.6k
  claude          (2/3)  time [████████████├═══┼────┤] 278.1/373.6/480.0s  cache 64.0%/85.3%/96.6%  tok 63.0k/457.2k/715.3k
  freehand        (3/3)  time [█████├══┼───┤         ] 122.0/186.2/273.1s  cache 95.5%/96.7%/98.1%  tok 211.9k/405.7k/621.9k

[C8-c-ringbuf-protocol]
  entropy         (2/3)  time [████├══┼──┤           ] 101.3/148.7/217.8s  cache 97.5%/98.1%/98.7%  tok 216.8k/425.4k/735.3k
  entropy-minimal (3/3)  time [███████├═┼─┤          ] 149.7/208.9/259.4s  cache 97.8%/98.4%/98.7%  tok 268.5k/528.8k/667.6k
  pi              (3/3)  time [██████┼┤              ] 126.5/139.3/150.6s  cache 97.5%/98.1%/98.7%  tok 319.5k/482.3k/698.6k
  a0lite          (2/3)  time [████├═════┼───┤       ] 91.4/220.5/320.8s  cache 94.7%/97.2%/98.8%  tok 193.3k/949.4k/1.88M
  opencode        (3/3)  time [██████████├┼┤         ] 236.0/251.7/270.2s  cache 97.7%/98.3%/98.9%  tok 438.4k/894.6k/1.38M
  claude          (1/3)  time [███████████████████├┼┤] 439.8/466.6/480.0s  cache 88.6%/91.2%/95.3%  tok 198.7k/619.4k/1.42M
  freehand        (3/3)  time [████████├══════┼────┤ ] 178.1/349.8/451.3s  cache 96.4%/97.8%/98.9%  tok 566.0k/892.1k/1.08M

[C9-rust-expr-interpreter]
  entropy         (2/3)  time [███├┼─┤               ] 68.6/94.2/131.9s  cache 93.3%/93.7%/94.0%  tok 141.3k/208.3k/289.2k
  entropy-minimal (3/3)  time [█████├═┼─┤            ] 114.3/164.4/212.8s  cache 93.2%/96.0%/97.6%  tok 122.9k/334.0k/560.6k
  pi              (3/3)  time [██├┼┤                 ] 52.9/69.8/93.7s  cache 89.3%/93.9%/96.7%  tok 74.6k/194.8k/292.3k
  a0lite          (3/3)  time [██├┼                  ] 53.6/61.5/75.2s  cache 80.9%/85.7%/90.9%  tok 55.1k/91.8k/140.0k
  opencode        (3/3)  time [██████├══┼───┤        ] 132.7/205.6/308.5s  cache 96.1%/96.8%/98.0%  tok 397.5k/661.6k/1.09M
  claude          (1/3)  time [██████████████████├═┼┤] 417.4/459.1/480.0s  cache 70.0%/86.3%/96.3%  tok 89.9k/706.0k/1.35M
  freehand        (3/3)  time [███████├═┼───┤        ] 170.6/213.5/289.6s  cache 95.2%/96.2%/97.7%  tok 192.0k/451.4k/824.9k

[C10-python-http-router]
  entropy         (3/3)  time [████├═┼─┤             ] 90.4/129.4/193.6s  cache 95.6%/96.9%/98.0%  tok 123.4k/148.5k/193.3k
  entropy-minimal (3/3)  time [████├═┼┤              ] 88.3/132.1/160.2s  cache 96.0%/97.3%/98.1%  tok 65.9k/120.6k/152.5k
  pi              (2/3)  time [███┼┤                 ] 64.5/72.6/83.5s  cache 94.2%/95.2%/96.6%  tok 62.6k/80.0k/106.8k
  a0lite          (2/3)  time [████├┼                ] 85.8/108.7/121.5s  cache 82.6%/90.6%/95.3%  tok 30.2k/127.0k/205.8k
  opencode        (3/3)  time [██████├═┼─┤           ] 140.0/178.0/221.3s  cache 96.7%/97.0%/97.6%  tok 328.1k/375.2k/447.1k
  claude          (2/3)  time [██████████████├═══┼──┤] 319.6/406.4/480.0s  cache 64.9%/85.7%/97.5%  tok 61.7k/627.8k/1.25M
  freehand        (3/3)  time [████├═══┼────┤        ] 81.0/173.9/289.6s  cache 94.3%/96.1%/98.3%  tok 73.9k/359.1k/900.4k

[C11-ts-crdt-merge]
  entropy         (1/3)  time [█├┼┤                  ] 29.9/52.8/70.5s  cache 87.8%/93.6%/97.2%  tok 45.4k/140.4k/242.4k
  entropy-minimal (3/3)  time [██┼┤                  ] 50.6/53.7/59.8s  cache 91.3%/93.5%/96.0%  tok 40.7k/70.1k/106.2k
  pi              (3/3)  time [█├┼                   ] 29.4/40.5/53.9s  cache 89.9%/91.8%/95.5%  tok 47.6k/68.5k/109.1k
  a0lite          (2/3)  time [██├┼─┤                ] 40.7/77.7/105.2s  cache 82.2%/91.4%/96.4%  tok 40.2k/194.4k/281.5k
  opencode        (3/3)  time [█████├┼─┤             ] 105.1/142.8/186.1s  cache 84.4%/85.8%/88.3%  tok 179.2k/283.6k/384.0k
  claude          (1/3)  time [████████████████├══┼─┤] 369.3/426.9/480.0s  cache 88.3%/93.2%/95.8%  tok 574.0k/706.9k/943.7k
  freehand        (3/3)  time [██████├══┼─┤          ] 135.1/211.7/253.4s  cache 80.9%/86.5%/96.5%  tok 165.0k/254.5k/399.0k

[L1-256k-ledger-audit]
  entropy         (3/3)  time [████├══┼─┤            ] 50.7/91.7/126.2s  cache 87.9%/91.1%/93.7%  tok 321.7k/500.5k/610.6k
  entropy-minimal (3/3)  time [██████├┼┤             ] 75.6/88.1/101.7s  cache 88.0%/90.8%/92.4%  tok 248.1k/332.1k/413.8k
  pi              (3/3)  time [███                   ] 34.0/36.1/37.3s  cache 80.4%/83.5%/85.4%  tok 192.9k/231.3k/250.8k
  a0lite          (3/3)  time [███├┼                 ] 40.3/47.6/51.4s  cache 83.5%/87.1%/89.5%  tok 155.9k/172.8k/181.7k
  opencode        (3/3)  time [██████████├═┼─┤       ] 139.9/166.5/189.5s  cache 92.2%/93.0%/94.6%  tok 984.6k/1.04M/1.10M
  claude          (3/3)  time [███████████├════┼────┤] 153.9/214.1/283.6s  cache 90.3%/92.5%/93.7%  tok 865.6k/1.04M/1.39M
  freehand        (3/3)  time [████├══┼──┤           ] 57.6/99.1/138.4s  cache 82.1%/89.5%/94.7%  tok 204.1k/403.5k/603.0k

[L2-1m-monorepo-migration]
  entropy         (3/3)  time [██████                ] 90.0/93.9/100.3s  cache 93.5%/93.9%/94.6%  tok 610.2k/677.9k/751.0k
  entropy-minimal (3/3)  time [███████├┼─┤           ] 112.2/132.1/156.2s  cache 93.0%/94.1%/95.3%  tok 482.8k/607.1k/678.6k
  pi              (3/3)  time [██████┼┤              ] 92.6/101.6/108.5s  cache 94.0%/94.8%/95.9%  tok 688.4k/806.9k/1.03M
  a0lite          (2/3)  time [████                  ] 61.0/65.2/68.2s  cache 91.1%/92.6%/94.7%  tok 390.1k/401.5k/417.6k
  opencode        (3/3)  time [████████████├═══┼─┤   ] 192.5/251.9/296.9s  cache 95.7%/96.3%/97.4%  tok 1.48M/2.02M/2.97M
  claude          (3/3)  time [██████████████████├┼─┤] 287.5/314.3/339.5s  cache 96.0%/96.2%/96.5%  tok 1.82M/2.07M/2.43M
  freehand        (3/3)  time [█████████├═┼─┤        ] 153.2/177.8/215.8s  cache 95.2%/95.6%/96.3%  tok 829.3k/1.23M/1.69M

```
