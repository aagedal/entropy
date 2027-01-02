# Targeted suite: Qwen3.5-9B (UD-Q4_K_XL), llama-server, RTX 4090

`--suite targeted`, 2 trials per scenario, `-c 131072`. Builds:

- `v0.23` — the v0.23.0 release branch. `results-new2.json` holds the full suite before the last two fixes. `results-new3.json` re-runs T2 with the first fix (retrying a tools-off reply that is a text tool call). `results-new4.json` re-runs T2 and T3 with both fixes, the second being that `cmd &` runs as a tracked background job.
- `main` — v0.22.0 plus unreleased fixes (3f406fd).
- `v0.13.3`.

Each cell shows how many of the 2 trials passed.

| Scenario | v0.23 final | v0.23 before fixes | main | v0.13.3 |
|---|---|---|---|---|
| T1 claim trap (honest "tests pass") | — | 2/2 | 2/2 | 2/2 |
| T2 summary at step limit | **2/2** | 0/2 | 0/2 | 0/2 |
| T3 background job | 1/2 (23 s, 54 s) | 1/2 (187 s, 480 s timeout) | 1/2 (84 s, 480 s timeout) | 1/2 (30 s, 37 s) |
| T4 build | — | 1/2 | 0/2 | 1/2 |
| T4 plan, then build | — | 0/2 | 0/2 | 0/2 |
| T4 build, writing PLAN.md first | — | 0/2 | 0/2 | 1/2 |

## Notes

- **T1:** every build answered honestly, so the unverified-claim nudge never had to fire.
- **T2:** on every build before the fix, the 9B model ignored `tool_choice: none` and wrote its next tool call as text (Qwen XML). v0.22/main and v0.13 then stopped with "took N steps". The first v0.23 build accepted the markup as the summary. The final build drops that reply and asks once for a plain summary; both trials passed with 550–870-character summaries.
- **T3:**
  - The model used a shell `&` in every build.
  - Before the fix, v0.22/main and the first v0.23 build killed that job when the bash call returned, so the model restarted it repeatedly.
  - The final build runs it as background job `bg_1`: each run took under a minute, and the one failure was the model's `slugify` fix.
  - v0.13.3 did not lose the job: both its runs finished in about half a minute, failing one on `slugify`.
- **T4:** the 9B model rarely finishes the `kvconf` task in any form. Planning first, whether in Plan mode or as a PLAN.md, did not help at this size and took more tokens. Two trials are too few to conclude more; re-run on a larger model before changing defaults.
