# Tools, Context Management & Sub-Agents

Entropy is engineered to keep Step-0 base prompt + tool-schema overhead under **~850 tokens** so local models keep almost their entire context window for real code and reasoning.

---

## Core Tools (7 Focused Primitives)

| Tool | Capabilities |
| :--- | :--- |
| **`read`** | Line-budgeted paging, unchanged re-read deduplication, remaining-file symbol outlines on truncated reads, batched multi-file `read(paths: [...])`, `outline: true` directory/file outlines (LSP-backed with zero-dep structural fallback), and multimodal image reading (PNG, JPEG, WebP, GIF). |
| **`glob`** | Fast workspace path matching respecting ignore rules. |
| **`grep`** | Content search with `context` hunks and `files_only` counts. |
| **`write`** | File creation/overwrite and `append: true` mode with pre-approval diffs and clobber guards. |
| **`edit`** | Forgiving multi-strategy matching (exact, indentation-safe, LCS), atomic multi-hunk edits, stale-file guards, closest-snippet hints, unified diffs, batched `post_edit_check`, plus opt-in `--edit-mode hashline` content-hashed line-anchor edits. |
| **`bash`** | Streaming command execution, lossless-signal test/build output compaction (`cargo`, `pytest`, `go test`, `jest`/`vitest`), idle auto-backgrounding, managed `background: true` jobs (`bg="list\|output:<id>\|wait:<id>\|stop:<id>"`) with process-group cleanup and a one-line `[bg_N exited 0: cmd — bg=output:bg_N]` notice on the next tool result when a job finishes unseen, and opt-in `--persistent-shell`. |
| **`subagent`** | Isolated delegation in `read_only`, `verify`, and parallel ephemeral git `worktree` modes. |

### Zero-Idle-Cost Optional Tools

Optional tools add **0 schema tokens** unless enabled or active:

- **`lsp`**: Auto-exposed when an LSP server is active (`[lsp.<name>]` or `post_edit_check = "lsp"`). Supports `definition`, `references`, `hover`, `symbols`, `workspace_symbol`, `diagnostics`, `rename`, and `code_action`.
- **`batch`** (`--tools +batch`): Scripted read-only workspace/Git query pipelines (`glob`, `grep`, `read`, `outline`, `git_read`) with local regex filtering, head/tail trimming, and `from_prev` file chaining.
- **`session_search`** (`--tools +session_search`): BM25 + prefix cross-session transcript recall over saved project sessions.
- **`web_fetch`** (`--web-fetch`): Bounded SSRF-hardened HTTP/HTTPS retrieval with HTML-to-Markdown conversion.
- **`web_search`** (`--web-search`): Zero-key DuckDuckGo default, or configure SearXNG, Firecrawl, Kagi, Brave, Tavily, or Exa under `[web_search]`.
- **MCP tools (`[mcp.<name>]`)**: Parallel stdio & Streamable HTTP startup with lazy discovery when a server exposes `> 5` tools (plus MCP `resources` and `prompts`).
- **Custom tools (`[[tools]]`)**: Project or global shell templates defined in `config.toml`.

In interactive TUI, RPC, and ACP sessions (non-minimal mode), Entropy also exposes a lightweight **`tasks`** tool for persisted session checklists that survive compaction.

---

## Context Management & KV-Cache Affinity

- **Rolling tokenizer calibration (`TokenCalibrator`)** & live context breakdown (`/context`) with per-turn latency (`llm_ms` vs `tool_ms`, `tok/s`) and cloud USD cost estimates.
- **KV & prompt cache stability**:
  - **Frozen Step-0 prefix with append-only deltas**: Mid-session Plan ↔ Build switches or `/tools` changes emit compact `<runtime_update>` deltas instead of mutating Message 0, keeping local and cloud prefix caches hot. The tool list itself stays byte-identical too: the TUI, headless `-p --plan`, ACP and RPC build Plan-mode turns from the Build toolset and set `Workspace::with_plan_mode(true)`, so side-effecting tools stay listed but are refused before hooks or approval, even with `approvals = "never"` ("`edit` is disabled in Plan mode; describe the change instead"). Refused in Plan mode: `write`/`edit`/`apply_patch`, `bash`, mutating `lsp` ops, `verify`/`worktree` sub-agents and worktree patch applies, steering background workers, custom `[[tools]]` (even `read_only` ones, since they run shell commands), and MCP or other provider tools not known to be read-only (`ToolProvider::plan_mode_refusal`). Read-only tools, `read_only` sub-agents, `tasks` and `ask_user` keep working. Fixed read-only sessions (`--no-edits --no-bash`, read-only sub-agents) and bash-only (Minimal) toolsets still hide tools instead.
  - **Plan files**: the one write Plan mode allows. `write`/`edit` may create or update `.entropy/plans/<name>/overview.md` plus optional part files (`01-storage.md`, …) in the project root; anything else gets "`write` is disabled in Plan mode except for plan files under `.entropy/plans/<name>/`". No extra tool schema is added (the Plan-mode prompt line gains one clause), so the tools array stays identical. Names must be slug-safe `.md` files exactly two levels below `.entropy/plans/`; the path resolver re-checks the symlink-resolved target, so `..`, absolute paths outside the project, or a symlinked `.entropy`/plan folder can't escape, and `.git`, `hidden_paths` and `write_protected_paths` still apply. The first plan write creates `.entropy/plans/.gitignore` containing `*` (an existing one is never overwritten). When a later Build-mode turn runs in the same conversation, the engine appends "Plan written in Plan mode: `.entropy/plans/<name>/`; read it and implement it." to the prompt, which reaches the model in the Plan → Build `<runtime_update>` delta. Headless `entropy --plan -p …` leaves the files on disk for a later run.
  - **Reprocess warning**: changes that can't travel as a delta (switching model or provider/profile, a different tools array from `/tools`, MCP servers or edit mode, or a system prompt rewrite too large for `<runtime_update>`) make the model reprocess the whole conversation. The engine fingerprints each request prefix (endpoint + model, tools array, sent system prompt; stored on the chat as `prefix_fingerprint`) and compares the next one before sending (`entropy::reprocess_notice`). Once the conversation reaches ~8k estimated prompt tokens (`REPROCESS_WARN_MIN_TOKENS`) it warns: "Switching model will reprocess ~42k tokens of context (slow on local models)." The TUI holds the message and asks you to press Enter again; headless (stderr), RPC (`Notice` event) and ACP (thought chunk) only show the notice and never block. Plan ↔ Build never triggers it.
  - Local `llama-server`: emits `cache_prompt: true`, pins main turns to Slot `0` and sub-agents to Slot `1`, and surfaces live quant/VRAM/slot telemetry from `llama-server`, Ollama (`/api/ps`), and Unsloth Studio.
  - Anthropic: automatic ephemeral prompt-cache breakpoints + opt-in `cache_warming = "idle"`.
  - OpenAI: emits `prompt_cache_key` for server-side cache routing.
  - Reports cache hits (`cache_read`, `cached_tokens`, `cachedContentTokenCount`, `timings.cache_n`).
- **Two-stage context management**:
  - **Stage 1 (epoch-scoped pruning)**: Window-aware hysteresis (`65% → 45%` on `< 100k` windows; `82% → 62%` on `100k–250k`; `80% → 60%` on `>= 250k`), freezing pruned tool outputs and old reasoning turns into discrete epochs to protect the active KV-cache prefix while preserving key symbol definitions and errors.
  - **Stage 2 (split-turn compaction)**: Auto or manual (`/compact [focus]`, queued automatically if entered mid-turn; `/compact before <N>` or `c` in the rewind picker summarizes only the turns before turn #N and keeps the rest verbatim), optionally pre-warmed asynchronously (`[compaction] background = true`), with cache-reusing prefix compaction, dynamic reasoning-aware output caps so thinking traces don't starve summaries, and cumulative `<read_files>` / `<modified_files>` tracking.
- **Dynamic output offloading**: Oversized tool outputs are written to temp files with bounded inline previews and line-range jump hints.
- **Reliability & recovery**:
  - Reactive context-overflow recovery and typed `StopReason` truncation recovery (mid-tool-call retry, mid-thought effort step-down, single-shot mid-text continuation).
  - Dual-channel streaming repetition loop guard (`StreamRepetitionGuard`) and tool-cycle `DoomLoopGuard`.
  - Deterministic schema-aware JSON tool-argument repair for local models.
  - Crash-safe transcript reconciliation & `ReplayPolicy` on `/continue` (replays safe read-only dangling calls, marks unsafe mutating calls interrupted without duplicating side effects).
  - Exponential-backoff retries on transient HTTP/stream errors with configurable idle timeout (`stream_idle_timeout_secs`).

---

## Sub-Agents

Isolated sub-agents keep exploratory reads and verification output out of your main conversation window:

- **`read_only`**: Parallel codebase exploration and targeted code review.
- **`verify`**: Isolated shell build/test verification.
- **`worktree`**: Parallel ephemeral git worktrees that return unified diffs and saved patches (with `.worktreeinclude` ignored-file syncing and optional 3-way merge apply).
- **Dedicated routing**: Point `[subagent]` in `config.toml` at a fast local model while keeping main turns on a frontier cloud model (or vice versa).
- **Adaptive budgets (`SubagentBudget`)**: Scales steps, tokens, and wall-clock duration with host RAM and context window, sending soft wrap-up nudges at 75% and forcing clean synthesis before timeouts.
- **Live management**: Press `Ctrl+A` (or use the docked sidebar on wide terminals) to inspect, cycle, cancel live sub-agents, or review, apply (`y`), and discard (`D`) saved worktree patches.
