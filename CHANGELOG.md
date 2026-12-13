# Changelog

All notable changes to Entropy are documented in this file.

## [0.11.0] - 2026-12-13

### TUI Rendering Performance, Themes & UX
- **60 FPS frame coalescing & incremental streaming caches**: Added incremental `StreamingRenderCache` and `StreamingThinkingCache` prefix/tail caching, lock-free thread-local theme caching, zero-allocation `Cow` terminal sanitization, bounded `O(max_cols)` inline truncation, plain/ASCII wrapping fast paths, and cached transcript search (`TranscriptSearchCache`), diff overlays (`DiffOverlayCache`), and `@file` suggestions (`AtSuggestCache`), while pacing high-frequency streaming bursts to a 16ms frame budget with immediate redraws for input, approvals, and turn completion.
- **Live-preview `/theme` picker, new palettes & reasoning/tool separation**: Added 6 curated truecolor palettes (`tokyo`, `catppuccin`, `gruvbox`, `synthwave`, `nord`, `rose-pine`) with an interactive `/theme` modal featuring live palette swatches and a 5-row live sample preview; separated reasoning blocks from tool executions across all themes with dedicated semantic tokens (`think_border`, `think_fg`, `think_bg`, `tool_bg`, `tool_accent`), italic dotted thought rails, and solid framed tool cards; added an animated idle launch prism screen with wordmark shimmer, orbital particles, and rippling swatches.
- **Actionable `/status` view, hot-reloaded config & shortcut fallbacks**: Enhanced all 4 `/status` tabs with explicit `→ <how to change>` hints, quick-edit hotkeys (`[p]` provider, `[m]` model, `[t]` theme, `[e]` edit config), and live config hot-reload after `/config edit` (guarded by `mutate_global_config_file` to prevent overwriting malformed TOML); added `F2`/`F3`/`F4` non-Alt fallbacks and opt-in `macos_option_shortcuts`; preserved auto-detect across `/config save` and rejected non-model probe JSON; added instant substring-preserving `Ctrl+F` highlighting, an 8-step fractional context gauge, live tool elapsed timers, `~N tok` draft estimates, and picker `(cur/total)` counters.

### Long-Context Harness (256k–1M) & Local KV-Cache Scaling
- **Window-scaled output caps, pruning & compaction**: Split read `inline_output_cap` (48 KB at 256k, 84 KB at 1M+, `subagent_inline_output_cap` up to 32 KB) from non-read tools (`bash`/`grep`/`glob` capped at 28 KB); scaled Stage 1 pruning and Stage 2 compaction parameters (`keep_recent_tokens`, retention counts, `prune_ratio`, `min_prune_epoch_savings`, summary budget, and `0.95` cache-reusing `safe_ceiling`) plus local idle/synthesis timeouts (`600s` at `>=250k`, `900s` at `>=500k`) for 256k–1M context windows.
- **Prompt & KV-cache alignment**: Added the 4th Anthropic ephemeral prompt-cache breakpoint on the penultimate `user` message, probed `llama-server` `/props` for `total_slots` to reserve Slot 0 for the parent while clamping `CapableLocal` sub-agent concurrency and pinning `SUBAGENT_CACHE_SLOT`, and added KV-cache prefix byte-stability regression coverage.

### Security, Secret Masking & Core Reliability
- **Provider secret stripping & streaming redaction**: Added `SecretMasker` and `StreamingSecretMasker` to strip built-in and config-defined provider secret env vars from local, persistent, and sandboxed child shells (including sub-agents and `!cmd`) and redact raw, multiline, JSON-escaped, URL-encoded, and 3-phase base64-aligned secrets across streaming tool output, offloaded temp files, hook/sub-agent outputs, and composer history.
- **Approval, worktree & skill-import hardening**: Auto-allowed leading relative `cd <subpath> && <safe>` chains while keeping path escapes gated; closed approval bypasses across `xargs`/`find -exec` (re-quoting argv and unwrapping for custom `deny_commands`), `git branch`, `git grep --open-files-in-pager`, `python3 -m`/`uv run`/`npx --no-install`, `eslint`/`biome`, `node`/`mypy`/`jest`/`vitest`/`bun`/`unittest`, `mkfs`, and stdin-piped `dd`; rejected out-of-workspace sub-agent worktree patches; and hardened skill importer Git URLs, `0o700` temp dirs, and `git clone` timeouts (`ProcessGroupKillGuard`).
- **Core engine, wire, LSP & TUI/ACP/RPC fixes**: Serialized Unix subprocess spawns via `spawn_tokio_command`, preserved pre-bash Git checkpoints across idle auto-backgrounding, added split multi-byte UTF-8 buffering in `HeadTailBuffer`, stripped orphaned/unmatched `role: "tool"` wire messages instead of synthesizing unmatched IDs, guarded sampling overrides on reasoning models and text tool-call extraction when `disable_tool_calls` is set, fixed stale `LspManager` diagnostics, fixed TUI `TurnFinished` disk overwrite, `Ctrl+W` UTF-8 panic in search, `_snake_case` italic leaks, and multi-line CSS block comments.

### Benchmarking
- **256k / 1M long-context benchmark suite (`--suite long`)**: Added hidden-graded `L1-256k-ledger-audit` (256k) and `L2-1m-monorepo-migration` (1M) tasks under `benchmarks/context-bench/long_tasks/` with per-scenario `min_timeout_s` and proxy `upstream_timeout` support, verified on `Qwen4-35B-A3B` (`llama-server`, 1M ctx) with 85.1% and 92.4% KV-cache hit rates.

## [0.10.0] - 2026-12-12

### TUI Overhaul & Daily-Driver UX
- **Full-width left-accent layout & live `/theme` switcher**: Overhauled the TUI with a calm left-accent transcript layout, adaptive dark/light/ANSI-16/`NO_COLOR` palettes with live `/theme` switching, high-contrast selection indicators (`▸ ` + `REVERSED` mono fallback), rich parse-before-wrap Markdown (including `**bold with \`code\`**`), and highlight-before-wrap syntax highlighting (fixing `// ... */` inside multi-line block comments).
- **In-transcript search (`Ctrl+F`), history search (`Ctrl+R`) & scroll anchoring**: Added live in-transcript search with match highlighting and `Enter`/`Shift+Enter` jumping, reverse prompt-history search (`Ctrl+R`), scroll-top anchoring when scrolled up during live streaming, and a floating `↓ +N lines · End` indicator.
- **Composer, queue & tool-card polish**: Added collapsible large-paste chips (preserved across undo/redo, atomic Backspace/Delete, expanded on `Alt+Enter` follow-up), persistent mid-turn steer/follow-up queue strip, `Ctrl+Backspace`/`Alt+D` word deletion, compact stacked read-only tool summaries with per-tool durations, collapsed live thinking previews, accurate per-step live `tok/s`, inline approval denial feedback (`[f]`), true split-pane `/diff` chat reflow, async clipboard image paste (`Ctrl+V`), typed toast severities with one-shot expiry timers, and startup config parse warnings.

### Core Harness, Local Models & Reliability
- **KV-cache stability, thinking headroom & local discovery**: Added Unsloth Studio local discovery, Qwen4 window defaults, front-loaded `/think first` (`first_step_effort`), per-profile sampling/`extra_body` overrides, OpenAI Responses encrypted reasoning, `<think>` stripping in non-streaming responses, KV-cache-aligned `chat_template_kwargs` + thinking output headroom during cached-prefix compaction, and opt-in redacted wire error diagnostic dumps (`ENTROPY_DUMP_WIRE_ERRORS`).
- **Leaner schemas & forgiving local-model tool loops**: Tightened `tasks`, `lsp` (`4.3 KB` → `3.9 KB`), and `subagent` schemas (~200+ tokens saved per turn), removed `{line_no:>6}\t` gutters from `edit` `Closest lines` hints, ignored empty optional `"edits": []` / `"update": []` arrays, invalidated read-dedup ranges on failed `edit`, added LCS edit matching, and added tool-argument repetition & doom-loop circuit-breaker guards.
- **Safe `bash` git checkpoints, approvals & output compaction**: Added Git-backed `bash` checkpoints that capture pre-dirty/untracked files asynchronously without clobbering untouched user edits on `/undo`; added safe Unix pipelines and `&&` verification chains + common verifiers (`cargo build`, `node --test`, `npm/pnpm run test|typecheck|lint`, `eslint`, `biome check`, `uv run ruff check`); and upgraded Cargo (`thiserror`/`fail` crate-safe) and `go test ./...` output compaction.
- **Skills, MCP & extensibility**: Added cross-harness `/import skills` (with optional LLM adaptation), resilient remote HTTP MCP tool manifest caching with lazy reconnect, MCP `readOnlyHint` + `tasks remove`, cloud env auto-connect, global memory, persisted session cost, and per-tool hook parallelism.

### Benchmarking
- **Full 16-scenario `Qwen4-35B-A3B` benchmark & harness isolation**: Hardened `opencode`, `omp`, and `claude` isolation in `benchmarks/context-bench/run_bench.py` and verified all 16 Linux scenarios (`S1`–`S6` + `C1`–`C4`, `C6`–`C11`) against `pi 1.8.0`, `omp 19.4.9`, `opencode 2.5.0`, and `claude 2.1.340` on `llama-server` (0 timeouts, lowest cumulative tokens at 1.84M, fastest total wall-clock at 13.5m, only harness passing tight-24k `C4-rust-wal-compaction`).

## [0.9.0] - 2026-12-11

### Tooling, LSP & Context Discovery
- **LSP `rename` & `code_action` refactoring**: Added workspace-wide `lsp(action: "rename")` and `lsp(action: "code_action")` with atomic workspace-edit application, `/undo` checkpointing, approval gating, readiness retries, and ACP diff previews.
- **Directory outlines & module doc summaries (`read(outline: true)`)**: Extended `read(outline: true)` to summarize source directories with pagination, compact per-file symbol/doc-comment outlines, and safe in-workspace symlink handling.
- **Hierarchical & lazy `AGENTS.md` / `CLAUDE.md` discovery**: Loads repository-root-to-cwd instruction chains top-down at startup and lazily injects subdirectory `AGENTS.md`/`CLAUDE.md` files on first `read`/`write`/`edit`, with per-directory symlink containment, canonical deduplication, and cache invalidation on pruning/compaction.
- **Idle `bash` auto-backgrounding & partial timeout output**: Automatically promotes silent foreground `bash` commands (without an explicit `timeout`) into `BackgroundProcessManager` after 45s of silence with captured partial output and clean orphan process-group teardown, while preserving partial output on explicit timeouts.
- **Tool ergonomics & output compaction**: Added line-range hints on offloaded outputs, compact `write` confirmations, multi-hunk no-op hunk skipping with fuzzy no-op rejection, `edits: null` handling, tail-biased bash offloading, UI-only `entropy_display` diffs stripped from wire payloads, and hardened ANSI/OSC/test-runner output compaction.

### KV-Cache Stability, Compaction & Agent Loop Reliability
- **Epoch-scoped Stage 1 pruning & `reasoning_content` pruning**: Eliminated Stage 1 KV-cache prefix thrashing by freezing pruned tool outputs and old `reasoning_content` turns into discrete epochs, while preserving the active KV-cache prefix across sub-agent synthesis and Anthropic tool-choice fallback.
- **Hardened Stage 2 compaction**: Added cache-reusing prefix compaction (`complete_cached_prefix_text`), pinned original user intent, progressive `100% → 70% → 45%` shrink-retry (including scaled tool clips), wire-token retention budgeting (ignoring UI-only `entropy_display`), and error-preserving pruned stubs.
- **Expanded loop guards & step budgets**: Raised `MAX_STEPS` to `100`, added main-loop soft/final step-budget wrap-up nudges, clearer stale-read errors, and upgraded `DoomLoopGuard` to detect per-file `edit` failure streaks and repeated normalized `bash`/tool errors (while ignoring passing `"0 failed"` summaries).
- **Wire, TUI & ACP hardening**: Preserved structured error codes/statuses across Anthropic, OpenAI Responses, and Gemini SSE parsers for reliable transient retries; routed mutating `lsp` `PostEdit` hook diagnostics to the model; fixed TUI raw-mode `entropy_display` and multimodal image tool rendering; fixed ACP `entropy_display` fallback, chained multi-edit diff previews, and post-stream `<think>` deduplication; and replaced prose scraping with harness-recorded `SubagentEvent::Completed.patch_path`.

### Benchmarking
- **Multi-language capability suite (`C1`–`C11`) & `S6` LSP benchmark**: Added contamination-free capability tasks across Rust, Python, TypeScript, C, and Swift, plus the `S6` LSP refactoring benchmark, Min/Avg/Max whisker charts, and hardened scoring/verifier hygiene.

## [0.8.1] - 2026-12-07

### Harness Reliability & Tooling
- **Blocking `stop` lifecycle hook**: Added `event = "stop"` to `[[hooks]]` (`HookEvent::Stop`, `StopHookOutcome`) to run verification commands before a turn completes with zero tool calls, feeding concise failure diagnostics back into the agent loop (capped at 2 retries) with zero base prompt token overhead.
- **`write` `append` mode & chunked-write clobber guard**: Added optional `append: boolean` support to the `write` tool (with TUI and ACP pre-approval diff previews) plus a one-shot clobber guard in `FileReadTracker` that warns when overwriting a recently written substantial file while dropping its opening header.
- **Mid-stream disconnect & transient HTTP-200 error retries**: Extended `stream_chat_with_cache` to retry mid-stream disconnects, idle timeouts, and transient HTTP 200 SSE/JSON error bodies (`overloaded`, `rate_limit`, `502`/`503`/`504`/`529`) up to `options.max_retries`, clearing partial streamed UI deltas before re-streaming while failing fast on auth/client/context-overflow errors.
- **Schema coercion & `DoomLoopGuard` cycle detection**: Extended `coerce_value_to_schema` to losslessly coerce whole-number floats for `integer` parameters and unpack stringified JSON arrays/objects, and upgraded `DoomLoopGuard` with a sliding ring buffer detecting 2- and 3-step ping-pong tool-call cycles (`A → B` × 3, `A → B → C` × 3) with cooldown.

### Benchmarking
- **Multi-trial `context-bench` evaluation & trace archiving**: Added `--trials N`, `--token-cost-weight`, `--compare-baseline`, and `--min-delta` to `benchmarks/context-bench/run_bench.py`, archiving per-trial JSONL traces and stdout/stderr, reporting spread and collapse counts, and recomputing blended scores from raw trial metrics.

## [0.8.0] - 2026-12-07

### Adaptive Local-First Capabilities & New Tools
- **Adaptive `RuntimeProfile`**: Added live host RAM probing (macOS/Linux) to scale local-model sub-agent step/token/concurrency budgets, fuzzy edit thresholds, and `read` deduplication windows automatically while preserving local-model-first defaults.
- **Shared task list (`tasks` tool)**: Added a persisted `tasks` tool stored on `Chat`, preserved across Stage 2 compaction snapshots, rendered in the TUI task strip and `/tasks` overlay, emitted as ACP plan updates, and exposed in RPC state.
- **Opt-in `web_search` tool & `/web-search`**: Added zero-idle-cost opt-in web search (0 schema tokens when disabled) supporting DuckDuckGo (zero-key default), SearXNG, Firecrawl (plus SSRF-gated `/v2/scrape` integration for `web_fetch`), Kagi (v1 & legacy v0), Brave, Tavily, and Exa, with TUI `/web-search` provider switching.
- **Tooling, LSP & sub-agent upgrades**: Added `read(force)` + deduplication window, `grep` flags/pagination/safe symlinks, `bash(cwd)`, indentation-safe `edit`, LSP `workspace_symbol` + `diagnostics`, resumable sub-agents, per-call `max_steps`, and checkpointed worktree `apply_patch`.

### Wire, Engine & Local-Model Reliability
- **Tool-call recovery & wire hardening**: Hardened tool-call recovery, text-embedded tool-call markdown code-fence guards, image fallback/stripping, `max_tokens` clamping, retry handling, non-interactive shell environment defaults, and request/body timeouts across wire adapters.
- **Protocol & context accuracy**: Fixed unique tool-call ID disambiguation, observed-token position-indexed pruning before compaction, explicit compaction buffer preservation, Anthropic/Gemini/OpenAI Responses/SSE protocol edge cases (including Gemini free-form/empty tool schemas, explicit `/chat/completions` wire preservation, root-mounted & query-param URLs, and rejecting zero-context models), crash-recovery replay, follow-up/queued message draining, and clean turn-stop / background compaction reaping.
- **Benchmark proxy & test reliability**: Fixed `context-bench` proxy `/v1` prefix duplication, `S4`/`S5` timeout handling, and fail-fast mock-server cancellation tests.

### Security, Sandbox & Cross-Platform Hardening
- **Shell approval parser & template safety**: Hardened shell deny/approval parsing against wrapper/flag bypasses, redirection splits, line continuations, and nested command substitutions; tightened shell template quoting and persistent environment filtering.
- **OS sandbox & filesystem containment**: Fixed `workspace-net` DNS resolution in macOS Seatbelt and Linux sandboxes, Seatbelt UNIX socket rules, Linux Landlock device/symlink rules (omitting `/dev/stdin|stdout|stderr|fd` to prevent `EBADFD`), `O_NOFOLLOW` reads, Windows verbatim `\\?\` / UNC `cwd` / CRLF / worktree path handling, atomic checkpoint restore with relative-path validation and strict temp-file permissions, and evicted temp-file cleanup.
- **Web, MCP, LSP & sub-agent isolation**: Eliminated `O(N^2)` HTML/web parsing DoS, tightened SSRF pinning and UTF-8/delimiter bounds in `web_fetch`/`web_search`, hardened MCP argument validation/HTTP re-init/OAuth refresh locking & `WWW-Authenticate` discovery, hardened LSP backoff/respawn/URI handling, enforced private worktrees with literal git pathspecs and workspace-scoped offloading, and hardened workspace-trust persistence.
- **TUI, CLI, ACP & RPC polish**: Sanitized terminal escape sequences across CLI/TUI output, guarded inline popup bounds / CJK approval width / notice clamping / scrollback / Windows AltGr & resume quoting, fixed ACP/RPC active-turn cleanup on broken stdout transport and reverse-RPC/terminal/MCP cancellation lifecycles, and validated CLI workspace directory arguments.

## [0.7.0] - 2026-12-04

### Local-Model Reliability & Context Management
- **Streaming repetition loop guard**: Added incremental dual-channel (`content` + `reasoning`) `StreamRepetitionGuard` / `RepetitionDetector` to abort degenerate token loops early, preserve the non-degenerate prefix, and discard corrupted partial tool calls without false-positive aborts on repetitive code boilerplate (`#[serde(...)]`, schemas, tables).
- **Mid-thought truncation recovery & intent nudges**: Added inline `<think>` normalization (`normalize_inline_thinking`), single-shot cut-thought recovery (temporarily lowering reasoning effort so the model emits its answer/tool call), short-intent-without-action nudging, and window-aware thinking budgets across Anthropic and Gemini.
- **Schema-aware tool-call argument repair**: Expanded `repair_tool_arguments_with_schema` to recover malformed delimiters, coerced primitives, bare-string arguments, and `<tool_call>` text-embedded tool calls on local models.
- **Rolling compaction headroom & background pre-compaction**: Added configurable `[compaction]` (`buffer` headroom and `background = true` async pre-compaction anchored between Stage 1 pruning and Stage 2 compaction), rolling compaction target headroom (~72% of compact threshold for local KV-cache stability), and DeepSeek / OpenAI-compatible active-turn `reasoning_content` replay (including across split-turn compactions) with automatic 400/422 strip-and-retry fallback.

### Protocols, Sessions & Cross-Harness Ergonomics
- **MCP `2026-07-28` stateless HTTP support**: Added `protocol` configuration, automatic stateless fallback on `initialize` rejection (JSON & SSE), custom protocol header/body alignment, and negotiated stateless upgrade.
- **Isolated session worktrees (`-w` / `--worktree[=NAME]`)**: Added persistent named or collision-safe auto-named git worktree sessions (`create_or_attach_session_worktree`) keyed by common git dir, with validation on re-attach and branch/path summaries on exit.
- **Opt-in persistent shell (`--persistent-shell` / `persistent_shell = true`)**: Added `PersistentShellRunner` preserving `cwd` and exported env vars across `bash` turns in TUI, RPC, and ACP modes (including inside macOS Seatbelt and Linux Bubblewrap/Landlock sandboxes), while isolating `post_edit_check` and `verify` sub-agents on the stateless inner runner.
- **Cross-harness `/import` command**: Added `/import [claude|codex|pi|opencode] [--project] [--apply] [--overwrite]` to migrate MCP servers from Claude Code, Codex CLI, Pi, and OpenCode with bounded reads, inline-secret detection, and strict workspace-trust isolation (workspace-local configs never auto-import into global `config.toml`).
- **TUI & provider polish**: Added tabbed `/status` overlay, side-by-side split-pane `/diff` view (with safe small-terminal clamping), OSC 7577 terminal resume protocol support, opt-in Anthropic idle prompt-cache warming (`cache_warming = "idle"`), OpenAI Responses `reasoning_summary` (`/think summary`), provider-aware `stream_idle_timeout_secs`, llama-server router `[loaded]`/`[unloaded]` model badges, and cumulative sub-agent token/USD cost rollup.

### Security & Stability Hardening
- **Hardened `PersistentShellRunner` & Linux `bwrap` sandbox**: Replaced predictable `/tmp` state files with private `0o700` dirs + pre-created `0o600` files, RAII cleanup on cancellation, `O_NOFOLLOW | O_NONBLOCK` + UID + size-capped NUL-delimited parsing, strict env denylist (`LD_*`, `DYLD_*`, `PATH`, `IFS`, `ENV`, `SSH_AUTH_SOCK`, `DOCKER_HOST`, etc.), inner-script application for `build_command` (preventing host `bwrap`/`sandbox-exec` env injection), and Bubblewrap `session_temp_dir` bind-mounting.
- **Trust & lifecycle fixes**: Gated untrusted workspace files in `/import` and extreme `stream_idle_timeout_secs` in `.entropy/config.toml`; propagated `persistent_shell`, `cache_warming`, and `sandbox_writable_paths` on workspace trust approval; fixed background compaction cancellation leaks and stale-handle handling; aligned Anthropic `warm_prompt_cache` with the exact real turn prefix and trimmed trailing assistant turns; prevented split-pane `/diff` panics on short wide terminals; and protected pre-existing directories on worktree creation failure.

## [0.6.0] - 2026-12-02

### ACP v1 Host Integration
- **Host-delegated filesystem (`fs/read_text_file`, `fs/write_text_file`)**: Added pluggable `entropy::HostFileSystem` on `Workspace` and wired `AcpHostFileSystem` when advertised by `clientCapabilities.fs`, allowing editors to serve unsaved dirty buffers to `read`/`edit` and track agent writes in their native undo stack.
- **Host-delegated terminal (`terminal/*`)**: Added `AcpTerminalRunner` implementing `CommandRunner` over `terminal/create`, `terminal/wait_for_exit`, `terminal/output`, `terminal/kill`, and `terminal/release` when advertised by `clientCapabilities.terminal` (while preserving OS sandboxing whenever `sandbox != off`).
- **Inline diff previews & mid-turn steering**: Attached structured ACP `diff` content blocks (`{ type: "diff", path, oldText, newText }`) to `edit`/`write` `session/request_permission` and `tool_call_update` messages, and added mid-turn steering support via `session/prompt` `_meta.steer: true`.
- **Worktree patch management over ACP & RPC**: Added `/patches`, `/apply-patch [id|path] [--3way]`, and `/discard-patch [id|path]` in `--acp`, plus `patches`, `apply_patch`, and `discard_patch` commands in `--rpc`.

### Sub-Agent & Core Tooling Level-Up
- **Parallel `worktree` sub-agents**: Upgraded `engine::run_turn` to execute contiguous `worktree` (and mixed `read_only`/`worktree`) sub-agent batches concurrently via `join_all` (with sequential interactive approval gating and deterministic result ordering).
- **3-way merge fallback & persisted patch metadata**: Added `git::apply_patch_file_with_options(..., allow_three_way)` for combining parallel worktree patches, persisted `patch_path` in `SubagentMeta` across reloads, and added shared `list_worktree_patches` / `discard_worktree_patch` helpers.
- **Prompt alignment**: Updated base system prompt to inform models of `verify` and parallel `worktree` sub-agent modes when enabled (0 extra tokens in Plan mode).
- **Opt-in zero-idle-cost `web_fetch` tool**: Added `WebFetchProvider` (`--web-fetch` or `web_fetch = true` in `config.toml`; 0 schema tokens when off or under offline `--sandbox workspace`) with per-hop DNS/IP SSRF protection, 2 MiB download caps, cancellation, and zero-dependency HTML-to-Markdown conversion.

### Local-Model Context & Benchmark Efficiency
- **Lossless-signal build & test output compaction**: Automatically strips ANSI/carriage-return spinner noise and collapses repetitive `cargo` compile/passing-test, `pytest`, `go test`, and `jest`/`vitest` lines inside `bash` while preserving every failure, panic, warning, error, and summary line verbatim (0 prompt/schema overhead).
- **Tighter local `read` & sub-agent budgets**: Tuned `inline_output_cap` (5 KB at 16k, 16 KB at 64k), added `subagent_inline_output_cap` (~10.6 KB on 64k paired with remaining-file jump outlines), introduced `ContextBudget::for_subagent` (`55% → 35%` pruning on `<=64k` windows), and tightened local `SubagentBudget` defaults (`8` steps, `2×` window / `131k` tok cap, `120s` duration) to prevent multi-read timeouts.
- **Fact-preserving pruning & compaction (`S5` retention)**: Deterministically retains key constant/definition declarations in Stage 1 `read` pruning stubs (`Key defs: ...`), Stage 2 clipped compaction transcripts (`[tool key defs]`), and fallback extractive summaries; updated `S5-compaction-retention` benchmark paths for modularized `subagent/mod.rs` and `mcp/mod.rs`.

### Ecosystem, Security & Daily-Driver Polish
- **Workspace-trust gating for `.entropy/config.toml`**: Added SHA-256-pinned `WorkspaceTrustStore` (`~/.config/entropy/trusted-workspaces.json`, `0o600` on Unix) gating sensitive project-local settings (`[mcp.*]`, `[lsp.*]`, `[[hooks]]`, `post_edit_check`, `[[tools]]`, `approvals`, `sandbox`, `permissions`, `web_fetch`, elevated `subagent` limits, project prompts, and endpoint/credential overrides) with interactive TUI trust modal, `/trust [status|revoke]`, `--trust-workspace` CLI flag, and fail-closed defaults in headless/ACP/RPC modes.
- **MCP 2025-03-26 OAuth 2.0 Interactive PKCE + Dynamic Client Registration**: Added `entropy::mcp::oauth` with zero-dependency FIPS 180-4 SHA-256 PKCE `S256`, RFC 9728/8414 metadata discovery, RFC 7591 Dynamic Client Registration, `0o600` persistent token store (`~/.config/entropy/mcp-tokens.json`) with cross-process locking, automatic `refresh_token` renewal on expiry/401, CLI `--mcp-auth <server>`, and TUI `/mcp auth <server>` + `/mcp reconnect`.
- **`/redo` checkpoints across TUI, RPC & ACP**: Added `TurnCheckpoint::restore_with_redo()` (with workspace-containment and symlink checks) producing exact inverse checkpoints so `/undo` can be cleanly re-applied via `/redo` (TUI & ACP) and `redo` (RPC).
- **Pre-approval colored unified diff previews**: When approving `edit` or `write` calls in the TUI (e.g. under `approvals = "everything"`), the inline approval bar dynamically expands to preview colored `+`/`-`/`@@` unified diff lines before pressing `[y]`/`[n]`.
- **`/learn [focus]` project memory curation**: Added `distill_project_memory` and `/learn [focus]` to distill durable project lessons from the active session into `.entropy/MEMORY.md` while strictly deduplicating and enforcing the 3,000-char cap.
- **Windows CI/Release & `crates.io` readiness**: Added `windows-latest` to CI and `x86_64-pc-windows-msvc` `.zip` + `.sha256` artifacts to Release workflows, made shell quoting and tests cross-platform for `cmd.exe`, and added full `crates.io` metadata (`readme`, `homepage`, `documentation`, `keywords`, `categories`) to both crate manifests.

### Security, Reliability & Performance Hardening
- **OS sandbox & approval hardening**: Allocated per-session `0o700` `TMPDIR`, tightened Seatbelt/Bubblewrap/Landlock IPC/network/socket/credential rules (including Landlock ABI v6 and hiding `~/.config/entropy`), hardened POSIX & Windows `cmd.exe` shell parsing and wrapper/flag bypass checks (`env`, `timeout`, `chrt`, `taskset`, `sh -c`, `git`, `cargo`, `go`, `ruff`, `pytest`, `tsc`), unified quote-state-aware `interpolate_shell_template` across hooks/tools/`post_edit_check`, and eliminated `write`/`edit` symlink TOCTOU and FIFO hangs.
- **MCP, OAuth & LSP safety & stability**: Added DNS/IP SSRF pinning, strict RFC 8414/9728 validation, redirect/frame size caps, concurrent 401 refresh deduplication, verified absolute `PATH` resolution for auto-detected LSPs, process-group (`killpg`) child cleanup, and incremental read/cache optimizations (`doc_versions` hashing + URI key caching).
- **Engine, wire adapters & TUI performance**: Added Anthropic multi-block `thinking`/`redacted_thinking` signature preservation, OpenAI SSE reused `index: 0` tool-call handling, cancel-safe bounded `LimitedLineReader` and non-blocking `AsyncFrameWriter` for ACP/RPC stdio, per-message `TranscriptCache` with idle redraw gating and O(M+K) notice merging, shared `OnceLock` HTTP clients, `spawn_blocking` offloading for heavy filesystem operations, and LTO/stripped release builds.

## [0.5.0] - 2026-11-30

First non-beta `0.5.0` release of the Entropy coding harness (`entropy`) and terminal UI (`entropy-tui`).

### ACP (`--acp`) Deepening
- **Full session lifecycle**: Added `session/list` (with RFC 3339 `updatedAt` and branch metadata), `session/fork` (with optional `atMessageIndex` and inherited session settings), and `session/resume` (attach without history replay), advertised via `agentCapabilities.sessionCapabilities`.
- **Typed `configOptions`**: Returned full `configOptions` from `session/new`, `session/load`, `session/resume`, and `session/fork`, and expanded `session/set_config_option` to control `mode`, `model` (with full discovered model list), `thought_level`, per-session `approvals`, and per-session `sandbox` — emitting `config_option_update` on every change.
- **Richer `session/update` telemetry & editor fidelity**:
  - Added clickable `locations` (`{ path, line? }`) to `tool_call` and `session/request_permission` updates for `read`, `edit`, `write`, `lsp`, and `grep`, plus dedicated `lsp` tool titles and `"search"` kind.
  - Emitted live `usage_update` notifications (token usage + USD cost estimates when available) and `session_info_update` notifications on first-prompt title generation.
  - Upgraded `session/load` history replay to replay persisted `tool_calls` and `tool` outputs alongside user/assistant/reasoning chunks.
- **Expanded ACP slash commands & skills**: Added `/context`, `/undo` (checkpoint restoration), `/continue` (crash-safe resume), and automatic exposure/expansion of discovered `SKILL.md` skills in `available_commands_update`.
- Parsed host `clientCapabilities` (`fs.readTextFile`, `fs.writeTextFile`, `terminal`) during `initialize`.

### Agent & TUI Polish
- **Worktree sub-agent patch workflow (`Ctrl+A` `/agents`)**:
  - Added `entropy::extract_worktree_patch_path` and `entropy::git::apply_patch_file` (with `git apply --check` preflight safety and `--stat` summary).
  - Surfaced `[patch]` / `[applied]` badges in the sub-agent status pill and `/agents` list, plus a dedicated **Worktree Patch** action strip in the agent detail view: press `d` to inspect the colored unified diff (`Esc` returns to the agent detail view), `y` to apply directly to the workspace and refresh git status, or `D` to discard and clean up the patch file.
  - Added `g` / `G` top/bottom scroll navigation in the agent detail overlay.
- **macOS keyboard & modal ergonomics**:
  - Fixed `Option+M` on Nordic macOS keyboard layouts (Norwegian, Swedish, Finnish), where macOS composes `’` (`U+2019`) instead of `µ`.
  - Pressing `Opt+M`/`Alt+M` while the Models overlay is open (or `Opt+P`/`Alt+P` while Providers is open) now cleanly toggles the overlay closed instead of inserting characters into the filter.
- **Codebase modularization**: Split `acp`, `rpc`, `subagent`, `mcp`, and `lsp` into structured submodules (`mod.rs` + focused helpers/tests).
