# Coding Agent Harness Comparison: Entropy vs. Pi vs. OpenCode vs. Codex CLI

This document compares **Entropy** with three leading open-source terminal coding harnesses — **Pi (`pi-coding-agent`)**, **OpenCode (`anomalyco/opencode`)**, and **OpenAI Codex CLI** — focusing on architecture, startup speed, context-window overhead, local-model ergonomics, cloud API workflows, and TUI UX.

---

## At a Glance

| Dimension | **Entropy** | **Pi (`pi-coding-agent`)** | **OpenCode (`anomalyco/opencode`)** | **Codex CLI** |
| :--- | :--- | :--- | :--- | :--- |
| **Primary focus** | Local-model-first, low-context, embeddable Rust harness (with easy cloud API profiles) | Ultra-minimalist, hackable context-engineering harness | Full-featured client-server coding agent & multi-client ecosystem | Native Rust agent deeply tuned for OpenAI models & OS sandboxing |
| **Stack / Runtime** | Single native Rust binary (`tokio` + `ratatui` + `crossterm`) | TypeScript / Node (`pi-mono` monorepo + custom `pi-tui`) | Bun/TypeScript server + Zig/SolidJS `OpenTUI` frontend (HTTP/SSE OpenAPI contract) | Single native Rust binary (`tokio` + `ratatui` + `crossterm`) |
| **Time to first prompt** | **Instant (<15ms)** — non-blocking background discovery, prompt queueing before backend is ready | Fast (Node startup ~150–300ms) | Moderate (client + server bootstrap ~300–800ms) | Fast (native Rust binary) |
| **Base prompt + tool overhead** | **~616–893 tokens** (2.4–3.5 KB total Step-0 payload; 4 tools in Plan, 7 in Build; lazy MCP >5 tools) | **~1,325–1,422 tokens** (5.2–5.6 KB Step-0 payload; 4 core tools) | High (~10.5k tok Step-0; 14 tools / 18 KB schema + background title call) | Very High (~45k tok Step-0; 19 tools / 158.6 KB schema) |
| **Context management** | **2-stage KV-cache-friendly**: Stage 1→2 order with rolling `TokenCalibrator`, explicit `cache_prompt` + main/sub-agent `id_slot` affinity & OpenAI `prompt_cache_key`, window-aware `ContextBudget` (`65% → 45%` hysteresis pruning on `<=64k` local windows; deferred on `>=100k`), redundant unchanged `read` deduplication + truncated-read remaining outlines, superseded-read pruning stubs, token-budgeted split-turn compaction (`/compact [focus]`) with `<read_files>`/`<modified_files>`, typed `StopReason` truncation recovery, reactive overflow recovery & dynamic output offloading | Manual & auto compaction (token-budgeted split-turn, customizable via TS extensions) + artifact handoffs | Manual (`/compact`) & auto structured compaction + LSP offloading to avoid reading full files | Automatic & manual context compaction + token/status reporting |
| **Local model experience** | **Zero-config parallel auto-discovery** (Agent Superviser `:8787`, `llama-server` `:8080`, LM Studio `:1234`, Ollama `:11434`, oMLX `:8000`) + forgiving multi-strategy edit matching + stale-file guard + deterministic JSON argument repair + doom-loop guard | Manual provider/endpoint config (`models.json` / OpenAI-compat) | Supported via Ollama / `llama.cpp` / custom base URLs in config | Supported via OpenAI-compatible local endpoints (`--oss` / config profiles), though optimized primarily for OpenAI cloud models |
| **Cloud API providers** | Built-in presets (`openai`, `anthropic`, `gemini`, `openrouter`, `deepseek`, `groq`, `xai`, `mistral`, `together`, `fireworks`), **4 native wire adapters** (OpenAI Chat Completions, Anthropic Messages w/ ephemeral prompt caching & signed thinking, OpenAI Responses, **Google GenAI** w/ signed thoughts & cache telemetry), per-turn latency & cloud USD cost telemetry, `/think` reasoning budget, named `[profiles.<name>]`, per-project `.entropy/config.toml` pinning (`api_key_env`), `Opt+P` / `Alt+P` switcher | **300+ models** across 4 native wire protocols (`pi-ai`: OpenAI Completions/Responses, Anthropic Messages, Google GenAI) | **75+ providers** via Models.dev + AI SDK + OAuth/BYOK auth store | Native OpenAI + enterprise proxies (e.g. AWS Bedrock) + custom OpenAI-compatible gateways |
| **TUI layout & UX** | Chat-window bubbles (right-aligned user, left-aligned assistant), syntax highlighting, colored diffs, live streaming bash, Plan/Build toggle (`Shift+Tab`), filterable modals (`Opt+P`/`Opt+M` on macOS, `Alt+P`/`Alt+M` elsewhere), responsive latency/cost footer, bracketed paste, `--inline` & `Opt+R`/`Alt+R` raw scrollback, `$EDITOR` (`Ctrl+G`) | Minimalist retained-mode TUI, inline scroll, custom extension overlays/status bars, mid-turn steering & follow-up queues | Multi-pane TUI with live sidebar, Plan/Build modes, `@file` fuzzy finder, `/undo`/`/redo`, diffs, image drag-and-drop | Full-screen or inline `ratatui` TUI, scrollable previews, syntax-highlighted diffs, `/review`, `/plan`, `/status`, `/fork` |
| **Session branching, undo & crash recovery** | **Persisted** per-turn file checkpoints (`/undo` survives restarts), `Esc×2` `/rewind` (restore or fork), `/fork` branching, **tree-view `/sessions` navigator**, plus Pi-Durable-style **crash-safe transcript reconciliation & `ReplayPolicy`** (`/continue` auto-replays safe reads, never duplicates side-effecting calls, reconciles orphaned sub-agents) | Tree-structured `session.jsonl` (branch/navigate any node in history) + `pi-durable` companion runtime | Session list, `/undo` & `/redo` revision snapshots, shareable sessions | Session resume & `/fork` branching |
| **Sub-agents** | Built-in isolated `subagent` tool (`read_only`, `verify` w/ shell checks, and ephemeral `worktree` git-worktree editing returning diff & patch) with parallel tool batches, overflow recovery, adaptive step/token/duration budgets (`SubagentBudget`), built-in `/review` diff reviewer, optional dedicated `[subagent]` model/profile routing + compact status pill + `Ctrl+A` `/agents` inspector | Via extensions (not baked into core) | Built-in sub-agent delegation & specialized agent modes | Multi-agent orchestration via `.toml` config |
| **Sandboxing & approvals** | **Built-in optional OS sandbox** (`--sandbox` / `/sandbox`: macOS Seatbelt, Linux Bubblewrap w/ automatic kernel Landlock LSM fallback & credential isolation) + granular `[permissions]` rules & catastrophic-command denylist + pluggable `CommandRunner` trait | Host execution (sandbox via extensions or container) | Permission prompts + configurable tool approvals | **Built-in OS sandboxing** (macOS Seatbelt, Linux Landlock/Bubblewrap, Windows restricted tokens) |
| **Extensibility & embedding** | **Embeddable Rust crate (`crates/entropy`)** + sequenced cursor-resumable `EventLog` + **bidirectional `--rpc` stdio mode** + **Agent Client Protocol (`--acp`)** + parallel stdio & **Streamable HTTP** MCP (lazy >5 tools) + zero-schema **lightweight stdio LSP diagnostics & symbol outlines** (`/check lsp`, `read(outline: true)`, `[lsp.<name>]`) + `[[tools]]` shell tools + `[[hooks]]` lifecycle hooks + batched `post_edit_check` + progressive-disclosure `SKILL.md` + `AGENTS.md` / `.entropy/SYSTEM.md` + headless `--output jsonl` | **Deep TypeScript extension API** (custom tools, commands, keybinds, UI overlays, custom compaction) + RPC mode | Client-server OpenAPI protocol (desktop/web/IDE frontends) + MCP + LSP + plugins + skills | MCP client & server + `AGENTS.md` + scriptable hooks + `codex exec` headless mode |

---

## Key Architectural Differences

### 1. Context Efficiency & Limited-Memory Local Models
Most commercial and cloud-first harnesses assume 200k–1M token windows, prompt caching on provider servers, and frontier tool-calling accuracy. On local hardware (e.g. 16–64 GB unified memory running 8B–32B quantized models with 16k–64k context windows), two things break immediately:
- **Prompt & schema bloat** eats 5k–20k tokens before the user types a word (especially when MCP servers dump dozens of schemas).
- **Naive sliding-window truncation** mutates the prompt prefix on every step, invalidating `llama-server` / MLX KV caches and forcing full prompt re-prefill on every tool call.

**How each harness handles this:**
- **Entropy** keeps base system prompt + all 7 tool schemas under **~850 tokens** (enforced by a unit test), switches MCP servers to deferred `mcp_discover`/`mcp_call` (~120 tokens) above 5 tools, scales inline tool-output caps dynamically to the model's context window (offloading large outputs to temp files), and uses **discrete hysteresis pruning epochs** (65% → 45%) so the prompt prefix stays byte-for-byte identical between epochs for maximal local KV-cache reuse. It also includes forgiving multi-strategy edit matching (indentation-normalized + block-anchor) and a 3× doom-loop guard specifically because smaller local models occasionally drift on exact whitespace or repeat failing calls.
- **Pi** shares the same low-context philosophy (~1.3k–1.4k tokens with 4 focused tools) and gives developers full programmatic control over context engineering and compaction via TypeScript extensions.
- **OpenCode** relies on LSP symbol/diagnostic queries and structured compaction to keep large repositories manageable, trading a heavier runtime and slightly larger base tool surface for rich IDE-like intelligence.
- **Codex CLI** leans on OpenAI's large context windows and server-side caching, paired with compact patch tools and OS-level sandboxing.

### 2. Startup Latency & Input Readiness
- **Entropy** compiles to a single native Rust binary and **never blocks TUI startup on network or filesystem probes**. On launch, it immediately opens the composer (<15ms) while probing local servers (with priority-aware short-circuiting), indexing `@file` paths, loading `SKILL.md` skills, probing Git status, and connecting MCP servers in parallel. If the user types and hits `Enter` before discovery finishes, Entropy queues the prompt and dispatches it automatically the instant the backend connects (or fires immediately when an explicit profile/model is already configured).
- **Codex CLI** also benefits from being a native Rust binary with low cold-start overhead.
- **Pi** and **OpenCode** run on Node/Bun runtimes (and OpenCode boots a local server + TUI client), which adds a small but noticeable launch delay compared to a native binary.

### 3. Local Models vs. Cloud APIs (Per-Project & Per-Task)
A common developer workflow is using a **fast, private local model** for everyday exploration, small repos, or offline work, and switching to a **frontier cloud API model** (Claude, GPT, Gemini, OpenRouter) for complex architecture or specific repositories.

- **Entropy** makes local discovery zero-config while keeping cloud API switching one step away:
  - Ships **four native wire adapters**: **OpenAI Chat Completions** (default for local servers & gateways), **Anthropic Messages** (with automatic ephemeral prompt caching & thinking blocks), **OpenAI Responses** (with reasoning summaries), and **Google GenAI** (native `streamGenerateContent`, signed thought blocks, and `cachedContentTokenCount` telemetry).
  - Define reusable `[profiles.<name>]` once in `~/.config/entropy/config.toml` referencing `api_key_env` (never hardcoding keys in project files).
  - Pin any repository to a specific local or API profile with a single line in `.entropy/config.toml` (`profile = "claude"`) or via `/config project` / `Opt+P` (`Alt+P`) → `Ctrl+S`.
  - Switch on the fly with `Opt+P` (`Alt+P` / `/provider`), `/connect openrouter`, `--profile`, or `--provider`.
- **Pi** and **OpenCode** shine when you want huge curated model registries (75–300+ models) with OAuth/BYOK auth stores.
- **Codex CLI** is the strongest choice when you primarily live in the OpenAI ecosystem (ChatGPT/Codex auth, native reasoning-effort tuning, and Responses API features).

### 4. Measured Benchmarks (`benchmarks/context-bench/`)

#### A. Cold-Start Exact Wire Overhead (`S1-cold-question`, isolated configs, no user MCP servers)

| Harness | Mode | Tools (# / Schema KB) | Exact Step-0 Request Size | Est. Step-0 Tokens (~4 B/tok) |
| :--- | :--- | ---: | ---: | ---: |
| **Entropy** | Plan (read-only) | 4 / 1.5 KB | 2.5 KB | ~616 |
| **Entropy** | Build (all tools) | 7 / 2.7 KB | 4.1 KB | ~900 |
| **Pi** `v1.7.0` | Read-only (`--tools read,grep,find,ls`) | 4 / 3.0 KB | 5.3 KB | ~1,325 |
| **Pi** `v1.7.0` | Build (default 4 tools) | 4 / 2.9 KB | 6.2 KB | ~1,422 |
| **OpenCode** `v2.4.1` | Plan | 14 / 18.0 KB | 40.8 KB | ~10,453 (+2.2 KB title call) |
| **Claude Code** `v2.1.326` | Plan (isolated) | 12 / 29.6–45.2 KB | 55.9–94.7 KB | ~12.8k–24.2k |
| **Codex CLI** `v0.172.0` | Read-only | 19 / 158.6 KB | 177.0–181.2 KB | ~45.3k *(~7.4k on `llama-server`)* |

#### B. Live 5-Harness Head-to-Head on Local **Gemma 4 12B** (`gemma-4-12b-it`, `Q4_K_M`, `64k` ctx)

Measured live on this repository via `benchmarks/context-bench/run_bench.py` against Agent Superviser (`:8787` / `llama.cpp`, `n_ctx = 65,536`, `360s` per-run cap):

| Scenario | Harness | Steps | Step-0 Tok | Peak Tok | Cumulative Tok | Cache Hit % | Elapsed | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1** Cold Q | **Entropy** | 2 | **617** | **2,375** | **2,992** | 20.5% | **14.2s** | OK |
| **S1** Cold Q | **Pi** `v1.7.0` | 3 | 1,331 | 17,493 | 20,972 | 17.8% | 47.8s | OK |
| **S1** Cold Q | **Codex CLI** | 19 | 7,146 | 26,942 | 364,997 | 93.1% | 158.2s | OK |
| **S1** Cold Q | **OpenCode** | 7 | 9,852 | 23,046 | 67,968 | — | 250.9s | OK |
| **S1** Cold Q | **Claude Code** | 6 | 12,169 | 45,636 | 120,771 | 62.8% | 161.8s | OK |
| **S2** Multi-read | **Entropy** *(w/ `subagent`)* | 11 | **623** | 26,715 *(2.4k main)* | **90,538** | 67.8% | 172.6s | OK |
| **S2** Multi-read | **Pi** `v1.7.0` | 7 | 1,337 | 50,522 | 133,877 | 61.5% | 278.1s | OK |
| **S2** Multi-read | **Codex CLI** | 10 | 7,152 | **20,640** | 140,621 | 86.7% | **171.1s** | OK |
| **S2** Multi-read | **OpenCode** | 9 | 9,858 | 41,670 | 180,343 | 47.1% | 360.0s | Timeout |
| **S2** Multi-read | **Claude Code** | 11 | 12,175 | 44,190 | 180,328 | 65.3% | 360.0s | Timeout |
| **S3** 20-file survey | **Entropy** *(w/ `subagent`)* | 5 | **618** | **1,987** | **5,969** | 34.8% | **61.3s** | OK |
| **S3** 20-file survey | **Codex CLI** | 7 | 7,147 | 24,038 | 101,311 | 77.4% | 179.7s | OK |
| **S3** 20-file survey | **Pi** `v1.7.0` | 16 | 1,332 | 45,627 | 296,809 | 63.1% | 360.0s | Timeout |
| **S3** 20-file survey | **Claude Code** | 9 | 12,171 | 44,999 | 197,581 | 56.2% | 360.0s | Timeout |
| **S3** 20-file survey | **OpenCode** | 1 | 9,853 | 9,853 | 9,853 | — | 72.2s | Plan-only (no reads) |
| **S4** Multi-turn fix | **Entropy** | 10 | **1,051** | 35,279 | 191,128 | 81.5% | 360.1s | Timeout |
| **S4** Multi-turn fix | **Pi** `v1.7.0` | 12 | 1,512 | 41,889 | 380,828 | 90.9% | 360.2s | Timeout |
| **S4** Multi-turn fix | **Codex CLI** | 6 | 7,286 | 12,439 | 62,459 | 80.2% | 360.0s | Timeout |
| **S4** Multi-turn fix | **OpenCode** | 5 | 9,865 | 33,522 | 117,184 | 34.6% | 360.1s | Timeout |
| **S4** Multi-turn fix | **Claude Code** | 5 | 10,784 | 40,593 | 137,653 | 75.0% | 360.2s | Timeout |

#### C. Live 5-Harness Head-to-Head on Local **Qwen 3.8 27B** (`qwen3.8-27b`, `Q4_K_M`, `64k` ctx)

Measured live on the identical repository & endpoint (`n_ctx = 65,536`):

| Scenario | Harness | Steps | Step-0 Tok | Peak Tok | Cumulative Tok | Cache Hit % | Elapsed | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1** Cold Q | **Entropy** | 5 | **908** | 7,861 | 24,021 | 67.2% | 85.3s | OK |
| **S1** Cold Q | **Pi** `v1.7.0` | 5 | 1,579 | **6,142** | **19,857** | 71.5% | **81.9s** | OK |
| **S1** Cold Q | **Codex CLI** | 7 | 7,421 | 16,685 | 84,305 | 82.3% | 164.3s | OK |
| **S1** Cold Q | **OpenCode** | 5 | 10,420 | 21,896 | 83,877 | 74.8% | 223.2s | OK |
| **S1** Cold Q | **Claude Code** | 5 | 12,846 | 20,803 | 84,313 | 77.8% | 206.3s | OK |
| **S2** Multi-read | **Entropy** *(w/ `subagent`)* | 17 | **909** | 43,577 | 337,078 | 82.8% | 480.0s | Timeout |
| **S2** Multi-read | **Pi** `v1.7.0` | 13 | 1,580 | 45,050 | 344,550 | 87.7% | 360.0s | Timeout |
| **S2** Multi-read | **Codex CLI** | 18 | 7,422 | 39,578 | 418,639 | 91.5% | 360.0s | Timeout |
| **S2** Multi-read | **OpenCode** | 8 | 10,421 | 36,402 | 172,082 | 78.8% | 360.0s | Timeout |
| **S2** Multi-read | **Claude Code** | 9 | 12,845 | 21,896 | 165,723 | 89.6% | 360.0s | Timeout |
| **S3** 20-file survey | **Entropy** | 8 | **904** | 40,118 | 161,651 | 75.2% | 351.0s | OK |
| **S3** 20-file survey | **Codex CLI** | 7 | 7,417 | **23,425** | 101,699 | 80.0% | **297.3s** | OK |
| **S3** 20-file survey | **OpenCode** | 5 | 10,416 | 23,713 | **77,675** | 70.9% | 337.4s | OK |
| **S3** 20-file survey | **Pi** `v1.7.0` | 8 | 1,575 | 42,319 | 184,888 | 77.7% | 420.0s | Timeout |
| **S3** 20-file survey | **Claude Code** | 5 | 12,852 | 61,930 | 106,147 | 43.8% | 420.0s | Timeout |
| **S4** Multi-turn fix | **Entropy** *(7 tools)* | 8 | **1,372** | 27,965 | 141,980 | 80.3% | 301.2s | **PASS** |
| **S4** Multi-turn fix | **Pi** `v1.7.0` *(4 tools)* | 5 | 1,736 | **19,779** | **74,409** | 76.1% | **168.7s** | **PASS** |
| **S4** Multi-turn fix | **Codex CLI** | 9 | 7,548 | 20,064 | 141,992 | 88.6% | 251.7s | **PASS** |
| **S4** Multi-turn fix | **Claude Code** | 12 | 11,498 | 26,527 | 246,366 | 90.6% | 330.7s | **PASS** |
| **S4** Multi-turn fix | **OpenCode** | 2 | 10,427 | 29,925 | 40,352 | 26.3% | 360.1s | **FAIL** (timeout) |

**Key takeaways & methodology notes:**
- **Real 12B impact (`Gemma 4 12B`)**: On `S1`–`S3`, **Entropy** had the lowest Step-0 overhead (`617–623` tok), finished `S1` **3.4× faster with 7× fewer cumulative tokens than Pi**, and automatically delegated broad exploration (`S2`, `S3`) to its isolated `subagent` — cutting `S2` peak context by **47%** (`26.7k` vs `50.5k`, `2.4k` in main chat) and finishing `S3` in **61.3s** (`5,969` cum tok) while Pi and Claude Code timed out at `360s`.
- **Verified multi-turn edit/debug (`S4` on `Qwen 3.8 27B`)**: **Entropy**, **Pi**, **Codex CLI**, and **Claude Code** all passed automated test verification (`cargo test -p entropy --lib context::tests` + new regression unit test); **OpenCode** timed out. Entropy maintained **99.98% step-to-step KV-cache prefix reuse** (`80.3%` cumulative cache hit across 8 steps) while exposing all 7 tools at just **1,372** Step-0 tokens.
- **Local-server wire notes**: `llama-server`'s `/v1/responses` endpoint tokenizes Codex CLI's 19-tool (`158.6 KB`) payload at ~`7.4k` tokens because non-function built-in tool descriptors are filtered by the local shim (native OpenAI Responses tokenizes ~`45k`). For Claude Code v2.1 on local Qwen/Gemma Jinja templates, `proxy.py` folds mid-conversation `role: "system"` entries into the top-level `system` string after recording exact untouched payload sizes so local Jinja templates don't reject the request with HTTP 500.

### 5. TUI UX & Interaction Ergonomics
All four harnesses have converged on a core set of high-leverage terminal ergonomics, with distinct twists:
- **Plan / Read-Only Mode**: OpenCode popularized instant Plan/Build toggling; Codex offers `/plan`; Entropy supports `Shift+Tab` (`/plan` / `/build`), which also drops `edit`/`write`/`bash` schemas to save even more tokens while planning.
- **Mid-Turn Steering & Follow-Ups**: Pioneered by Pi (`Enter` steers mid-batch, `Opt+Enter` / `Alt+Enter` queues a follow-up after the turn completes); adopted natively by Entropy.
- **Rewind, Undo & Branching**: Pi uses tree-structured `session.jsonl`; OpenCode provides `/undo` & `/redo`; Entropy combines per-turn file checkpoints (`/undo`) with `Esc×2` `/rewind` (restore in-place or fork into a branch with composer prefill).
- **Native Scrollback & Copy**: Alternate-screen TUIs can break native terminal selection. Entropy addresses this with `--inline` viewport mode (flushing finalized bubbles to native scrollback), `Opt+R` / `Alt+R` borderless raw scrollback toggle, and `Ctrl+O` OSC 52 + OS clipboard copy.

---

## Which Harness Should You Pick?

- **Choose Entropy** if you primarily run **local models** (`llama-server`, Ollama, LM Studio, oMLX, Agent Superviser) on memory-constrained machines, care deeply about **instant startup**, **minimal token overhead + KV-cache preservation**, want to **seamlessly mix local and cloud API profiles per project**, or want an **embeddable Rust library (`crates/entropy`)** inside your own application.
- **Choose Pi** if you want **maximum programmatic hackability** in TypeScript (custom TUI widgets, custom compaction algorithms, custom tools), tree-structured branching sessions, and native multi-protocol support across 300+ cloud models.
- **Choose OpenCode** if you want a **full-featured IDE-grade ecosystem** with built-in LSP diagnostics, 75+ providers out of the box, and a client-server architecture that also drives desktop/web/editor frontends.
- **Choose Codex CLI** if you are **primarily on OpenAI models** and want first-class **built-in OS sandboxing** (Seatbelt / Landlock / Bubblewrap) out of the box in a standalone Rust CLI.
