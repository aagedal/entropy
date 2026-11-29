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
| **Context management** | **2-stage KV-cache-friendly**: Stage 1 cross-turn persistent hysteresis pruning epochs (65% → 45%, byte-identical prefixes) + Stage 2 structured auto/manual compaction (80%) + reactive overflow recovery + dynamic output offloading + live cache-hit telemetry | Manual & auto compaction (customizable via TS extensions) + artifact handoffs | Manual (`/compact`) & auto structured compaction + LSP offloading to avoid reading full files | Automatic & manual context compaction + token/status reporting |
| **Local model experience** | **Zero-config parallel auto-discovery** (Agent Superviser `:8787`, `llama-server` `:8080`, LM Studio `:1234`, Ollama `:11434`, oMLX `:8000`) + forgiving multi-strategy edit matching + stale-file guard + deterministic JSON argument repair + doom-loop guard | Manual provider/endpoint config (`models.json` / OpenAI-compat) | Supported via Ollama / `llama.cpp` / custom base URLs in config | Supported via OpenAI-compatible local endpoints (`--oss` / config profiles), though optimized primarily for OpenAI cloud models |
| **Cloud API providers** | Built-in presets (`openai`, `anthropic`, `openrouter`, `gemini`, `deepseek`, `groq`, `xai`, `mistral`, `together`, `fireworks`), **3 native wire adapters** (OpenAI Chat Completions, Anthropic Messages w/ ephemeral prompt caching & signed thinking, OpenAI Responses), `/think` reasoning budget, named `[profiles.<name>]`, per-project `.entropy/config.toml` pinning (`api_key_env`), `Opt+P` / `Alt+P` switcher | **300+ models** across 4 native wire protocols (`pi-ai`: OpenAI Completions/Responses, Anthropic Messages, Google GenAI) | **75+ providers** via Models.dev + AI SDK + OAuth/BYOK auth store | Native OpenAI + enterprise proxies (e.g. AWS Bedrock) + custom OpenAI-compatible gateways |
| **TUI layout & UX** | Chat-window bubbles (right-aligned user, left-aligned assistant), syntax highlighting, colored diffs, live streaming bash, Plan/Build toggle (`Shift+Tab`), filterable modals (`Opt+P`/`Opt+M` on macOS, `Alt+P`/`Alt+M` elsewhere), bracketed paste, `--inline` & `Opt+R`/`Alt+R` raw scrollback, `$EDITOR` (`Ctrl+G`) | Minimalist retained-mode TUI, inline scroll, custom extension overlays/status bars, mid-turn steering & follow-up queues | Multi-pane TUI with live sidebar, Plan/Build modes, `@file` fuzzy finder, `/undo`/`/redo`, diffs, image drag-and-drop | Full-screen or inline `ratatui` TUI, scrollable previews, syntax-highlighted diffs, `/review`, `/plan`, `/status`, `/fork` |
| **Session branching & undo** | File checkpoints per turn (`/undo`), `Esc×2` `/rewind` (restore or fork), `/fork` branching, **tree-view `/sessions` navigator** with fork points & filtering | Tree-structured `session.jsonl` (branch/navigate any node in history) | Session list, `/undo` & `/redo` revision snapshots, shareable sessions | Session resume & `/fork` branching |
| **Sub-agents** | Built-in isolated read-only `subagent` tool with parallel tool batches, overflow recovery, optional dedicated `[subagent]` model/profile routing + compact status pill + `Ctrl+A` `/agents` inspector | Via extensions (not baked into core) | Built-in sub-agent delegation & specialized agent modes | Multi-agent orchestration via `.toml` config |
| **Sandboxing & approvals** | **Built-in optional OS sandbox** (`--sandbox` / `/sandbox`: macOS Seatbelt, Linux Bubblewrap w/ credential dir & file masking) + granular `[permissions]` rules & catastrophic-command denylist + pluggable `CommandRunner` trait | Host execution (sandbox via extensions or container) | Permission prompts + configurable tool approvals | **Built-in OS sandboxing** (macOS Seatbelt, Linux Landlock/Bubblewrap, Windows restricted tokens) |
| **Extensibility & embedding** | **Embeddable Rust crate (`crates/entropy`)** + parallel stdio & **Streamable HTTP** MCP (lazy >5 tools) + `[[tools]]` shell tools + `[[hooks]]` lifecycle hooks + batched `post_edit_check` + `SKILL.md` + `AGENTS.md` / `.entropy/SYSTEM.md` + headless `--output jsonl` | **Deep TypeScript extension API** (custom tools, commands, keybinds, UI overlays, custom compaction) + RPC mode | Client-server OpenAPI protocol (desktop/web/IDE frontends) + MCP + LSP + plugins + skills | MCP client & server + `AGENTS.md` + scriptable hooks + `codex exec` headless mode |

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
  - Ships three native wire adapters: **OpenAI Chat Completions** (default for local servers & gateways), **Anthropic Messages** (with automatic ephemeral prompt caching & thinking blocks), and **OpenAI Responses** (with reasoning summaries).
  - Define reusable `[profiles.<name>]` once in `~/.config/entropy/config.toml` referencing `api_key_env` (never hardcoding keys in project files).
  - Pin any repository to a specific local or API profile with a single line in `.entropy/config.toml` (`profile = "claude"`) or via `/config project` / `Opt+P` (`Alt+P`) → `Ctrl+S`.
  - Switch on the fly with `Opt+P` (`Alt+P` / `/provider`), `/connect openrouter`, `--profile`, or `--provider`.
- **Pi** and **OpenCode** shine when you want huge curated model registries (75–300+ models) with built-in cost tracking, OAuth/BYOK auth stores, or Google's native GenAI wire protocol.
- **Codex CLI** is the strongest choice when you primarily live in the OpenAI ecosystem (ChatGPT/Codex auth, native reasoning-effort tuning, and Responses API features).

### 4. Measured Cold-Start Wire Overhead (`benchmarks/context-bench/`)
Using [`benchmarks/context-bench/proxy.py`](benchmarks/context-bench/proxy.py) on this repository (`S1-cold-question`, isolated configs with no user MCP servers), exact Step-0 HTTP request payloads emitted by each harness before reading a single file are:

| Harness | Mode | Tools (# / Schema KB) | Exact Step-0 Request Size | Est. Step-0 Tokens (~4 B/tok) |
| :--- | :--- | ---: | ---: | ---: |
| **Entropy** | Plan (read-only) | 4 / 1.5 KB | 2.4 KB | ~616 |
| **Entropy** | Build (all tools) | 7 / 2.7 KB | 3.5 KB | ~893 |
| **Pi** `v1.7.0` | Read-only (`--tools read,grep,find,ls`) | 4 / 3.0 KB | 5.2 KB | ~1,325 |
| **Pi** `v1.7.0` | Build (default 4 tools) | 4 / 2.9 KB | 5.6 KB | ~1,422 |
| **OpenCode** `v2.4.1` | Plan | 14 / 18.0 KB | 40.8 KB | ~10,453 (+2.2 KB title call) |
| **Claude Code** `v2.1.326` | Plan (isolated) | 12 / 45.2 KB | 94.7 KB | ~24,244 |
| **Codex CLI** `v0.172.0` | Read-only | 19 / 158.6 KB | 177.0 KB | ~45,315 |

*(Live multi-step token counts and real server KV/prompt cache hit rates across `S1`, `S2`, and `S3` can be reproduced via `python3 benchmarks/context-bench/run_bench.py` against any local or cloud model.)*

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
