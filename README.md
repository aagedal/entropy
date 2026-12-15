# Entropy

A lean, local-model-first coding agent harness and terminal UI written in Rust.

Entropy keeps base prompt + tool schema overhead under **~850 tokens** so local models retain nearly their entire context window, while providing both:
- **`entropy`** (`crates/entropy`) — a standalone, UI-agnostic Rust library crate embeddable in host applications (such as [Agent Superviser](https://github.com/aagedal/Aagedal_Agent_Superviser)) with pluggable sandboxes (`CommandRunner`), path mappers, event sinks, sub-agent observers, and MCP/custom tool providers.
- **`entropy-tui`** (`crates/entropy-tui`, binary `entropy`) — a fast `ratatui` terminal chat frontend and scriptable CLI built strictly on top of `crates/entropy`.

## Features

- **Instant launch & prompt queueing** — Opens the TUI in milliseconds without blocking on network probes, skill/file scans, or MCP startup; you can type and submit immediately and Entropy auto-dispatches once the backend connects.
- **Lean prompt & 7 focused tools** — `read` (line-budgeted paging, redundant unchanged re-read deduplication, remaining-file symbol outlines on budget-truncated reads, plus `outline: true` backed by warm LSP `documentSymbol` with zero-dep structural fallback), `glob`, `grep` (with `context` hunks & `files_only` counts), `write`, `edit` (forgiving multi-strategy matching, atomic multi-hunk edits, stale-file modification guard, closest-snippet hints, unified diffs, batched `post_edit_check` / `/check`, plus optional zero-schema **lightweight stdio LSP diagnostics & symbol navigation** via `/check lsp` or `[lsp.<name>]`), streaming `bash` (including managed `background: true` jobs + `bg="list|output:<id>|stop:<id>"` with automatic process-group cleanup), and isolated `subagent` delegation (`read_only`, `verify`, and ephemeral `git worktree` implementation modes).
- **Zero-config local discovery + 4 native cloud API wire adapters** — Probes **Agent Superviser** (`:8787`, reading its local API key automatically), **llama-server** (`:8080`), **LM Studio** (`:1234`), **Ollama** (`:11434`), and **oMLX** (`:8000`) in parallel with priority short-circuiting, OR switches in one step (`Opt+P` on macOS / `Alt+P` on Linux & Windows, `/provider`, `--profile`, `--provider`) to built-in cloud presets (**OpenAI** via native Responses API, **Anthropic** via native Messages API with automatic ephemeral prompt caching & signed thinking blocks, **Google Gemini** via native `streamGenerateContent` API with signed thought blocks & cache telemetry, **OpenRouter**, **DeepSeek**, **Groq**, **xAI**, **Mistral**, **Together**, **Fireworks**) or named `[profiles.<name>]` — pin local vs. API per repo in `.entropy/config.toml` (`/config project`).
- **Context management, KV-cache affinity, crash recovery & turn telemetry** — Live visual token meter, rolling tokenizer calibration (`TokenCalibrator`), explicit **KV/prompt cache hints** (`cache_prompt` + separate `id_slot` affinity for main vs. sub-agents on local `llama-server` with automatic single-slot downgrade, plus `prompt_cache_key` on OpenAI endpoints), prompt/KV-cache hit telemetry (`cache_read`, `cached_tokens`, `cachedContentTokenCount`, `llama-server` `timings.cache_n`), per-turn & cumulative session latency (`llm_ms` vs `tool_ms`, `tok/s`) and cloud USD cost estimates in `/context`, footer, JSONL, and RPC, window-aware `ContextBudget` (`65% → 45%` hysteresis pruning on `<=64k` local windows; deferred pruning on `>=100k` windows), tool-aware pruning stubs prioritizing superseded reads, dynamic output offloading, lazy MCP tool discovery (>5 tools), reactive context-overflow recovery, typed `StopReason` truncation recovery (mid-tool-call synthetic retry + single-shot mid-text continuation across all 4 wire adapters), Pi-Durable-style **crash-safe transcript reconciliation & `ReplayPolicy`** (automatically replays `Safe` read-only dangling calls on `/continue` while marking `Unsafe` calls interrupted without duplicating side effects, plus orphaned sub-agent recovery), exponential-backoff retries with SSE idle timeout, deterministic JSON tool-argument repair, reasoning effort control (`--think` / `/think auto|off|low|medium|high`), and token-budgeted split-turn auto/manual (`/compact [focus]`) compaction with cumulative `<read_files>`/`<modified_files>` tracking.
- **Granular approvals & built-in OS sandbox** — Fine-grained `[permissions]` allow/deny/ask rules, interactive `p` allow-prefix approval, hardcoded catastrophic-command denylist, plus `--sandbox` (`/sandbox workspace|workspace-net|off`) with configurable `sandbox_writable_paths` (e.g. `["~/.cargo", "~/.npm"]`) to confine shell writes to the workspace + temp + approved caches while withholding sensitive credentials (`~/.ssh`, `~/.aws`, `~/.gnupg`, etc.) via macOS Seatbelt or Linux Bubblewrap with automatic kernel **Landlock LSM** fallback (Linux >= 5.13; ABI v4+ / 6.7+ also blocks TCP networking).
- **Sub-agent parity & dedicated routing** — Isolated `subagent` modes (`read_only` parallel exploration, `verify` shell test/build verification, and `worktree` parallel ephemeral git-worktree implementation returning unified diffs & saved patches with optional 3-way merge apply) with parallel tool batches, doom-loop nudges, overflow recovery, and adaptive step/token/duration budgets (`SubagentBudget`: soft wrap-up nudges at 75% + forced synthesis before local timeouts); optionally route sub-agents to a dedicated fast/local model via `[subagent]` in `config.toml` and inspect/cycle/cancel live runs or review, apply (`y`), and discard (`D`) saved worktree patches directly from `Ctrl+A`, `--acp` (`/patches`, `/apply-patch`, `/discard-patch`), or `--rpc`.
- **Chat-window TUI** — Full-width left-accent transcript layout (open-canvas assistant blocks for clean copying), live-preview `/theme` picker (`dark`, `tokyo`, `catppuccin`, `gruvbox`, `synthwave`, `light`, `ansi`, `mono`), syntax-highlighted code blocks, colored `+`/`-` unified diffs (including **pre-approval diff previews** before approving `edit`/`write`), live streaming `bash` output, read-only **Plan mode** (`Shift+Tab` / `/plan`), filterable provider/model modals (`Opt+P`/`Opt+M` on macOS, `Alt+P`/`Alt+M` elsewhere), **Pi-style tree-view `/sessions` navigator**, **cross-session full-text `/search`** (titles, messages, tool outputs & compaction summaries), **compact project memory (`/memory` + `/learn [focus]` → `.entropy/MEMORY.md`, capped at 3k chars / 0 tokens when absent)**, collapsible reasoning (`Ctrl+T`), expandable tool cards (`Ctrl+E`), Pi-style mid-turn steering & follow-ups (`Opt+Enter` / `Alt+Enter`), bracketed paste, persisted per-turn file checkpoints (`/undo`, `/redo`, `Esc×2` `/rewind` surviving restarts), crash-resume (`/continue`), chat branching (`/fork`), and `--inline` / `Opt+R` (`Alt+R`) native scrollback.
- **Live autocomplete & Git/GitHub workflow** — `/` slash-command & argument autosuggest (including discovered `SKILL.md` skills and provider presets), `@file` fuzzy workspace path autocomplete, header branch/dirty badge, and `/diff`, `/review [staged|base] [focus]` (isolated read-only sub-agent code review with zero base prompt cost), `/commit [msg]` (with AI commit-message drafting), `/push`, `/pr [--draft] [title]`, and `/git`.
- **Headless scripting, bidirectional RPC, ACP & benchmarks** — Scriptable `-p` mode with `--output text|jsonl` and `--max-steps`, bidirectional **`--rpc` JSON-lines mode** backed by cursor-resumable `EventLog` (sequenced events, mid-turn `steer`/`follow_up`, interactive `approve`, `replay`, `continue`, `fork`, `rewind`, `delete_session`, `undo`, `redo`, `compact`, `set_mode`, `set_model`, `set_approvals`, `set_sandbox`, `context`, `messages`, `skills`, `patches`/`apply_patch`/`discard_patch`, and `mcp_*` status/resources/prompts), native **Agent Client Protocol (`--acp`)** JSON-RPC 2.0 stdio server (`initialize` w/ host-delegated `fs/read_text_file`, `fs/write_text_file`, and `terminal/*` execution + `sessionCapabilities`, `session/new`, `session/list`, `session/load` with full tool-call history replay, `session/resume`, `session/fork`, `session/set_mode`, `session/set_model`, `session/set_config_option` for `mode`/`model`/`thought_level`/`approvals`/`sandbox`, `session/prompt` incl. `_meta.steer`, `session/cancel`, streaming `session/update` with `locations`, structured `diff` blocks, `usage_update`, `config_option_update`, `session_info_update`, reverse `session/request_permission` with inline `diff` previews, and `/review`, `/compact`, `/context`, `/undo`, `/redo`, `/continue`, `/patches`, `/apply-patch`, `/discard-patch`, `/plan`, `/build`, plus discovered `SKILL.md` commands) for Zed / T3 Code / Neovim / JetBrains, full MCP **tools + `resources` + `prompts` + Streamable HTTP OAuth 2.0 (client credentials AND interactive PKCE + RFC 7591 Dynamic Client Registration via `--mcp-auth <server>` / `/mcp auth <server>` with `0o600` token persistence & auto-refresh)** (zero schema overhead when unused), opt-in SSRF-hardened `web_fetch` (`--web-fetch` / `web_fetch = true`, 0 tokens when off or offline), plus a zero-dependency multi-harness context-use benchmark suite under [`benchmarks/context-bench/`](benchmarks/context-bench/README.md).
- **Extensible** — Persistent `~/.config/entropy/config.toml` + `.entropy/config.toml`, parallel stdio & **Streamable HTTP** MCP servers (`[mcp.<name>]`), persistent lazy-started stdio **LSP servers** (`[lsp.<name>]`) exposing post-edit diagnostics, `read(outline: true)`, and an automatic zero-overhead-when-inactive `lsp` navigation tool (`definition`, `references`, `hover`, `symbols` with automatic `symbol` column resolution), user-defined **custom tools** (`[[tools]]`), lifecycle **hooks** (`[[hooks]]`: `pre-tool`, `post-edit`, `post-tool`, `stop`, `post-turn`), `AGENTS.md` / `CLAUDE.md` / `.entropy/SYSTEM.md`, progressive-disclosure `SKILL.md` skills (model-visible compact index + on-demand read-only access), and multimodal image support (`/attach`, `--image`, and `read` on workspace PNG/JPEG/WebP/GIF files across all 4 wire adapters).

See [COMPARISON.md](COMPARISON.md) for a detailed comparison with **Pi**, **OpenCode**, **Codex CLI**, and **Claude Code** (including measured Step-0 wire overhead).

## Quick Start

Prebuilt release binaries (macOS Apple Silicon / Intel, Linux x86_64 / arm64, and Windows x86_64) and a generated Homebrew formula (`entropy.rb`) are published on [GitHub Releases](https://github.com/aagedal/entropy/releases), or build from source (needs Rust 1.90+):

```sh
# Install via Cargo directly from GitHub
cargo install --git https://github.com/aagedal/entropy entropy-tui

# Or install a tagged release via Homebrew formula
curl -fsSLO https://github.com/aagedal/entropy/releases/latest/download/entropy.rb
brew install --formula ./entropy.rb

# Check for or install verified GitHub Releases (SHA-256 verified, atomic binary swap)
entropy --check-update
entropy --update                 # or `/update` inside the TUI (set `auto_update_check = false` or `ENTROPY_NO_UPDATE_CHECK=1` to disable startup checks)

# Or run from a local checkout (auto-discovers local servers in the background)
cargo run -p entropy-tui
cargo run -p entropy-tui -- --url http://127.0.0.1:8080/v1 --model qwen3-coder
cargo run -p entropy-tui -- --provider openrouter --model anthropic/claude-sonnet-4.5
cargo run -p entropy-tui -- --profile claude --plan --think medium
cargo run -p entropy-tui -- --sandbox workspace
cargo run -p entropy-tui -- -p "Summarize Cargo.toml" --output jsonl
cargo run -p entropy-tui -- --rpc --profile local
cargo run -p entropy-tui -- --acp --profile local
```

## Configuration (`~/.config/entropy/config.toml` & `.entropy/config.toml`)

Define reusable local and cloud API profiles once in `~/.config/entropy/config.toml`:

```toml
profile = "local"
approvals = "commands" # commands | everything | never
reasoning_effort = "auto" # auto | off | low | medium | high
post_edit_check = "lsp" # or "auto" or "cargo check --message-format=short"

[profiles.local]
provider = "superviser" # or llama-server | lmstudio | ollama | omlx
model = "gemma-4-12b-it"

[profiles.claude]
provider = "anthropic"  # reads ANTHROPIC_API_KEY automatically
model = "claude-sonnet-4-5"

[profiles.gemini]
provider = "gemini"     # native Google GenAI API; reads GEMINI_API_KEY automatically
model = "gemini-2.5-pro"

[profiles.openrouter]
provider = "openrouter" # reads OPENROUTER_API_KEY automatically
model = "anthropic/claude-sonnet-4.5"

# Optional: route read-only sub-agents to a fast local model while main turns use a cloud profile
[subagent]
profile = "local"
max_steps = 12
max_tokens = 196608      # optional cumulative token budget before forcing synthesis (0 disables)
max_duration_secs = 180  # optional wall-clock seconds before forcing synthesis (0 disables)

# Granular bash approval rules
[permissions]
allow_commands = ["cargo test", "git status"]
deny_commands = ["rm -rf"]

# Stdio or Streamable HTTP MCP servers (started in parallel; lazy >5 tools)
[mcp.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]

[mcp.remote_docs]
url = "https://mcp.example.com/mcp"
bearer_token_env = "DOCS_MCP_TOKEN"

[[tools]]
name = "check"
description = "Run cargo check on the workspace"
command = "cargo check --workspace"

[[hooks]]
event = "post-edit" # pre-tool | post-edit | post-tool | stop | post-turn
command = "cargo fmt --check"

# Optional custom stdio LSP servers (or set `post_edit_check = "lsp"` to auto-detect)
[lsp.rust]
command = "rust-analyzer"
extensions = ["rs"]
```

Then pin any individual project to a specific local or API profile in `.entropy/config.toml` (safe to commit — no raw secrets; or run `/config project` / `Opt+P` (`Alt+P`) → `Ctrl+S`):

```toml
profile = "claude"
```

## Context-Use Benchmark

Entropy ships a reproducible recording-proxy benchmark in [`benchmarks/context-bench/`](benchmarks/context-bench/README.md) (`S1`–`S6`, Capability `C1`–`C11`, Long-Context `L1`–`L2`) that measures real server-reported `prompt_tokens`, tool-schema overhead, cumulative context growth, KV/prompt cache hit rates, slot affinity, verified multi-turn fix correctness, and tight-window compaction retention across **Entropy**, **Pi**, **Mistral Vibe**, **OMP**, **Codex CLI**, **OpenCode**, and **Claude Code**.

### Full-Suite 3-Trial Head-to-Head on Local Qwen 4 35B-A3B (`18 scenarios × 3 trials = 162 runs`)

Measured live via `benchmarks/context-bench/run_bench.py --suite all --trials 3` on **`Qwen4-35B-A3B-UD-IQ4_XS`** (`IQ4_XS` 4.25 bpw, `llama-server` `1.1.1-dev` CUDA on RTX 4090 24 GiB + Ryzen 7 9800X3D, `--fit on -c 262144 -np 2 -kvu -fa on -ctk q8_0 -ctv q8_0 --jinja`):

| Harness | Overall (18 scens) | Tight Window (`16k`/`24k`) | Standard/Large (15 scens) | Avg Step-0 Tok | Avg Cum. Prompt Tok | Avg Elapsed | Collapses | Blended Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entropy** `v0.11.1` | **52/54 (96.3%)** | **9/9 (100%)** | **43/45 (95.6%)** | **1,513** | 180,975 | 65.6s | **0** | **0.9620** |
| **Pi** `v1.8.0` | 50/54 (92.6%) | 7/9 (77.8%) | **43/45 (95.6%)** | 1,699 | **176,000** | **64.9s** | 1 | 0.9250 |
| **Mistral Vibe** `v3.2.3` | 43/54 (79.6%) | 0/9 (0.0%) | **43/45 (95.6%)** | 10,299 | 469,417 | 140.0s | 9 | 0.7939 |

- All three harnesses tied at **43/45 (95.6%)** on the 15 ample-context scenarios (including 6/6 on `L1` and `L2`), where Vibe's ~10.3k Step-0 overhead (`11` tools / `15.9 KB` + `24.7 KB` system prompt) still cost **2.4× more cumulative prompt tokens** and **1.5× longer runtime**. Under tight windows (`S5` `16k`, `C4`/`C11` `24k`), Entropy scored **9/9** while Vibe failed `S5` on startup and compaction-thrashed to timeout on `C4`/`C11`. See [COMPARISON.md](COMPARISON.md) for the full 18-scenario table and runtime breakdown.

### Live 5-Harness Head-to-Head on Local 12B & 27B Models (`64k` ctx, Agent Superviser / `llama.cpp`)

Measured live on this repository via `benchmarks/context-bench/proxy.py` on **Gemma 4 12B** (`gemma-4-12b-it`, `Q4_K_M`, `64k` ctx) and **Qwen 3.8 27B** (`qwen3.8-27b`, `Q4_K_M`, `64k` ctx):

| Model & Scenario | Harness | Steps | Step-0 Tok | Peak Tok | Cumulative Tok | Cache Hit % | Elapsed | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 12B** · `S1` Cold Q | **Entropy** | 2 | **617** | **2,375** | **2,992** | 20.5% | **14.2s** | OK |
| | **Pi** `v1.7.0` | 3 | 1,331 | 17,493 | 20,972 | 17.8% | 47.8s | OK |
| | **Codex CLI** `v0.172.0` | 19 | 7,146 | 26,942 | 364,997 | 93.1% | 158.2s | OK |
| | **OpenCode** `v2.4.1` | 7 | 9,852 | 23,046 | 67,968 | — | 250.9s | OK |
| | **Claude Code** `v2.1.326` | 6 | 12,169 | 45,636 | 120,771 | 62.8% | 161.8s | OK |
| **Gemma 4 12B** · `S2` Multi-read | **Entropy** *(w/ `subagent`)* | 11 | **623** | 26,715 *(2.4k main)* | **90,538** | 67.8% | 172.6s | OK |
| | **Pi** `v1.7.0` | 7 | 1,337 | 50,522 | 133,877 | 61.5% | 278.1s | OK |
| | **Codex CLI** `v0.172.0` | 10 | 7,152 | 20,640 | 140,621 | 86.7% | 171.1s | OK |
| | **OpenCode** `v2.4.1` | 9 | 9,858 | 41,670 | 180,343 | 47.1% | 360.0s | Timeout |
| | **Claude Code** `v2.1.326` | 11 | 12,175 | 44,190 | 180,328 | 65.3% | 360.0s | Timeout |
| **Gemma 4 12B** · `S3` 20-file survey | **Entropy** *(w/ `subagent`)* | 5 | **618** | **1,987** | **5,969** | 34.8% | **61.3s** | OK |
| | **Codex CLI** `v0.172.0` | 7 | 7,147 | 24,038 | 101,311 | 77.4% | 179.7s | OK |
| | **Pi** `v1.7.0` | 16 | 1,332 | 45,627 | 296,809 | 63.1% | 360.0s | Timeout |
| | **Claude Code** `v2.1.326` | 9 | 12,171 | 44,999 | 197,581 | 56.2% | 360.0s | Timeout |
| | **OpenCode** `v2.4.1` | 1 | 9,853 | 9,853 | 9,853 | — | 72.2s | Plan-only (no reads) |
| **Qwen 3.8 27B** · `S1` Cold Q | **Entropy** | 5 | **908** | 7,861 | 24,021 | 67.2% | 85.3s | OK |
| | **Pi** `v1.7.0` | 5 | 1,579 | **6,142** | **19,857** | 71.5% | **81.9s** | OK |
| | **Codex CLI** `v0.172.0` | 7 | 7,421 | 16,685 | 84,305 | 82.3% | 164.3s | OK |
| | **OpenCode** `v2.4.1` | 5 | 10,420 | 21,896 | 83,877 | 74.8% | 223.2s | OK |
| | **Claude Code** `v2.1.326` | 5 | 12,846 | 20,803 | 84,313 | 77.8% | 206.3s | OK |
| **Qwen 3.8 27B** · `S3` 20-file survey | **Entropy** | 8 | **904** | 40,118 | 161,651 | 75.2% | 351.0s | OK |
| | **Codex CLI** `v0.172.0` | 7 | 7,417 | **23,425** | 101,699 | 80.0% | **297.3s** | OK |
| | **OpenCode** `v2.4.1` | 5 | 10,416 | 23,713 | **77,675** | 70.9% | 337.4s | OK |
| | **Pi** `v1.7.0` | 8 | 1,575 | 42,319 | 184,888 | 77.7% | 420.0s | Timeout |
| | **Claude Code** `v2.1.326` | 5 | 12,852 | 61,930 | 106,147 | 43.8% | 420.0s | Timeout |
| **Qwen 3.8 27B** · `S4` Multi-turn fix | **Entropy** *(7 tools)* | 8 | **1,372** | 27,965 | 141,980 | 80.3% | 301.2s | **PASS** |
| | **Pi** `v1.7.0` *(4 tools)* | 5 | 1,736 | **19,779** | **74,409** | 76.1% | **168.7s** | **PASS** |
| | **Codex CLI** `v0.172.0` | 9 | 7,548 | 20,064 | 141,992 | 88.6% | 251.7s | **PASS** |
| | **Claude Code** `v2.1.326` | 12 | 11,498 | 26,527 | 246,366 | 90.6% | 330.7s | **PASS** |
| | **OpenCode** `v2.4.1` | 2 | 10,427 | 29,925 | 40,352 | 26.3% | 360.1s | **FAIL** (timeout) |

See [COMPARISON.md](COMPARISON.md) for the complete 40-run 12B/27B breakdown and the 162-run Qwen 4 35B-A3B full-suite comparison (including Mistral Vibe, cold-start exact payload sizes, and protocol notes).

Reproduce locally against Agent Superviser (`:8787`), `llama-server` (`:8080`), or any cloud API:

```sh
cargo build --release -p entropy-tui
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,pi,opencode,claude,codex \
  --upstream http://127.0.0.1:8787/v1 \
  --model qwen3.8-27b \
  --entropy-bin target/release/entropy
```

## Embedding `entropy` in another Rust app

Add `entropy` as a git dependency in your `Cargo.toml`:

```toml
[dependencies]
entropy = { git = "https://github.com/aagedal/entropy", tag = "v0.13.0" }
```

Implement `CommandRunner` (for custom OS sandboxes or VMs), `EventSink`, and optionally `SubagentHandler` / `ToolProvider`, then call `entropy::run_turn(...)`.

## License

MIT
