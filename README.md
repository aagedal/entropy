# Entropy

A lean, local-model-first coding agent harness and terminal UI written in Rust.

Entropy keeps base prompt + tool schema overhead under **~850 tokens** so local models retain nearly their entire context window, while providing both:
- **`entropy`** (`crates/entropy`) — a standalone, UI-agnostic Rust library crate embeddable in host applications (such as [Agent Superviser](https://github.com/aagedal/Aagedal_Agent_Superviser)).
- **`entropy-tui`** (`crates/entropy-tui`, binary `entropy`) — a fast `ratatui` terminal frontend, scriptable CLI, and RPC/ACP server built on top of `crates/entropy`.

See [COMPARISON.md](COMPARISON.md) for a detailed comparison with **Pi**, **OpenCode**, **Codex CLI**, **Mistral Vibe**, and **Claude Code**.

---

## Quick Start

Prebuilt binaries (macOS Apple Silicon, Linux x86_64 / arm64, Windows x86_64) and a Homebrew formula (`entropy.rb`) are published on [GitHub Releases](https://github.com/aagedal/entropy/releases), or install from source (Rust 1.90+):

```sh
# Install via Cargo
cargo install --git https://github.com/aagedal/entropy entropy-tui

# Or install via Homebrew formula
curl -fsSLO https://github.com/aagedal/entropy/releases/latest/download/entropy.rb
brew install --formula ./entropy.rb

# Check for or install SHA-256 verified updates
entropy --check-update
entropy --update
```

Run `entropy` in any repository—it opens immediately and discovers local servers in the background:

```sh
entropy                                                        # Auto-detect local server
entropy --url http://127.0.0.1:8080/v1 --model qwen3           # Explicit endpoint
entropy --url http://192.168.1.50:8080/v1 --save-profile lan   # Save custom endpoint profile
entropy --provider ollama --stream-idle-timeout 1800           # Slow / CPU local model
entropy --profile claude --plan --think medium                 # Cloud profile in Plan mode
entropy --sandbox workspace                                    # OS-sandboxed shell
entropy -p "Summarize Cargo.toml" --output jsonl               # Headless scripting
```

---

## Features

### Local-First & Cloud Providers
- **Zero-config local discovery**: Probes Agent Superviser, `llama-server`, LM Studio, Ollama, oMLX, and Unsloth Studio in parallel at startup.
- **4 native wire adapters + 25+ cloud presets & custom headers**: Built-in support for OpenAI (Responses API), Anthropic (Messages API + prompt caching), Google Gemini (`streamGenerateContent`), OpenRouter, DeepSeek, Groq, Cerebras, xAI, Mistral, Moonshot (Kimi), Z.AI (GLM), MiniMax, Alibaba DashScope (Qwen), Together, Fireworks, NVIDIA NIM, SambaNova, DeepInfra, Nebius, Hugging Face, Vercel AI Gateway, GitHub Models, Chutes, Venice, Baseten, and Ollama Cloud — plus custom HTTP `[headers]` for enterprise gateways & proxies.
- **Built-in custom API endpoints & reusable profiles**: Add, live-test (`Ctrl+T`), edit (`Ctrl+E`), or delete (`Ctrl+D`) custom local, LAN, or remote API endpoints directly inside `Opt+P` / `Alt+P` (`/provider` → `+ Add custom endpoint…` or `/provider add`), or via CLI (`entropy --url ... --save-profile <name>`) — plus per-repo pinning in `.entropy/config.toml`.
- **Configurable timeouts for CPU / slow local models**: Adjust `stream_idle_timeout_secs` in `config.toml` or pass `--stream-idle-timeout <SECS>` (`0` disables).

> Details: [Configuration, Providers & Timeouts →](docs/configuration.md)

### Lean Tools & Context Management
- **7 focused core tools**: `read`, `glob`, `grep`, `write`, `edit` (with opt-in `hashline` mode), streaming `bash` (with background jobs & test-output compaction), and isolated `subagent`.
- **Zero-idle-cost optional tools**: `lsp`, `web_fetch`, `web_search`, custom tools, and lazy-discovered MCP tools add **0 tokens** when unused (plus a persisted interactive `tasks` checklist).
- **KV-cache stability & two-stage compaction**: Local `llama-server` slot affinity (`cache_prompt` + `id_slot`), epoch-scoped pruning, split-turn compaction (`/compact`), and live `/context` telemetry.
- **Local-model resilience**: Deterministic tool-argument repair, streaming repetition & doom-loop guards, truncation/overflow recovery, and crash-safe `/continue` reconciliation.

> Details: [Tools, Context Management & Sub-Agents →](docs/tools-and-context.md)

### Fast Terminal UI & Workflows
- **Instant launch & prompt queueing**: Start typing immediately while backends and MCP servers connect in the background.
- **Rich terminal UX**: Live-preview `/theme` picker (10 palettes), syntax highlighting, pre-approval unified diffs, mouse selection + `/copy`, inline scrollback (`--inline`), mid-turn steering (`Enter` while busy), and queued follow-ups (`Opt+Enter` / `Alt+Enter`).
- **Sessions & checkpoints**: Tree-view `/sessions`, full-text `/search`, `/fork`, `/handoff`, `/cd` workspace switching, and persistent per-turn `/undo`, `/redo`, and `/rewind` (`Esc×2`).
- **Command palette, settings & notifications**: Fuzzy `Ctrl+P` palette over every command and action, a searchable `/settings` screen, grouped tool-activity rows, and terminal notifications/status/progress when a turn needs you (`[terminal]`).
- **Spending caps**: `[budget] session_usd`, `--max-cost`, or `/budget` stop cloud spend at a limit (local models are free and never capped).
- **Built-in Git & project knowledge**: `/init`, `/diff`, `/review`, `/commit` (incl. `/commit split` into logical commits), `/push`, `/pr`, plus `AGENTS.md` / `CLAUDE.md`, project memory (`/memory`, `/learn`), `SKILL.md` skills (`/import`), and custom Markdown agents (`/agent`).

> Details: [Terminal UI, Keybindings & Workflows →](docs/tui-and-workflows.md)

### Safety, Approvals & OS Sandbox
- **Granular approvals**: Configure `[permissions]` allow/deny rules, interactive prefix approvals, and hardcoded catastrophic-command guards.
- **Built-in OS sandbox**: `--sandbox workspace` / `workspace-net` confines shell writes via macOS Seatbelt or Linux Bubblewrap (with automatic kernel Landlock fallback) while withholding `~/.ssh`, `~/.aws`, `~/.gnupg`, and provider secrets.
- **Workspace trust gating**: Security-sensitive settings in repository `.entropy/config.toml` files require explicit `/trust` approval before taking effect.

> Details: [Permissions & OS Sandbox →](docs/configuration.md#permissions--os-sandbox)

### Sub-Agents, Extensibility & Editor Protocols
- **Isolated sub-agents**: Parallel `read_only`, `verify`, and ephemeral git `worktree` sub-agents (with patch review & apply via `Ctrl+A` and optional 3-way merge apply via `subagent`/RPC/ACP) plus optional dedicated `[subagent]` model routing.
- **MCP, LSP, custom tools & hooks**: Parallel stdio & Streamable HTTP MCP (including OAuth 2.0 PKCE + DCR), stdio LSP diagnostics & navigation, user-defined `[[tools]]`, and lifecycle `[[hooks]]`.
- **Headless, RPC & ACP**: Scriptable `-p` mode (`text`/`jsonl`), cursor-resumable `--rpc`, and native **ACP v1** (`--acp`) for Zed, T3 Code, Neovim, and JetBrains.

> Details: [Headless, RPC, ACP & Embedding →](docs/automation-and-protocols.md)

---

## Configuration

Add custom local, LAN, or remote API endpoints directly inside the TUI (`Opt+P` / `Alt+P` → **`+ Add custom endpoint…`**, or `/provider add` with live `Ctrl+T` connection testing), via CLI (`entropy --url ... --wire ... --api-key-env ... --save-profile <name>`, `--list-profiles`, `--remove-profile`), or by editing `~/.config/entropy/config.toml` (press `[e]` in `/status` to edit and hot-reload):

```toml
profile = "local"
approvals = "commands"    # commands | everything | never
reasoning_effort = "auto" # auto | off | low | medium | high | xhigh
post_edit_check = "lsp"   # "lsp" | "auto" | shell command

[profiles.local]
provider = "superviser"   # superviser | llama-server | lmstudio | ollama | omlx | unsloth
model = "gemma-4-12b-it"

[profiles.lan-vllm]
base_url = "http://192.168.1.50:8001/v1" # custom local/LAN or remote gateway URL
model = "qwen3-coder"                    # omit to auto-detect from /models

[profiles.ollama-cpu]
provider = "ollama"
model = "qwen3-coder"
stream_idle_timeout_secs = 1800 # 0 disables idle timeout (default: 300s)

[profiles.claude]
provider = "anthropic"    # reads ANTHROPIC_API_KEY automatically
model = "claude-sonnet-4-5"
```

Pin a repository to a specific profile in `.entropy/config.toml`:

```toml
profile = "claude"
```

> Full reference (all providers, timeouts, `[subagent]`, `[modes]`, `[permissions]`, `[mcp]`, `[lsp]`, `[[tools]]`, `[[hooks]]`, and CLI flags): **[docs/configuration.md](docs/configuration.md)**

---

## Context-Use Benchmark

Entropy ships a reproducible recording-proxy benchmark in [`benchmarks/context-bench/`](benchmarks/context-bench/README.md) (`S1`–`S6`, Capability `C1`–`C11`, Long-Context `L1`–`L2`) measuring real server-reported tokens, KV-cache hit rates, verified correctness, and tight-window retention.

### Full-Suite 3-Trial Head-to-Head on Local Qwen 4 35B-A3B (`18 scenarios × 7 harnesses × 3 trials = 378 runs`)

Measured live via `benchmarks/context-bench/run_bench.py --suite all --trials 3` on **`Qwen4-35B-A3B-UD-IQ4_XS`** (`llama-server`, RTX 4090 24 GiB + Ryzen 7 9800X3D, `256k` unified KV cache, 2 slots, `480s` default cap):

| Harness | Overall (54) | Tight Window (`16k`/`24k`) | Standard/Large (45) | Step-0 Tok (Min/Avg/Max) | Cum. Prompt Tok (Min/Avg/Max) | Elapsed (Min/Avg/Max) | Collapses | Blended Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entropy Minimal** `v0.13.2` | **54/54 (100.0%)** | **9/9 (100%)** | **45/45 (100%)** | **389 / 682 / 1,001** | 3.4k / 194.5k / 678.6k | 4.3 / 92.2 / 299.7s | **0** | **0.9990** |
| **FreeHand** `0.1.5` | 53/54 (98.1%) | 8/9 (88.9%) | **45/45 (100%)** | 1,018 / 1,295 / 1,606 | 3.4k / 357.7k / 1.69M | 4.2 / 141.2 / 480.0s | 1 | 0.9796 |
| **OpenCode** `v2.5.0` | 51/54 (94.4%) | 8/9 (88.9%) | 43/45 (95.6%) | 6,521 / 6,790 / 7,084 | 24.6k / 506.0k / 2.97M | 8.3 / 145.7 / 480.0s | 2 | 0.9418 |
| **Entropy** `v0.13.2` *(normal)* | 49/54 (90.7%) | 7/9 (77.8%) | 42/45 (93.3%) | 908 / 1,568 / 2,139 | 7.4k / 224.7k / 751.0k | 4.9 / 88.6 / 360.2s | **0** | 0.9062 |
| **Agent Zero Lite** `0.12.0` | 49/54 (90.7%) | 8/9 (88.9%) | 41/45 (91.1%) | 806 / 1,117 / 1,440 | 5.1k / 231.5k / 3.85M | 4.9 / 71.4 / 320.8s | **0** | 0.9062 |
| **Pi** `v1.8.0` | 48/54 (88.9%) | 7/9 (77.8%) | 41/45 (91.1%) | 1,368 / 1,699 / 2,028 | 6.7k / **192.6k** / 1.03M | **5.7 / 58.9 / 150.6s** | **0** | 0.8879 |
| **Claude Code** `v2.1.340` | 38/54 (70.4%) | 4/9 (44.4%) | 34/45 (75.6%) | 19.2k / 19.8k / 20.8k | 61.7k / 916.0k / 4.18M | 16.3 / 306.4 / 480.0s | 15 | 0.6990 |

See [COMPARISON.md](COMPARISON.md) for the full 18-scenario breakdown, the post-optimization validation delta (`+0.0998` → `PROMOTE`, lifting normal Entropy on the 5 hardest capability tasks from `10/15` → `13/15`), and archived datasets in [`benchmarks/context-bench/results/`](benchmarks/context-bench/results/).

<details>
<summary>5-harness comparison on local 12B &amp; 27B models (64k ctx) &amp; how to reproduce</summary>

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

Reproduce locally against Agent Superviser (`:8787`), `llama-server` (`:8080`), or any cloud API:

```sh
cargo build --release -p entropy-tui
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,pi,opencode,claude,codex \
  --upstream http://127.0.0.1:8787/v1 \
  --model qwen3.8-27b \
  --entropy-bin target/release/entropy
```

</details>

---

## Embedding `entropy`

Add `entropy` as a git dependency in your `Cargo.toml` (see [docs/automation-and-protocols.md](docs/automation-and-protocols.md#embedding-entropy-in-a-rust-application)):

```toml
[dependencies]
entropy = { git = "https://github.com/aagedal/entropy", tag = "v0.21.0" }
```

## License

MIT
