# Entropy

A lean, local-model-first coding agent harness and terminal UI written in Rust.

Entropy keeps base prompt + tool schema overhead under **~850 tokens** so local models retain nearly their entire context window, while providing both:
- **`entropy`** (`crates/entropy`) — a standalone, UI-agnostic Rust library crate embeddable in host applications (such as [Agent Superviser](https://github.com/aagedal/Aagedal_Agent_Superviser)) with pluggable sandboxes (`CommandRunner`), path mappers, event sinks, sub-agent observers, and MCP/custom tool providers.
- **`entropy-tui`** (`crates/entropy-tui`, binary `entropy`) — a fast `ratatui` terminal chat frontend and scriptable CLI built strictly on top of `crates/entropy`.

## Features

- **Instant launch & prompt queueing** — Opens the TUI in milliseconds without blocking on network probes, skill/file scans, or MCP startup; you can type and submit immediately and Entropy auto-dispatches once the backend connects.
- **Lean prompt & 7 focused tools** — `read`, `glob`, `grep`, `write`, `edit` (forgiving multi-strategy matching, atomic multi-hunk edits, stale-file modification guard, closest-snippet hints, unified diffs, batched `post_edit_check` / `/check`), streaming `bash`, and isolated read-only `subagent` delegation.
- **Zero-config local discovery + native cloud API wire adapters** — Probes **Agent Superviser** (`:8787`, reading its local API key automatically), **llama-server** (`:8080`), **LM Studio** (`:1234`), **Ollama** (`:11434`), and **oMLX** (`:8000`) in parallel with priority short-circuiting, OR switches in one step (`Opt+P` on macOS / `Alt+P` on Linux & Windows, `/provider`, `--profile`, `--provider`) to built-in cloud presets (**OpenAI** via native Responses API, **Anthropic** via native Messages API with automatic ephemeral prompt caching & signed thinking blocks, **OpenRouter**, **Gemini**, **DeepSeek**, **Groq**, **xAI**, **Mistral**, **Together**, **Fireworks**) or named `[profiles.<name>]` — pin local vs. API per repo in `.entropy/config.toml` (`/config project`).
- **Context management & turn resilience** — Live visual token meter, prompt/KV-cache hit telemetry (`cache_read`, `cached_tokens`, `llama-server` `timings.cache_n`), `/context` breakdown, cross-turn persistent hysteresis pruning epochs (byte-identical prefixes for KV-cache reuse), dynamic output offloading, lazy MCP tool discovery (>5 tools), reactive context-overflow recovery, exponential-backoff retries with SSE idle timeout, deterministic JSON tool-argument repair, reasoning effort control (`--think` / `/think auto|off|low|medium|high`), and automatic or manual (`/compact`) non-destructive summary checkpoints.
- **Granular approvals & built-in OS sandbox** — Fine-grained `[permissions]` allow/deny/ask rules, interactive `p` allow-prefix approval, hardcoded catastrophic-command denylist, plus `--sandbox` (`/sandbox workspace|workspace-net|off`) to confine shell writes to the workspace + temp and mask sensitive credentials (`~/.ssh`, `~/.aws`, `~/.gnupg`, etc.) via macOS Seatbelt or Linux Bubblewrap.
- **Sub-agent parity & dedicated routing** — Read-only `subagent` runs with parallel tool batches, doom-loop nudges, and overflow recovery; optionally route sub-agents to a dedicated fast/local model via `[subagent]` in `config.toml` and inspect/cycle/cancel live runs with `Ctrl+A`.
- **Chat-window TUI** — Right-aligned user bubbles, left-aligned Entropy cards, syntax-highlighted code blocks, colored `+`/`-` unified diffs, live streaming `bash` output, read-only **Plan mode** (`Shift+Tab` / `/plan`), filterable provider/model modals (`Opt+P`/`Opt+M` on macOS, `Alt+P`/`Alt+M` elsewhere), **Pi-style tree-view `/sessions` navigator**, collapsible reasoning (`Ctrl+T`), expandable tool cards (`Ctrl+E`), Pi-style mid-turn steering & follow-ups (`Opt+Enter` / `Alt+Enter`), bracketed paste, file checkpoints (`/undo`, `Esc×2` `/rewind`), chat branching (`/fork`), and `--inline` / `Opt+R` (`Alt+R`) native scrollback.
- **Live autocomplete & Git/GitHub workflow** — `/` slash-command & argument autosuggest (including discovered `SKILL.md` skills and provider presets), `@file` fuzzy workspace path autocomplete, header branch/dirty badge, and `/diff`, `/commit [msg]` (with AI commit-message drafting), `/push`, `/pr [--draft] [title]`, and `/git`.
- **Headless scripting & benchmarks** — Scriptable `-p` mode with `--output text|jsonl` and `--max-steps` for CI/automation, plus a zero-dependency multi-harness context-use benchmark suite under [`benchmarks/context-bench/`](benchmarks/context-bench/README.md).
- **Extensible** — Persistent `~/.config/entropy/config.toml` + `.entropy/config.toml`, parallel stdio & **Streamable HTTP** MCP servers (`[mcp.<name>]`), user-defined **custom tools** (`[[tools]]`), lifecycle **hooks** (`[[hooks]]`: `pre-tool`, `post-edit`, `post-tool`, `post-turn`), `AGENTS.md` / `CLAUDE.md` / `.entropy/SYSTEM.md`, `SKILL.md` skills, and multimodal image attachments (`/attach`, `--image`).

See [COMPARISON.md](COMPARISON.md) for a detailed comparison with **Pi**, **OpenCode**, **Codex CLI**, and **Claude Code** (including measured Step-0 wire overhead).

## Quick Start

Needs Rust 1.90+:

```sh
# Install the `entropy` binary directly
cargo install --git https://github.com/aagedal/entropy entropy-tui

# Or run from a local checkout (auto-discovers local servers in the background)
cargo run -p entropy-tui
cargo run -p entropy-tui -- --url http://127.0.0.1:8080/v1 --model qwen3-coder
cargo run -p entropy-tui -- --provider openrouter --model anthropic/claude-sonnet-4.5
cargo run -p entropy-tui -- --profile claude --plan --think medium
cargo run -p entropy-tui -- --sandbox workspace
cargo run -p entropy-tui -- -p "Summarize Cargo.toml" --output jsonl
```

## Configuration (`~/.config/entropy/config.toml` & `.entropy/config.toml`)

Define reusable local and cloud API profiles once in `~/.config/entropy/config.toml`:

```toml
profile = "local"
approvals = "commands" # commands | everything | never
reasoning_effort = "auto" # auto | off | low | medium | high
post_edit_check = "cargo check --message-format=short"

[profiles.local]
provider = "superviser" # or llama-server | lmstudio | ollama | omlx
model = "gemma-4-12b-it"

[profiles.claude]
provider = "anthropic"  # reads ANTHROPIC_API_KEY automatically
model = "claude-sonnet-4-5"

[profiles.openrouter]
provider = "openrouter" # reads OPENROUTER_API_KEY automatically
model = "anthropic/claude-sonnet-4.5"

# Optional: route read-only sub-agents to a fast local model while main turns use a cloud profile
[subagent]
profile = "local"
max_steps = 12

# Granular bash approval rules
[permissions]
allow = ["cargo test*", "git status*"]
deny = ["rm -rf*"]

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
event = "post-edit" # pre-tool | post-edit | post-tool | post-turn
command = "cargo fmt --check"
```

Then pin any individual project to a specific local or API profile in `.entropy/config.toml` (safe to commit — no raw secrets; or run `/config project` / `Opt+P` (`Alt+P`) → `Ctrl+S`):

```toml
profile = "claude"
```

## Context-Use Benchmark

Entropy ships a reproducible recording-proxy benchmark in [`benchmarks/context-bench/`](benchmarks/context-bench/README.md) that measures exact Step-0 request sizes, tool-schema overhead, cumulative prompt tokens, and KV/prompt cache hit rates across harnesses on identical prompts and repositories.

Cold-start exact wire payload measured on this repository (`S1-cold-question`, clean isolated configs with no user MCP servers):

| Harness | Mode | Tools (# / Schema KB) | Exact Step-0 Request Size | Est. Step-0 Tokens (~4 B/tok) |
| :--- | :--- | ---: | ---: | ---: |
| **Entropy** | Plan (read-only) | 4 / 1.5 KB | 2.4 KB | ~616 |
| **Entropy** | Build (all tools) | 7 / 2.7 KB | 3.5 KB | ~893 |
| **Pi** `v1.7.0` | Read-only (`--tools read,grep,find,ls`) | 4 / 3.0 KB | 5.2 KB | ~1,325 |
| **Pi** `v1.7.0` | Build (default 4 tools) | 4 / 2.9 KB | 5.6 KB | ~1,422 |
| **OpenCode** `v2.4.1` | Plan | 14 / 18.0 KB | 40.8 KB | ~10,453 (+2.2 KB title call) |
| **Claude Code** `v2.1.326` | Plan (isolated) | 12 / 45.2 KB | 94.7 KB | ~24,244 |
| **Codex CLI** `v0.172.0` | Read-only | 19 / 158.6 KB | 177.0 KB | ~45,315 |

Run live multi-step token & KV-cache benchmarks against your own local server or cloud API:

```sh
cargo build --release -p entropy-tui
python3 benchmarks/context-bench/run_bench.py \
  --harnesses entropy,pi,opencode \
  --upstream http://127.0.0.1:8787/v1 \
  --model gemma-4-12b-it \
  --entropy-bin target/release/entropy
```

## Embedding `entropy` in another Rust app

Add `entropy` as a git dependency in your `Cargo.toml`:

```toml
[dependencies]
entropy = { git = "https://github.com/aagedal/entropy", tag = "v0.3.0-beta.1" }
```

Implement `CommandRunner` (for custom OS sandboxes or VMs), `EventSink`, and optionally `SubagentHandler` / `ToolProvider`, then call `entropy::run_turn(...)`.

## License

MIT
