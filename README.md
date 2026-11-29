# Entropy

A lean, local-model-first coding agent harness and terminal UI written in Rust.

Entropy keeps base prompt + tool schema overhead under **~850 tokens** so local models retain nearly their entire context window, while providing both:
- **`entropy`** (`crates/entropy`) — a standalone, UI-agnostic Rust library crate embeddable in host applications (such as [Agent Superviser](https://github.com/aagedal/Aagedal_Agent_Superviser)) with pluggable sandboxes (`CommandRunner`), path mappers, event sinks, sub-agent observers, and MCP/custom tool providers.
- **`entropy-tui`** (`crates/entropy-tui`, binary `entropy`) — a fast `ratatui` terminal chat frontend and scriptable CLI built strictly on top of `crates/entropy`.

## Features

- **Instant launch & prompt queueing** — Opens the TUI in milliseconds without blocking on network probes, skill/file scans, or MCP startup; you can type and submit immediately and Entropy auto-dispatches once the backend connects.
- **Lean prompt & 7 focused tools** — `read`, `glob`, `grep`, `write`, `edit` (forgiving multi-strategy matching, atomic multi-hunk edits, closest-snippet hints, unified diffs), streaming `bash`, and isolated read-only `subagent` delegation.
- **Zero-config local discovery + native cloud API wire adapters** — Probes **Agent Superviser** (`:8787`, reading its local API key automatically), **llama-server** (`:8080`), **LM Studio** (`:1234`), **Ollama** (`:11434`), and **oMLX** (`:8000`) in parallel with priority short-circuiting, OR switches in one step (`Alt+P` / `/provider` / `--profile` / `--provider`) to built-in cloud presets (**OpenAI** via native Responses API, **Anthropic** via native Messages API with automatic ephemeral prompt caching, **OpenRouter**, **Gemini**, **DeepSeek**, **Groq**, **xAI**, **Mistral**, **Together**, **Fireworks**) or named `[profiles.<name>]` — pin local vs. API per repo in `.entropy/config.toml` (`/config project`).
- **Optional built-in OS sandbox** — Pass `--sandbox` (or `/sandbox workspace|workspace-net|off`) to confine shell writes to the workspace + temp and hide sensitive credential folders (`~/.ssh`, `~/.aws`, `~/.gnupg`, etc.) using macOS Seatbelt or Linux Bubblewrap.
- **Context management** — Live visual token meter & `/context` breakdown, KV-cache-friendly hysteresis pruning epochs, dynamic output offloading, lazy MCP tool discovery (>5 tools), and automatic or manual (`/compact`) non-destructive summary checkpoints.
- **Chat-window TUI** — Right-aligned user bubbles, left-aligned Entropy cards, syntax-highlighted code blocks, colored `+`/`-` unified diffs, live streaming `bash` output, read-only **Plan mode** (`Shift+Tab` / `/plan`), filterable model/provider modals, **Pi-style tree-view `/sessions` navigator**, collapsible reasoning (`Ctrl+T`), expandable tool cards (`Ctrl+E`), Pi-style mid-turn steering & follow-ups, file checkpoints (`/undo`, `Esc×2` `/rewind`), chat branching (`/fork`), and `--inline` / `Alt+R` native scrollback.
- **Live autocomplete** — `/` slash-command & argument autosuggest (including discovered `SKILL.md` skills and provider presets) and `@file` fuzzy workspace path autocomplete.
- **Built-in Git & GitHub workflow** — Header branch/dirty badge plus `/diff`, `/commit [msg]` (with AI commit-message drafting), `/push`, `/pr [--draft] [title]`, and `/git`.
- **Extensible** — Persistent `~/.config/entropy/config.toml` + `.entropy/config.toml`, parallel stdio & Streamable HTTP **MCP servers** (`[mcp.<name>]`), user-defined **custom tools** (`[[tools]]`), `AGENTS.md` / `CLAUDE.md` / `.entropy/SYSTEM.md`, `SKILL.md` skills, and multimodal image attachments (`/attach`, `--image`).

See [COMPARISON.md](COMPARISON.md) for a detailed comparison with **Pi**, **OpenCode**, and **Codex CLI**.

## Quick Start

Needs Rust 1.90+:

```sh
# Install the `entropy` binary directly
cargo install --git https://github.com/aagedal/entropy entropy-tui

# Or run from a local checkout (auto-discovers local servers in the background)
cargo run -p entropy-tui
cargo run -p entropy-tui -- --url http://127.0.0.1:8080/v1 --model qwen3-coder
cargo run -p entropy-tui -- --provider openrouter --model anthropic/claude-sonnet-4.5
cargo run -p entropy-tui -- --profile claude --plan
cargo run -p entropy-tui -- -p "Summarize Cargo.toml"
```

## Configuration (`~/.config/entropy/config.toml` & `.entropy/config.toml`)

Define reusable local and cloud API profiles once in `~/.config/entropy/config.toml`:

```toml
profile = "local"
approvals = "commands" # commands | everything | never

[profiles.local]
provider = "superviser" # or llama-server | lmstudio | ollama | omlx
model = "gemma-4-12b-it"

[profiles.claude]
provider = "anthropic"  # reads ANTHROPIC_API_KEY automatically
model = "claude-sonnet-4-5"

[profiles.openrouter]
provider = "openrouter" # reads OPENROUTER_API_KEY automatically
model = "anthropic/claude-sonnet-4.5"

[mcp.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]

[[tools]]
name = "check"
description = "Run cargo check on the workspace"
command = "cargo check --workspace"
```

Then pin any individual project to a specific local or API profile in `.entropy/config.toml` (safe to commit — no raw secrets; or run `/config project` / `Alt+P` → `Ctrl+S`):

```toml
profile = "claude"
```

## Embedding `entropy` in another Rust app

Add `entropy` as a git dependency in your `Cargo.toml`:

```toml
[dependencies]
entropy = { git = "https://github.com/aagedal/entropy", tag = "v0.1.0" }
```

Implement `CommandRunner` (for custom OS sandboxes or VMs), `EventSink`, and optionally `SubagentHandler` / `ToolProvider`, then call `entropy::run_turn(...)`.

## License

MIT
