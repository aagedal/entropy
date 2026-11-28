# Entropy

A lean, local-model-first coding agent harness and terminal UI written in Rust.

Entropy keeps base prompt + tool schema overhead under **~850 tokens** so local models retain nearly their entire context window, while providing both:
- **`entropy`** (`crates/entropy`) — a standalone, UI-agnostic Rust library crate embeddable in host applications (such as [Agent Superviser](https://github.com/aagedal/Aagedal_Agent_Superviser)) with pluggable sandboxes (`CommandRunner`), path mappers, event sinks, sub-agent observers, and MCP/custom tool providers.
- **`entropy-tui`** (`crates/entropy-tui`, binary `entropy`) — a fast `ratatui` terminal chat frontend and scriptable CLI built strictly on top of `crates/entropy`.

## Features

- **Lean prompt & 7 focused tools** — `read`, `glob`, `grep`, `write`, `edit` (forgiving multi-strategy matching, atomic multi-hunk edits, closest-snippet hints, unified diffs), streaming `bash`, and isolated read-only `subagent` delegation.
- **Zero-config local server discovery** — Probes **Agent Superviser** (`:8787`, reading its local API key automatically), **llama-server** (`:8080`), **LM Studio** (`:1234`), **Ollama** (`:11434`), and **oMLX** (`:8000`) in parallel, or connects to any OpenAI-compatible API via `--url` / `ENTROPY_BASE_URL` / `OPENAI_BASE_URL`.
- **Context management** — Live token tracking, automatic stale tool-output pruning, and automatic or manual (`/compact`) non-destructive summary checkpoints.
- **Chat-window TUI** — Right-aligned user bubbles, left-aligned Entropy cards, syntax-highlighted code blocks, colored `+`/`-` unified diffs, live streaming `bash` output, collapsible reasoning (`Ctrl+T`), expandable tool cards (`Ctrl+E`), Pi-style mid-turn steering, chat branching (`/fork`), and persistent per-workspace sessions (`/sessions`).
- **Live autocomplete** — `/` slash-command & argument autosuggest (including discovered `SKILL.md` skills) and `@file` fuzzy workspace path autocomplete.
- **Built-in Git & GitHub workflow** — Header branch/dirty badge plus `/commit [msg]` (with AI commit-message drafting), `/push`, `/pr [--draft] [title]`, and `/git`.
- **Extensible** — Persistent `~/.config/entropy/config.toml` + `.entropy/config.toml`, stdio **MCP servers** (`[mcp.<name>]`), user-defined **custom tools** (`[[tools]]`), `AGENTS.md` / `CLAUDE.md` / `.entropy/SYSTEM.md`, `SKILL.md` skills, and multimodal image attachments (`/attach`, `--image`).

## Quick Start

Needs Rust 1.90+:

```sh
# Install the `entropy` binary directly
cargo install --git https://github.com/aagedal/entropy entropy-tui

# Or run from a local checkout
cargo run -p entropy-tui
cargo run -p entropy-tui -- --url http://127.0.0.1:8080/v1 --model qwen3-coder
cargo run -p entropy-tui -- -p "Summarize Cargo.toml"
```

## Configuration (`~/.config/entropy/config.toml` or `.entropy/config.toml`)

```toml
base_url = "http://127.0.0.1:8787/v1"
model = "gemma-4-12b-it"
approvals = "commands" # commands | everything | never

[mcp.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]

[[tools]]
name = "check"
description = "Run cargo check on the workspace"
command = "cargo check --workspace"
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
