# Headless Scripting, RPC, ACP & Embedding

Beyond the interactive TUI, Entropy can be scripted in CI/shell pipelines, driven over JSON-lines RPC, embedded in editors via the Agent Client Protocol (ACP), or used directly as a Rust library crate.

---

## Headless Mode (`-p`), Automations & Shared MCP Broker

Run a single prompt non-interactively and print either plain text or structured JSONL events + terminal summary:

```sh
entropy -p "Summarize Cargo.toml"
entropy -p "Find all TODOs in crates/" --output jsonl --max-steps 20 --verbosity low
entropy --sandbox workspace --approvals never -p "Run tests and report failures"
entropy --list-automations
entropy --automation nightly-tests
entropy --mcp-broker
entropy --ssh dev@gpu-box:/srv/repo
entropy --max-cost 2.50 -p "Fix the failing tests" --output jsonl
```

**Spending caps**: `--max-cost <USD>` (or `[budget] session_usd`, or `max_cost_usd` on an `[[automations]]` entry) caps the priced cloud spend of a run, including sub-agents. When the cap is reached, the run stops before its next model request and Entropy exits with code **`3`**. The JSONL `summary` line includes `"finished_reason"` (`"completed"`, `"error"`, `"interrupted"`, or `"budget_exhausted"`) and a `"budget"` object: `limit_usd`, `spent_usd`, `remaining_usd`, `exhausted`, `priced_calls`, `unpriced_calls`, `unpriced_models`, and `local_calls`. Threshold warnings and the stop message appear as `notice` events.

---

## Bidirectional RPC Mode (`--rpc`)

```sh
entropy --rpc --profile local
```

Exposes a cursor-resumable `EventLog` over stdin/stdout JSON-lines with:
- Sequenced streaming events, token/latency/cost telemetry, and `replay` from a cursor. A `[budget]` / `--max-cost` spending cap is shared by every turn in the RPC process; threshold warnings and the stop at the cap arrive as `notice` events.
- Mid-turn `steer` / `follow_up`, interactive tool `approve`, and `answer_question` (for `UserQuestion` events).
- Session lifecycle: `new`, `switch`, `sessions`, `continue`, `fork`, `rewind`, `delete_session`, `undo`, `redo`, `compact`, `clear_context`, `side_chat`, `stop`, `quit`.
- Runtime controls: `config`, `set_mode`, `set_model`, `set_approvals`, `set_sandbox`, `context`, `messages`, `skills`.
- Worktree patches (`patches`, `apply_patch`, `discard_patch`) and MCP inspection (`mcp_*` status, resources, prompts).

---

## Agent Client Protocol (`--acp`)

```sh
entropy --acp --profile local
```

Native **ACP v1** JSON-RPC 2.0 stdio server for **Zed**, **T3 Code**, **Neovim**, **JetBrains**, and other ACP hosts:
- Host-delegated filesystem (`fs/read_text_file`, `fs/write_text_file` for unsaved editor buffers and native undo stacks) and host terminal execution (`terminal/*`) when advertised by the client (preserving OS sandboxing whenever `sandbox != off`).
- Full session lifecycle (`session/new`, `session/list`, `session/load` with tool-call replay, `session/resume`, `session/fork`, `session/cancel`).
- Live configuration (`session/set_mode`, `session/set_model`, `session/set_config_option` for `mode`, `model`, `thought_level`, `approvals`, `sandbox`).
- Streaming `session/update` with file `locations`, structured `diff` blocks, `usage_update`, and reverse `session/request_permission` with inline diff previews. Each ACP session enforces the `[budget]` / `--max-cost` spending cap; a turn stopped by the cap ends with `stopReason: "end_turn"` after an `agent_message_chunk` explaining the stop.
- Mid-turn steering via `session/prompt` `_meta.steer: true`, plus slash commands (`/doctor`, `/btw`, `/clear`, `/review`, `/compact`, `/context`, `/undo`, `/redo`, `/continue`, `/patches`, `/apply-patch`, `/discard-patch`, `/plan`, `/build`, and discovered `SKILL.md` commands).

---

## Embedding `entropy` in a Rust Application

`crates/entropy` is UI-agnostic and designed to be embedded in host applications (such as [Agent Superviser](https://github.com/aagedal/Aagedal_Agent_Superviser)).

Add `entropy` as a git dependency in your `Cargo.toml`:

```toml
[dependencies]
entropy = { git = "https://github.com/aagedal/entropy", tag = "v0.22.0" }
```

Implement `CommandRunner` (for custom OS sandboxes or VMs), `EventSink`, and optionally `HostFileSystem`, `SubagentHandler`, or `ToolProvider`, then call `entropy::run_turn(...)`.
