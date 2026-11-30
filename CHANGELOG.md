# Changelog

All notable changes to Entropy are documented in this file.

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
