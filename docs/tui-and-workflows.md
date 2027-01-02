# Terminal UI, Keybindings & Workflows

`entropy` (`crates/entropy-tui`) is a fast `ratatui` terminal frontend that launches in milliseconds without blocking on network probes, file scans, or MCP connections—start typing immediately and prompts dispatch automatically once connected.

---

## Modes & Controls

- **Build vs. Plan mode** (`Shift+Tab`, `/plan`, `/build`): Plan mode disables file edits and shell execution for safe exploration and architecture design. The tool list sent to the model doesn't change (so prompt caches survive the switch); edits, commands and other side-effecting calls are refused instead. The one exception is the plan itself: the agent may write markdown to `.entropy/plans/<name>/` (`overview.md` plus optional parts like `01-storage.md`; git-ignored automatically). When you switch back to Build, the plan path is passed along in the mode-change update so Build knows where the plan is. Optionally pin separate profiles per mode via `[modes]` in `config.toml`.
- **Reprocess warning**: if a change would make the model reprocess a conversation of ~8k+ tokens (switching model or profile/provider, changing `/tools`, MCP servers or edit mode, or a large system prompt change), Entropy holds the message and shows e.g. "Switching model will reprocess ~42k tokens of context (slow on local models). Press Enter again to send." Pressing Enter again sends it. Plan ↔ Build never triggers this.
- **Minimal Context mode** (`/minimal`, `--minimal`): Opt-in single-tool (`bash`-only) mode with catastrophic and recursive `rm` safety guards intact.
- **Autonomous Goal mode** (`/goal <objective>`): Persisted 250-step autonomous loop with completion/blocked verification nudges (`/goal status`, `/goal clear`). Pair it with a spending cap (`[budget] session_usd`, `--max-cost`, or `/budget <usd>`) on cloud profiles; the loop stops cleanly at the next step once the cap is reached.
- **Lightweight Persistent mode** (`/persistent [on|off]`, `--persistent`): Verifies file edits with real build/test checks before stopping a turn.
- **Modal Vim composer & history ghost-text** (`/vim [on|off]`, `vim_composer = true`): Full Normal/Insert Vim editing in the prompt box (`hjkl`/`wb`/`0$`/`x`/`dd`/`dw`/`u`/`Ctrl+R`), Fish-style inline prompt history ghost-text (`Right`/`End` to accept), and `Q` in `Alt+V` copy mode to quote lines straight into the composer.
- **Accessible / screen-reader mode** (`--accessible`, `screen_reader = "on"`): Disables animations/spinners, uses plain borders, and turns off terminal title and progress updates unless set explicitly.
- **Terminal attention signals** (`[terminal]`): Desktop notifications when a turn finishes or an approval / `ask_user` question is waiting while the terminal is unfocused (background threads included). Also a status window title (`● entropy — <project>` working, `? …` waiting), `OSC 9;4` tab progress, and `OSC 7501` program status. Each one can be turned off; see [Configuration](configuration.md#terminal-attention-signals).
- **Mid-turn steer, follow-up & send now**: While a turn runs, `Enter` sends a steer and `Opt+Enter` / `Alt+Enter` queues a follow-up. `Ctrl+Enter` (kitty-keyboard-protocol terminals such as kitty, Ghostty, WezTerm, foot) or `Ctrl+X` (every terminal) **sends now**: it stops the turn exactly like `Esc` (checkpoints and `/undo` unchanged) and, once the turn has actually ended, sends every queued follow-up plus the current draft (and pending images) merged into a single message. Press `Esc` before the turn stops to cancel the merged message back into the composer. The queued strip above the composer shows the `Ctrl+X send now` hint.
- **Cleared-draft recovery**: Clearing a non-empty draft with `Esc` or `Ctrl+C` keeps it (text and collapsed `[Pasted #N]` chips); press `↑` on the empty composer to restore it before falling back to prompt history. The draft is forgotten once you submit another prompt. `Ctrl+Z` / `Ctrl+Y` composer undo/redo also recovers it; pending image attachments are never cleared by `Esc`/`Ctrl+C` (use `/detach`).
- **Slash-command argument completion**: After `/command `, the same popup offers `Tab`-completable arguments for `/think` (levels plus `first <level|clear>` and `summary <mode>`), `/theme`, `/provider` & `/connect` (profiles + presets), `/model` (loaded model list), `/tools`, `/approvals`, `/sandbox`, `/sidebar`, `/fold`, `/vim`, `/persistent`, `/minimal`, `/export`, `/context`, `/skills`, `/agent <name>`, `/automations run <name>`, `/mcp auth <server>`, `/web-search on <provider>`, `/check`, `/trust`, `/width`, `/diff`, `/config`, `/copy`, `/goal`, `/stats`, `/import`, `/memory`, `/review`, `/update`, and `/cd` directories.
- **Reasoning effort** (`/think auto|off|low|medium|high|xhigh`, `/think first <level>`, `/think summary <mode>`): Control thinking budgets on cloud and local reasoning models.
- **Searchable settings (`/settings`, or bare `/config`)**: Fuzzy-search the commonly changed scalar settings (approvals, sandbox, reasoning effort, post-edit check, theme, Vim composer, thinking visibility, transcript verbosity, conversation width, screen reader, skills auto-load, image resizing, stream timeout, web tools, persistent shell, …). Each row shows the effective value and where it comes from (`default`, `user`, `project`, `cli`, or `session`). `Enter` (or `Space` while the search is empty) toggles bools and cycles choices, `←`/`→` cycle backward/forward, numbers and custom commands open a validated inline input, `Enter` on `theme` opens the live `/theme` picker, `Del` / `Ctrl+D` resets to the default, `Ctrl+E` opens `config.toml` in `$EDITOR`, and `Esc` cancels input, then clears the search, then closes. Edits are saved to `~/.config/entropy/config.toml` with comments and formatting preserved and applied live through the same hot-reload path as `/config edit` (settings marked `restart` apply on next launch). `/settings <query>` opens the overlay already filtered.
- **Live themes & in-TUI theme creator (`/theme`, `/theme new`, `/theme edit`)**: Interactive live-preview picker with `dark`, `tokyo`, `catppuccin`, `gruvbox`, `synthwave`, `nord`, `rose-pine`, `light`, `ansi`, `mono`, plus custom themes saved to `~/.config/entropy/themes/<id>.toml`. Press `n` (new), `e` (edit/fork), or `d` (delete custom) inside `/theme` to open the split-pane Theme Editor with HSL/RGB channel sliders, `#RRGGBB` input/paste, live WCAG contrast ratios, and live preview.

- **Fuzzy command palette** (`Ctrl+P`, `/palette`): One searchable list of every built-in slash command, discovered skill, custom agent, MCP prompt command, and named keybinding action (toggle Plan/Build, switch provider/model, toggle thinking, expand tool cards, sub-agents, commands view, sidebars, copy picker/mode, transcript & history search, rewind, theme picker, …). Each row shows its keybinding right-aligned, so the palette doubles as a shortcut cheat sheet. Matching is tiered (prefix → word prefix → substring → description/keyword → subsequence) and entries you ran earlier in the session rank first. `Enter` runs the entry: argument-free commands and actions execute immediately (through the same code path as their keybinding, so they behave identically while a turn is busy); commands that need an argument (e.g. `/goal`, `/agent <name>`) are inserted into the composer as `/name ` ready for typing (a replaced draft is recoverable with `Ctrl+Z`). `↑`/`↓` (or `Ctrl+P`/`Ctrl+N`) select, `PgUp`/`PgDn` page, `Ctrl+U`/`Ctrl+W` clear the filter, `Esc` clears the filter then closes. Works in accessible/screen-reader mode (plain borders, `>` marker, and a footer describing what `Enter` will do). While a `/` or `@` autocomplete popup is open, `Ctrl+P` keeps moving its selection up instead.

---

## Sessions, Navigation & Checkpoints

- **Tree-view session navigator (`/sessions`)** & **cross-session full-text search (`/search`)**: Search across titles, messages, tool outputs, and compaction summaries; press `Tab` inside `/sessions` to switch to linked git worktrees.
- **Resume, fork, clear, export & handoff**:
  - `/continue` (or `-c`): Resume the latest workspace session with crash-safe tool reconciliation (`--session <ID>` also falls back and forks cleanly if a session's original workspace directory was moved or deleted).
  - `/clear`: Reset model context in-thread while keeping full scrollback history.
  - `/fork`: Branch the current conversation into a new session.
  - `/handoff`: Create a linked-child session handoff with carried context.
  - `/export [md|json] [path]`: Export the full session transcript (including turns prior to compaction or `/clear`, with configured secrets redacted) to Markdown or JSON.
  - `/compact [focus|cancel]`: Compact earlier turns into a summary checkpoint; if entered while a turn is busy, queues automatically for right after the turn finishes.
  - `/compact before <N> [focus]` (or `c` in the `Esc×2` / `/rewind` picker): "Summarize up to here" — folds only the turns *before* turn #N (numbered as in the picker) into the same summary checkpoint and keeps turn #N onward verbatim, without touching files. Resume, `/export`, `/undo` and `/continue` keep working as with a regular `/compact`; the model's prompt prefix changes once (as with any compaction). Turns already behind the checkpoint show `[compacted]` in the picker. Requires an idle turn and isn't available for external CLI harnesses.
- **Per-turn file checkpoints**: Persisted across restarts (including async Git snapshots around `bash` commands):
  - `/undo`, `/redo`, and `Esc×2` (`/rewind`: `Enter` fork + edit, `r` rewind + restore files, `f` fork, `c` compact everything before the selected turn).
- **Workspace switching (`/cd <dir>`)**: Switch project directories mid-session with directory autocomplete and full security-boundary isolation (resets workspace trust, approvals, and workspace-scoped MCP/LSP servers).
- **Inspect & copy**:
  - `/settings [query]`: Searchable inline settings editor (see *Modes & Controls*); `/config` with no arguments opens it too, while `/config save|project|show|edit` keep their existing behavior.
  - `/status`: Tabbed status overview with quick hotkeys (`[p]` provider, `[m]` model, `[t]` theme, `[e]` edit config with live hot-reload) plus live provider rate-limit telemetry.
  - `/stats [csv|json|cost]`: Inspect persistent token usage, API/local cost estimates, and export CSV/JSON summaries. The **Overview** tab (default) shows totals, a breakdown by source (API, harness, local), top models, and stacked token bars for the last 24 hours (per UTC hour), 7 days or 30 days (per UTC day); pick the range with `d`/`w`/`m` or `←`/`→`. Daily history is kept for about 400 days and starts when you upgrade, so older usage only appears in the totals. The **Models** tab (`Tab`, `Shift+Tab`, or `1`/`2`) lists each model (`A` API, `H` harness, `L` local) with details; `c` sets a custom rate, `e`/`v` export JSON/CSV, `r` refreshes. External harness turns (Claude Code, Codex, ACP agents) get their own rows. Their cost (reported by the harness, or priced from the API table for Codex) is shown as an estimate, separate from actual API spend, because subscription plans aren't billed per token. In JSON exports `api_cost_usd` covers API spend only, and `harness_estimated_cost_usd`, `by_source` and `daily_utc` are added; existing fields keep their meaning.
  - `/budget [<usd>|off|reset|status]`: Show or change the session spending cap (`[budget] session_usd` / `--max-cost`). `status` lists the cap, spend, and remaining amount, plus unpriced and local calls. A number sets the cap for this session only, `off` (or `0`) disables it, and `reset` goes back to the configured value. When a cap is set, the footer shows `$spent/$cap` (amber from the first warning, red at the cap) and `/status` shows the same summary.
  - `/doctor` (or CLI `entropy --doctor`): Deterministic workspace audit (instruction bloat, emphatic anti-patterns, unprotected `.env*` files, duplicate memory notes, trust & Stop gate health).
  - `/btw <question>`: Quick tool-free side question using the current session context without adding to chat history.
  - **Structured clarification cards (`ask_user`)**: Interactive single/multi-select + custom `"Other…"` prompts above the composer when the model needs a user decision (`Tab`/`Shift+Tab` between questions, `Space`/`1`–`6` select, `Enter` advance/submit, `Esc` skip).
  - `/tools [default|lean|minimal|read-only|chat-only|all-tools|grouped|normal|verbose|all|errors|none|zen|expand <id>]`: Open the interactive Tools & Presets overlay (toggle tools, switch presets, press `i` on any tool to inspect the exact active wire-protocol JSON schema, token/byte cost, and gated system-prompt guidance, `f` to compare wire vs. canonical schema, `c` to copy JSON), switch transcript tool-activity verbosity, or filter transcript tool visibility (including Zen mode).
  - **Grouped tool activity (default)**: Each run of consecutive tool calls in a turn (plus the reasoning between them) collapses into one clickable activity row, e.g. `▸ Read 4 files, searched 2 patterns, ran 3 commands (1 failed) · 12s`; single calls get a specific label (`▸ Ran cargo test`). While a turn runs, the row updates live and the in-flight call shows as one spinner line (its streaming output stays in `Ctrl+B`). Assistant prose, the final reply, failed/declined tool results, interrupted calls, and approval prompts (with their diff previews) always stay visible. Click a row to expand it in place (click the `▾` header to collapse), press `Ctrl+E` to expand every card, or type a `Ctrl+F` query (groups open while searching so matches inside tool output are found). Switch with `/tools grouped|normal|verbose` or `transcript_verbosity = "grouped" | "normal" | "verbose"` in `config.toml` (`normal` = one compact card per call, `verbose` = fully expanded cards; legacy `expand_tools = true` maps to `verbose`). Grouping is skipped in `--inline` mode, raw mode, and under `/tools errors|none|zen`.
  - `/fold [all|none|N]`: Fold completed multi-step turns into clickable summary banners while preserving user prompts and final replies.
  - `/stash [pop]` & `/sidebar [show|hide|files]` (`F7`): Stash/restore composer drafts, toggle the live Changed-Files Git sidebar, and collapse/restore docked right-hand sidebars.
  - `/memory review [approve <id>|dismiss <id>|clear]`: Review and approve staged memory or skill suggestions (opt-in `background_review = true`).
  - `/automations [list|run <name>]`: List or trigger configured `[[automations]]` routines.
  - `/context`: Stacked-bar token breakdown modal (with `[` / `]` / `a` or `/context <size|auto>` for capability-bounded context window overrides).
  - `/copy` (`Alt+C` / `F5`), keyboard-only Vim transcript copy mode (`Alt+V` / `F8` / `/select` with `hjkl`/`wb`/`v`/`V`/`y`), & mouse drag/double/triple-click selection for copying messages, code blocks, or tool outputs.
  - `/width <cols|auto|off>`: Adjust the main conversation column width cap (defaults to `120` cols on wide terminals; `/width off` for full width); `/update [check|<tag>|--force]`: Check for or install verified releases.
  - `--inline`: Launch in inline viewport mode preserving native terminal scrollback (`Opt+R` / `Alt+R` / `F4` opens a plain native-scrollback dump in alt-screen mode or toggles borderless raw mode under `--inline`).

---

## Git & GitHub Workflow

- Header badge shows current branch and dirty state.
- `/diff [turn [N]|last|args]`: Side-by-side split-pane working-tree diff viewer or per-turn checkpoint diff (`/diff turn [N]`, `/diff last`).
- `/review [staged|base] [focus]`: Isolated read-only sub-agent code review (zero base prompt cost).
- `/commit [msg]`: Commit changes (drafts a commit message with the active model when omitted).
- `/commit split [guidance]`: The agent splits uncommitted changes into small logical commits. Entropy first snapshots the working tree (saved at `refs/entropy/commit-split-backup`) and afterwards verifies that `HEAD` matches it exactly. Untracked files that look like secrets (`.env*`, keys, credentials), editor/OS junk, or large files, plus files you removed from the index with `git rm --cached`, are left untracked and listed rather than committed. Only one split runs at a time across threads, and queued follow-ups wait until verification finishes.
- `/push`, `/pr [--draft] [title]`, and `/git`: Push branches, draft/open GitHub PRs, and run quick git helpers.

---

## Memory, Instructions, Skills & Custom Agents

- **Hierarchical instructions**: Automatically loads `AGENTS.md` / `CLAUDE.md` top-down from repo root to `cwd` (plus `.entropy/SYSTEM.md`) and lazily injects subdirectory instruction files on first file access.
- **Project memory (`/memory`, `/learn [focus]`)**: Curates concise durable project notes in `.entropy/MEMORY.md` (capped at 3k chars; 0 tokens when absent).
- **Skills (`SKILL.md`)**: Discovered for `/` autocomplete, on-demand `/<skill>` invocation, and the scrollable Markdown reader (`/skills` + `Space`/`→`, or `/skills show <name>`) at **0 base prompt tokens** by default. Run `/skills auto on` (or set `auto_load_skills = true` / `--auto-load-skills`) to optionally inject the skill index into context so the agent can proactively use skills. Migrate skills/MCP configs from Claude Code, Codex CLI, Pi, or OpenCode via `/import`.
- **Custom Markdown agents (`/agent`) & advisor (`/oracle <question>`)**: Define project (`.entropy/agents/*.md`) or global custom agent personas, or query a dedicated `[oracle]` model without switching your active session model.
- **MCP prompt slash commands (`/<server>:<prompt> [args]`)**: Connected MCP servers exposing prompts automatically appear in `/` autocomplete with zero base prompt tokens.
- **Multimodal input**: Attach images via `--image <PATH>`, `/attach`, drag-and-drop, or `Ctrl+V` clipboard paste across all 4 wire adapters (oversized images are automatically downscaled to a `2048px` long edge by default; disable with `image_auto_resize = false`, `image_max_dimension = 0`, or `--no-image-resize`).
- **Context mentions**: Type `@` in the composer for fuzzy workspace file autocomplete, `@path#start-end` line-range pins, plus `@diff`, `@staged`, `@problems`, and `@git:<ref>`.

---

## Common Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+P` *(or `/palette`)* | Open fuzzy command palette (every command, skill, agent & keybinding action, with shortcuts shown) |
| `Shift+Tab` | Toggle Plan / Build mode |
| `Opt+P` / `Alt+P` *(or `F2`)* | Switch provider / profile, or manage custom API endpoints (`/provider`; `+ Add custom endpoint…` / `Ctrl+A` add with live `Ctrl+T` test, `Ctrl+E` edit/fork, `Ctrl+D` delete, `Ctrl+K` set/rotate key) |
| `Opt+M` / `Alt+M` *(or `F3`)* | Switch model (`/model`) |
| `Enter` *(while busy)* | Send mid-turn steer |
| `Opt+Enter` / `Alt+Enter` | Queue follow-up message *(while busy)* / insert newline *(idle)* |
| `Ctrl+Enter` *(kitty protocol)* / `Ctrl+X` | Send now: stop the turn and send queued follow-ups + draft as one message *(while busy)* / submit *(idle)* |
| `Opt+R` / `Alt+R` *(or `F4`)* | Open plain scrollback view *(or toggle borderless raw mode under `--inline`)* |
| `Ctrl+T` | Toggle reasoning / thinking blocks |
| `Ctrl+E` *(empty composer)* | Expand / collapse tool activity rows & cards |
| `Ctrl+A` *(empty composer)* | Open sub-agent monitor & patch review (`x` cancel one, `X` stop all running) |
| `Ctrl+B` / `F6` | Expand ongoing & recent `bash` commands (full command + live output; `Tab`/`1`-`9` switch between concurrent commands, `b` moves an active foreground command to background, `x` stops a background job; docked right sidebar on wide terminals) |
| `F7` | Collapse / restore docked right-hand Sub-agents & Commands sidebars (`/sidebar`) |
| `Alt+Up` | Pop queued prompt back into composer for editing |
| `Alt+S` *(or `/stash [draft]`)* | Stash / pop the current composer draft |
| `↑` *(empty composer)* | Restore the draft last cleared by `Esc` / `Ctrl+C`, then browse prompt history |
| `?` *(during `bash` approval)* | Open plain-English command breakdown & risk warnings |
| `Ctrl+F` | Search in transcript |
| `Ctrl+R` | Reverse prompt history search |
| `Ctrl+V` | Paste clipboard image |
| `Alt+C` / `F5` | Open `/copy` picker |
| `Alt+V` / `F8` | Enter keyboard-only Vim transcript copy/browse mode (`/select`) |
| `Esc` *(while busy)* | Stop turn (restores last prompt into empty composer for quick edit if no files mutated yet) |
| `Esc×2` | Rewind to, fork from, or compact up to an earlier turn (`/rewind`) |

All keys above are defaults. Most single-action shortcuts can be remapped; see [Remapping Keys](#remapping-keys).

### Remapping Keys

Add a `[keybindings]` table to your **user** config (`~/.config/entropy/config.toml`; `/config edit` opens it) to map an action id to one chord or a list of chords. Your list replaces that action's defaults. Use `[]` or `"none"` to unbind an action:

```toml
[keybindings]
open_commands_view = ["ctrl+shift+b", "f6"]  # free up Ctrl+B for the tmux prefix
open_subagents = "alt+a"                     # free up Ctrl+A for the GNU screen prefix
toggle_sidebar = []                          # unbind F7
open_theme_picker = "f10"                    # bind an action that has no default key
```

- **Chord syntax**: modifiers `ctrl`, `alt` (also `opt` / `option` / `meta`), `shift`, and `super` (also `cmd`) joined with `+` to a key. Keys are letters, digits, symbols (`?`, `/`, `+` as `plus` or `ctrl++`), `enter`, `tab`, `esc`, `space`, `backspace`, `delete`, `insert`, `up` / `down` / `left` / `right`, `home` / `end`, `pageup` / `pagedown`, and `f1`–`f24`. Matching ignores case (`Ctrl+B` = `ctrl+b`), and the labels shown in `/keys` and the palette parse back as chords. Use the character a shifted key produces (`?`, not `shift+/`).
- **Terminal limits**: `ctrl+shift+<letter>`, `ctrl+enter`, and `super+…` need a terminal with the kitty keyboard protocol (kitty, WezTerm, Ghostty, foot, recent iTerm2) or `modifyOtherKeys`. Other terminals send them as the plain chord. Function keys work everywhere. With `macos_option_shortcuts`, the composed Option characters (`π`, `µ`, `®`, `†`) follow whichever action owns the matching `alt+<letter>` chord.
- **Context rules stay the same**: `open_subagents` and `toggle_tool_cards` only fire with an empty composer, so `Ctrl+A` / `Ctrl+E` still move to line start / end while you type. Plain-character chords (like the default `?`) also only fire with an empty composer. Autocomplete popups keep `↑` / `↓` / `Tab` / `Shift+Tab` / `Ctrl+P` / `Ctrl+N`, and Vim Normal mode keeps `Ctrl+R` for redo.
- **Validation**: an unknown action id, a malformed chord, or a wrongly typed value keeps that action's defaults and shows a warning. `Enter`, `Esc`, and `Ctrl+C` are reserved and can't be bound. If one of your chords is also another action's default, your binding wins and the other action loses that chord. If two of your own entries use the same chord, the action listed first in the table below keeps it. Binding a built-in editing key (for example `ctrl+k` or `alt+b`) works, but you get a warning that it shadows the editing key. Warnings appear at startup, on config reload, in `/doctor`, at the top of `/keys`, and as a count on the `/status` **Keybindings** row.
- **Where it applies**: `/keys`, the command palette's key column, footer hints, the sub-agent strip, and the queued-prompt "send now" hint all show your effective bindings. Edits made with `/config edit` (or `[e]` in `/status`) apply right away.
- **User-level only**: `[keybindings]` in a project `.entropy/config.toml` is ignored with a warning, even in a trusted workspace, so a cloned repository can never change your keys.

**Not remappable (built in)**: `Enter` (submit / steer), `Esc` (stop, cancel, `Esc×2` rewind), `Ctrl+C`, `Alt+Enter` (queue follow-up / newline), `Shift+Enter` / `Ctrl+J` (newline), and composer editing keys: cursor and word movement, `Ctrl+K` / `Ctrl+U` / `Ctrl+W` / `Ctrl+D` deletes, `Ctrl+Z` / `Ctrl+Y` undo / redo, history `↑` / `↓`, scrolling (`PgUp` / `PgDn`, `Shift+↑` / `Shift+↓`), plus keys inside overlays, approval prompts, and Vim copy mode.

| Action id | Default | Action |
| :--- | :--- | :--- |
| `toggle_plan_mode` | `Shift+Tab` | Toggle Plan / Build mode |
| `open_provider_picker` | `Alt+P` / `F2` | Provider / profile picker |
| `open_model_picker` | `Alt+M` / `F3` | Model picker |
| `toggle_thinking` | `Ctrl+T` | Toggle reasoning blocks |
| `toggle_tool_cards` | `Ctrl+E` | Expand / collapse tool cards *(empty composer only)* |
| `open_subagents` | `Ctrl+A` | Sub-agent monitor *(empty composer only)* |
| `open_commands_view` | `Ctrl+B` / `F6` | Bash commands view |
| `toggle_sidebar` | `F7` | Collapse / restore docked sidebars |
| `open_sessions` | `Ctrl+S` | Sessions tree |
| `open_threads` | `Alt+T` / `F9` | Threads overview |
| `open_transcript_search` | `Ctrl+F` | Search in transcript |
| `open_history_search` | `Ctrl+R` | Reverse prompt history search |
| `open_copy_picker` | `Alt+C` / `F5` | `/copy` picker |
| `enter_copy_mode` | `Alt+V` / `F8` | Vim transcript copy mode |
| `copy_last_response` | `Ctrl+O` | Copy last response |
| `open_rewind` | *(none; `Esc×2` is built in)* | Rewind / fork overlay |
| `open_theme_picker` | *(none)* | Theme picker |
| `open_shortcuts` | `?` / `F1` | Keyboard shortcuts viewer (`/keys`) |
| `stash_draft` | `Alt+S` | Stash / pop composer draft |
| `pop_queued_prompt` | `Alt+↑` | Pop queued prompt into the composer |
| `jump_prev_user_message` | `Ctrl+↑` | Jump to previous user message |
| `jump_next_user_message` | `Ctrl+↓` | Jump to next user message |
| `open_raw_scrollback` | `Alt+R` / `F4` | Plain scrollback view |
| `edit_in_external_editor` | `Ctrl+G` | Edit draft in `$VISUAL` / `$EDITOR` |
| `paste_clipboard_image` | `Ctrl+V` | Paste clipboard image |
| `open_command_palette` | `Ctrl+P` | Command palette (`Ctrl+P` still moves up inside an open `/` or `@` popup) |
| `send_now` | `Ctrl+Enter` / `Ctrl+X` | Send now (busy) / submit (idle) |
| `quit` | `Ctrl+Q` | Quit Entropy |
