# Configuration & CLI Reference

Entropy loads global settings from `~/.config/entropy/config.toml` and optional per-project overrides from `<workspace>/.entropy/config.toml`.

Security-sensitive settings in a repository's `.entropy/config.toml` (MCP/LSP servers, hooks, custom tools, `post_edit_check`, `done_check`, `worktree_setup_command`, `git_checkpoints = true`, `minimal_context`, `[toolset]` / `[model_tools]` widening or bash-only overrides, `[modes]`, `[oracle]`, `[web_search]`, `[extra_body]`, `[headers]`, approvals/sandbox overrides, custom endpoints, `stream_idle_timeout_secs` outside `30..=600`, a `[budget]` that disables or raises your spending cap, or `[model_pricing]` rates below the built-in API price or below your own configured rate) are withheld until you approve the workspace with `/trust` or `--trust-workspace`.

### Editing settings from the TUI (`/settings`)

Run `/settings` (or bare `/config`) to open a fuzzy-searchable editor for the commonly changed scalar settings instead of hand-editing TOML. Every row shows the effective value and its source:

| Source | Meaning |
| :--- | :--- |
| `default` | Unset everywhere; the built-in default applies. |
| `user` | Set in `~/.config/entropy/config.toml`. |
| `project` | Set in `<workspace>/.entropy/config.toml`, which overrides the user value in this workspace. |
| `cli` | A command-line flag overrides it for this run (e.g. `--approvals`, `--sandbox`, `--think`). |
| `session` | The running session differs from the saved config (an unsaved slash command such as `/vim on`, plan/minimal mode, or the active profile's own value). |

- Edits are written **only** to the user config `~/.config/entropy/config.toml`, never to a project config. Untouched keys, comments, blank lines and key order are preserved. Resetting a setting (`Del` / `Ctrl+D`) removes the key so the default (or project value) applies again.
- Settings marked **applies live** go through the same hot-reload path as `/config edit` (UI changes take effect immediately, turn settings on the next turn). Settings marked **needs restart** (e.g. `auto_update_check`) take effect on next launch. Like `/config edit`, a hot-reload re-syncs any unsaved session toggles to the saved config.
- Project values are shown as overriding instead of being edited silently. Project values for security-sensitive keys (marked "project value needs /trust") are listed as *withheld* until you `/trust` the workspace.
- A user config that doesn't parse is shown read-only. Press `Ctrl+E` to fix it in `$EDITOR`.
- Settings changed by other slash commands (`/width`, `/theme`, `/think`, `/skills auto`, `/entropy loop`, `/provider`, `/tools` saves) are also persisted without dropping your comments or formatting.

The list is driven by a single descriptor table (`entropy::SETTINGS` in `crates/entropy/src/config/settings.rs`) that a unit test checks against [`config.schema.json`](config.schema.json). Nested or structured settings (profiles, MCP servers, hooks, permissions) still live in the file. Edit them with `/config edit` or `Ctrl+E` from the overlay.

---

## Profiles & Providers

Define reusable local and cloud profiles once in `~/.config/entropy/config.toml`:

```toml
profile = "local"
approvals = "commands"    # commands | everything | never
reasoning_effort = "auto" # auto | off | low | medium | high | xhigh
post_edit_check = "lsp"   # "lsp" | "auto" | shell command

[profiles.local]
provider = "superviser"   # superviser | llama-server | lmstudio | ollama | omlx | unsloth
model = "gemma-4-12b-it"

[profiles.ollama-cpu]
provider = "ollama"
model = "qwen3-coder"
stream_idle_timeout_secs = 1200

[profiles.claude]
provider = "anthropic"    # reads ANTHROPIC_API_KEY automatically
model = "claude-sonnet-4-5"

[profiles.gemini]
provider = "gemini"       # reads GEMINI_API_KEY automatically
model = "gemini-2.5-pro"

[profiles.openrouter]
provider = "openrouter"   # reads OPENROUTER_API_KEY automatically
model = "anthropic/claude-sonnet-4.5"
```

Pin a repository to a named profile in `.entropy/config.toml` (safe to commit — no raw secrets; or run `/config project`):

```toml
profile = "claude"
```

### Built-in Custom API Endpoints (Local, LAN, or Remote)

You don't need to hand-edit TOML to add a custom local server (vLLM, SGLang, TabbyAPI, LAN `llama-server`, etc.) or remote gateway (LiteLLM, Cloudflare AI Gateway, Azure OpenAI, self-hosted proxies):

- **Interactive TUI form**: Press `Opt+P` / `Alt+P` (`/provider`) and choose **`+ Add custom endpoint…`** (or press `Ctrl+A`, or run `/provider add`). Enter a name, base URL (supports shorthands like `:8001` or `192.168.1.50:8080`), wire protocol (`chat/completions`, `openai/responses`, `anthropic/messages`, `google/genai`), auth mode (`None`, `Env var`, or `API key` saved to `0600` config), optional model, context window, and custom HTTP headers — press `Ctrl+T` to live-test `/models` before saving, `Ctrl+E` on any saved profile to edit (or on any preset to fork), and `Ctrl+D` twice to delete.
- **Quick slash commands**:
  - `/provider add` (or `/provider add <url>`) — open the interactive form
  - `/provider add <name> <url> [model] [--wire ...] [--key-env VAR] [--context 128k] [--header "K: V"]` — save and connect directly
  - `/provider edit [name]` — edit a saved profile (or save your active `/connect <url>` session as a reusable profile)
  - `/provider delete <name>` — remove a saved profile from global config
- **CLI flags (for scripts & dotfiles)**:
  ```sh
  # Save a local or LAN endpoint
  entropy --url http://192.168.1.50:8080/v1 --model qwen3-coder --save-profile lan-box

  # Save a remote gateway with custom wire protocol, env-var auth, and header
  entropy --url https://gateway.example.com/v1 --wire anthropic-messages \
    --api-key-env GATEWAY_API_KEY --header "X-Title: Entropy" --save-profile work

  # List or remove saved profiles
  entropy --list-profiles
  entropy --remove-profile lan-box
  ```

All custom endpoints are stored as standard `[profiles.<name>]` entries in `~/.config/entropy/config.toml` (`0600`), so they work everywhere (`--profile`, `/provider`, `.entropy/config.toml` pinning, `[modes]`, `[subagent]`, and `[oracle]`).

### Built-in Provider Presets

| Category | Preset IDs | Notes |
| :--- | :--- | :--- |
| **Local** (auto-probed in parallel) | `superviser` (`:8787`), `llama-server` (`:8080`), `lmstudio` (`:1234`), `ollama` (`:11434`), `omlx` (`:8000`), `unsloth` (`:8888`) | Agent Superviser local API key is read automatically. |
| **Cloud** (native wire adapters) | `openai` (Responses API), `anthropic` (Messages API), `gemini` (`streamGenerateContent`) | Automatic prompt caching / signed thinking blocks where supported. |
| **Cloud** (OpenAI-compatible) | `openrouter`, `deepseek`, `groq`, `cerebras`, `xai`, `mistral`, `moonshot` (`kimi`), `zai` (`glm`/`zhipu`), `minimax`, `dashscope` (`qwen`), `together`, `fireworks`, `nvidia` (`nim`), `sambanova`, `deepinfra`, `nebius`, `huggingface` (`hf`), `vercel` (`ai-gateway`), `github-models`, `chutes`, `venice`, `baseten`, `ollama-cloud` | Reads standard `<PROVIDER>_API_KEY` env vars (and common aliases such as `GOOGLE_API_KEY`, `KIMI_API_KEY`, `ZHIPU_API_KEY`, `QWEN_API_KEY`, `HUGGINGFACE_HUB_TOKEN`) automatically. |
| **External CLI Harnesses** (uses your CLI subscription) | `claude-code` (`claude`), `codex` (`codex app-server`), `antigravity` / `agy` (`agy acp`), `opencode` (`opencode acp`), `gemini-cli` (`gemini --experimental-acp`), `claude-acp`, `codex-acp` | Delegates turns to an installed external CLI over native drivers (`claude` stream-json, `codex app-server`) or ACP v1 stdio. |

### llama-server Router Mode

When `llama-server` runs as a model router (`llama-server --models-dir …` or a `--models-preset` file), `/model` lists every model the router knows, with a status badge: `loaded`, `sleeping`, `loading`, `unloaded`, `downloading` or `failed`. Loaded and sleeping models are listed first, and paused downloads (`incomplete`) are hidden. When you pick an `unloaded` or `failed` model, Entropy sends a best-effort `POST /models/load` to the router, so the model starts loading while you type and selection also works on routers started with `--no-models-autoload`. Single-model servers are unaffected. A model's context window comes from the router's `context_length`, which the router reports even before the model is loaded.

### External CLI Harness Backends (Subscriptions via Entropy TUI)

You can drive external subscription-backed CLI coding harnesses through the Entropy TUI without configuring API keys in Entropy — authentication uses your existing CLI login (`claude login`, `codex login`, `gemini`, `opencode`, etc.).

- **Switch interactively**: Press `Opt+P` / `Alt+P` (`/provider`) and select any entry under **`[Harness]`**, or run:
  ```sh
  entropy --provider claude-code
  entropy --provider codex
  entropy --provider agy
  entropy --provider opencode
  entropy --provider gemini-cli
  ```
- **Custom ACP or CLI harness profile** in `~/.config/entropy/config.toml` (trust-gated when placed in a project's `.entropy/config.toml`):
  ```toml
  [profiles.goose]
  harness = "acp"        # "acp" | "claude-code" | "codex"
  command = "goose"
  args = ["acp"]
  model = "default"
  env = { GOOSE_MODE = "auto" }
  ```
- **Clear TUI indication & feature differences**: Whenever an external CLI harness is active, Entropy shows an `EXT · <HARNESS>` badge in the top bar, a persistent `⇄ External harness` banner strip, a welcome-card notice, and external-backend details in `/status`. Tools, context pruning/compaction, MCP/LSP servers, and sandboxing are owned by the external CLI; Entropy-native features such as `/tools` presets, `/minimal`, `/btw`, `/oracle`, `/review`, and idle cache warming are unavailable while an external harness is active (visual toggles like `/tools expand`, themes, diff/copy/vim, approvals, and git checkpoints continue to work).

Per-profile options also include `base_url`, `wire`, `api_key_env`, `context_window`, `reasoning_effort`, `first_step_effort`, `reasoning_summary`, `verbosity` (`"auto"` | `"low"` | `"medium"` | `"high"`), `cache_warming` (`"off"` | `"idle"`), `stream_idle_timeout_secs`, `temperature`, `top_p`, `minimal_context`, `[profiles.<name>.toolset]`, `[profiles.<name>.extra_body]`, `[profiles.<name>.sampling_by_effort.<level>]`, `[profiles.<name>.headers]`, and external CLI harness fields (`harness`, `command`, `args`, `env`).

#### Sampling per reasoning effort

Many local thinking models recommend different sampling settings with thinking on and off. `[profiles.<name>.sampling_by_effort.<level>]` overrides `temperature`, `top_p` and `extra_body` keys (such as `top_k` or `min_p`) whenever a request runs at that effort. The key is the request's effective effort: `first_step_effort` on the first request of a prompt, `reasoning_effort` (or `--think` / the TUI toggle) after that. Fields you leave out fall back to the profile's own `temperature` / `top_p` / `extra_body`, and levels without an entry use the base values unchanged. Valid keys are `auto`, `off`, `low`, `medium`, `high` and `xhigh`.

```toml
[profiles.local]
provider = "llama-server"
reasoning_effort = "high"
temperature = 0.7          # base / fallback

[profiles.local.sampling_by_effort.high]
temperature = 0.6
top_p = 0.95
extra_body = { top_k = 20, min_p = 0.0 }

[profiles.local.sampling_by_effort.off]
temperature = 0.7
top_p = 0.8
```

Sampling fields only change request parameters, never the prompt, so switching effort keeps the llama.cpp KV cache and cloud prompt caches warm. Provider guards still apply: for example, `temperature` and `top_p` are dropped while Anthropic extended thinking or OpenAI reasoning is active. Like the rest of a profile, this is withheld from a repository `.entropy/config.toml` until the workspace is trusted.

---

## Slow / CPU Local Models (Timeouts)

By default, Entropy waits **300 seconds** for response headers (prompt prefill) or between streamed SSE chunks. It automatically scales to **600s** for local `>= 250k` windows and DeepSeek/Gemini cloud thinking endpoints, and **900s** for local `>= 500k` windows.

If you run Ollama or `llama-server` on **CPU** (or heavy RAM offload) where prompt prefill or token generation can exceed 5 minutes, raise or disable the timeout:

- **In `~/.config/entropy/config.toml`** (top-level or inside a `[profiles.<name>]` block):

  ```toml
  # Wait up to 30 minutes per prefill / stream gap (or set 0 to disable the idle timeout)
  stream_idle_timeout_secs = 1800
  ```

- **Via CLI flag or environment variable** (overrides `config.toml` and profile settings):

  ```sh
  entropy --provider ollama --stream-idle-timeout 1800
  # Or disable the idle timeout completely:
  entropy --provider ollama --stream-idle-timeout 0
  # Or set once in your shell:
  export ENTROPY_STREAM_IDLE_TIMEOUT_SECS=1800
  ```

Setting `stream_idle_timeout_secs` also extends sub-agent final synthesis timeouts and one-shot helper calls (`/commit`, `/pr`, skill drafting). If you use sub-agents on CPU, you may also want to raise or disable the sub-agent wall-clock budget:

```toml
[subagent]
max_duration_secs = 0 # 0 disables wall-clock cutoff
```

You can inspect the active effective timeout at any time in `/status`.

---

## Spending Caps (`[budget]`)

Cap the estimated API spend of one Entropy session (useful for unattended `/goal`, `/persistent`, `[[automations]]`, headless `-p`, background threads, and sub-agents on cloud profiles):

```toml
[budget]
session_usd = 5.0        # 0 or unset = no cap
warn_at = [0.5, 0.8]     # one-time warnings at 50% and 80% (default)
```

- **What counts**: every priced cloud model request triggered by the session — main turns, sub-agents (including `/review`, `/oracle`, `/agent`), background threads, idle cache-warming pings, and external CLI harness turns (using the cost the harness reports; for subscription logins this is an API-equivalent estimate). Prices come from `[model_pricing]` when set, else the built-in API table. A "session" is one Entropy process (TUI launch, `-p` run, or RPC server; each ACP session has its own tracker).
- **What doesn't**: local/LAN endpoints are free and never count, so the cap never nags on local models. Cloud models without a known price (or responses without token usage) count as `$0`; `/budget status` reports them as `N calls unpriced` so the total isn't mistaken for the full spend. Compaction summaries (automatic, background, `/compact` and `/compact before`) are counted from an estimate, because those requests don't report token usage. Small one-shot helper calls (`/commit` drafting, `/rename` titles, Guardian reviews, `/btw`, background memory review) are not metered. Once the cap is reached, `/compact`, `/btw` and `/handoff` are refused too.
- **Warnings**: each `warn_at` threshold is announced once as a transcript notice, and the footer cost turns into `$spent/$cap` (amber after the first threshold, red at the cap).
- **At the cap**: the running turn finishes its in-flight request and tool batch, then stops before the next model request, using the same clean path as a user stop. `/goal`, `/persistent`, and queued follow-ups halt too, and sub-agents stop before their next request. New prompts are refused (and put back in the composer) until you raise or disable the cap. External harness turns can't be interrupted mid-turn, so the cap is checked between their turns.
- **Overrides**: `--max-cost <USD>` (env `ENTROPY_MAX_COST`; `0` disables) overrides the config for any mode, `max_cost_usd` on an `[[automations]]` entry sets a per-run cap for `--automation`, and `/budget <usd>|off|reset` changes the cap for the current TUI session only.
- **Workspace trust**: a repository `.entropy/config.toml` may *lower* your cap (or add one when you have none) without trust. Disabling it (`session_usd = 0`), raising it above your global cap, or setting `[model_pricing]` rates below the built-in API price requires `/trust`. Dropping a model's long-context tier, or moving its threshold up, counts as a lower rate.

### Long-context pricing

Some providers bill a whole request at a higher rate once its prompt passes a size threshold. Entropy prices each request on its own, so the cap, the footer cost and `/stats` count the higher rate only for requests that crossed the threshold, never for many small requests that add up. The built-in table includes tiers for OpenAI models (above 272k input tokens), Gemini 3.1 Pro (above 200k), Claude Haiku 5.5 (above 100k) and Grok 4.3, 4.5+ and 4.20 (above 200k). Auto-compaction stays just below a model's tier by default (see [Per-model compaction thresholds](#per-model-compaction-thresholds)).

For other models, or to correct a rate, add a tier to the model's custom pricing:

```toml
[model_pricing."my-gateway-model"]
input_per_mtok = 2.0
output_per_mtok = 12.0
cache_read_per_mtok = 0.20

[model_pricing."my-gateway-model".long_context]
above_tokens = 200000     # prompt size, cached tokens included
input_per_mtok = 4.0
output_per_mtok = 18.0
# cache_read_per_mtok / cache_write_per_mtok default to the base cache rates scaled by input
```

A custom `[model_pricing]` entry replaces the built-in rate completely, so include `long_context` if the model has a tier. Editing a rate from `/stats` keeps a tier you configured. Usage recorded before this release has no per-request breakdown, so `/stats` prices it at base rates.

---

## Permissions & OS Sandbox

```toml
approvals = "commands"      # commands | everything | never
sandbox = "workspace"       # off | workspace | workspace-net
sandbox_writable_paths = ["~/.cargo", "~/.npm"]

[permissions]
allow_commands = ["cargo test", "git status"]
deny_commands = ["rm -rf"]
hidden_paths = [".env", ".env.*", "secrets/"]
write_protected_paths = ["tests/", ".github/workflows/", "CODEOWNERS"]
default_allow_safe = true
default_deny_dangerous = true
```

- **macOS**: uses Seatbelt (`sandbox-exec`).
- **Linux**: uses Bubblewrap (`bwrap`) with automatic kernel **Landlock LSM** fallback (Linux `>= 5.13`; ABI v4+ / `6.7+` also restricts TCP networking).
- Sensitive credential directories (`~/.ssh`, `~/.aws`, `~/.gnupg`, etc.) are withheld from sandboxed shell writes/reads, and configured provider API keys are stripped from child shell environments and masked in output.
- The `write`, `edit` and `apply_patch` tools never change git metadata (anything under a `.git` folder, or a worktree's `.git` file). Repository config and hooks can run commands, and `git status`/`git diff` are allowed without asking, so those changes have to go through shell commands you approve. For the same reason, agent shell commands run with git's `safe.bareRepository=explicit`, so git won't pick up a look-alike repository the agent wrote as plain files. Pass `--git-dir` to work with a bare repository.

---

## Sub-Agents, Modes & Compaction

```toml
# Route sub-agents to a fast local model while main turns use a cloud profile
[subagent]
profile = "local"
max_steps = 12
max_tokens = 196608      # optional cumulative token budget (0 disables)
max_duration_secs = 180  # optional wall-clock seconds (0 disables)
max_depth = 1            # 1..=2 (2 allows depth-1 sub-agents to fan out read-only child sub-agents)

# Optional per-mode model pinning (Architect / Editor workflow)
[modes]
plan_profile = "claude"
build_profile = "local"

# Optional context compaction tuning (also per profile via `[profiles.<name>.compaction]`
# and per model via `[model_compaction."<model>"]`; see below)
[compaction]
auto_compact_at = "75%"  # explicit trigger threshold (overrides buffer when set)
buffer = "15%"           # headroom reserved before Stage 2 compaction
max_tokens = 367000      # explicit compaction ceiling; overrides built-in caps (0 = window default)
background = true        # async pre-compaction between Stage 1 and Stage 2

# Optional fast auxiliary model for AI Guardian approvals (`approvals_reviewer = "guardian"`),
# commit drafting, and background memory review
[classifier]
profile = "local"
reasoning_effort = "off"

# Optional advisor model for `/oracle <question>`
[oracle]
profile = "claude"
reasoning_effort = "high"

# Optional web search provider configuration (used with `--web-search`)
[web_search]
enabled = false          # set true to enable by default
provider = "duckduckgo"  # duckduckgo | searxng | firecrawl | kagi | brave | tavily | exa
```

### Per-model compaction thresholds

Some models get slower, less accurate or more expensive past a certain context size. `[model_compaction."<model>"]` takes the same keys as `[compaction]` and applies only to that model, whichever profile serves it:

```toml
[model_compaction."gemini-*-pro*"]
auto_compact_at = "180k"

[model_compaction."qwen3-coder-30b"]
max_tokens = 48000
```

- **Matching**: keys match the model name case-insensitively and may use `*` wildcards. An exact key beats a wildcard, and the more specific wildcard wins. A gateway prefix such as `openrouter/` is ignored on both sides.
- **Order**: `[compaction]`, then `[profiles.<name>.compaction]`, then `[model_compaction]`. Each layer only changes the keys it sets.
- **Long-context pricing**: when the model charges more for requests above a prompt size (see [Spending Caps](#spending-caps-budget)), Entropy compacts just below that size: 5% under it, at least 8k tokens. This applies even if `auto_compact_at` or `buffer` asks for later. To go past it on purpose, set `max_tokens` (an explicit ceiling, or `0` for the window default). Sub-agents stay below it too. `/status` shows when the price tier is lowering the trigger.
- **External CLI harnesses**: when you've set a threshold for the harness model, or it has a long-context price tier, Entropy passes it on at launch. Codex gets `-c model_auto_compact_token_limit=<tokens>` (Codex never compacts later than 90% of its window). Claude Code gets `CLAUDE_CODE_AUTO_COMPACT_WINDOW=<tokens>`, raised to its 100k minimum; Claude Code compacts a little before that size. A value already set in the profile's own `args` or `env` (or `--autocompact` for Claude Code) is left alone. ACP harnesses have no standard setting, so they keep their own behaviour. `/status` shows what was passed.
- **Workspace trust**: like `[compaction]`, a repository may only switch background compaction off. Other `[model_compaction]` keys in `.entropy/config.toml` need `/trust`.

Additional top-level options: `edit_mode` (`"replace"` | `"hashline"`), `ask_user` (`true`/`false`, defaults to `true` in interactive TUI/RPC sessions), `reasoning_summary` (`"auto"` | `"concise"` | `"detailed"` | `"none"`, alias `"off"`), `verbosity` (`"auto"` | `"low"` | `"medium"` | `"high"`), `[toolset]` & `[model_tools."<model>"]` (custom tool presets and enable/disable lists), `minimal_context` (`true`/`false`, also supported per `[profiles.<name>]`), `resource_meter` (`true`/`false`, defaults to `true` — appends a compact `[ctx: ...]` footer to the final tool result of each step with zero KV-cache impact), `max_bash_timeout_secs` (default `600`, clamped `1..=3600`), `idle_background_secs` (default `15`; `0` disables), `foreground_background_secs` (default `30`; `0` disables early promotion), `persistent_shell` (`true`/`false`), `auto_load_skills` (`true`/`false`, defaults to `false`), `git_checkpoints` (`true`/`false`, defaults to `false`), `worktree_setup_command` (trust-gated one-shot command run in freshly created `--worktree` checkouts) & `worktree_setup_timeout_secs` (default `120`), `done_check` (`"auto"` | `"off"` | shell command), `post_edit_check_timeout_secs` (default `15`), `web_fetch` (`true`/`false`), `[model_pricing."<model>"]` (optional custom/local per-1M token pricing for `/stats` and `[budget]`, with an optional `long_context` tier; see [Long-context pricing](#long-context-pricing)), `[model_compaction."<model>"]` (per-model compaction; see [Per-model compaction thresholds](#per-model-compaction-thresholds)), `show_thinking` (`true`/`false`), `expand_tools` (`true`/`false`), `transcript_verbosity` (`"grouped"` (default) | `"normal"` | `"verbose"`; how much tool activity the TUI transcript shows), `welcome_animation_loop` (`true`/`false`), `theme` (preset name or custom theme slug), `auto_update_check` (`true`/`false`), `image_auto_resize` (`true`/`false`, defaults to `true`), `image_max_dimension` (max long-edge pixels, defaults to `2048`; set `0` or `image_auto_resize = false` to disable), `macos_option_shortcuts` (`true`/`false`), `[keybindings]` (user config only; see [Keybindings](#keybindings)), and `max_conversation_width` (columns; defaults to `120`, set `0` for unbounded full width).

---

## MCP Servers, LSP, Custom Tools & Hooks

```toml
# Stdio or Streamable HTTP MCP servers (started in parallel; lazy discovery >5 tools)
[mcp.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]

[mcp.remote_docs]
url = "https://mcp.example.com/mcp"
bearer_token_env = "DOCS_MCP_TOKEN"

# Optional stdio LSP servers (or set `post_edit_check = "lsp"` to auto-detect)
[lsp.rust]
command = "rust-analyzer"
extensions = ["rs"]

# User-defined shell tools
[[tools]]
name = "check"
description = "Run cargo check on the workspace"
command = "cargo check --workspace"

# Lifecycle hooks: session-start | user-prompt | pre-tool | post-edit | post-tool | pre-compact |
#                  stop | post-turn | needs-input | interrupt | subagent-stop
[[hooks]]
event = "post-edit"
command = "cargo fmt --check"
```

### Lifecycle hooks

Hooks run through the workspace command runner (so `--sandbox` applies), add zero prompt tokens, and are trust-gated like every other `[[hooks]]` entry in a repository `.entropy/config.toml`. Each hook gets `ENTROPY_HOOK_EVENT`, `ENTROPY_TOOL_NAME`, `ENTROPY_TOOL_PATH`, `ENTROPY_TOOL_ARGS` and `ENTROPY_HOOK_REASON` in its environment, and the `{{tool}}`, `{{path}}`, `{{args}}` (alias `{{prompt}}`) and `{{reason}}` placeholders are safely shell-quoted. `tools = [...]` narrows a hook to specific tools, and `timeout_secs` defaults to 15 (max 120).

| Event | When | Effect |
| :--- | :--- | :--- |
| `session-start` | First turn of a fresh session | Failures / stdout shown as notices |
| `user-prompt` | Before a prompt reaches the model (`{{prompt}}`) | Non-zero exit blocks the turn; stdout is added as context |
| `pre-tool` | Before a tool runs | Non-zero exit, error or timeout **blocks** the call (fail-closed) |
| `post-edit` | After an `edit`/`write` batch | Non-zero exit appends a diagnostic tail |
| `post-tool` | After a tool runs | Non-zero exit appends a diagnostic tail; with `rewrite = true`, replaces the result (see below) |
| `pre-compact` | Before Stage 2 compaction | Stdout becomes extra compaction guidance |
| `stop` | Before a turn ends with no tool calls | Non-zero exit sends the agent back to work (bounded retries) |
| `post-turn` | When a turn completes | Failures shown as notices |
| `needs-input` | The agent is blocked on you: a tool approval or an `ask_user` question | Detached notification |
| `interrupt` | You stopped a running turn | Detached notification |
| `subagent-stop` | A sub-agent (foreground or background) finished | Detached notification |

The last three are **fire-and-forget**: they run on a background task, never delay the prompt or turn, ignore exit codes, and are bounded only by `timeout_secs`. They fire from the engine, so they work the same in the TUI, `--rpc` and `--acp`.

- `needs-input`: `{{reason}}` is `approval` or `question`, `ENTROPY_TOOL_NAME` is the tool waiting for approval (or `ask_user`), and `ENTROPY_TOOL_ARGS` is JSON such as `{"chat":"…","reason":"approval","tool":"bash","call_id":"…","arguments":"{\"command\":\"…\"}"}` (arguments clipped to 4 KiB) or `{"chat":"…","reason":"question","tool":"ask_user","questions":["…"]}`. A `tools` filter matches the tool name.
- `interrupt`: `{{reason}}` is `user` and `ENTROPY_TOOL_ARGS` is `{"chat":"…","reason":"user"}`.
- `subagent-stop`: `{{reason}}` is the outcome (`completed`, `error` or `cancelled`), and `ENTROPY_TOOL_ARGS` is `{"id","role","mode","outcome","background","summary"}` with the summary clipped to 2 KiB. A `tools` filter matches the sub-agent **role** (for example `["Explore"]`).

```toml
# Desktop notification whenever Entropy is waiting for you
[[hooks]]
event = "needs-input"
command = "notify-send 'Entropy needs input' \"$ENTROPY_HOOK_REASON: $ENTROPY_TOOL_NAME\""

[[hooks]]
event = "subagent-stop"
command = "notify-send 'Sub-agent finished' {{reason}}"
```

#### Rewriting or redacting tool output (`post-tool` + `rewrite = true`)

A `post-tool` hook with `rewrite = true` gets the tool result on **stdin**, and when it exits 0 its output **replaces** the result the model sees and the session stores. Use it to redact secrets or trim noisy output:

```toml
[[hooks]]
event = "post-tool"
tools = ["bash", "read"]
command = "sed -E 's/(api[_-]?key|token)=[^ ]+/\\1=[REDACTED]/gI'"
rewrite = true
on_failure = "block"   # "keep" (default) | "block"
```

- Input is the model-visible text of the result (an attached image is kept unchanged; a richer TUI-only display is dropped so the TUI shows the rewritten text). Input over 256 KiB is cut off and `ENTROPY_TOOL_OUTPUT_TRUNCATED=1` is set, so only the hook's output ever reaches the model. Output over 128 KiB is clipped, trailing newlines are trimmed, and empty output becomes `(no output)`.
- stdout and stderr are both captured, so send diagnostics to `/dev/null` or a log file rather than stderr.
- Several rewrite hooks run in config order, each reading the previous hook's output. Plain `post-tool` hooks still run and append their diagnostics.
- **On failure** (non-zero exit, error or timeout):
  - `on_failure = "keep"` (default, fail-open): the original result is kept and a diagnostic tail is appended.
  - `on_failure = "block"` (fail-closed, recommended for redaction): the result is replaced with `[withheld: post-tool rewrite hook failed (…)]`, no hook output tail is added (it could echo the unredacted text), and later rewrite hooks are skipped.
- Rewrite hooks still run when a turn is stopped right after a tool finishes, and a stop while a `block` hook is pending withholds the result rather than keeping the raw output.
- They also apply to tool calls made by sub-agents the model spawns, and a hook scoped to `read`, `grep`, `glob`, `outline` or `git_read` also covers the `batch` tool, which can chain those operations.
- Live streaming output in the TUI (for example a running `bash` command) is shown before the hook runs. Only the final result is rewritten.
- Rewrite hooks need the local or OS-sandboxed command runner. They fail (and follow `on_failure`) on runners that can't pass stdin.

Remote Streamable HTTP MCP servers also support OAuth 2.0 (`client_credentials` and interactive PKCE + RFC 7591 Dynamic Client Registration via `entropy --mcp-auth <server>` or `/mcp auth <server>`).

---

## Terminal Attention Signals

The interactive TUI tells your terminal what it is doing so you can leave it in a background tab or window. Headless, RPC, and ACP modes never emit these. All of them are safe to set in an untrusted project `.entropy/config.toml`.

```toml
[terminal]
notifications = "auto"   # "auto" | "osc9" | "osc777" | "bell" | "off"
title = true             # window/tab title with status + project (default false in accessible mode)
progress = true          # OSC 9;4 tab/taskbar progress (default false in accessible mode)
program_status = true    # OSC 7501 program status reports
```

- **Notifications** fire when a turn finishes or fails, or a tool approval / `ask_user` question becomes pending, **only while the terminal is unfocused** (this needs focus reporting, which most modern terminals support). Parked background threads notify too, and several events at once are combined into one notification. The text is short, stripped of control characters, and includes the project and thread name. `auto` uses `OSC 9` on iTerm2, WezTerm, Ghostty, and kitty, `OSC 777` on foot and rxvt, and the terminal bell (`BEL`) everywhere else.
- **Title** shows `● entropy — <project>` while working, `? …` while waiting on you, `✓ …` / `✗ …` after a turn finishes or fails until you focus the terminal or press a key, and `entropy — <project>` when idle. Entropy saves the previous title on the terminal's title stack and restores it on exit.
- **Progress** shows `OSC 9;4` indeterminate progress during a turn, "paused" while waiting on you, and "error" after a failed turn. It is cleared when idle, while `$EDITOR` is open, and on exit or panic. It is skipped by default on iTerm2 older than 3.6, which shows `OSC 9;4` as notification popups.
- **Program status** sends `OSC 7501` reports (`working`, `blocked` with `kind=permission|question`, `done`, `error`, `idle`, and `clear` on exit) for terminals that implement the proposed protocol. It is skipped inside tmux, which drops it.
- **tmux**: notifications and progress are wrapped in tmux passthrough, which needs `set -g allow-passthrough on`. The bell and title use tmux's own handling.

---

## Keybindings

Remap TUI shortcuts with a `[keybindings]` table in the **user** config (`~/.config/entropy/config.toml`). Keys are action ids, and values are a chord string or a list of chord strings that replaces the action's defaults. `[]` or `"none"` unbinds the action.

```toml
[keybindings]
open_commands_view = ["ctrl+shift+b", "f6"]  # instead of Ctrl+B (tmux prefix)
open_subagents = "alt+a"                     # instead of Ctrl+A (GNU screen prefix)
send_now = ["ctrl+enter", "f12"]
toggle_sidebar = []                          # unbind
```

- Chords join modifiers `ctrl`, `alt` (`opt` / `option` / `meta`), `shift`, and `super` (`cmd`) with `+` to a key: a letter, digit, or symbol, `enter`, `tab`, `esc`, `space`, `backspace`, `delete`, `insert`, `up` / `down` / `left` / `right`, `home` / `end`, `pageup` / `pagedown`, or `f1`–`f24`.
- If an entry is invalid (unknown id, malformed chord, wrong value type, or a reserved `enter` / `esc` / `ctrl+c` chord), that action keeps its defaults and you get a config warning. Chord conflicts and chords that shadow built-in editing keys also produce warnings. Warnings show at startup, on reload, in `/doctor`, in `/keys`, and as a count on the `/status` **Keybindings** row.
- `[keybindings]` is **user-level only**. A project `.entropy/config.toml` can't set it, even when the workspace is trusted; Entropy ignores the table and shows a warning.
- Changes apply as soon as you save from `/config edit` or `[e]` in `/status`.

See [Remapping Keys](tui-and-workflows.md#remapping-keys) for the full list of action ids, their defaults, context rules, and the keys that stay built in.

---

## CLI Flags & Environment Variables

| Flag | Env Var | Description |
| :--- | :--- | :--- |
| `[DIR]` | — | Optional workspace directory path (defaults to current working directory). |
| `--profile <NAME>` | `ENTROPY_PROFILE` | Named profile from `[profiles.<name>]`. |
| `--provider <ID>` | `ENTROPY_PROVIDER` | Built-in provider preset (`ollama`, `llama-server`, `anthropic`, etc.). |
| `--url <URL>` | `ENTROPY_BASE_URL` | API base URL (overrides profile/provider URL). |
| `--wire <PROTO>` | `ENTROPY_WIRE` | Wire protocol override (`openai-completions`, `openai-responses`, `anthropic-messages`, `google-genai`). |
| `--api-key <KEY>` | `ENTROPY_API_KEY` | Explicit API key. |
| `--api-key-env <VAR>` | `ENTROPY_API_KEY_ENV` | Environment variable name holding the API key. |
| `--header <K:V>` | — | Custom HTTP header for model requests (repeatable). |
| `--save-profile <NAME>` | — | Save the `--url`/`--provider`/`--wire`/`--model`/`--api-key-env`/`--header` flags as `[profiles.<NAME>]` in global `config.toml` and exit. |
| `--list-profiles` | — | List configured endpoint profiles (`--output jsonl` supported) and exit. |
| `--remove-profile <NAME>` | — | Remove `[profiles.<NAME>]` from global `config.toml` and exit. |
| `-m, --model <ID>` | `ENTROPY_MODEL` | Model ID (auto-selected from `/v1/models` when omitted). |
| `--context <TOKENS>` | `ENTROPY_CONTEXT_WINDOW` | Context window override. |
| `--think <LEVEL>` | `ENTROPY_THINK` | Reasoning budget: `auto`, `off`, `low`, `medium`, `high`, `xhigh`. |
| `--reasoning-summary <MODE>` | `ENTROPY_REASONING_SUMMARY` | Reasoning summary detail: `auto`, `concise`, `detailed`, `none` (alias `off`). |
| `--verbosity <LEVEL>` | `ENTROPY_VERBOSITY` | Output & OpenAI Responses `text.verbosity` level: `auto`, `low`, `medium`, `high`. |
| `--tool-preset <PRESET>` | — | Toolset preset override: `default`, `lean`, `minimal`, `read-only`, `chat-only`, `all-tools`. |
| `--tools <SPEC>` | — | Comma-separated tool overrides (e.g. `+web_search,-ask_user`). |
| `--stream-idle-timeout <SECS>` | `ENTROPY_STREAM_IDLE_TIMEOUT_SECS` | Idle timeout waiting for headers/SSE chunks (`0` disables; default `300`). |
| `--approvals <POLICY>` | — | `commands`, `everything`, or `never`. |
| `--approvals-reviewer <REV>` | — | `user` (default) or `guardian` (AI safety reviewer failing closed to user). |
| `--persistent` | — | Lightweight single-turn Persistent mode (nudges build/test verification after edits). |
| `--list-automations` / `--automation <NAME>` | — | Validate/list or execute declarative `[[automations]]` routines headlessly. |
| `--mcp-broker` | — | Run the cross-process shared local MCP broker daemon (`0600` Unix socket; clients must present the secret in `~/.config/entropy/mcp-broker.token`, which sandboxed commands cannot read). |
| `--accessible` | `ENTROPY_ACCESSIBLE` | Screen-reader / accessible TUI mode (plain borders, no animations/spinners). |
| `--ssh <TARGET>` | — | Run shell & file operations on a remote host (`[user@]host[:port]:/remote/path`). |
| `--sandbox [MODE]` | — | `workspace` (default when passed), `workspace-net`, or `off`. |
| `--plan` | — | Start in read-only Plan mode. |
| `--minimal` | — | Bash-only minimal context mode. |
| `--edit-mode <MODE>` | — | `replace` (default) or `hashline` (content-hashed line anchors). |
| `--persistent-shell` | — | Persist `cwd` and exported env vars across `bash` calls. |
| `-w, --worktree[=NAME]` | — | Launch or re-attach in an isolated git worktree session. |
| `--web-fetch` / `--web-search` | — | Enable opt-in web tools (auto-disabled under offline `--sandbox workspace`). |
| `--check <CMD>` | — | Post-edit checker command (or `lsp` / `auto`). |
| `--image <PATH>` | — | Attach an image file to the initial prompt (repeatable). |
| `--image-max-dimension <PX>` | — | Max long-edge pixel cap for automatic image downscaling (default `2048`; `0` disables). |
| `--no-image-resize` | — | Disable automatic image downscaling and send original full-resolution images unchanged. |
| `--trust-workspace` | — | Trust the current workspace's `.entropy/config.toml` for this run. |
| `--mcp-auth <SERVER>` | — | Run interactive OAuth 2.0 PKCE login for a remote HTTP MCP server. |
| `--policy-check <CMD>` | — | Evaluate a shell command against approval rules and exit. |
| `--doctor` | — | Run the deterministic workspace prompt, memory, and safety audit and exit. |
| `--auto-load-skills` | — | Automatically include discovered `SKILL.md` skills in the system prompt index. |
| `--no-edits` / `--no-bash` / `--no-subagents` | — | Disable specific capability groups for the session. |
| `--chats-dir <PATH>` | — | Override session history storage directory. |
| `-c, --continue` / `--session <ID>` | — | Resume the latest or a specific session. |
| `-p, --prompt <TEXT>` | — | Run non-interactively (`--output text\|jsonl`, `--max-steps`). |
| `--max-cost <USD>` | `ENTROPY_MAX_COST` | Session spending cap for priced cloud usage (overrides `[budget] session_usd`; `0` disables). Headless runs stopped by the cap exit with code `3`. |
| `--rpc` / `--acp` | — | Run in bidirectional JSON-lines RPC or ACP v1 stdio mode. |
| `--inline` | — | Use inline viewport (preserves native terminal scrollback). |
| `--check-update` / `--update[=TAG]` / `--force-update` | — | Check for or install SHA-256 verified GitHub Releases. |
| — | `ENTROPY_NO_UPDATE_CHECK` | Disable automatic 12-hour startup update checks. |
| — | `ENTROPY_THEME` | Override TUI theme (`dark`, `tokyo`, `catppuccin`, `gruvbox`, `synthwave`, `nord`, `rose-pine`, `light`, `ansi`, `mono`). |
| — | `NO_COLOR` | Disable ANSI colors in the TUI. |
| — | `ENTROPY_DUMP_WIRE_ERRORS` | Opt-in redacted wire error diagnostic dumps. |
