# amo-agent-gr

**Autonomous multi-character virtual companion agent for Android Termux.**

`amo-agent-gr` is a real agent platform, not a chat wrapper: independent companion
characters with isolated long-term memory, adaptive personalities, a plan → act →
observe agent loop, web research, a permissioned plugin system, scheduled daily
routines, ntfy/Telegram notifications and an OpenCode-inspired terminal UI.

It runs in plain Termux (no root, no Docker, no desktop GUI, no mandatory server)
and also on any Linux/macOS terminal with Python 3.12+.

> Characters are fictional AI companions. "Emotional states" are conversational
> style states, not consciousness or real feelings.

---

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Data locations](#data-locations)
- [LLM providers](#llm-providers)
- [Model parameters](#model-parameters)
- [Characters and conversations](#characters-and-conversations)
- [Personality engine](#personality-engine)
- [Long-term memory](#long-term-memory)
- [Autonomous agent tasks](#autonomous-agent-tasks)
- [Web search and browsing](#web-search-and-browsing)
- [Plugins](#plugins)
- [Notifications](#notifications)
- [Scheduler and daily routines](#scheduler-and-daily-routines)
- [Security and permissions](#security-and-permissions)
- [Terminal UI](#terminal-ui)
- [CLI reference](#cli-reference)
- [Multilingual text](#multilingual-text)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)

---

## Installation

### Termux (Android)

```bash
pkg update && pkg upgrade
pkg install python git clang rust libffi openssl
git clone https://github.com/OMIDPYTHON3/amo-agent-gr.git
cd amo-agent-gr
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
cp .env.example .env      # optional: fill in keys later
amo-agent-gr config init
```

Or use the installer, which performs dependency checks and the same steps:

```bash
git clone https://github.com/OMIDPYTHON3/amo-agent-gr.git
cd amo-agent-gr
bash scripts/install-termux.sh
```

`rust`/`clang` are only needed when a Termux wheel is missing and
`pydantic-core` has to compile. The installer checks for them.

### Linux / macOS

```bash
git clone https://github.com/OMIDPYTHON3/amo-agent-gr.git
cd amo-agent-gr
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
amo-agent-gr config init
```

Optional Playwright browser backend (not required, often unavailable on Termux):

```bash
pip install -e '.[browser]'
playwright install chromium
```

Run without installing the console script:

```bash
python main.py          # TUI
python main.py --help   # CLI
```

---

## Quick start

```bash
# 1. Add an LLM provider (key referenced from the environment, never committed)
amo-agent-gr provider add \
  --name openai --type openai --model gpt-4o-mini \
  --api-key env:OPENAI_API_KEY --activate

# 2. Verify connectivity
export OPENAI_API_KEY=sk-...
amo-agent-gr provider test openai

# 3. Open the TUI
amo-agent-gr

# or chat in the terminal
amo-agent-gr chat
```

Ollama requires no key:

```bash
amo-agent-gr provider add --name ollama --type ollama \
  --base-url http://127.0.0.1:11434/v1 --model llama3.1 --activate
amo-agent-gr provider test ollama
```

---

## Data locations

Source code and private runtime data are deliberately separate.

| What | Default path | Override |
|---|---|---|
| Config | `~/.config/amo-agent-gr/config.json` | `AMO_CONFIG`, `AMO_CONFIG_DIR` |
| Database (characters, memories, tasks) | `~/.local/share/amo-agent-gr/amo.db` | `AMO_DATA_DIR` |
| Logs | `~/.local/share/amo-agent-gr/logs/amo.log` | `AMO_DATA_DIR` |
| Audit log | `~/.local/share/amo-agent-gr/audit.jsonl` | `AMO_DATA_DIR` |
| User plugins | `~/.local/share/amo-agent-gr/plugins/` | `AMO_DATA_DIR` |
| Exports | `~/.local/share/amo-agent-gr/exports/` | `AMO_DATA_DIR` |

Show the effective paths:

```bash
amo-agent-gr config paths
```

Configuration and audit files are written with owner-only permissions (0600).
The database is excluded from Git; never commit it.

---

## LLM providers

Seven provider types are supported, switchable at runtime without restarting:

| Type | Default endpoint | Notes |
|---|---|---|
| `openai` | `https://api.openai.com/v1` | Chat Completions |
| `anthropic` | `https://api.anthropic.com` | Messages API (tools, streaming) |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta` | `generateContent` |
| `openrouter` | `https://openrouter.ai/api/v1` | OpenAI-compatible |
| `ollama` | `http://127.0.0.1:11434/v1` | Local, usually no key |
| `openai_compatible` | user `base_url` | Any OpenAI-style server |
| `custom` | user `base_url` | Arbitrary JSON API with mapping |

Add / inspect / switch / test / discover models:

```bash
amo-agent-gr provider add --name claude --type anthropic --model claude-3-5-haiku-latest \
  --api-key env:ANTHROPIC_API_KEY --activate
amo-agent-gr provider list
amo-agent-gr provider use claude
amo-agent-gr provider test claude
amo-agent-gr provider models claude
amo-agent-gr provider show claude          # secrets masked
```

Multiple profiles can coexist. `provider use` or the TUI (`Ctrl+P`) switches
without restarting the process.

### Custom HTTP APIs

The `custom` type builds a request from a JSON template and reads the response
with dotted paths:

```bash
amo-agent-gr provider add \
  --name my-api --type custom \
  --base-url https://api.example.com \
  --api-path /v1/generate \
  --http-method POST \
  --model my-model \
  --api-key env:MY_API_KEY \
  --request-template-json '{"input":"{{messages}}","model":"{{model}}","settings":"{{params}}"}' \
  --response-mapping-json '{"content":"output.text","total_tokens":"meta.tokens"}' \
  --activate
```

Template placeholders: `{{messages}}`, `{{model}}`, `{{params}}`, `{{tools}}`,
`{{stream}}`. If `{{params}}` is not used, parameters are merged at the top level.

Response mapping keys (all optional): `content`, `tool_calls`, `prompt_tokens`,
`completion_tokens`, `total_tokens`, `models`, `stream_content`.

Other custom fields: `headers`, `auth` (`bearer`/`header`/`query`/`basic`/`none`),
`message_format` (`openai`/`anthropic`/`plain`), `models_path`, `timeout`,
`request_extra`, `supported_params`.

### Secrets

Provider keys can be:

- literal values in `config.json` (file is 0600; discouraged), or
- environment references: `env:OPENAI_API_KEY` or `${OPENAI_API_KEY}` (recommended).

`.env` in the current directory is loaded without overriding real environment
variables. `.env` is gitignored; only `.env.example` is committed.

---

## Model parameters

Every parameter is optional and validated:

| Parameter | Range / notes |
|---|---|
| `temperature` | 0–2 |
| `top_p` | 0–1 |
| `top_k` | ≥ 1 |
| `max_tokens` | ≥ 1 |
| `max_completion_tokens` | ≥ 1 |
| `frequency_penalty` | −2–2 |
| `presence_penalty` | −2–2 |
| `repetition_penalty` | 0–3 |
| `seed` | integer |
| `stop` | string or list of strings |
| `min_p` | 0–1 |
| `typical_p` | 0–1 |
| `reasoning_effort` | provider-specific string |
| `response_format` | JSON object, e.g. `{"type":"json_object"}` |
| anything else | passed through as a custom parameter |

Parameters are merged in this order (later wins):

1. Preset attached to the provider
2. `provider.params`
3. `provider.model_params[model]`
4. `character.params_override`

```bash
# Reusable presets
amo-agent-gr provider preset set creative --params-json '{"temperature":0.9,"top_p":0.95}'
amo-agent-gr provider preset apply openai creative
amo-agent-gr provider preset list

# Per-provider or per-model settings
amo-agent-gr provider params openai --set-json '{"max_tokens":1200}'
amo-agent-gr provider params openai --model gpt-4o-mini --set-json '{"top_p":0.8}'

# Effective configuration (preset + provider + model + character)
amo-agent-gr provider params openai --model gpt-4o-mini

# Per-character override
amo-agent-gr character edit Ava --params-json '{"temperature":0.5}'
```

Capabilities are declared per provider type and can be overridden with
`supported_params` (`["*"]` means pass everything). Parameters a backend does not
support are **omitted with an explicit warning** in the result/logs, never
silently sent or silently dropped.

---

## Characters and conversations

Each character is fully independent: its own personality, memory, tasks,
routines, notification preferences, provider/model overrides and conversations.
Memories never cross between characters.

```bash
amo-agent-gr character list
amo-agent-gr character create --name Mina --age 29 --interests "poetry, hiking" --activate
amo-agent-gr character show Mina
amo-agent-gr character select Mina
amo-agent-gr character duplicate Mina --name "Mina alt"
amo-agent-gr character export Mina --output mina.json
amo-agent-gr character import mina.json --activate
amo-agent-gr character delete "Mina alt" --yes
```

The first launch creates a default character (`Ava`) so the app is usable
immediately. Characters must be adults (age 22+).

Daily routine entries are managed with:

```bash
amo-agent-gr character routine list Ava
amo-agent-gr character routine add Ava --name "Morning hello" --activity morning_greeting --time 09:00
amo-agent-gr character routine add Ava --name "Research" --activity research_interest --time 14:00 --days tue,thu
amo-agent-gr character routine remove Ava ROUTINE_ID
```

Conversations:

- TUI: sidebar → **Conversations** to browse/open/archive/delete; `Ctrl+N` starts a new one.
- CLI: `amo-agent-gr chat` (persistent history; `/new`, `/character NAME`, `/exit`).

---

## Personality engine

Ten traits, all 0–1: `warmth`, `humor`, `curiosity`, `confidence`, `initiative`,
`sociability`, `affection`, `independence`, `playfulness`,
`communication_frequency`.

Adaptation is experience-based but deliberately restrained:

- small updates from conversation signals (positivity, humor, curiosity, explicit
  preferences such as "please be warmer"),
- at most **0.25 deviation** from the character's baseline, so the core identity
  stays consistent,
- every change is versioned in the database,
- can be disabled, manually edited or reset at any time.

```bash
amo-agent-gr character edit Ava --trait humor=0.8
amo-agent-gr character edit Ava --no-auto-adapt
amo-agent-gr character edit Ava --reset-personality
amo-agent-gr character history Ava
```

In the TUI, the character editor exposes traits as JSON, auto-adaptation, behavior
settings and routines.

---

## Long-term memory

Persistent SQLite memory, isolated per character, with optional FTS5 search:

Categories: `conversation`, `user`, `character`, `episodic`, `shared`,
`relationship`, `interest`, `event`, `preference`, `task`.

Features:

- automatic extraction from user messages,
- conversation summarisation,
- FTS5 keyword retrieval with fallback to `LIKE` when FTS5 is unavailable,
- relevance ranking combining lexical match, FTS rank, importance, recency,
  access frequency and optional embeddings,
- exact and near-duplicate merging,
- importance scoring,
- optional embeddings (`MemoryStore(..., embedding_provider=...)`; a
  dependency-free hashed embedding is included),
- editing, deletion, export and import.

```bash
amo-agent-gr memory list --category preference
amo-agent-gr memory search "dark roast coffee"
amo-agent-gr memory add "Prefers concise replies" --category preference --importance 0.8
amo-agent-gr memory edit MEMORY_ID --content "Prefers very concise replies" --importance 0.9
amo-agent-gr memory delete MEMORY_ID
amo-agent-gr memory stats
amo-agent-gr memory export --output memories.json
amo-agent-gr memory import memories.json
```

TUI: `Ctrl+M` or `F3` (see the shortcut note).

---

## Autonomous agent tasks

The runtime implements a real loop: retrieve memory → plan → choose tools →
execute → observe → evaluate → persist → continue or finish.

```bash
amo-agent-gr task run "Research two interesting facts about Saturn and save them to memory" \
  --max-iterations 8 --token-budget 20000
amo-agent-gr task list
amo-agent-gr task show TASK_ID
amo-agent-gr task pause TASK_ID
amo-agent-gr task resume TASK_ID
amo-agent-gr task cancel TASK_ID
amo-agent-gr task recover --run
```

Safety limits:

- maximum iterations per task,
- token budget per task,
- daily token budget for scheduled work,
- provider timeouts and retries,
- repeated identical tool-call detection,
- tool permission checks, timeouts and output truncation,
- pause / resume / cancel with persisted state.

Tasks interrupted by a crash or shutdown are marked **paused** on the next start
and can be inspected or resumed; nothing is silently lost.

---

## Web search and browsing

Search providers:

- **Brave Search** (`search.provider = "brave"`, key from config or `BRAVE_SEARCH_API_KEY`)
- **Tavily** (`"tavily"`, key from config or `TAVILY_API_KEY`)
- **Custom JSON search API** (`"custom"`, configured via `search.custom`)

Example `config.json` search section:

```json
{
  "search": {
    "provider": "brave",
    "api_key": "env:BRAVE_SEARCH_API_KEY",
    "max_results": 5,
    "timeout": 20
  }
}
```

The web reader fetches public pages over HTTPX, extracts readable text and links
with BeautifulSoup, tracks sources and stores research history. It:

- accepts only public `http(s)` URLs,
- resolves DNS and blocks private/loopback/link-local addresses (SSRF protection),
- re-validates every redirect,
- enforces size and content-type limits,
- never bypasses authentication, CAPTCHA or access restrictions.

Optional Playwright automation is available through the `browser` tool when
installed. On Termux, Chromium binaries often do not work; the app reports this
clearly and the HTTP reader remains the fallback.

---

## Plugins

Plugins are Python modules discovered from `plugins.paths` plus the user plugin
directory. A module exposes a `PLUGIN` instance or a `Plugin` subclass.

```python
from amo_agent.plugins.api import Plugin, PluginMetadata
from amo_agent.tools.base import FunctionTool, ToolResult

async def word_count(arguments, context):
    words = str(arguments.get("text", "")).split()
    return ToolResult.success(f"{len(words)} words")

class WordStats(Plugin):
    metadata = PluginMetadata(
        name="word-stats", version="1.0.0",
        description="Count words", permissions=["local"],
    )
    def tools(self):
        return [FunctionTool(
            "word_count", "Count words",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            word_count, permission="local",
        )]
```

A complete example lives in `examples/plugins/word_stats.py`. Install it:

```bash
cp examples/plugins/word_stats.py ~/.local/share/amo-agent-gr/plugins/
amo-agent-gr plugin list
amo-agent-gr plugin enable word-stats
```

Plugin guarantees:

- metadata, versioning, input schemas, output validation, async execution,
  timeouts, enable/disable, configuration and logging,
- a tool may only use a permission the plugin declares,
- every call still goes through the permission manager,
- no implicit filesystem, shell or code-execution access.

Plugins are trusted Python code running in-process. Only install plugins you
trust; permissions limit what their *tools* may do through the agent, not what
import-time Python can do. Add untrusted plugin isolation at the process level if
that matters for your threat model.

---

## Notifications

Two channels: **ntfy** and **Telegram**.

```bash
amo-agent-gr notify test
```

Configure in `config.json` (env references recommended):

```json
{
  "notifications": {
    "ntfy": {
      "enabled": true,
      "server_url": "https://ntfy.sh",
      "topic": "my-private-topic",
      "token": "env:NTFY_TOKEN",
      "priority": "default"
    },
    "telegram": {
      "enabled": false,
      "bot_token": "env:TELEGRAM_BOT_TOKEN",
      "chat_id": "env:TELEGRAM_CHAT_ID"
    },
    "quiet_hours": {"enabled": true, "start": "22:00", "end": "08:00"},
    "events": ["task_completed", "research", "scheduled_conversation", "error", "daily_summary", "character_activity"]
  }
}
```

Per-character preferences (events, quiet hours, preview) live in the character
profile. Credentials are redacted from messages, logs and the audit trail; private
memory is not included in notifications by default.

---

## Scheduler and daily routines

Routines are defined per character and mirrored into persistent scheduled jobs.
The scheduler runs while the app is open (no background daemon is required or
installed).

Activities: `morning_greeting`, `check_in`, `evening_conversation`,
`research_interest`, `review_memories`, `prepare_topics`, `daily_summary`,
`custom`.

```bash
amo-agent-gr scheduler status
amo-agent-gr scheduler sync
amo-agent-gr scheduler list
amo-agent-gr scheduler add --character Ava --name "Night check" --activity check_in --cron "0 22 * * *"
amo-agent-gr scheduler enable JOB_ID
amo-agent-gr scheduler disable JOB_ID
amo-agent-gr scheduler run JOB_ID
```

Behavior:

- five-field cron schedules and per-job timezones,
- quiet hours (global defaults plus character preferences),
- concurrency limit (`scheduler.max_concurrent_tasks`),
- daily API budget shared with agent tasks (`scheduler.daily_api_budget`; `0` = unlimited),
- missed runs within `missed_task_grace_minutes` execute once after restart,
- next/last run timestamps persist in SQLite.

---

## Security and permissions

Restricted by default:

| Permission | Default | Used by |
|---|---|---|
| `local` | allow | clock, calculator |
| `web.search` | allow | web search tool |
| `web.read` | allow | web reader |
| `browser` | allow | optional Playwright |
| `memory.read` | allow | memory search |
| `memory.write` | ask | memory write tool |
| `notification` | ask | notify tool |
| `scheduler` | ask | scheduler tool |
| `filesystem` | deny | plugins only if enabled |
| `shell` | deny | never provided built-in |
| `code.exec` | deny | never provided built-in |
| `external.messaging` | deny | reserved for plugins |

`ask` prompts in the TUI/CLI; with no approver it is treated as deny.
Also enforced: tool allowlist, per-tool timeout, output truncation, secret
redaction and an append-only JSONL audit log (`audit.jsonl`, 0600).

Change policy in the TUI settings screen or directly in `config.json`:

```json
{"security": {"permissions": {"memory.write": "allow", "shell": "deny"}}}
```

---

## Terminal UI

OpenCode-inspired dark layout:

- left sidebar: characters, conversations, tasks, scheduler, memory, providers, plugins
- center: chat history, streaming responses, multiline input
- right: live agent activity (objective, step, tool, tokens, duration, recent events)
- footer: active bindings

| Shortcut | Action |
|---|---|
| `Ctrl+C` | graceful shutdown (takes precedence over copy) |
| `Ctrl+Enter` / `F5` | send message |
| `Ctrl+P` | providers / models / parameters |
| `Ctrl+N` | new conversation |
| `Ctrl+T` | tasks |
| `Ctrl+S` | settings |
| `Ctrl+M` | memory (when the input is not focused; `F3` always works) |
| `Ctrl+L` | clear the chat view |
| `Ctrl+K` | characters (when the input is not focused; `F2` always works) |
| `Ctrl+R` | show/hide the activity panel |
| `F2` / `F3` / `F4` | characters / memory / tasks |
| `F5` | send message (reliable alternative to Ctrl+Enter) |
| `Escape` | close a dialog |
| `Enter` | newline in the message box |

Known terminal conflicts: `Ctrl+M` is the same byte as Enter, and TextArea uses
`Ctrl+K` to delete a line. The `F2`/`F3` alternatives are always available; these
conflicts cannot be fully removed by any terminal app. `Ctrl+C` quits the app
rather than copying text; use your terminal's selection for copy.

On narrow terminals the activity panel starts hidden; toggle it with `Ctrl+R`.

---

## CLI reference

```bash
amo-agent-gr --help
amo-agent-gr tui
amo-agent-gr chat [--character NAME] [--no-stream]
amo-agent-gr character {list,create,show,edit,select,delete,duplicate,export,import,history,routine}
amo-agent-gr provider {list,add,use,remove,show,test,models,params,preset}
amo-agent-gr task {run,list,show,pause,resume,cancel,recover}
amo-agent-gr memory {list,search,add,edit,delete,stats,export,import}
amo-agent-gr scheduler {status,list,sync,add,enable,disable,run,remove}
amo-agent-gr notify test
amo-agent-gr plugin {list,enable,disable,reload}
amo-agent-gr config {paths,show,init,edit}
amo-agent-gr doctor
```

Every command has its own `--help`, e.g. `amo-agent-gr provider add --help`.

---

## Multilingual text

All storage is UTF-8, and the memory tokenizer/FTS handles non-Latin scripts
including Persian. Terminals must have a suitable font and locale; right-to-left
shaping is the terminal's responsibility, so Persian may render with imperfect
directionality depending on your terminal emulator. Textual deals with wide
characters; set a UTF-8 locale (`LANG=fa_IR.UTF-8` or `C.UTF-8`) when possible.

---

## Testing

The suite is fully offline (mock HTTP transports and a mock provider; no API keys):

```bash
pip install -e '.[dev]'
pytest
```

Covered areas include provider configuration/switching/authentication/streaming/
tool calling/custom parameters, character isolation, memory retrieval and
deduplication, personality adaptation, scheduler behavior, task persistence and
recovery, plugin permissions, notifications, permissions/audit, CLI integration,
application shutdown and TUI smoke tests.

---

## Troubleshooting

**`pydantic-core` fails to build in Termux**
```bash
pkg install python clang rust libffi openssl
pip install --upgrade pip setuptools wheel
pip install -e .
```

**`No LLM provider configured`** - add one and activate it:
```bash
amo-agent-gr provider add --name openai --type openai --model gpt-4o-mini \
  --api-key env:OPENAI_API_KEY --activate
export OPENAI_API_KEY=...
amo-agent-gr provider test openai
```

**401/403 from a provider** - check that the environment variable exists in the
same shell (`echo ${OPENAI_API_KEY:+set}`), or store the key in the profile.

**SQLite is locked** - run one amo-agent-gr instance per data directory, or point
`AMO_DATA_DIR` elsewhere. WAL mode allows concurrent readers, not conflicting
writers.

**Memory search falls back to LIKE** - your Python SQLite lacks FTS5. Search still
works with lower-quality ranking; use a Python build with FTS5 for best results.

**Playwright/browser fails on Termux** - expected. Use `web_reader` (HTTP) instead;
Chromium binaries usually cannot run in Termux.

**Ctrl+M does nothing in the chat box** - it is Enter at the terminal level. Use
`F3` or unfocus the input.

**TUI looks cramped** - enlarge the terminal; the activity panel auto-hides below
110 columns and can be toggled with `Ctrl+R`.

**Diagnostics**
```bash
amo-agent-gr doctor
amo-agent-gr config paths
```

---

## Project layout

```
amo-agent-gr/
├── main.py                 # entry point
├── pyproject.toml
├── README.md
├── .gitignore
├── .env.example
├── config/
│   └── config.example.json
├── scripts/                # install, run, update, diagnose
├── examples/plugins/
├── amo_agent/
│   ├── core/               # config, params, paths, events, logging, time
│   ├── providers/          # OpenAI-compatible, Anthropic, Gemini, custom, mock
│   ├── agents/             # characters, conversations, tasks, runtime, chat
│   ├── personality/        # traits, adaptation, emotional-state labels
│   ├── memory/             # SQLite store, extraction, embeddings
│   ├── tools/              # tool interface, registry, built-ins
│   ├── plugins/            # plugin API and loader
│   ├── browser/            # search providers, fetcher, optional Playwright
│   ├── scheduler/          # routines, jobs, budgets, activity prompts
│   ├── notifications/      # ntfy + Telegram
│   ├── security/           # permission manager, audit log
│   ├── storage/            # SQLite schema
│   ├── cli/                # argparse CLI
│   └── tui/                # Textual app, screens, widgets
└── tests/
```

See `docs/ARCHITECTURE.md` for the internal design.

---

## License

MIT - see [LICENSE](LICENSE).
