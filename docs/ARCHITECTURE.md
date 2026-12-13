# Architecture

`amo-agent-gr` is a single-process, asyncio Python application. It is designed to
run comfortably in Termux: SQLite for all persistence, HTTPX for network access,
Textual for the UI, and no mandatory external service.

## Layers

```
main.py / amo_agent.cli.app
        │
        ├── amo_agent.tui.app (Textual)
        │       └── tui.screens / tui.widgets
        │
        └── amo_agent.app.AppContext  ── wires everything ──
                │
   ┌────────────┼───────────────┬──────────────┬─────────────┐
   │            │               │              │             │
 agents       memory        providers       scheduler      security
 (runtime,    (SQLite,      (OpenAI,        (APScheduler,  (permissions,
  chat,        FTS5,         Anthropic,      routines,      audit)
  characters,  extraction,   Gemini,         budgets,
  conversations, embeddings) OpenRouter,     quiet hours)
  tasks)                     Ollama, custom,
   │                         mock)
   │
 tools.registry ── plugins.manager ── security.permissions ── storage.db
```

`AppContext.create()` is the composition root. It creates directories, loads
configuration, opens/migrates SQLite, constructs managers, registers built-in
tools, loads plugins, builds the scheduler, chat service and agent runtime,
ensures a default character exists, and recovers interrupted tasks.

Both the TUI and every CLI command use the same context, so behavior is identical
in both front ends.

## Storage

One SQLite database (WAL mode, foreign keys enabled) with these tables:

- `characters` - profile JSON plus the active flag
- `conversations`, `messages` - per-character chat history
- `tasks` - objective, status, plan, steps, serialized agent messages, budgets
- `personality_versions` - append-only trait history
- `memories` (+ `memories_fts`) - private per-character memories
- `scheduled_jobs` - routines and ad-hoc jobs, last/next run
- `usage_counters` - daily counts/tokens per character and kind
- `research_history` - web queries and sources
- `plugin_state`, `settings`

Every character-scoped query includes `character_id`; the store APIs require it,
so cross-character access is not expressible accidentally. Foreign keys cascade
on character deletion.

Runtime data lives outside the repository (`AMO_DATA_DIR`), and `.gitignore`
also excludes databases and exports.

## Provider abstraction

`providers.base` defines transport-neutral messages, tool specs/calls, usage,
stream chunks and capabilities. Each backend translates those to its own wire
format.

Parameter flow:

```
ModelParams (validated, arbitrary extras preserved)
  → merge preset → provider.params → model_params[model] → character.params_override
  → BaseProvider.prepare_params()
  → capability filter (unsupported parameters are *warned*, never silent)
  → provider payload
  → request_extra / per-request extra merge
```

`openai_compat` covers OpenAI, OpenRouter, Ollama and generic OpenAI-style
servers. `anthropic`, `gemini` and `custom` have their own translations. The mock
provider makes every layer testable offline.

`ProviderManager` caches instantiated providers and supports switching at
runtime. Editing configuration invalidates the cached instance.

## Agent runtime

`agents.engine.AgentRuntime` executes persisted `AgentTask`s:

1. Resolve provider/model/parameters for the character.
2. Retrieve relevant memories for the objective.
3. Build a character system prompt plus autonomous-task instructions.
4. If no plan exists, ask for a short plan and persist it.
5. Loop: enforce pause/cancel/iteration/token limits → call the model →
   account tokens → persist the assistant message → execute any tool calls
   through the registry → persist observations → repeat.
6. On a final text response: mark completed, append it to the conversation,
   emit events.
7. On failure/cancel/budget: persist the terminal state and error.

The task's serialized messages make resume-after-restart possible. A semaphore
limits concurrency. Repeated identical tool calls trigger a corrective message
and eventually a hard stop.

`ChatService` uses the same provider/tool/memory/personality building blocks but
is optimized for a bounded tool loop instead of long-running autonomy.

## Memory

`MemoryStore` writes normalized content, a hash, importance, category, metadata
and an optional embedding. Duplicate handling is two-stage:

1. exact hash match → bump importance/access,
2. token-set Jaccard ≥ 0.82 within the category → merge content and re-hash.

Retrieval uses FTS5 `bm25` when available, otherwise `LIKE` on query tokens. Both
paths rerank candidates in Python:

```
score = 0.30·lexical + 0.20·fts + 0.20·importance
      + 0.10·recency + 0.05·access + 0.15·embedding
```

Returned memories update access statistics. Exports contain no embeddings.

## Personality

Traits are bounded floats. Adaptations use a small rate (0.04) and clamp to
`baseline ± 0.25`, so personality can grow from experience without losing its
core. Each persisted change is a row in `personality_versions`. Emotional state
labels are explicitly marked as fictional conversational states.

## Tools, plugins and permissions

A `Tool` declares a name, description, JSON-schema parameters, permission,
timeout and async `run`. `ToolRegistry` validates arguments, asks the permission
manager, enforces a timeout, truncates output and emits activity events.

Plugins are Python modules exposing a `Plugin`. Their metadata declares
permissions; a plugin tool using an undeclared permission is refused at
registration. All tool calls still pass through the same permission manager and
audit log.

Permissions are `allow`, `ask` or `deny`. With no approver, `ask` is deny. The
defaults allow local computation and public web/memory reads; memory writes and
scheduling ask; filesystem, shell, code execution and external messaging are
denied.

## Scheduler

APScheduler (AsyncIO) holds cron jobs loaded from SQLite. Character routines are
synchronised into that table. Execution checks:

- job enabled,
- quiet hours (character or global),
- daily token budget,
- concurrency semaphore,
then invokes an injected callback (`AppContext`) that builds the activity prompt
and runs an agent task.

Last/next run times are persisted. On startup, a missed job within the grace
window is executed once. No daemon or background service is installed: work
happens only while the app is running, and unfinished tasks are recovered on the
next start.

## Notifications

Notifications (ntfy/Telegram) were removed. The scheduler and agent loop still
emit activity events to the in-app event bus; nothing is sent to external
channels. Quiet hours remain as a scheduling gate, configured per character or
globally via `scheduler.default_quiet_hours`.

## TUI

Textual widgets are split into `tui.app` (layout, bindings, live state),
`tui.screens` (provider wizard/list, character, model, model parameters, task,
memory, settings, conversation modals) and `tui.widgets` (multiline chat input
with Enter/Shift+Enter handling, per-message chat blocks with streaming/thinking,
filterable lists, parameter forms, key/value editors, permission/confirm dialogs).

The app builds `AppContext` on mount, subscribes to the event bus for the
activity panel, and delegates all data operations to the same managers the CLI
uses. Chat runs in a Textual worker; streaming deltas update the last assistant
block and the final reply is appended to the log.

## Failure handling

- Provider calls retry transient errors (not authentication failures).
- Tool failures become observations the model can react to; they do not crash
  the loop.
- Tasks persist after every step; restart recovery marks running tasks paused.
- Shutdown closes the scheduler, cancels runtime tasks, and closes HTTP clients.
- One process should own a data directory at a time (SQLite WAL still serializes
  writers).

## Testing strategy

Tests are offline and deterministic:

- `httpx.MockTransport` for provider HTTP shapes (OpenAI/Anthropic/Gemini/custom,
  headers, payloads, SSE streams, tool calls),
- `MockProvider` for agent/chat loops,
- temporary SQLite databases for memory/character isolation, personality
  versions, tasks and plugins,
- Textual's `run_test` pilot for TUI smoke tests,
- subprocess checks for the CLI entry point.

No real API keys are required.

## Extension points

- New provider type: subclass `BaseProvider`, register it with
  `register_provider`.
- New tool: implement `Tool` or wrap a function with `FunctionTool`, register in
  `ToolRegistry` (built-in or plugin).
- New search backend: implement `SearchProvider` and map it in
  `browser.search.PROVIDERS`.
- New embedding backend: any object with `embed(text) -> list[float]`.
- New scheduled activity: add a prompt in `scheduler.activities` and a routine
  activity name.
