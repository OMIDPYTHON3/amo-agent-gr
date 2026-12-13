"""Command-line interface for amo-agent-gr.

Running without a subcommand opens the Textual TUI. Every management action is
also available headlessly, which is useful over SSH or inside Termux.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from rich.console import Console

from amo_agent import __version__
from amo_agent.app import AppContext
from amo_agent.agents.character import Character, RoutineEntry
from amo_agent.core.config import AppConfig, ProviderConfig, load_config, save_config
from amo_agent.core.errors import AmoError
from amo_agent.core.paths import (
    config_path,
    data_dir,
    database_path,
    ensure_runtime_dirs,
    exports_dir,
    is_termux,
    logs_dir,
    plugins_dir,
)
from amo_agent.providers.params import ModelParams
from amo_agent.providers.registry import PROVIDER_TYPES
from amo_agent.scheduler.activities import ACTIVITY_LABELS

console = Console()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amo-agent-gr",
        description="Autonomous multi-character virtual companion agent for Termux.",
        epilog="Run 'amo-agent-gr <command> --help' for command details. No command opens the TUI.",
    )
    parser.add_argument("--version", action="version", version=f"amo-agent-gr {__version__}")
    parser.add_argument("--config", help="Path to config.json (default: $AMO_CONFIG or XDG config dir)")
    parser.add_argument("--yes", action="store_true", help="Approve permission prompts non-interactively")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("tui", help="Open the terminal UI (default)")
    chat = sub.add_parser("chat", help="Chat in the terminal")
    chat.add_argument("--character", help="Character id or name")
    chat.add_argument("--no-stream", action="store_true", help="Disable streaming output")

    character = sub.add_parser("character", help="Manage companion characters")
    char_sub = character.add_subparsers(dest="character_command", required=True)
    char_list = char_sub.add_parser("list", help="List characters")
    char_list.add_argument("--all", action="store_true", help="Include inactive characters")
    char_create = char_sub.add_parser("create", help="Create a character")
    char_create.add_argument("--name", required=True)
    char_create.add_argument("--age", type=int, default=26)
    char_create.add_argument("--interests", default="", help="Comma-separated interests")
    char_create.add_argument("--style", default="warm, curious and concise")
    char_create.add_argument("--relationship", default="a close virtual companion")
    char_create.add_argument("--prompt", default="", help="Extra system prompt text")
    char_create.add_argument("--provider")
    char_create.add_argument("--model")
    char_create.add_argument("--activate", action="store_true")
    char_show = char_sub.add_parser("show", help="Show one character")
    char_show.add_argument("identifier")
    char_edit = char_sub.add_parser("edit", help="Edit character fields")
    char_edit.add_argument("identifier")
    char_edit.add_argument("--name")
    char_edit.add_argument("--age", type=int)
    char_edit.add_argument("--interests", help="Comma-separated, replaces the list")
    char_edit.add_argument("--style")
    char_edit.add_argument("--relationship")
    char_edit.add_argument("--prompt")
    char_edit.add_argument("--provider")
    char_edit.add_argument("--model")
    char_edit.add_argument("--trait", action="append", default=[], help="name=value, e.g. humor=0.7")
    char_edit.add_argument("--params-json", help="Per-character model parameters as JSON")
    char_edit.add_argument("--proactivity", type=float, help="0-1")
    char_edit.add_argument("--verbosity", choices=["concise", "balanced", "detailed"])
    char_edit.add_argument("--max-tool-rounds", type=int)
    char_edit.add_argument("--tools", action=argparse.BooleanOptionalAction, default=None)
    char_edit.add_argument("--auto-adapt", action=argparse.BooleanOptionalAction, default=None)
    char_edit.add_argument("--reset-personality", action="store_true")
    char_edit.add_argument("--activate", action="store_true")
    char_history = char_sub.add_parser("history", help="Show personality version history")
    char_history.add_argument("identifier")
    char_select = char_sub.add_parser("select", help="Set the active character")
    char_select.add_argument("identifier")
    char_deactivate = char_sub.add_parser("deactivate", help="Deactivate a character and switch to another")
    char_deactivate.add_argument("identifier")
    char_delete = char_sub.add_parser("delete", help="Delete a character and its private data")
    char_delete.add_argument("identifier")
    char_delete.add_argument("--yes", action="store_true", help="Skip confirmation")
    char_dupe = char_sub.add_parser("duplicate", help="Duplicate a character (memories are not copied)")
    char_dupe.add_argument("identifier")
    char_dupe.add_argument("--name")
    char_export = char_sub.add_parser("export", help="Export a character profile as JSON")
    char_export.add_argument("identifier")
    char_export.add_argument("--output")
    char_import = char_sub.add_parser("import", help="Import a character profile")
    char_import.add_argument("file")
    char_import.add_argument("--activate", action="store_true")
    routine = char_sub.add_parser("routine", help="Manage daily routine entries")
    routine_sub = routine.add_subparsers(dest="routine_command", required=True)
    routine_list = routine_sub.add_parser("list", help="List routines")
    routine_list.add_argument("identifier")
    routine_add = routine_sub.add_parser("add", help="Add a routine")
    routine_add.add_argument("identifier")
    routine_add.add_argument("--name", default="Daily check-in")
    routine_add.add_argument("--activity", default="check_in", choices=sorted(ACTIVITY_LABELS))
    routine_add.add_argument("--time", default="09:00", help="HH:MM local time")
    routine_add.add_argument("--days", default="*", help="Comma-separated weekdays, e.g. mon,wed or *")
    routine_add.add_argument("--prompt")
    routine_remove = routine_sub.add_parser("remove", help="Remove a routine")
    routine_remove.add_argument("identifier")
    routine_remove.add_argument("routine_id")

    provider = sub.add_parser("provider", help="Manage LLM providers")
    provider_sub = provider.add_subparsers(dest="provider_command", required=True)
    provider_sub.add_parser("list", help="List provider profiles")
    provider_add = provider_sub.add_parser("add", help="Add or replace a provider profile")
    provider_add.add_argument("--name", required=True)
    provider_add.add_argument("--type", required=True, choices=PROVIDER_TYPES)
    provider_add.add_argument("--base-url")
    provider_add.add_argument("--api-key", help="Key value, or env:VARIABLE_NAME (recommended)")
    provider_add.add_argument("--model")
    provider_add.add_argument("--api-path")
    provider_add.add_argument("--header", action="append", default=[], help="Key: value (repeatable)")
    provider_add.add_argument("--auth-type", choices=["none", "bearer", "header", "query", "basic"])
    provider_add.add_argument("--auth-header")
    provider_add.add_argument("--timeout", type=float, default=120)
    provider_add.add_argument("--params-json", help="Advanced model parameters as JSON")
    provider_add.add_argument("--request-extra-json", help="Extra request body fields as JSON")
    provider_add.add_argument("--request-template-json", help="Custom provider request template as JSON")
    provider_add.add_argument("--response-mapping-json", help="Custom response mapping as JSON")
    provider_add.add_argument("--message-format", choices=["openai", "anthropic", "plain"], default="openai")
    provider_add.add_argument("--models-path", help="Path for model discovery on custom providers")
    provider_add.add_argument("--http-method", default="POST", help="HTTP method for custom providers")
    provider_add.add_argument("--supported-params", help="Comma-separated override or *")
    provider_add.add_argument("--preset", help="Apply a saved parameter preset")
    provider_add.add_argument("--no-stream", action="store_true")
    provider_add.add_argument("--no-tools", action="store_true")
    provider_add.add_argument("--activate", action="store_true")
    provider_use = provider_sub.add_parser("use", help="Select the active provider")
    provider_use.add_argument("name")
    provider_remove = provider_sub.add_parser("remove", help="Remove a provider profile")
    provider_remove.add_argument("name")
    provider_show = provider_sub.add_parser("show", help="Show a provider (secrets masked)")
    provider_show.add_argument("name")
    provider_test = provider_sub.add_parser("test", help="Test connectivity")
    provider_test.add_argument("name")
    provider_models = provider_sub.add_parser("models", help="Discover models")
    provider_models.add_argument("name")
    provider_params = provider_sub.add_parser("params", help="Show or set effective parameters")
    provider_params.add_argument("name")
    provider_params.add_argument("--model", help="Target model (per-model settings)")
    provider_params.add_argument("--preset", help="Preview with a specific preset")
    provider_params.add_argument("--set-json", help="Persist parameters as JSON for the provider or model")

    provider_preset = provider_sub.add_parser("preset", help="Manage reusable parameter presets")
    preset_sub = provider_preset.add_subparsers(dest="preset_command", required=True)
    preset_sub.add_parser("list", help="List presets")
    preset_set = preset_sub.add_parser("set", help="Create or replace a preset")
    preset_set.add_argument("name")
    preset_set.add_argument("--params-json", required=True)
    preset_remove = preset_sub.add_parser("remove", help="Delete a preset")
    preset_remove.add_argument("name")
    preset_apply = preset_sub.add_parser("apply", help="Attach a preset to a provider")
    preset_apply.add_argument("provider")
    preset_apply.add_argument("name")
    preset_clear = preset_sub.add_parser("clear", help="Detach a preset from a provider")
    preset_clear.add_argument("provider")

    task = sub.add_parser("task", help="Manage autonomous agent tasks")
    task_sub = task.add_subparsers(dest="task_command", required=True)
    task_run = task_sub.add_parser("run", help="Create and execute an autonomous task")
    task_run.add_argument("objective")
    task_run.add_argument("--character")
    task_run.add_argument("--max-iterations", type=int, default=8)
    task_run.add_argument("--token-budget", type=int, default=20000)
    task_list = task_sub.add_parser("list", help="List tasks")
    task_list.add_argument("--character")
    task_list.add_argument("--status")
    task_show = task_sub.add_parser("show", help="Show a task and its steps")
    task_show.add_argument("task_id")
    for name, text in (("pause", "Pause a task"), ("resume", "Resume a paused task"), ("cancel", "Cancel a task")):
        command = task_sub.add_parser(name, help=text)
        command.add_argument("task_id")
    task_recover = task_sub.add_parser("recover", help="Recover interrupted tasks after a restart")
    task_recover.add_argument("--run", action="store_true", help="Resume recovered tasks immediately")

    memory = sub.add_parser("memory", help="Inspect and edit long-term memory")
    memory_sub = memory.add_subparsers(dest="memory_command", required=True)
    memory_list = memory_sub.add_parser("list", help="List memories")
    memory_list.add_argument("--character")
    memory_list.add_argument("--category")
    memory_list.add_argument("--limit", type=int, default=30)
    memory_search = memory_sub.add_parser("search", help="Search memories")
    memory_search.add_argument("query")
    memory_search.add_argument("--character")
    memory_search.add_argument("--limit", type=int, default=8)
    memory_add = memory_sub.add_parser("add", help="Add a memory")
    memory_add.add_argument("content")
    memory_add.add_argument("--character")
    memory_add.add_argument("--category", default="user")
    memory_add.add_argument("--importance", type=float, default=0.6)
    memory_edit = memory_sub.add_parser("edit", help="Edit a memory by id")
    memory_edit.add_argument("memory_id")
    memory_edit.add_argument("--character")
    memory_edit.add_argument("--content")
    memory_edit.add_argument("--category")
    memory_edit.add_argument("--importance", type=float)
    memory_delete = memory_sub.add_parser("delete", help="Delete a memory by id")
    memory_delete.add_argument("memory_id")
    memory_delete.add_argument("--character")
    memory_stats = memory_sub.add_parser("stats", help="Memory counts by category")
    memory_stats.add_argument("--character")
    memory_export = memory_sub.add_parser("export", help="Export memories as JSON")
    memory_export.add_argument("--character")
    memory_export.add_argument("--output")
    memory_import = memory_sub.add_parser("import", help="Import memories from JSON")
    memory_import.add_argument("file")
    memory_import.add_argument("--character")

    scheduler = sub.add_parser("scheduler", help="Inspect and control daily routines")
    scheduler_sub = scheduler.add_subparsers(dest="scheduler_command", required=True)
    sched_status = scheduler_sub.add_parser("status", help="Scheduler status")
    sched_list = scheduler_sub.add_parser("list", help="List scheduled jobs")
    sched_list.add_argument("--character")
    sched_sync = scheduler_sub.add_parser("sync", help="Sync character routines into the scheduler")
    sched_sync.add_argument("--character")
    sched_add = scheduler_sub.add_parser("add", help="Add an ad-hoc scheduled job")
    sched_add.add_argument("--character")
    sched_add.add_argument("--name", required=True)
    sched_add.add_argument("--activity", default="check_in", choices=sorted(ACTIVITY_LABELS))
    sched_add.add_argument("--cron", required=True, help="Five-field cron, e.g. '0 9 * * *'")
    sched_add.add_argument("--timezone")
    sched_add.add_argument("--prompt")
    for name, text in (("enable", "Enable a job"), ("disable", "Disable a job"), ("run", "Run a job now"), ("remove", "Delete a job")):
        command = scheduler_sub.add_parser(name, help=text)
        command.add_argument("job_id")

    notify = sub.add_parser("notify", help="Notification utilities")
    notify_sub = notify.add_subparsers(dest="notify_command", required=True)
    notify_sub.add_parser("test", help="Send a test notification (ignores quiet hours)")

    config = sub.add_parser("config", help="Configuration utilities")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    config_sub.add_parser("paths", help="Show data/config paths")
    config_sub.add_parser("show", help="Show the effective config (secrets masked)")
    config_sub.add_parser("init", help="Create runtime directories and a default config")
    config_sub.add_parser("edit", help="Open config.json in $EDITOR")

    plugin = sub.add_parser("plugin", help="Manage plugins")
    plugin_sub = plugin.add_subparsers(dest="plugin_command", required=True)
    plugin_sub.add_parser("list", help="List discovered plugins")
    for name, text in (("enable", "Enable a plugin"), ("disable", "Disable a plugin"), ("reload", "Reload a plugin")):
        command = plugin_sub.add_parser(name, help=text)
        command.add_argument("name")

    sub.add_parser("doctor", help="Run environment diagnostics")
    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _config_arg(args: argparse.Namespace) -> Path | None:
    return Path(args.config).expanduser() if getattr(args, "config", None) else None


@asynccontextmanager
async def app_context(args: argparse.Namespace) -> AsyncIterator[AppContext]:
    context = await AppContext.create(_config_arg(args))
    if getattr(args, "yes", False):
        async def approve(permission: str, tool: str, detail: str) -> bool:
            return True

        context.set_approver(approve)
    else:
        async def approve(permission: str, tool: str, detail: str) -> bool:
            if not sys.stdin.isatty():
                console.print(f"[yellow]Permission {permission} for {tool} denied (non-interactive).[/yellow]")
                return False
            answer = await asyncio.to_thread(
                input, f"Allow tool {tool!r} ({permission})? {detail} [y/N] "
            )
            return answer.strip().lower() in ("y", "yes")

        context.set_approver(approve)
    try:
        yield context
    finally:
        await context.close()


def _character(context: AppContext, identifier: str | None) -> Character:
    return context.resolve_character(identifier)


def _json_arg(value: str | None, label: str) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object")
    return parsed


def _split(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
async def cmd_chat(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        context.require_provider()
        character = _character(context, args.character)
        conversation = context.conversation_for(character)
        console.print(f"[bold]{character.name}[/bold] - conversation {conversation.id[:12]} (/exit, /new, /character NAME)")
        while True:
            try:
                line = await asyncio.to_thread(input, "\nYou: ")
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            text = line.strip()
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/new":
                conversation = context.conversation_for(character, new=True)
                console.print("[dim]New conversation.[/dim]")
                continue
            if text.startswith("/character "):
                try:
                    character = context.select_character(text.split(" ", 1)[1])
                    conversation = context.conversation_for(character)
                    console.print(f"[dim]Switched to {character.name}.[/dim]")
                except AmoError as exc:
                    console.print(f"[red]{exc}[/red]")
                continue
            on_delta = None if args.no_stream else _print_delta
            try:
                response = await context.chat.send(character, conversation, text, on_delta=on_delta)
            except (AmoError, ValueError) as exc:
                console.print(f"[red]Error: {exc}[/red]")
                continue
            if on_delta is not None:
                console.print()
            else:
                console.print(f"\n{character.name}: {response.text}")
            if response.tool_rounds:
                console.print(f"[dim]({response.tool_rounds} tool round(s), {response.usage.total_tokens} tokens)[/dim]")
    return 0


async def _print_delta(delta: str) -> None:
    console.print(delta, end="", markup=False, highlight=False)
    try:
        console.file.flush()
    except Exception:  # noqa: BLE001 - best effort
        pass


async def cmd_character(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        command = args.character_command
        if command == "list":
            characters = context.characters.list(include_inactive=args.all)
            if not characters:
                console.print("No characters.")
            for character in characters:
                marker = "*" if character.id == context.config.active_character else " "
                console.print(
                    f"{marker} {character.id[:14]}  {character.name:<20} age {character.age}  "
                    f"{len(character.interests)} interests  v{character.personality.version}"
                )
            return 0
        if command == "create":
            character = Character(
                name=args.name,
                age=args.age,
                interests=_split(args.interests),
                communication_style=args.style,
                relationship_context=args.relationship,
                system_prompt=args.prompt,
                provider_override=args.provider,
                model_override=args.model,
                active=False,
            )
            context.characters.create(character)
            if args.activate:
                context.select_character(character.id)
            console.print(f"Created character [bold]{character.name}[/bold] ({character.id})")
            return 0
        if command == "show":
            character = _character(context, args.identifier)
            console.print_json(json.dumps(character.export_dict(), default=str))
            return 0
        if command == "select":
            character = context.select_character(args.identifier)
            console.print(f"Active character: [bold]{character.name}[/bold]")
            return 0
        if command == "deactivate":
            character = _character(context, args.identifier)
            others = [item for item in context.characters.list() if item.id != character.id]
            if not others:
                console.print("[yellow]At least one character must stay active.[/yellow]")
                return 1
            character.active = False
            context.characters.update(character)
            target = context.select_character(others[0].id)
            console.print(f"Deactivated {character.name}. Active character: [bold]{target.name}[/bold]")
            return 0
        if command == "delete":
            character = _character(context, args.identifier)
            if not args.yes:
                answer = await asyncio.to_thread(input, f"Delete {character.name} and all private data? [y/N] ")
                if answer.strip().lower() not in ("y", "yes"):
                    console.print("Cancelled.")
                    return 1
            context.characters.delete(character.id)
            remaining = [item for item in context.characters.list(include_inactive=False) if item.id != character.id]
            if remaining:
                context.select_character(remaining[0].id)
            else:
                created = context.characters.ensure_default()
                context.select_character(created.id)
            console.print(f"Deleted {character.name}.")
            return 0
        if command == "duplicate":
            copy = context.characters.duplicate(_character(context, args.identifier).id, args.name)
            console.print(f"Duplicated as {copy.name} ({copy.id}) - memories are not copied.")
            return 0
        if command == "export":
            character = _character(context, args.identifier)
            payload = context.characters.export(character.id)
            target = Path(args.output).expanduser() if args.output else exports_dir() / f"character-{character.name}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            console.print(f"Exported to {target}")
            return 0
        if command == "import":
            data = json.loads(Path(args.file).expanduser().read_text(encoding="utf-8"))
            character = context.characters.import_profile(data, activate=args.activate)
            console.print(f"Imported {character.name} ({character.id})")
            return 0
        if command == "edit":
            character = _character(context, args.identifier)
            if args.name:
                character.name = args.name
            if args.age is not None:
                character.age = args.age
            if args.interests is not None:
                character.interests = _split(args.interests)
            if args.style:
                character.communication_style = args.style
            if args.relationship:
                character.relationship_context = args.relationship
            if args.prompt is not None:
                character.system_prompt = args.prompt
            if args.provider is not None:
                character.provider_override = args.provider or None
            if args.model is not None:
                character.model_override = args.model or None
            for item in args.trait:
                if "=" not in item:
                    raise ValueError(f"--trait must be name=value, got {item!r}")
                name, value = item.split("=", 1)
                character.personality = context.personality.set_trait(character.personality, name.strip(), float(value))
            if args.params_json is not None:
                character.params_override = ModelParams.from_payload(_json_arg(args.params_json, "--params-json"))
            if args.proactivity is not None:
                character.behavior.proactivity = max(0.0, min(1.0, args.proactivity))
            if args.verbosity:
                character.behavior.verbosity = args.verbosity
            if args.max_tool_rounds is not None:
                character.behavior.max_tool_rounds = max(0, min(12, args.max_tool_rounds))
            if args.tools is not None:
                character.behavior.allow_tools = args.tools
            if args.auto_adapt is not None:
                character.personality.auto_adapt = args.auto_adapt
                character.behavior.auto_adapt_personality = args.auto_adapt
            if args.reset_personality:
                result = context.personality.reset(character.id, character.personality, reason="manual CLI reset")
                character.personality = result.profile
            context.characters.update(character)
            if args.activate:
                context.select_character(character.id)
            console.print(f"Updated {character.name}.")
            return 0
        if command == "history":
            character = _character(context, args.identifier)
            entries = context.personality.history(character.id)
            if not entries:
                console.print("No personality changes recorded.")
            for entry in entries:
                console.print(f"v{entry['version']}  {entry['created_at']}  {entry['reason']}")
                console.print(f"  before: {entry['before_traits']}")
                console.print(f"  after:  {entry['after_traits']}")
            return 0
        if command == "routine":
            character = _character(context, args.identifier)
            if args.routine_command == "list":
                if not character.daily_routine:
                    console.print("No routines.")
                for routine in character.daily_routine:
                    console.print(
                        f"{routine.id[:14]}  {routine.time}  {routine.activity:<22} {routine.name}"
                        f"  days={','.join(routine.days_of_week)}  enabled={routine.enabled}"
                    )
                return 0
            if args.routine_command == "add":
                character.daily_routine.append(
                    RoutineEntry(
                        name=args.name,
                        activity=args.activity,
                        time=args.time,
                        days_of_week=_split(args.days) or ["*"],
                        prompt=args.prompt,
                    )
                )
                context.characters.update(character)
                context.scheduler.sync_character(character)
                console.print("Routine added.")
                return 0
            if args.routine_command == "remove":
                before = len(character.daily_routine)
                character.daily_routine = [r for r in character.daily_routine if r.id != args.routine_id]
                if len(character.daily_routine) == before:
                    console.print("[yellow]Routine not found.[/yellow]")
                    return 1
                context.characters.update(character)
                context.scheduler.sync_character(character)
                console.print("Routine removed.")
                return 0
    return 0


async def cmd_provider(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        command = args.provider_command
        if command == "list":
            for name, provider in context.config.providers.items():
                marker = "*" if name == context.config.active_provider else " "
                console.print(
                    f"{marker} {name:<20} type={provider.type:<18} model={provider.model or '-':<24} "
                    f"enabled={provider.enabled}"
                )
            if not context.config.providers:
                console.print("No providers. Add one with: amo-agent-gr provider add ...")
            return 0
        if command == "add":
            headers: dict[str, str] = {}
            for item in args.header:
                if ":" not in item:
                    raise ValueError("--header must be 'Key: value'")
                key, value = item.split(":", 1)
                headers[key.strip()] = value.strip()
            provider = ProviderConfig(
                name=args.name,
                type=args.type,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                api_path=args.api_path,
                headers=headers,
                timeout=args.timeout,
                streaming=not args.no_stream,
                tool_calling=not args.no_tools,
                params=ModelParams.from_payload(_json_arg(args.params_json, "--params-json")),
                request_extra=_json_arg(args.request_extra_json, "--request-extra-json"),
                request_template=_json_arg(args.request_template_json, "--request-template-json") or None,
                response_mapping=_json_arg(args.response_mapping_json, "--response-mapping-json"),
                message_format=args.message_format,
                models_path=args.models_path,
                http_method=args.http_method,
                supported_params=_split(args.supported_params) or None,
                preset=args.preset,
            )
            if args.auth_type:
                provider.auth.type = args.auth_type
            if args.auth_header:
                provider.auth.header = args.auth_header
            context.providers.add(provider, activate=args.activate)
            context.save()
            console.print(f"Saved provider [bold]{provider.name}[/bold]" + (" (active)" if args.activate else ""))
            return 0
        if command == "use":
            context.providers.switch(args.name)
            context.save()
            console.print(f"Active provider: [bold]{args.name}[/bold]")
            return 0
        if command == "remove":
            context.providers.remove(args.name)
            context.save()
            console.print(f"Removed provider {args.name}.")
            return 0
        if command == "show":
            provider = context.config.provider(args.name)
            console.print_json(json.dumps(provider.public_dict(), indent=2, default=str))
            return 0
        if command == "test":
            result = await context.providers.test(args.name)
            console.print(("[green]OK[/green] " if result.ok else "[red]FAIL[/red] ") + result.message)
            return 0 if result.ok else 1
        if command == "models":
            models = await context.providers.list_models(args.name)
            if not models:
                console.print("No models reported.")
            for model in models:
                console.print(f"- {model}")
            return 0
        if command == "params":
            provider = context.config.provider(args.name)
            if args.set_json:
                params = ModelParams.from_payload(_json_arg(args.set_json, "--set-json"))
                if args.model:
                    provider.model_params[args.model] = params
                    target = f"{args.name}/{args.model}"
                else:
                    provider.params = params
                    target = args.name
                context.save()
                await context.providers.invalidate(args.name)
                console.print(f"Saved parameters for {target}.")
                return 0
            params = context.config.effective_params(
                args.name, model=args.model or provider.model, preset=args.preset
            )
            console.print(
                f"Effective parameters for {args.name}/{args.model or provider.model or '-'}"
                f" (preset={args.preset or provider.preset or 'none'}):"
            )
            for line in params.describe() or ["(provider defaults)"]:
                console.print(f"- {line}")
            return 0
        if command == "preset":
            sub = args.preset_command
            if sub == "list":
                if not context.config.presets:
                    console.print("No presets.")
                for name, params in context.config.presets.items():
                    console.print(f"{name}: {params.to_payload()}")
                return 0
            if sub == "set":
                context.config.presets[args.name] = ModelParams.from_payload(
                    _json_arg(args.params_json, "--params-json")
                )
                context.save()
                console.print(f"Preset {args.name} saved.")
                return 0
            if sub == "remove":
                removed = context.config.presets.pop(args.name, None)
                context.save()
                console.print("Removed." if removed is not None else "Preset not found.")
                return 0 if removed is not None else 1
            if sub == "apply":
                if args.name not in context.config.presets:
                    raise ValueError(f"Unknown preset {args.name!r}")
                context.config.provider(args.provider).preset = args.name
                context.save()
                console.print(f"Preset {args.name} applied to {args.provider}.")
                return 0
            if sub == "clear":
                context.config.provider(args.provider).preset = None
                context.save()
                console.print(f"Preset cleared for {args.provider}.")
                return 0
    return 0


async def cmd_task(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        command = args.task_command
        if command == "run":
            context.require_provider()
            character = _character(context, args.character)
            conversation = context.conversation_for(character)
            task = context.tasks.create(
                character.id,
                args.objective,
                conversation_id=conversation.id,
                max_iterations=args.max_iterations,
                token_budget=args.token_budget,
            )

            def on_event(**payload: Any) -> None:
                if payload.get("kind") == "tool":
                    console.print(f"  [dim]tool {payload.get('tool')} ok={payload.get('ok')}[/dim]")
                elif payload.get("kind") == "plan":
                    console.print(f"[dim]plan: {payload.get('content', '')[:200]}[/dim]")

            context.events.subscribe("task_step", on_event)
            console.print(f"Running task {task.id} for {character.name}...")
            final = await context.runtime.execute(task.id)
            console.print(f"Status: [bold]{final.status.value}[/bold]  tokens={final.tokens_used}")
            if final.result:
                console.print(final.result)
            if final.error:
                console.print(f"[red]{final.error}[/red]")
            return 0 if final.status.value == "completed" else 1
        if command == "list":
            character = _character(context, args.character) if args.character else None
            tasks = context.tasks.list(character_id=character.id if character else None, limit=50)
            for task in tasks:
                console.print(
                    f"{task.id[:14]}  {task.status.value:<10} {task.objective[:60]:<62} tokens={task.tokens_used}"
                )
            if not tasks:
                console.print("No tasks.")
            return 0
        if command == "show":
            task = context.tasks.get(args.task_id)
            if not task:
                console.print("[red]Task not found.[/red]")
                return 1
            console.print_json(
                json.dumps(
                    {
                        "id": task.id,
                        "character_id": task.character_id,
                        "objective": task.objective,
                        "status": task.status.value,
                        "plan": task.plan,
                        "iterations": task.iterations,
                        "tokens": task.tokens_used,
                        "result": task.result,
                        "error": task.error,
                        "steps": [step.model_dump(mode="json") for step in task.steps],
                    },
                    indent=2,
                    default=str,
                )
            )
            return 0
        if command in ("pause", "resume", "cancel"):
            task = context.tasks.get(args.task_id)
            if not task:
                console.print("[red]Task not found.[/red]")
                return 1
            changed = context.runtime.pause(task.id) if command == "pause" else (
                context.runtime.resume(task.id) if command == "resume" else context.runtime.cancel(task.id)
            )
            console.print(f"{command}: {'done' if changed else 'no change (check task status)'}")
            return 0
        if command == "recover":
            recovered = context.tasks.recover()
            console.print(f"Recovered {len(recovered)} task(s) as paused.")
            if args.run:
                context.require_provider()
                for task in recovered:
                    final = await context.runtime.execute(task.id)
                    console.print(f"{task.id}: {final.status.value}")
            return 0
    return 0


async def cmd_memory(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        character = _character(context, getattr(args, "character", None))
        command = args.memory_command
        if command == "list":
            memories = context.memory.list(character.id, category=args.category, limit=args.limit)
            for item in memories:
                console.print(
                    f"{item['id'][:14]}  [{item['category']:<12}] {item['importance']:.2f}  {item['content'][:100]}"
                )
            if not memories:
                console.print("No memories.")
            return 0
        if command == "search":
            results = context.memory.search(character.id, args.query, limit=args.limit)
            for item in results:
                console.print(f"{item['score']:.3f}  [{item['category']}] {item['content'][:120]}")
            if not results:
                console.print("No matches.")
            return 0
        if command == "add":
            memory_id = context.memory.add(
                character.id, args.content, args.category, importance=args.importance, source="cli"
            )
            console.print("Stored." if memory_id else "Nothing stored (content too short).")
            return 0
        if command == "edit":
            updated = context.memory.update(
                character.id,
                args.memory_id,
                content=args.content,
                category=args.category,
                importance=args.importance,
            )
            console.print("Updated." if updated else "Not found.")
            return 0 if updated else 1
        if command == "delete":
            deleted = context.memory.delete(character.id, args.memory_id)
            console.print("Deleted." if deleted else "Not found.")
            return 0 if deleted else 1
        if command == "stats":
            stats = context.memory.stats(character.id)
            console.print_json(json.dumps(stats))
            return 0
        if command == "export":
            items = context.memory.export(character.id)
            target = Path(args.output).expanduser() if args.output else exports_dir() / f"memory-{character.name}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            console.print(f"Exported {len(items)} memories to {target}")
            return 0
        if command == "import":
            items = json.loads(Path(args.file).expanduser().read_text(encoding="utf-8"))
            if not isinstance(items, list):
                raise ValueError("Memory import file must contain a JSON array")
            count = context.memory.import_items(character.id, items)
            console.print(f"Imported {count} memories.")
            return 0
    return 0


async def cmd_scheduler(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        command = args.scheduler_command
        if command == "status":
            console.print_json(json.dumps(context.scheduler.describe(), default=str))
            return 0
        if command == "list":
            character = _character(context, args.character) if args.character else None
            jobs = context.scheduler.list_jobs(character_id=character.id if character else None)
            for job in jobs:
                console.print(
                    f"{job.id[:18]}  {job.schedule:<18} {job.activity:<22} {job.name[:28]:<30} "
                    f"enabled={job.enabled} next={job.next_run or '-'}"
                )
            if not jobs:
                console.print("No scheduled jobs. Add routines with: character routine add ...")
            return 0
        if command == "sync":
            characters = [_character(context, args.character)] if args.character else context.characters.list()
            total = sum(context.scheduler.sync_character(character) for character in characters)
            console.print(f"Synced {total} routine(s).")
            return 0
        if command == "add":
            character = _character(context, args.character)
            job = context.scheduler.add_job(
                character.id,
                args.name,
                args.activity,
                args.cron,
                timezone=args.timezone,
                quiet_hours=character.notification_preferences.quiet_hours.model_dump(mode="json"),
                payload={"prompt": args.prompt},
            )
            console.print(f"Added job {job.id}.")
            return 0
        if command in ("enable", "disable"):
            changed = context.scheduler.set_enabled(args.job_id, command == "enable")
            console.print("Updated." if changed else "Job not found.")
            return 0 if changed else 1
        if command == "remove":
            removed = context.scheduler.remove_job(args.job_id)
            console.print("Removed." if removed else "Job not found.")
            return 0 if removed else 1
        if command == "run":
            job = context.scheduler.get_job(args.job_id)
            if not job:
                console.print("[red]Job not found.[/red]")
                return 1
            context.require_provider()
            console.print(f"Running {job.name}...")
            await context.scheduler.run_now(job.id)
            console.print("Done.")
            return 0
    return 0


async def cmd_notify(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        results = await context.notifier.test()
        if not results:
            console.print("[yellow]No notification channels are enabled/configured.[/yellow]")
            return 1
        for result in results:
            console.print(f"{result.channel}: {result.status} {result.detail}")
        return 0 if any(result.status == "sent" for result in results) else 1


async def cmd_plugin(args: argparse.Namespace) -> int:
    async with app_context(args) as context:
        command = args.plugin_command
        if command == "list":
            plugins = context.plugins.list_plugins()
            for item in plugins:
                error = f"  [red]error: {item['error']}[/red]" if item.get("error") else ""
                console.print(
                    f"{item['name']:<20} v{item.get('version', '?'):<8} tools={','.join(item.get('tools') or []) or '-'}"
                    f"  enabled={context.plugins.is_enabled(item['name'])}{error}"
                )
            if not plugins:
                console.print(f"No plugins found. Put plugin .py files in {plugins_dir()}")
            return 0
        if command in ("enable", "disable"):
            context.plugins.set_enabled(args.name, command == "enable")
            context.save()
            context.plugins.reload(args.name)
            console.print(f"Plugin {args.name}: {command}d.")
            return 0
        if command == "reload":
            entry = context.plugins.reload(args.name)
            console.print("Reloaded." if entry else "Plugin not loaded.")
            return 0 if entry else 1
    return 0


async def cmd_config(args: argparse.Namespace) -> int:
    command = args.config_command
    if command == "paths":
        console.print(f"config:   {config_path()}")
        console.print(f"data:     {data_dir()}")
        console.print(f"database: {database_path()}")
        console.print(f"logs:     {logs_dir()}")
        console.print(f"plugins:  {plugins_dir()}")
        console.print(f"exports:  {exports_dir()}")
        return 0
    if command == "init":
        ensure_runtime_dirs()
        path = _config_arg(args) or config_path()
        if not path.exists():
            save_config(AppConfig(), path)
            console.print(f"Created {path}")
        else:
            console.print(f"Config already exists: {path}")
        async with app_context(args) as context:
            context.save()
            console.print(f"Default character: {context.character.name}")
        return 0
    async with app_context(args) as context:
        if command == "show":
            console.print_json(json.dumps(context.config.public_dict(), indent=2, default=str))
            return 0
        if command == "edit":
            import os
            import subprocess

            editor = os.environ.get("EDITOR", "vi")
            context.save()
            subprocess.call([editor, str(context.config_file)])
            return 0
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[tuple[str, bool, str, bool]] = []  # label, ok, detail, required

    def add(label: str, ok: bool, detail: str = "", required: bool = True) -> None:
        checks.append((label, ok, detail, required))

    add("Python >= 3.12", sys.version_info >= (3, 12), sys.version.split()[0])
    for module in ("textual", "rich", "httpx", "pydantic", "apscheduler", "bs4"):
        try:
            __import__(module)
            add(f"dependency {module}", True)
        except ImportError:
            add(f"dependency {module}", False, "pip install -e .", True)
    try:
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        connection.close()
        add("SQLite FTS5", True)
    except sqlite3.OperationalError as exc:
        add("SQLite FTS5", False, f"{exc} (memory search will fall back to LIKE)")
    try:
        dirs = ensure_runtime_dirs()
        probe = dirs["data"] / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        add("runtime data directory", True, str(dirs["data"]))
    except OSError as exc:
        add("runtime data directory", False, str(exc))
    add("Termux environment", True, "detected" if is_termux() else "not Termux (still supported)")
    try:
        config = load_config(_config_arg(args))
        add("configuration", True, str(_config_arg(args) or config_path()))
        add("LLM provider configured", bool(config.providers), f"{len(config.providers)} provider(s)", False)
        add("web search configured", bool(config.search.provider), config.search.provider or "not configured", False)
        notification_ready = config.notifications.ntfy.enabled or config.notifications.telegram.enabled
        add("notifications configured", notification_ready, "", False)
    except Exception as exc:  # noqa: BLE001
        add("configuration", False, str(exc))
    try:
        import playwright  # noqa: F401

        add("Playwright (optional browser)", True, "installed", False)
    except ImportError:
        add("Playwright (optional browser)", True, "not installed; web_reader fallback in use", False)
    failures = 0
    for label, ok, detail, required in checks:
        if ok:
            console.print(f"[green]ok[/green]   {label}" + (f"  [dim]{detail}[/dim]" if detail else ""))
        else:
            style = "red" if required else "yellow"
            word = "fail" if required else "warn"
            console.print(f"[{style}]{word}[/{style}] {label}" + (f"  [dim]{detail}[/dim]" if detail else ""))
            failures += 1 if required else 0
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
async def dispatch(args: argparse.Namespace) -> int:
    command = args.command
    if command == "chat":
        return await cmd_chat(args)
    if command == "character":
        return await cmd_character(args)
    if command == "provider":
        return await cmd_provider(args)
    if command == "task":
        return await cmd_task(args)
    if command == "memory":
        return await cmd_memory(args)
    if command == "scheduler":
        return await cmd_scheduler(args)
    if command == "notify":
        return await cmd_notify(args)
    if command == "plugin":
        return await cmd_plugin(args)
    if command == "config":
        return await cmd_config(args)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "tui"):
        from amo_agent.tui.app import run_tui

        return run_tui(config_file=_config_arg(args))
    if args.command == "doctor":
        return cmd_doctor(args)
    try:
        return asyncio.run(dispatch(args))
    except KeyboardInterrupt:
        console.print("\nInterrupted.")
        return 130
    except (AmoError, ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
