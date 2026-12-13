"""TUI modal screens for providers, characters, tasks, memory and settings."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Label, ListItem, ListView, RichLog, Static, TextArea

from amo_agent.agents.character import Character, RoutineEntry
from amo_agent.core.config import SecurityConfig
from amo_agent.core.paths import exports_dir
from amo_agent.personality.models import PersonalityTraits
from amo_agent.providers.params import ModelParams


def _text(value: str, style: str | None = None) -> Text:
    return Text(value, style=style)


class ProviderScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self) -> None:
        super().__init__()
        self._names: list[str] = []

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Providers & models", classes="dialog-title"),
            Horizontal(
                Vertical(
                    Label("Profiles", classes="field-label"),
                    ListView(id="provider-list"),
                    classes="dialog-col",
                ),
                VerticalScroll(
                    Label("Model", classes="field-label"),
                    Input(id="provider-model", placeholder="e.g. gpt-4o-mini"),
                    Label("Base URL", classes="field-label"),
                    Input(id="provider-base", placeholder="https://api.openai.com/v1"),
                    Label("Preset (optional)", classes="field-label"),
                    Input(id="provider-preset", placeholder="parameter preset name"),
                    Label("API key (blank keeps the current value)", classes="field-label"),
                    Input(id="provider-key", password=True, placeholder="env:OPENAI_API_KEY"),
                    Label("Advanced parameters (JSON)", classes="field-label"),
                    TextArea(id="provider-params", classes="json-editor"),
                    Static("", id="provider-status", classes="muted"),
                    classes="dialog-col grow",
                ),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Save", id="provider-save", variant="primary"),
                Button("Use", id="provider-use"),
                Button("Test", id="provider-test"),
                Button("Close", id="provider-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        self._refresh()
        if not self.ctx.config.providers:
            self._status("No providers yet. Add one from the CLI: amo-agent-gr provider add ...", error=True)

    def _refresh(self) -> None:
        view = self.query_one("#provider-list", ListView)
        view.clear()
        self._names = list(self.ctx.config.providers)
        for name in self._names:
            marker = "*" if name == self.ctx.config.active_provider else " "
            view.append(ListItem(Label(f"{marker} {name}")))
        if self._names:
            self._load(self._names[0])

    def _selected(self) -> str | None:
        index = self.query_one("#provider-list", ListView).index
        if index is None or index >= len(self._names):
            return self._names[0] if self._names else None
        return self._names[index]

    def _load(self, name: str) -> None:
        provider = self.ctx.config.providers[name]
        self.query_one("#provider-model", Input).value = provider.model or ""
        self.query_one("#provider-base", Input).value = provider.base_url or ""
        self.query_one("#provider-preset", Input).value = provider.preset or ""
        self.query_one("#provider-key", Input).value = ""
        self.query_one("#provider-params", TextArea).load_text(
            json.dumps(provider.params.to_payload(), indent=2, ensure_ascii=False)
        )
        self._status(f"Editing {name} ({provider.type})")

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#provider-status", Static).update(_text(message, "red" if error else "green"))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "provider-list":
            name = self._selected()
            if name:
                self._load(name)

    async def _save(self) -> bool:
        name = self._selected()
        if not name:
            return False
        provider = self.ctx.config.providers[name]
        try:
            params = ModelParams.model_validate_json(
                self.query_one("#provider-params", TextArea).text.strip() or "{}"
            )
        except ValidationError as exc:
            self._status(f"Invalid parameters: {exc.errors()[0]['msg']}", error=True)
            return False
        provider.model = self.query_one("#provider-model", Input).value.strip() or None
        provider.base_url = self.query_one("#provider-base", Input).value.strip() or None
        provider.preset = self.query_one("#provider-preset", Input).value.strip() or None
        key = self.query_one("#provider-key", Input).value.strip()
        if key:
            provider.api_key = key
        provider.params = params
        self.ctx.save()
        await self.ctx.providers.invalidate(name)
        self._status(f"Saved {name}.")
        return True

    async def _test(self) -> None:
        name = self._selected()
        if not name:
            return
        if not await self._save():
            return
        self._status(f"Testing {name}...")
        result = await self.ctx.providers.test(name)
        self._status(result.message, error=not result.ok)

    async def _use(self) -> None:
        name = self._selected()
        if not name:
            return
        if not await self._save():
            return
        self.ctx.providers.switch(name)
        self.ctx.save()
        self._refresh()
        self._status(f"Active provider: {name}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "provider-save":
            self.run_worker(self._save(), group="provider", exclusive=True)
        elif event.button.id == "provider-test":
            self.run_worker(self._test(), group="provider", exclusive=True)
        elif event.button.id == "provider-use":
            self.run_worker(self._use(), group="provider", exclusive=True)
        elif event.button.id == "provider-close":
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


class CharacterScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self) -> None:
        super().__init__()
        self._ids: list[str] = []
        self._current: str | None = None
        self._delete_armed: str | None = None

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Characters", classes="dialog-title"),
            Horizontal(
                Vertical(
                    ListView(id="character-list"),
                    Horizontal(
                        Button("New", id="character-new"),
                        Button("Duplicate", id="character-duplicate"),
                        classes="button-row",
                    ),
                    classes="dialog-col",
                ),
                VerticalScroll(
                    Label("Name", classes="field-label"),
                    Input(id="character-name"),
                    Label("Age (adult, 22+)", classes="field-label"),
                    Input(id="character-age"),
                    Label("Interests (comma separated)", classes="field-label"),
                    Input(id="character-interests"),
                    Label("Communication style", classes="field-label"),
                    Input(id="character-style"),
                    Label("Relationship context", classes="field-label"),
                    Input(id="character-relationship"),
                    Label("Extra system prompt", classes="field-label"),
                    TextArea(id="character-system", classes="short-editor"),
                    Checkbox("Automatic personality adaptation", id="character-autoadapt", value=True),
                    Label("Proactivity (0-1)", classes="field-label"),
                    Input(id="character-proactivity"),
                    Label("Verbosity (concise/balanced/detailed)", classes="field-label"),
                    Input(id="character-verbosity"),
                    Label("Max tool rounds", classes="field-label"),
                    Input(id="character-tool-rounds"),
                    Checkbox("Allow tools", id="character-allow-tools", value=True),
                    Label("Per-character model parameters (JSON)", classes="field-label"),
                    TextArea(id="character-params", classes="short-editor"),
                    Label("Current traits (JSON, 0-1)", classes="field-label"),
                    TextArea(id="character-traits", classes="json-editor"),
                    Label("Daily routine (JSON list)", classes="field-label"),
                    TextArea(id="character-routines", classes="json-editor"),
                    Static("", id="character-status", classes="muted"),
                    classes="dialog-col grow",
                ),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Save", id="character-save", variant="primary"),
                Button("Activate", id="character-activate"),
                Button("Delete", id="character-delete", variant="error"),
                Button("Close", id="character-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        self._refresh()

    def _refresh(self, select: str | None = None) -> None:
        view = self.query_one("#character-list", ListView)
        view.clear()
        characters = self.ctx.characters.list()
        self._ids = [character.id for character in characters]
        for character in characters:
            marker = "*" if character.id == self.ctx.config.active_character else " "
            view.append(ListItem(Label(f"{marker} {character.name} ({character.age})")))
        target = select or self._current or (self._ids[0] if self._ids else None)
        if target and target in self._ids:
            self._load(target)

    def _selected(self) -> str | None:
        index = self.query_one("#character-list", ListView).index
        if index is None or index >= len(self._ids):
            return self._current or (self._ids[0] if self._ids else None)
        return self._ids[index]

    def _load(self, character_id: str) -> None:
        character = self.ctx.characters.get(character_id)
        if not character:
            return
        self._current = character_id
        self._delete_armed = None
        self.query_one("#character-name", Input).value = character.name
        self.query_one("#character-age", Input).value = str(character.age)
        self.query_one("#character-interests", Input).value = ", ".join(character.interests)
        self.query_one("#character-style", Input).value = character.communication_style
        self.query_one("#character-relationship", Input).value = character.relationship_context
        self.query_one("#character-system", TextArea).load_text(character.system_prompt)
        self.query_one("#character-autoadapt", Checkbox).value = (
            character.personality.auto_adapt and character.behavior.auto_adapt_personality
        )
        self.query_one("#character-proactivity", Input).value = str(character.behavior.proactivity)
        self.query_one("#character-verbosity", Input).value = character.behavior.verbosity
        self.query_one("#character-tool-rounds", Input).value = str(character.behavior.max_tool_rounds)
        self.query_one("#character-allow-tools", Checkbox).value = character.behavior.allow_tools
        self.query_one("#character-params", TextArea).load_text(
            json.dumps(character.params_override.to_payload(), indent=2)
        )
        self.query_one("#character-traits", TextArea).load_text(
            json.dumps(character.personality.current.model_dump(), indent=2)
        )
        self.query_one("#character-routines", TextArea).load_text(
            json.dumps([item.model_dump(mode="json") for item in character.daily_routine], indent=2)
        )
        self._status(f"Editing {character.name}")

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#character-status", Static).update(_text(message, "red" if error else "green"))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "character-list":
            selected = self._selected()
            if selected:
                self._load(selected)

    def _save(self) -> None:
        character_id = self._selected()
        character = self.ctx.characters.get(character_id) if character_id else None
        if not character:
            return
        try:
            character.name = self.query_one("#character-name", Input).value.strip()
            character.age = int(self.query_one("#character-age", Input).value.strip())
            character.interests = [
                item.strip()
                for item in self.query_one("#character-interests", Input).value.split(",")
                if item.strip()
            ]
            character.communication_style = self.query_one("#character-style", Input).value.strip()
            character.relationship_context = self.query_one("#character-relationship", Input).value.strip()
            character.system_prompt = self.query_one("#character-system", TextArea).text
            character.behavior.proactivity = max(
                0.0, min(1.0, float(self.query_one("#character-proactivity", Input).value or "0.5"))
            )
            verbosity = self.query_one("#character-verbosity", Input).value.strip() or "balanced"
            if verbosity not in ("concise", "balanced", "detailed"):
                raise ValueError("verbosity must be concise, balanced or detailed")
            character.behavior.verbosity = verbosity
            character.behavior.max_tool_rounds = max(
                0, min(12, int(self.query_one("#character-tool-rounds", Input).value or "4"))
            )
            character.behavior.allow_tools = self.query_one("#character-allow-tools", Checkbox).value
            character.params_override = ModelParams.from_payload(
                json.loads(self.query_one("#character-params", TextArea).text or "{}")
            )
            traits = PersonalityTraits.model_validate(
                json.loads(self.query_one("#character-traits", TextArea).text or "{}")
            )
            character.personality.current = traits
            routine_data = json.loads(self.query_one("#character-routines", TextArea).text or "[]")
            character.daily_routine = [RoutineEntry.model_validate(item) for item in routine_data]
        except (ValueError, ValidationError) as exc:
            self._status(f"Invalid value: {exc}", error=True)
            return
        auto = self.query_one("#character-autoadapt", Checkbox).value
        character.personality.auto_adapt = auto
        character.behavior.auto_adapt_personality = auto
        character = self.ctx.characters.update(character)
        self.ctx.scheduler.sync_character(character)
        if character.id == self.ctx.config.active_character:
            self.ctx.character = character
            self.app.reload_chat()  # type: ignore[attr-defined]
        self._refresh(character.id)
        self._status(f"Saved {character.name}.")

    def _activate(self) -> None:
        character_id = self._selected()
        if not character_id:
            return
        self.ctx.select_character(character_id)
        self._refresh(character_id)
        self.app.reload_chat()  # type: ignore[attr-defined]
        self._status("Character activated.")

    def _new(self) -> None:
        character = Character(name="New character", active=False)
        self.ctx.characters.create(character)
        self._refresh(character.id)

    def _duplicate(self) -> None:
        character_id = self._selected()
        if not character_id:
            return
        copy = self.ctx.characters.duplicate(character_id)
        self._refresh(copy.id)

    def _delete(self) -> None:
        character_id = self._selected()
        if not character_id:
            return
        if self._delete_armed != character_id:
            self._delete_armed = character_id
            self._status("Press Delete again to confirm permanent deletion.", error=True)
            return
        self.ctx.characters.delete(character_id)
        remaining = self.ctx.characters.list()
        if remaining:
            if character_id == self.ctx.config.active_character:
                self.ctx.select_character(remaining[0].id)
        else:
            created = self.ctx.characters.ensure_default()
            self.ctx.select_character(created.id)
        self._current = None
        self._refresh()
        self.app.reload_chat()  # type: ignore[attr-defined]
        self._status("Character deleted.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {
            "character-save": self._save,
            "character-activate": self._activate,
            "character-new": self._new,
            "character-duplicate": self._duplicate,
            "character-delete": self._delete,
            "character-close": lambda: self.dismiss(None),
        }
        handler = handlers.get(event.button.id or "")
        if handler:
            handler()

    def action_close(self) -> None:
        self.dismiss(None)


class TaskScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self) -> None:
        super().__init__()
        self._ids: list[str] = []

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Autonomous tasks", classes="dialog-title"),
            Horizontal(
                Vertical(ListView(id="task-list"), classes="dialog-col"),
                VerticalScroll(
                    RichLog(id="task-detail", markup=False),
                    classes="dialog-col grow",
                ),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Pause", id="task-pause"),
                Button("Resume", id="task-resume"),
                Button("Cancel", id="task-cancel", variant="error"),
                Button("Close", id="task-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        self._refresh()

    def _refresh(self, select: str | None = None) -> None:
        view = self.query_one("#task-list", ListView)
        view.clear()
        tasks = self.ctx.tasks.list(character_id=self.ctx.character.id, limit=50)
        self._ids = [task.id for task in tasks]
        for task in tasks:
            view.append(ListItem(Label(f"{task.status.value:<10} {task.objective[:38]}")))
        detail = self.query_one("#task-detail", RichLog)
        detail.clear()
        if not tasks:
            detail.write(_text("No tasks for this character.", "dim"))
            return
        target = select if select in self._ids else self._ids[0]
        self._show(target)

    def _selected(self) -> str | None:
        index = self.query_one("#task-list", ListView).index
        if index is None or index >= len(self._ids):
            return self._ids[0] if self._ids else None
        return self._ids[index]

    def _show(self, task_id: str) -> None:
        task = self.ctx.tasks.get(task_id)
        detail = self.query_one("#task-detail", RichLog)
        detail.clear()
        if not task:
            return
        detail.write(_text(f"{task.objective}\n", "bold"))
        detail.write(
            _text(
                f"status={task.status.value}  iterations={task.iterations}  tokens={task.tokens_used}/"
                f"{task.token_budget}  id={task.id}\n",
                "dim",
            )
        )
        if task.plan:
            detail.write(_text(f"Plan:\n{task.plan}\n", "cyan"))
        for step in task.steps[-40:]:
            label = f"{step.index:>3} {step.kind:<10}"
            if step.tool:
                label += f" {step.tool}"
            detail.write(_text(label, "green" if step.ok is not False else "red"))
            if step.content:
                detail.write(_text(f"    {step.content[:400]}"))
            if step.result:
                detail.write(_text(f"    -> {step.result[:400]}", "dim"))
        if task.result:
            detail.write(_text(f"\nResult:\n{task.result}", "bold green"))
        if task.error:
            detail.write(_text(f"\nError: {task.error}", "red"))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "task-list":
            selected = self._selected()
            if selected:
                self._show(selected)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        task_id = self._selected()
        if not task_id:
            return
        if event.button.id == "task-pause":
            self.ctx.runtime.pause(task_id)
        elif event.button.id == "task-resume":
            self.ctx.runtime.resume(task_id)
        elif event.button.id == "task-cancel":
            self.ctx.runtime.cancel(task_id)
        elif event.button.id == "task-close":
            self.dismiss(None)
            return
        self._refresh(task_id)

    def action_close(self) -> None:
        self.dismiss(None)


class MemoryScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self) -> None:
        super().__init__()
        self._ids: list[str] = []

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Long-term memory", classes="dialog-title"),
            Horizontal(
                Input(id="memory-query", placeholder="Search this character's memories..."),
                Button("Search", id="memory-search", variant="primary"),
                classes="search-row",
            ),
            Horizontal(
                Vertical(ListView(id="memory-list"), classes="dialog-col"),
                VerticalScroll(
                    RichLog(id="memory-detail", markup=False),
                    Label("Add a memory", classes="field-label"),
                    TextArea(id="memory-new", classes="short-editor"),
                    Horizontal(
                        Input(id="memory-category", placeholder="category (user)", classes="small-input"),
                        Input(id="memory-importance", placeholder="importance 0-1", classes="small-input"),
                        classes="search-row",
                    ),
                    classes="dialog-col grow",
                ),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Add", id="memory-add", variant="primary"),
                Button("Delete", id="memory-delete", variant="error"),
                Button("Export", id="memory-export"),
                Button("Close", id="memory-close"),
                classes="button-row",
            ),
            Static("", id="memory-status", classes="muted"),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        self._refresh()

    def _refresh(self, query: str | None = None) -> None:
        view = self.query_one("#memory-list", ListView)
        view.clear()
        if query:
            memories = self.ctx.memory.search(self.ctx.character.id, query, limit=50)
        else:
            memories = self.ctx.memory.list(self.ctx.character.id, limit=50)
        self._ids = [item["id"] for item in memories]
        for item in memories:
            view.append(ListItem(Label(f"[{item['category']}] {item['content'][:52]}")))
        detail = self.query_one("#memory-detail", RichLog)
        detail.clear()
        if not memories:
            detail.write(_text("No memories. Chat with the character or add one below.", "dim"))
        else:
            self._show(memories[0]["id"])

    def _selected(self) -> str | None:
        index = self.query_one("#memory-list", ListView).index
        if index is None or index >= len(self._ids):
            return self._ids[0] if self._ids else None
        return self._ids[index]

    def _show(self, memory_id: str) -> None:
        memory = self.ctx.memory.get(self.ctx.character.id, memory_id)
        detail = self.query_one("#memory-detail", RichLog)
        detail.clear()
        if not memory:
            return
        detail.write(_text(f"[{memory['category']}] importance={memory['importance']:.2f}\n", "cyan"))
        detail.write(_text(memory["content"] + "\n"))
        detail.write(
            _text(
                f"source={memory['source']} created={memory['created_at']} accessed={memory['access_count']}x\n"
                f"id={memory['id']} metadata={json.dumps(memory['metadata'], ensure_ascii=False)}",
                "dim",
            )
        )

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#memory-status", Static).update(_text(message, "red" if error else "green"))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "memory-list":
            selected = self._selected()
            if selected:
                self._show(selected)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "memory-query":
            self._refresh(event.value.strip() or None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "memory-search":
            self._refresh(self.query_one("#memory-query", Input).value.strip() or None)
        elif button == "memory-add":
            content = self.query_one("#memory-new", TextArea).text.strip()
            category = self.query_one("#memory-category", Input).value.strip() or "user"
            try:
                importance = float(self.query_one("#memory-importance", Input).value.strip() or "0.6")
            except ValueError:
                self._status("Importance must be a number.", error=True)
                return
            memory_id = self.ctx.memory.add(
                self.ctx.character.id, content, category, importance=importance, source="tui"
            )
            if memory_id:
                self.query_one("#memory-new", TextArea).load_text("")
                self._refresh()
                self._status("Memory stored.")
            else:
                self._status("Memory was not stored (content too short).", error=True)
        elif button == "memory-delete":
            memory_id = self._selected()
            if memory_id and self.ctx.memory.delete(self.ctx.character.id, memory_id):
                self._refresh()
                self._status("Memory deleted.")
        elif button == "memory-export":
            items = self.ctx.memory.export(self.ctx.character.id)
            target = exports_dir() / f"memory-{self.ctx.character.name}.json"
            target.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            self._status(f"Exported to {target}")
        elif button == "memory-close":
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


class SettingsScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "close", "Close")]

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Settings", classes="dialog-title"),
            VerticalScroll(
                Static("", id="settings-paths", classes="muted"),
                Label("Quiet hours", classes="field-label"),
                Horizontal(
                    Checkbox("Enabled", id="quiet-enabled"),
                    Input(id="quiet-start", placeholder="22:00", classes="small-input"),
                    Input(id="quiet-end", placeholder="08:00", classes="small-input"),
                    classes="search-row",
                ),
                Checkbox("Scheduler enabled", id="scheduler-enabled"),
                Label("Daily API budget (tokens, 0 = unlimited)", classes="field-label"),
                Input(id="daily-budget"),
                Label("Permissions (JSON: allow / ask / deny)", classes="field-label"),
                TextArea(id="permissions-json", classes="json-editor"),
                Static("", id="settings-status", classes="muted"),
            ),
            Horizontal(
                Button("Save", id="settings-save", variant="primary"),
                Button("Close", id="settings-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        config = self.ctx.config
        quiet = config.notifications.quiet_hours
        self.query_one("#settings-paths", Static).update(
            _text(f"Config: {self.ctx.config_file}\nData:   {self.ctx.db.path.parent}", "dim")
        )
        self.query_one("#quiet-enabled", Checkbox).value = quiet.enabled
        self.query_one("#quiet-start", Input).value = quiet.start
        self.query_one("#quiet-end", Input).value = quiet.end
        self.query_one("#scheduler-enabled", Checkbox).value = config.scheduler.enabled
        self.query_one("#daily-budget", Input).value = str(config.scheduler.daily_api_budget)
        self.query_one("#permissions-json", TextArea).load_text(
            json.dumps(config.security.permissions, indent=2)
        )

    def _save(self) -> None:
        config = self.ctx.config
        try:
            budget = int(self.query_one("#daily-budget", Input).value.strip() or "0")
            permissions = json.loads(self.query_one("#permissions-json", TextArea).text or "{}")
            validated = SecurityConfig.model_validate(
                {**config.security.model_dump(), "permissions": permissions}
            )
        except (ValueError, ValidationError) as exc:
            self.query_one("#settings-status", Static).update(_text(f"Invalid value: {exc}", "red"))
            return
        quiet = config.notifications.quiet_hours
        quiet.enabled = self.query_one("#quiet-enabled", Checkbox).value
        quiet.start = self.query_one("#quiet-start", Input).value.strip() or quiet.start
        quiet.end = self.query_one("#quiet-end", Input).value.strip() or quiet.end
        config.scheduler.enabled = self.query_one("#scheduler-enabled", Checkbox).value
        config.scheduler.daily_api_budget = budget
        config.security.permissions = validated.permissions
        self.ctx.save()
        self.query_one("#settings-status", Static).update(_text("Settings saved.", "green"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-save":
            self._save()
        elif event.button.id == "settings-close":
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


class ConversationScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self) -> None:
        super().__init__()
        self._ids: list[str] = []
        self._delete_armed: str | None = None

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Conversations", classes="dialog-title"),
            Horizontal(
                Vertical(ListView(id="conversation-list"), classes="dialog-col"),
                VerticalScroll(RichLog(id="conversation-detail", markup=False), classes="dialog-col grow"),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Open", id="conversation-open", variant="primary"),
                Button("New", id="conversation-new"),
                Button("Archive", id="conversation-archive"),
                Button("Delete", id="conversation-delete", variant="error"),
                Button("Close", id="conversation-close"),
                classes="button-row",
            ),
            Static("", id="conversation-status", classes="muted"),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        self._refresh()

    def _refresh(self, select: str | None = None) -> None:
        view = self.query_one("#conversation-list", ListView)
        view.clear()
        conversations = self.ctx.conversations.list(self.ctx.character.id, include_archived=True, limit=100)
        self._ids = [conversation.id for conversation in conversations]
        for conversation in conversations:
            current = getattr(self.app, "conversation", None)
            marker = ">" if current and conversation.id == current.id else " "
            archived = " [archived]" if conversation.archived else ""
            view.append(ListItem(Label(f"{marker} {conversation.title[:40]}{archived}")))
        detail = self.query_one("#conversation-detail", RichLog)
        detail.clear()
        if not conversations:
            detail.write(_text("No conversations yet.", "dim"))
            return
        target = select if select in self._ids else self._ids[0]
        self._show(target)

    def _selected(self) -> str | None:
        index = self.query_one("#conversation-list", ListView).index
        if index is None or index >= len(self._ids):
            return self._ids[0] if self._ids else None
        return self._ids[index]

    def _show(self, conversation_id: str) -> None:
        conversation = self.ctx.conversations.get(conversation_id, self.ctx.character.id)
        detail = self.query_one("#conversation-detail", RichLog)
        detail.clear()
        if not conversation:
            return
        messages = self.ctx.conversations.messages(conversation_id, self.ctx.character.id, limit=20)
        detail.write(_text(f"{conversation.title}\n", "bold"))
        detail.write(_text(f"id={conversation.id} updated={conversation.updated_at}\n", "dim"))
        for message in messages:
            style = "green" if message.role == "user" else "cyan" if message.role == "assistant" else "dim"
            detail.write(_text(f"{message.role}: ", style))
            detail.write(_text((message.content or "")[:600] + "\n"))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "conversation-list":
            selected = self._selected()
            if selected:
                self._show(selected)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        conversation_id = self._selected()
        button = event.button.id
        if button == "conversation-close":
            self.dismiss(None)
            return
        if button == "conversation-new":
            self.app.action_new_conversation()  # type: ignore[attr-defined]
            self.dismiss(None)
            return
        if not conversation_id:
            return
        if button == "conversation-open":
            self.app.open_conversation(conversation_id)  # type: ignore[attr-defined]
            self.dismiss(None)
        elif button == "conversation-archive":
            self.ctx.conversations.archive(conversation_id, self.ctx.character.id)
            self._refresh()
        elif button == "conversation-delete":
            if self._delete_armed != conversation_id:
                self._delete_armed = conversation_id
                self.query_one("#conversation-status", Static).update(
                    _text("Press Delete again to confirm.", "red")
                )
                return
            self.ctx.conversations.delete(conversation_id, self.ctx.character.id)
            if getattr(self.app, "conversation", None) and self.app.conversation.id == conversation_id:
                self.app.conversation = None  # type: ignore[attr-defined]
                self.app.reload_chat()  # type: ignore[attr-defined]
            self._delete_armed = None
            self._refresh()

    def action_close(self) -> None:
        self.dismiss(None)
