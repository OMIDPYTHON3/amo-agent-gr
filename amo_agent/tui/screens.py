"""TUI modal screens: providers, models, parameters, characters, tasks, memory,
conversations and settings.

Every screen edits state through the app context and saves it to config or the
database; the user never has to edit JSON by hand.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import ValidationError
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Select,
    Static,
    TextArea,
)

from amo_agent.agents.character import Character, RoutineEntry
from amo_agent.core.config import PERMISSIONS, ProviderConfig
from amo_agent.core.paths import exports_dir
from amo_agent.personality.models import TRAIT_NAMES, PersonalityTraits
from amo_agent.providers.params import ModelParams
from amo_agent.scheduler.activities import ACTIVITY_LABELS
from amo_agent.tui.widgets import (
    ConfirmScreen,
    FilterableList,
    KeyValueEditor,
    LabeledInput,
    ParamsForm,
)

PROVIDER_TYPE_GUIDE: dict[str, tuple[str, str, str]] = {
    "openai": ("OpenAI", "https://api.openai.com/v1", "API key from platform.openai.com"),
    "anthropic": ("Anthropic", "https://api.anthropic.com", "API key from console.anthropic.com"),
    "gemini": ("Google Gemini", "https://generativelanguage.googleapis.com", "API key from Google AI Studio"),
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1", "Key from openrouter.ai (free models included)"),
    "ollama": ("Ollama (local)", "http://127.0.0.1:11434/v1", "Local server, no key required"),
    "openai_compatible": (
        "OpenAI-compatible",
        "http://127.0.0.1:8080/v1",
        "Any server exposing an OpenAI-compatible /v1 API",
    ),
    "custom": ("Custom HTTP", "https://your-server.example", "Fully custom HTTP JSON API"),
}

# Default auth strategy per provider type.
PROVIDER_AUTH: dict[str, str] = {
    "openai": "bearer",
    "anthropic": "bearer",
    "gemini": "query",
    "openrouter": "bearer",
    "ollama": "none",
    "openai_compatible": "bearer",
    "custom": "bearer",
}

PROVIDER_ORDER = ["openai", "anthropic", "gemini", "openrouter", "ollama", "openai_compatible", "custom"]


def _text(value: str, style: str | None = None) -> Text:
    return Text(value, style=style)


# ---------------------------------------------------------------------------
# Provider wizard (guided "Add a provider")
# ---------------------------------------------------------------------------
class ProviderWizardScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self) -> None:
        super().__init__()
        self._type: str | None = None
        self._saved: bool = False

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Add a provider", classes="dialog-title"),
            Horizontal(
                Vertical(
                    Label("1 · Choose a provider type", classes="field-label"),
                    ListView(id="wizard-type", classes="tall-list"),
                    classes="dialog-col",
                ),
                VerticalScroll(
                    LabeledInput("Name", placeholder="e.g. my-openai", input_id="wizard-name"),
                    LabeledInput(
                        "API base URL",
                        placeholder="https://api.openai.com/v1",
                        hint="Leave blank to use the type default",
                        input_id="wizard-base",
                    ),
                    LabeledInput(
                        "API key",
                        password=True,
                        placeholder="sk-... or env:MY_KEY",
                        hint="Can reference an environment variable: env:NAME",
                        input_id="wizard-key",
                    ),
                    Label("Auth type", classes="field-label"),
                    Select(
                        [
                            ("None", "none"),
                            ("Bearer token", "bearer"),
                            ("Custom header", "header"),
                            ("Query parameter", "query"),
                            ("Basic auth", "basic"),
                        ],
                        id="wizard-auth",
                        classes="select-field",
                    ),
                    LabeledInput(
                        "Auth header name",
                        placeholder="Authorization",
                        input_id="wizard-auth-header",
                    ),
                    Label("Custom headers", classes="field-label"),
                    KeyValueEditor(id="wizard-headers", key_label="Header", value_label="Value"),
                    Label("Model (optional now, can discover later)", classes="field-label"),
                    Horizontal(
                        Input(placeholder="e.g. gpt-4o-mini", id="wizard-model", classes="grow"),
                        Button("Discover", id="wizard-discover", variant="primary"),
                        classes="search-row",
                    ),
                    Static("", id="wizard-status", classes="muted"),
                    classes="dialog-col grow",
                ),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Create provider", id="wizard-create", variant="primary"),
                Button("Create & test", id="wizard-create-test"),
                Button("Cancel", id="wizard-cancel"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        view = self.query_one("#wizard-type", ListView)
        for type_name in PROVIDER_ORDER:
            label, _url, _desc = PROVIDER_TYPE_GUIDE[type_name]
            view.append(ListItem(Label(f"{label:<22} {type_name}")))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != "wizard-type":
            return
        index = event.list_view.index
        if index is not None and index < len(PROVIDER_ORDER):
            self._choose_type(PROVIDER_ORDER[index])

    def _choose_type(self, type_name: str) -> None:
        self._type = type_name
        label, default_url, _desc = PROVIDER_TYPE_GUIDE[type_name]
        base = self.query_one("#wizard-base", Input)
        if not base.value.strip():
            base.value = default_url
        if not self.query_one("#wizard-name", Input).value.strip():
            self.query_one("#wizard-name", Input).value = type_name.replace("_", "-")
        self.query_one("#wizard-auth", Select).value = PROVIDER_AUTH.get(type_name, "bearer")
        self._status(f"Provider type: {label}")

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#wizard-status", Static).update(_text(message, "red" if error else "green"))

    def _collect(self) -> ProviderConfig:
        name = self.query_one("#wizard-name", Input).value.strip()
        if not name:
            raise ValueError("A provider name is required")
        if name in self.ctx.config.providers:
            raise ValueError(f"A provider named {name!r} already exists")
        if not self._type:
            raise ValueError("Choose a provider type from the list on the left")
        base_url = self.query_one("#wizard-base", Input).value.strip() or None
        key = self.query_one("#wizard-key", Input).value.strip() or None
        model = self.query_one("#wizard-model", Input).value.strip() or None
        headers = dict(self.query_one("#wizard-headers", KeyValueEditor).rows())
        headers = {k.strip(): v for k, v in headers.items() if k.strip()}
        provider = ProviderConfig(
            name=name,
            type=self._type,
            base_url=base_url,
            api_key=key,
            model=model,
            headers=headers,
        )
        provider.auth.type = str(self.query_one("#wizard-auth", Select).value)  # type: ignore[arg-type]
        header_name = self.query_one("#wizard-auth-header", Input).value.strip()
        if header_name:
            provider.auth.header = header_name
        return provider

    async def _discover(self) -> None:
        if not self._type:
            self._status("Choose a provider type first", error=True)
            return
        name = self.query_one("#wizard-name", Input).value.strip() or "wizard"
        if name in self.ctx.config.providers:
            name = f"{name}-tmp"
        provider = self._collect()
        provider.name = name
        self.ctx.config.providers[name] = provider
        try:
            self._status("Discovering models...")
            models = await self.ctx.providers.list_models(name)
            if models:
                self.query_one("#wizard-model", Input).value = models[0]
                self._status(f"Found {len(models)} models; first one selected: {models[0]}. Edit it or discover again.")
            else:
                self._status("Discovery returned no models. Type a model id manually.")
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self._status(f"Discovery failed: {exc}", error=True)
        finally:
            self.ctx.config.providers.pop(name, None)

    async def _save(self, *, test: bool) -> bool:
        try:
            provider = self._collect()
        except ValueError as exc:
            self._status(str(exc), error=True)
            return False
        self.ctx.providers.add(provider, activate=True)
        self.ctx.save()
        self._saved = True
        self._status(f"Created provider {provider.name}.")
        if test:
            result = await self.ctx.providers.test(provider.name)
            self._status(result.message, error=not result.ok)
        return True

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "wizard-cancel":
            self.dismiss(None)
        elif button == "wizard-discover":
            self.run_worker(self._discover(), group="wizard", exclusive=True)
        elif button == "wizard-create":
            async def run() -> None:
                if await self._save(test=False):
                    self.dismiss(None)
            self.run_worker(run(), group="wizard", exclusive=True)
        elif button == "wizard-create-test":
            async def run() -> None:
                if await self._save(test=True):
                    self.dismiss(None)
            self.run_worker(run(), group="wizard", exclusive=True)

    def action_cancel(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Provider management
# ---------------------------------------------------------------------------
class ProviderScreen(ModalScreen[None]):
    """Manage, add, edit, test and switch providers, models and parameters."""

    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self) -> None:
        super().__init__()
        self._current: str | None = None

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Providers", classes="dialog-title"),
            Horizontal(
                Vertical(
                    FilterableList(id="provider-pane", list_id="provider-list", placeholder="Search providers..."),
                    Button("+ New provider", id="provider-new", variant="primary"),
                    classes="dialog-col",
                ),
                VerticalScroll(
                    LabeledInput("Name", input_id="provider-name"),
                    Label("Provider type (fixed once created)", classes="field-label"),
                    Static("", id="provider-type", classes="muted"),
                    LabeledInput("API base URL", placeholder="https://api.openai.com/v1", input_id="provider-base"),
                    LabeledInput("API path", placeholder="(type default)", hint="For custom APIs, e.g. /v1/chat/completions", input_id="provider-api-path"),
                    LabeledInput("Preset", placeholder="(none)", hint="Reusable parameter preset", input_id="provider-preset"),
                    Label("Model", classes="field-label"),
                    Horizontal(
                        Input(placeholder="model id", id="provider-model", classes="grow"),
                        Button("Discover", id="provider-discover", variant="primary"),
                        Button("Use", id="provider-model-use"),
                        classes="search-row",
                    ),
                    LabeledInput(
                        "API key",
                        password=True,
                        placeholder="blank keeps current · env:MY_KEY",
                        hint="Store as env:NAME to avoid saving secrets",
                        input_id="provider-key",
                    ),
                    Label("Auth type", classes="field-label"),
                    Select(
                        [
                            ("None", "none"),
                            ("Bearer token", "bearer"),
                            ("Custom header", "header"),
                            ("Query parameter", "query"),
                            ("Basic auth", "basic"),
                        ],
                        id="provider-auth-type",
                        classes="select-field",
                    ),
                    LabeledInput("Auth header", placeholder="Authorization", input_id="provider-auth-header"),
                    LabeledInput("Timeout (seconds)", placeholder="120", input_id="provider-timeout"),
                    Checkbox("Stream responses", id="provider-streaming", value=True),
                    Checkbox("Tool calling", id="provider-tool-calling", value=True),
                    Checkbox("Model discovery", id="provider-discovery", value=True),
                    Label("Custom headers", classes="field-label"),
                    KeyValueEditor(id="provider-headers", key_label="Header", value_label="Value"),
                    Label("Advanced (custom providers)", classes="field-label"),
                    Label("Message format", classes="field-label"),
                    Select(
                        [
                            ("OpenAI", "openai"),
                            ("Anthropic", "anthropic"),
                            ("Plain", "plain"),
                        ],
                        id="provider-message-format",
                        classes="select-field",
                    ),
                    LabeledInput("Models listing path", placeholder="(default /models)", input_id="provider-models-path"),
                    LabeledInput("HTTP method", placeholder="POST", input_id="provider-http-method"),
                    LabeledInput("Supported params", placeholder="* or comma list", hint="* passes every parameter through", input_id="provider-supported-params"),
                    Static("", id="provider-status", classes="muted"),
                    classes="dialog-col grow",
                ),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Save", id="provider-save", variant="primary"),
                Button("Test", id="provider-test"),
                Button("Make active", id="provider-use"),
                Button("Models", id="provider-models"),
                Button("Parameters", id="provider-params"),
                Button("Duplicate", id="provider-duplicate"),
                Button("Enable/disable", id="provider-toggle"),
                Button("Delete", id="provider-delete", variant="error"),
                Button("Close", id="provider-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        self._refresh()

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#provider-status", Static).update(_text(message, "red" if error else "green"))

    def _selected(self) -> str | None:
        name = self.query_one("#provider-pane", FilterableList).selected_text()
        if name is not None:
            return name.split("  ")[0].strip()
        return None

    def _refresh(self, select: str | None = None) -> None:
        flow = self.ctx.config.providers
        items: list[str] = []
        for name, provider in flow.items():
            active = "●" if name == self.ctx.config.active_provider else "○"
            state = "on " if provider.enabled else "off"
            model = provider.model or "no model"
            items.append(f"{active} {name}  [{state}] {provider.type}/{model}")
        self.query_one("#provider-pane", FilterableList).set_items(items)
        names = list(flow)
        target = select if select and select in flow else (self._current if self._current in flow else (names[0] if names else None))
        if target:
            self._current = target
            self._load(target)
            self.query_one("#provider-pane", FilterableList).set_items(items)
            view = self.query_one("#provider-list", ListView)
            for index, item in enumerate(items):
                if item.lstrip().lstrip("●○ ").split("  ")[0].strip() == target:
                    view.index = index
                    break

    def _load(self, name: str) -> None:
        provider = self.ctx.config.providers[name]
        self._current = name
        self.query_one("#provider-name", Input).value = provider.name
        self.query_one("#provider-type", Static).update(_text(f"{provider.type} — {PROVIDER_TYPE_GUIDE.get(provider.type, ('', '', ''))[0]}"))
        self.query_one("#provider-base", Input).value = provider.base_url or ""
        self.query_one("#provider-api-path", Input).value = provider.api_path or ""
        self.query_one("#provider-preset", Input).value = provider.preset or ""
        self.query_one("#provider-model", Input).value = provider.model or ""
        self.query_one("#provider-key", Input).value = ""
        self.query_one("#provider-auth-type", Select).value = provider.auth.type  # type: ignore[arg-type]
        self.query_one("#provider-auth-header", Input).value = provider.auth.header
        self.query_one("#provider-timeout", Input).value = str(provider.timeout)
        self.query_one("#provider-streaming", Checkbox).value = provider.streaming
        self.query_one("#provider-tool-calling", Checkbox).value = provider.tool_calling
        self.query_one("#provider-discovery", Checkbox).value = provider.model_discovery
        self.query_one("#provider-headers", KeyValueEditor).set_rows(provider.headers)
        self.query_one("#provider-message-format", Select).value = provider.message_format  # type: ignore[arg-type]
        self.query_one("#provider-models-path", Input).value = provider.models_path or ""
        self.query_one("#provider-http-method", Input).value = provider.http_method
        self.query_one("#provider-supported-params", Input).value = ",".join(provider.supported_params or []) if provider.supported_params else ""
        state = "active" if name == self.ctx.config.active_provider else "inactive"
        enabled = "enabled" if provider.enabled else "disabled"
        self._status(f"Editing {name} ({state}, {enabled}). Save before using Test/Models/Parameters.")

    def _collect(self) -> tuple[ProviderConfig, str]:
        name = self.query_one("#provider-name", Input).value.strip()
        if not name:
            raise ValueError("Provider name is required")
        provider = self.ctx.config.providers.get(self._current or name)
        if provider is None:
            raise ValueError("Select a provider to edit first")
        if name != provider.name:
            raise ValueError("Rename by duplicating or deleting + recreating")
        provider.base_url = self.query_one("#provider-base", Input).value.strip() or None
        provider.api_path = self.query_one("#provider-api-path", Input).value.strip() or None
        provider.preset = self.query_one("#provider-preset", Input).value.strip() or None
        provider.model = self.query_one("#provider-model", Input).value.strip() or None
        key = self.query_one("#provider-key", Input).value.strip()
        if key:
            provider.api_key = key
        provider.auth.type = str(self.query_one("#provider-auth-type", Select).value)  # type: ignore[arg-type]
        provider.auth.header = self.query_one("#provider-auth-header", Input).value.strip() or "Authorization"
        try:
            provider.timeout = float(self.query_one("#provider-timeout", Input).value.strip() or "120")
        except ValueError:
            raise ValueError("Timeout must be a number") from None
        if not (0 < provider.timeout <= 600):
            raise ValueError("Timeout must be between 0 and 600 seconds")
        provider.streaming = self.query_one("#provider-streaming", Checkbox).value
        provider.tool_calling = self.query_one("#provider-tool-calling", Checkbox).value
        provider.model_discovery = self.query_one("#provider-discovery", Checkbox).value
        provider.headers = {k.strip(): v for k, v in self.query_one("#provider-headers", KeyValueEditor).rows() if k.strip()}
        provider.message_format = str(self.query_one("#provider-message-format", Select).value)  # type: ignore[arg-type]
        provider.models_path = self.query_one("#provider-models-path", Input).value.strip() or None
        provider.http_method = self.query_one("#provider-http-method", Input).value.strip() or "POST"
        raw_params = self.query_one("#provider-supported-params", Input).value.strip()
        provider.supported_params = [item.strip() for item in raw_params.split(",") if item.strip()] if raw_params and raw_params != "*" else None
        if raw_params == "*":
            provider.supported_params = ["*"]
        return provider, name

    async def _save(self) -> bool:
        try:
            provider, _name = self._collect()
        except ValueError as exc:
            self._status(str(exc), error=True)
            return False
        self.ctx.save()
        await self.ctx.providers.invalidate(provider.name)
        self._status(f"Saved {provider.name}.")
        return True

    async def _test(self) -> None:
        if not await self._save():
            return
        name = self._current or ""
        self._status(f"Testing {name}...")
        result = await self.ctx.providers.test(name)
        if result.ok and result.models:
            self._refresh(name)
        self._status(result.message, error=not result.ok)

    async def _make_active(self) -> None:
        if not await self._save():
            return
        name = self._current or ""
        self.ctx.providers.switch(name)
        self.ctx.save()
        await self.ctx.providers.invalidate(name)
        self._refresh(name)
        self.app.reload_chat()  # type: ignore[attr-defined]
        self._status(f"Active provider: {name}")

    async def _discover_models(self) -> None:
        if not await self._save():
            return
        name = self._current or ""
        self._status(f"Discovering models for {name}...")
        try:
            models = await self.ctx.providers.list_models(name)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self._status(f"Discovery failed: {exc}", error=True)
            return
        if not models:
            self._status("No models reported. Enter the model id manually.", error=True)
            return
        self.app.push_screen(ModelScreen(name, models=models))  # type: ignore[attr-defined]

    def _status_requires_save(self) -> bool:
        self._status("Save the provider before using models / parameters.", error=True)
        return False

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "provider-list":
            name = self._selected()
            if name:
                self._load(name)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        pass

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "provider-close":
            self.dismiss(None)
        elif button == "provider-new":
            self.app.push_screen(ProviderWizardScreen(), callback=lambda _: self._refresh())  # type: ignore[attr-defined]
        elif button == "provider-save":
            self.run_worker(self._save(), group="provider", exclusive=True)
        elif button == "provider-test":
            self.run_worker(self._test(), group="provider", exclusive=True)
        elif button == "provider-use":
            self.run_worker(self._make_active(), group="provider", exclusive=True)
        elif button == "provider-discover":
            self.run_worker(self._discover_models(), group="provider", exclusive=True)
        elif button == "provider-model-use":
            self.run_worker(self._open_models(), group="provider", exclusive=True)
        elif button == "provider-models":
            self.run_worker(self._open_models(), group="provider", exclusive=True)
        elif button == "provider-params":
            self.run_worker(self._open_params(), group="provider", exclusive=True)
        elif button == "provider-duplicate":
            self._duplicate()
        elif button == "provider-toggle":
            self._toggle()
        elif button == "provider-delete":
            self._delete_armed()

    async def _open_models(self) -> None:
        if not await self._save():
            return
        name = self._current or ""
        self.app.push_screen(ModelScreen(name))  # type: ignore[attr-defined]

    async def _open_params(self) -> None:
        if not await self._save():
            return
        name = self._current or ""
        self.app.push_screen(ModelParamsScreen(name) if name else SettingsScreen())  # type: ignore[attr-defined]

    def _duplicate(self) -> None:
        name = self._current
        if not name:
            return
        config = self.ctx.config.providers[name]
        copy = config.model_copy(deep=True)
        copy.name = f"{config.name} copy"
        copy.enabled = True
        self.ctx.config.providers[copy.name] = copy
        self.ctx.save()
        self._refresh(copy.name)
        self._status(f"Duplicated as {copy.name}")

    def _toggle(self) -> None:
        name = self._current
        if not name:
            return
        provider = self.ctx.config.providers[name]
        provider.enabled = not provider.enabled
        self.ctx.save()
        asyncio.create_task(self.ctx.providers.invalidate(name))
        if not provider.enabled and name == self.ctx.config.active_provider:
            others = [item for item in self.ctx.config.providers if item != name and self.ctx.config.providers[item].enabled]
            if others:
                self.ctx.providers.switch(others[0])
                self.ctx.save()
                self.app.reload_chat()  # type: ignore[attr-defined]
        self._refresh(name)
        self._status(f"{name} is now {'enabled' if provider.enabled else 'disabled'}")

    def _delete_armed(self) -> None:
        name = self._current
        if not name:
            return
        self.app.push_screen(  # type: ignore[attr-defined]
            ConfirmScreen(
                f"Delete provider {name!r}?",
                note="This removes the connection and its stored API key from config.",
            ),
            callback=self._delete_confirmed,
        )

    def _delete_confirmed(self, ok: bool | None) -> None:
        if not ok:
            self._status("Deletion cancelled.")
            return
        name = self._current or ""
        was_active = name == self.ctx.config.active_provider
        self.ctx.providers.remove(name)
        self.ctx.save()
        self.app.reload_chat()  # type: ignore[attr-defined]
        self._current = None
        self._refresh()
        self._status(f"Deleted {name}." + (" Active provider changed." if was_active else ""))

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
class ModelScreen(ModalScreen[None]):
    """Pick a model for the active provider (optionally per character).

    Models can be discovered through the provider API or typed manually.
    The selection is persisted in config; nothing is ever picked silently.
    """

    BINDINGS = [Binding("escape", "close", "Close"), Binding("enter", "select", "Select", show=False)]

    def __init__(self, provider_name: str, *, character: Character | None = None, models: list[str] | None = None) -> None:
        super().__init__()
        self.provider_name = provider_name
        self.character = character
        self._models = models or []

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label(f"Model — {self.provider_name}", classes="dialog-title"),
            VerticalScroll(
                Static("", id="model-current", classes="muted"),
                Label("Search models", classes="field-label"),
                FilterableList(id="model-pane", list_id="model-list", placeholder="Type to filter..."),
                Label("Or enter a model id manually", classes="field-label"),
                Input(placeholder="gpt-4o-mini", id="model-manual"),
                Checkbox(
                    f"Apply to character {self.character.name} only" if self.character else "Apply to active provider only",
                    id="model-character",
                    value=bool(self.character),
                ),
                Static("", id="model-status", classes="muted"),
            ),
            Horizontal(
                Button("Discover models", id="model-discover", variant="primary"),
                Button("Select highlighted", id="model-select", variant="primary"),
                Button("Use manual id", id="model-manual-use"),
                Button("Close", id="model-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        provider = self.ctx.config.providers.get(self.provider_name)
        current = (self.character.model_override if self.character else None) or (provider.model if provider else None)
        self.query_one("#model-current", Static).update(
            _text(f"Provider: {self.provider_name}\nCurrently selected: {current or '(none)'}", "dim")
        )
        if self._models:
            self.query_one("#model-pane", FilterableList).set_items(self._models)
            self._status(f"{len(self._models)} models available from the last discovery.")

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#model-status", Static).update(_text(message, "red" if error else "green"))

    async def _discover(self) -> None:
        self._status("Discovering models...")
        try:
            models = await self.ctx.providers.list_models(self.provider_name)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self._status(f"Discovery failed: {exc}", error=True)
            return
        self._models = models
        if not models:
            self._status("No models reported. Enter one manually.", error=True)
            return
        self.query_one("#model-pane", FilterableList).set_items(models)
        self._status(f"Found {len(models)} models.")

    def _apply(self, model: str) -> None:
        model = model.strip()
        if not model:
            self._status("Model id cannot be empty.", error=True)
            return
        if self.character:
            self.character.model_override = model
            self.ctx.characters.update(self.character)
            if self.character.id == self.ctx.config.active_character:
                self.ctx.character = self.character
        else:
            provider = self.ctx.config.providers.get(self.provider_name)
            if provider is None:
                self._status("Provider not found.", error=True)
                return
            provider.model = model
            self.ctx.save()
        self.ctx.save()
        asyncio.create_task(self.ctx.providers.invalidate(self.provider_name))
        self.app.reload_chat()  # type: ignore[attr-defined]
        self.dismiss(None)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "model-list":
            selected = self.query_one("#model-pane", FilterableList).selected_text()
            if selected:
                self.query_one("#model-manual", Input).value = selected

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "model-close":
            self.dismiss(None)
        elif button == "model-discover":
            self.run_worker(self._discover(), group="model", exclusive=True)
        elif button == "model-select":
            selected = self.query_one("#model-pane", FilterableList).selected_text()
            self._apply(selected or self.query_one("#model-manual", Input).value)
        elif button == "model-manual-use":
            self._apply(self.query_one("#model-manual", Input).value)

    def action_select(self) -> None:
        self.on_button_pressed(Button.Pressed(Button("placeholder", id="model-select")))

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Model parameters (visual, not JSON)
# ---------------------------------------------------------------------------
class ModelParamsScreen(ModalScreen[None]):
    """Edit model parameters with real inputs, validation and reset.

    Scope:
      * provider      -> provider.params (applies to all models of the provider)
      * provider+model -> provider.model_params[model]
      * character     -> character.params_override
    """

    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self, provider_name: str | None = None, *, model: str | None = None, character: Character | None = None) -> None:
        super().__init__()
        self.provider_name = provider_name
        self.model = model
        self.character = character

    @property
    def ctx(self) -> Any:
        return self.app.context  # type: ignore[attr-defined]

    def _title(self) -> str:
        if self.character:
            return f"Model parameters — {self.character.name}"
        if self.model:
            return f"Model parameters — {self.provider_name}/{self.model}"
        return f"Model parameters — {self.provider_name or 'global'}"

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label(self._title(), classes="dialog-title"),
            VerticalScroll(
                Static("", id="params-scope", classes="muted"),
                ParamsForm(id="params-form", compact=self.model is not None),
                Horizontal(
                    Checkbox("Stream responses", id="params-streaming", value=True),
                    Checkbox("Tool calling", id="params-tool-calling", value=True),
                    classes="search-row",
                ) if self.character is None else Static("", classes="field-hint"),
                Static("", id="params-status", classes="muted"),
            ),
            Horizontal(
                Button("Save", id="params-save", variant="primary"),
                Button("Reset to defaults", id="params-reset"),
                Button("Close", id="params-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    def on_mount(self) -> None:
        form = self.query_one("#params-form", ParamsForm)
        scope_text = ""
        if self.character:
            scope_text = f"These parameters apply only to {self.character.name}'s replies and tasks."
        elif self.model:
            scope_text = f"These parameters apply whenever the provider {self.provider_name} uses the model {self.model}."
        else:
            scope_text = f"These parameters apply to every model of provider {self.provider_name} (unless overridden per model or character)."
        self.query_one("#params-scope", Static).update(_text(scope_text, "dim"))
        # populate values
        if self.character:
            form.from_params(self.character.params_override)
        elif self.model:
            provider = self.ctx.config.providers.get(self.provider_name or "")
            params = (provider.model_params.get(self.model) if provider else None) or ModelParams()
            form.from_params(params)
        else:
            provider = self.ctx.config.providers.get(self.provider_name or "")
            form.from_params(provider.params if provider else ModelParams())
            streaming = provider.streaming if provider else True
            tool_calling = provider.tool_calling if provider else True
            self.query_one("#params-streaming", Checkbox).value = streaming
            self.query_one("#params-tool-calling", Checkbox).value = tool_calling
        # capability warnings (no network needed)
        try:
            caps = self.ctx.providers.get(self.provider_name).capabilities
            form.set_supported(caps.supported_params)
            if not caps.streaming:
                self._warn("Streaming is not supported by this provider.")
            if not caps.tool_calling:
                self._warn("Tool calling is not supported by this provider.")
        except Exception:  # noqa: BLE001 - no provider instance available
            pass

    def _warn(self, message: str) -> None:
        current = self.query_one("#params-status", Static).renderable or ""
        base = str(current).strip()
        self.query_one("#params-status", Static).update(_text(f"{base}\n{message}" if base else message, "yellow"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "params-close":
            self.dismiss(None)
        elif button == "params-reset":
            self.query_one("#params-form", ParamsForm).reset()
            self.query_one("#params-status", Static).update("")
        elif button == "params-save":
            self._save()

    def _save(self) -> None:
        form = self.query_one("#params-form", ParamsForm)
        try:
            params = form.to_params()
        except ValueError as exc:
            self._status(f"Invalid value: {exc}", error=True)
            return
        if self.character:
            self.character.params_override = params
            self.ctx.characters.update(self.character)
            if self.character.id == self.ctx.config.active_character:
                self.ctx.character = self.character
        elif self.model:
            provider = self.ctx.config.providers.get(self.provider_name or "")
            if provider:
                if params.to_payload():
                    provider.model_params[self.model] = params
                else:
                    provider.model_params.pop(self.model, None)
        else:
            provider = self.ctx.config.providers.get(self.provider_name or "")
            if provider:
                provider.params = params
                provider.streaming = self.query_one("#params-streaming", Checkbox).value
                provider.tool_calling = self.query_one("#params-tool-calling", Checkbox).value
        self.ctx.save()
        if self.provider_name:
            asyncio.create_task(self.ctx.providers.invalidate(self.provider_name))
        self.app.reload_chat()  # type: ignore[attr-defined]
        self._status("Parameters saved.")

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#params-status", Static).update(_text(message, "red" if error else "green"))

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Characters
# ---------------------------------------------------------------------------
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
                    FilterableList(id="character-pane", list_id="character-list", placeholder="Search characters..."),
                    Horizontal(
                        Button("+ New", id="character-new"),
                        Button("Duplicate", id="character-duplicate"),
                        classes="button-row",
                    ),
                    classes="dialog-col",
                ),
                VerticalScroll(
                    LabeledInput("Name", input_id="character-name"),
                    Horizontal(
                        LabeledInput("Age (adult 22+)", input_id="character-age", classes="compact"),
                        LabeledInput("Pronouns", input_id="character-pronouns", classes="compact"),
                        classes="search-row",
                    ),
                    LabeledInput("Interests", placeholder="comma separated", input_id="character-interests"),
                    LabeledInput("Communication style", input_id="character-style"),
                    LabeledInput("Relationship context", input_id="character-relationship"),
                    Label("Extra system prompt", classes="field-label"),
                    TextArea(id="character-system", classes="short-editor"),
                    Label("Provider & model", classes="field-label"),
                    Horizontal(
                        Input(placeholder="provider override (optional)", id="character-provider", classes="grow"),
                        Input(placeholder="model override (optional)", id="character-model", classes="grow"),
                        Button("Models", id="character-models"),
                        Button("Parameters", id="character-params"),
                        classes="search-row",
                    ),
                    Horizontal(
                        Checkbox("Auto-adapt personality", id="character-autoadapt", value=True),
                        Checkbox("Allow tools", id="character-allow-tools", value=True),
                        classes="search-row",
                    ),
                    Horizontal(
                        LabeledInput("Proactivity (0-1)", input_id="character-proactivity", classes="compact"),
                        LabeledInput("Max tool rounds", input_id="character-tool-rounds", classes="compact"),
                        classes="search-row",
                    ),
                    Label("Verbosity", classes="field-label"),
                    Select(
                        [("Concise", "concise"), ("Balanced", "balanced"), ("Detailed", "detailed")],
                        id="character-verbosity",
                        classes="select-field",
                    ),
                    Label("Quiet hours (scheduler pauses during these)", classes="field-label"),
                    Horizontal(
                        Checkbox("Enabled", id="quiet-enabled"),
                        Input(placeholder="start 22:00", id="quiet-start", classes="small-input"),
                        Input(placeholder="end 08:00", id="quiet-end", classes="small-input"),
                        classes="search-row",
                    ),
                    Label("Personality traits (0-1)", classes="field-label"),
                    Horizontal(
                        Vertical(*[self._trait_field(name) for name in TRAIT_NAMES[:5]], classes="trait-col"),
                        Vertical(*[self._trait_field(name) for name in TRAIT_NAMES[5:]], classes="trait-col"),
                        classes="search-row",
                    ),
                    Button("Reset traits to baseline", id="character-traits-reset", classes="small-button"),
                    Label("Daily routine", classes="field-label"),
                    ListView(id="routine-list", classes="tall-list"),
                    Horizontal(
                        Button("+ Add routine", id="routine-add"),
                        Button("Remove selected", id="routine-remove", variant="error"),
                        classes="button-row",
                    ),
                    Horizontal(
                        Input(placeholder="name", id="routine-name", classes="grow"),
                        Input(placeholder="time 09:00", id="routine-time", classes="small-input"),
                        classes="search-row",
                    ),
                    Horizontal(
                        Select(
                            [(label, key) for key, label in sorted(ACTIVITY_LABELS.items())],
                            value="check_in",
                            id="routine-activity",
                            classes="select-field",
                        ),
                        Input(placeholder="days * (mon,fri)", id="routine-days", classes="grow"),
                        classes="search-row",
                    ),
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

    @staticmethod
    def _trait_field(name: str) -> LabeledInput:
        from amo_agent.personality.models import TRAIT_HELP

        return LabeledInput(name.replace("_", " ").title(), placeholder="0.5", hint=TRAIT_HELP.get(name, ""), input_id=f"trait-{name}")

    def on_mount(self) -> None:
        self._refresh()

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#character-status", Static).update(_text(message, "red" if error else "green"))

    def _selected(self) -> str | None:
        name = self.query_one("#character-pane", FilterableList).selected_text()
        if name:
            return name.split(" ")[0].strip()
        return None

    def _refresh(self, select: str | None = None) -> None:
        characters = self.ctx.characters.list()
        self._ids = [character.id for character in characters]
        items = []
        for character in characters:
            marker = "●" if character.id == self.ctx.config.active_character else "○"
            items.append(f"{marker} {character.name} ({character.age})")
        self.query_one("#character-pane", FilterableList).set_items(items)
        target = select or self._current or (self._ids[0] if self._ids else None)
        if target and target in self._ids:
            self._load(target)
        if not items:
            self.query_one("#character-status", Static).update(_text("No characters yet. Press + New.", "yellow"))

    def _load(self, character_id: str) -> None:
        character = self.ctx.characters.get(character_id)
        if not character:
            return
        self._current = character_id
        self._delete_armed = None
        self.query_one("#character-name", Input).value = character.name
        self.query_one("#character-age", Input).value = str(character.age)
        self.query_one("#character-pronouns", Input).value = character.pronouns
        self.query_one("#character-interests", Input).value = ", ".join(character.interests)
        self.query_one("#character-style", Input).value = character.communication_style
        self.query_one("#character-relationship", Input).value = character.relationship_context
        self.query_one("#character-system", TextArea).load_text(character.system_prompt)
        self.query_one("#character-provider", Input).value = character.provider_override or ""
        self.query_one("#character-model", Input).value = character.model_override or ""
        self.query_one("#character-autoadapt", Checkbox).value = character.personality.auto_adapt and character.behavior.auto_adapt_personality
        self.query_one("#character-allow-tools", Checkbox).value = character.behavior.allow_tools
        self.query_one("#character-proactivity", Input).value = str(character.behavior.proactivity)
        self.query_one("#character-tool-rounds", Input).value = str(character.behavior.max_tool_rounds)
        self.query_one("#character-verbosity", Select).value = character.behavior.verbosity  # type: ignore[arg-type]
        self.query_one("#quiet-enabled", Checkbox).value = character.quiet_hours.enabled
        self.query_one("#quiet-start", Input).value = character.quiet_hours.start
        self.query_one("#quiet-end", Input).value = character.quiet_hours.end
        for name in TRAIT_NAMES:
            self.query_one(f"#trait-{name}", Input).value = str(getattr(character.personality.current, name))
        self._refresh_routines(character)
        self._status(f"Editing {character.name}")

    def _refresh_routines(self, character: Character | None = None) -> None:
        character = character or (self.ctx.characters.get(self._current) if self._current else None)
        view = self.query_one("#routine-list", ListView)
        view.clear()
        if not character:
            return
        for routine in character.daily_routine:
            enabled = "on" if routine.enabled else "off"
            view.append(ListItem(Label(f"{routine.time}  {routine.activity:<20} {routine.name} [{enabled}]"), id=f"routine-{routine.id}"))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "character-list":
            selected = self._selected()
            if selected and selected in self._ids:
                self._load(selected)

    def _character(self) -> Character | None:
        if not self._current:
            return None
        return self.ctx.characters.get(self._current)

    def _save(self) -> None:
        character = self._character()
        if not character:
            self._status("Select a character first.", error=True)
            return
        try:
            character.name = self.query_one("#character-name", Input).value.strip()
            character.age = int(self.query_one("#character-age", Input).value.strip() or "0")
            character.pronouns = self.query_one("#character-pronouns", Input).value.strip() or "they/them"
            character.interests = [
                item.strip()
                for item in self.query_one("#character-interests", Input).value.split(",")
                if item.strip()
            ]
            character.communication_style = self.query_one("#character-style", Input).value.strip()
            character.relationship_context = self.query_one("#character-relationship", Input).value.strip()
            character.system_prompt = self.query_one("#character-system", TextArea).text
            character.provider_override = self.query_one("#character-provider", Input).value.strip() or None
            character.model_override = self.query_one("#character-model", Input).value.strip() or None
            if character.provider_override and character.provider_override not in self.ctx.config.providers:
                raise ValueError(f"Unknown provider override {character.provider_override!r}")
            character.behavior.proactivity = max(0.0, min(1.0, float(self.query_one("#character-proactivity", Input).value or "0.5")))
            character.behavior.max_tool_rounds = max(0, min(12, int(self.query_one("#character-tool-rounds", Input).value or "4")))
            verbosity = str(self.query_one("#character-verbosity", Select).value)
            if verbosity not in ("concise", "balanced", "detailed"):
                raise ValueError("verbosity must be concise, balanced or detailed")
            character.behavior.verbosity = verbosity  # type: ignore[assignment]
            character.behavior.allow_tools = self.query_one("#character-allow-tools", Checkbox).value
            auto = self.query_one("#character-autoadapt", Checkbox).value
            character.personality.auto_adapt = auto
            character.behavior.auto_adapt_personality = auto
            quiet = character.quiet_hours
            quiet.enabled = self.query_one("#quiet-enabled", Checkbox).value
            quiet.start = self.query_one("#quiet-start", Input).value.strip() or quiet.start
            quiet.end = self.query_one("#quiet-end", Input).value.strip() or quiet.end
            traits = {}
            for name in TRAIT_NAMES:
                raw = self.query_one(f"#trait-{name}", Input).value.strip()
                traits[name] = max(0.0, min(1.0, float(raw or "0.5")))
            character.personality.current = PersonalityTraits(**traits)
        except (ValueError, ValidationError) as exc:
            self._status(f"Invalid value: {exc}", error=True)
            return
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
        self._status("New character created. Edit the fields and press Save.")

    def _duplicate(self) -> None:
        character_id = self._selected()
        if not character_id:
            return
        copy = self.ctx.characters.duplicate(character_id)
        self._refresh(copy.id)
        self._status(f"Duplicated as {copy.name}")

    def _open_models(self) -> None:
        character = self._character()
        if not character:
            self._status("Select a character first.", error=True)
            return
        self.app.push_screen(ModelScreen(self.ctx.config.active_provider or "", character=character))  # type: ignore[attr-defined]

    def _open_params(self) -> None:
        character = self._character()
        if not character:
            self._status("Select a character first.", error=True)
            return
        self.app.push_screen(ModelParamsScreen(character=character))  # type: ignore[attr-defined]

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

    def _routine_add(self) -> None:
        character = self._character()
        if not character:
            return
        name = self.query_one("#routine-name", Input).value.strip() or "Ad-hoc activity"
        time_value = self.query_one("#routine-time", Input).value.strip() or "09:00"
        activity = str(self.query_one("#routine-activity", Select).value)
        days = [part.strip() for part in self.query_one("#routine-days", Input).value.strip().split(",") if part.strip()] or ["*"]
        try:
            routine = RoutineEntry(name=name, activity=activity, time=time_value, days_of_week=days)  # type: ignore[arg-type]
        except (ValueError, ValidationError) as exc:
            self._status(f"Invalid routine: {exc}", error=True)
            return
        character.daily_routine.append(routine)
        self.ctx.characters.update(character)
        self.ctx.scheduler.sync_character(character)
        self.query_one("#routine-name", Input).value = ""
        self.query_one("#routine-time", Input).value = ""
        self.query_one("#routine-days", Input).value = ""
        self._refresh_routines(character)
        self._status(f"Added routine {routine.name}.")

    def _routine_remove(self) -> None:
        character = self._character()
        if not character:
            return
        index = self.query_one("#routine-list", ListView).index
        if index is None or index >= len(character.daily_routine):
            self._status("Select a routine to remove.", error=True)
            return
        routine = character.daily_routine.pop(index)
        self.ctx.characters.update(character)
        self.ctx.scheduler.sync_character(character)
        self._refresh_routines(character)
        self._status(f"Removed routine {routine.name}.")

    def _reset_traits(self) -> None:
        character = self._character()
        if not character:
            return
        baseline = character.personality.baseline
        for name in TRAIT_NAMES:
            self.query_one(f"#trait-{name}", Input).value = str(getattr(baseline, name))
        self._status("Traits reset to their baseline values. Press Save to store.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {
            "character-save": self._save,
            "character-activate": self._activate,
            "character-new": self._new,
            "character-duplicate": self._duplicate,
            "character-delete": self._delete,
            "character-models": self._open_models,
            "character-params": self._open_params,
            "character-traits-reset": self._reset_traits,
            "routine-add": self._routine_add,
            "routine-remove": self._routine_remove,
            "character-close": lambda: self.dismiss(None),
        }
        handler = handlers.get(event.button.id or "")
        if handler:
            handler()

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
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
            detail.write(_text("No tasks for this character yet.", "dim"))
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
        if event.button.id == "task-close":
            self.dismiss(None)
            return
        if not task_id:
            return
        if event.button.id == "task-pause":
            self.ctx.runtime.pause(task_id)
        elif event.button.id == "task-resume":
            self.ctx.runtime.resume(task_id)
        elif event.button.id == "task-cancel":
            self.app.push_screen(  # type: ignore[attr-defined]
                ConfirmScreen("Cancel this task? In-progress work is discarded."),
                callback=self._cancel_callback(task_id),
            )
            return
        self._refresh(task_id)

    def _cancel_callback(self, task_id: str):
        def handle(ok: bool | None) -> None:
            if ok:
                self.ctx.runtime.cancel(task_id)
            self._refresh(task_id)

        return handle

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
class MemoryScreen(ModalScreen[None]):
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
            Label("Long-term memory", classes="dialog-title"),
            Horizontal(
                Vertical(
                    FilterableList(id="memory-pane", list_id="memory-list", placeholder="Search memories..."),
                    Button("Search", id="memory-search", variant="primary"),
                    classes="dialog-col",
                ),
                VerticalScroll(
                    RichLog(id="memory-detail", markup=False),
                    classes="dialog-col grow",
                ),
                Vertical(
                    Label("Add a memory", classes="field-label"),
                    TextArea(id="memory-new", classes="short-editor"),
                    Horizontal(
                        Input(placeholder="category (user)", id="memory-category", classes="small-input"),
                        Input(placeholder="importance 0-1", id="memory-importance", classes="small-input"),
                        classes="search-row",
                    ),
                    classes="dialog-col",
                ),
                classes="dialog-split",
            ),
            Horizontal(
                Button("+ Add", id="memory-add", variant="primary"),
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

    def _status(self, message: str, *, error: bool = False) -> None:
        self.query_one("#memory-status", Static).update(_text(message, "red" if error else "green"))

    def _refresh(self, query: str | None = None, select: str | None = None) -> None:
        if query:
            memories = self.ctx.memory.search(self.ctx.character.id, query, limit=50)
        else:
            memories = self.ctx.memory.list(self.ctx.character.id, limit=50)
        self._ids = [item["id"] for item in memories]
        items = [f"[{item['category']}] {item['content'][:52]}" for item in memories]
        self.query_one("#memory-pane", FilterableList).set_items(items)
        detail = self.query_one("#memory-detail", RichLog)
        detail.clear()
        if not memories:
            detail.write(_text("No memories yet. Chat with the character, or add one on the right.", "dim"))
        else:
            self._show(memories[0]["id"])

    def _selected(self) -> str | None:
        index = self.query_one("#memory-pane", FilterableList).list_view.index
        if index is None or index < 0 or index >= len(self._ids):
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

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "memory-close":
            self.dismiss(None)
        elif button == "memory-search":
            query = self.query_one("#memory-pane", FilterableList).query_text.strip()
            self._refresh(query or None)
        elif button == "memory-add":
            self._add()
        elif button == "memory-delete":
            self._delete()
        elif button == "memory-export":
            self._export()

    def _add(self) -> None:
        content = self.query_one("#memory-new", TextArea).text.strip()
        category = self.query_one("#memory-category", Input).value.strip() or "user"
        try:
            importance = float(self.query_one("#memory-importance", Input).value.strip() or "0.6")
        except ValueError:
            self._status("Importance must be a number.", error=True)
            return
        memory_id = self.ctx.memory.add(self.ctx.character.id, content, category, importance=importance, source="tui")
        if memory_id:
            self.query_one("#memory-new", TextArea).load_text("")
            self._refresh()
            self._status("Memory stored.")
        else:
            self._status("Memory was not stored (content too short).", error=True)

    def _delete(self) -> None:
        memory_id = self._selected()
        if not memory_id:
            self._status("No memory selected.", error=True)
            return
        if self._delete_armed != memory_id:
            self._delete_armed = memory_id
            self._status("Press Delete again to confirm.", error=True)
            return
        if self.ctx.memory.delete(self.ctx.character.id, memory_id):
            self._delete_armed = None
            self._refresh()
            self._status("Memory deleted.")

    def _export(self) -> None:
        items = self.ctx.memory.export(self.ctx.character.id)
        target = exports_dir() / f"memory-{self.ctx.character.name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        self._status(f"Exported {len(items)} memories to {target}")

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------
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
                Vertical(
                    FilterableList(id="conversation-pane", list_id="conversation-list", placeholder="Search conversations..."),
                    classes="dialog-col",
                ),
                VerticalScroll(RichLog(id="conversation-detail", markup=False), classes="dialog-col grow"),
                classes="dialog-split",
            ),
            Horizontal(
                Button("Open", id="conversation-open", variant="primary"),
                Button("New", id="conversation-new"),
                Button("Archive/restore", id="conversation-archive"),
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
        conversations = self.ctx.conversations.list(self.ctx.character.id, include_archived=True, limit=100)
        self._ids = [conversation.id for conversation in conversations]
        current = getattr(self.app, "conversation", None)
        items = []
        for conversation in conversations:
            marker = "▶" if current and conversation.id == current.id else " "
            archived = " [archived]" if conversation.archived else ""
            items.append(f"{marker} {conversation.title[:42]}{archived}")
        self.query_one("#conversation-pane", FilterableList).set_items(items)
        detail = self.query_one("#conversation-detail", RichLog)
        detail.clear()
        if not conversations:
            detail.write(_text("No conversations yet — chat with the character to start one.", "dim"))
            return
        target = select if select in self._ids else self._ids[0]
        self._show(target)

    def _selected(self) -> str | None:
        index = self.query_one("#conversation-pane", FilterableList).list_view.index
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
                self.query_one("#conversation-status", Static).update(_text("Press Delete again to confirm.", "red"))
                return
            self.ctx.conversations.delete(conversation_id, self.ctx.character.id)
            if getattr(self.app, "conversation", None) and self.app.conversation.id == conversation_id:
                self.app.conversation = None  # type: ignore[attr-defined]
                self.app.reload_chat()  # type: ignore[attr-defined]
            self._delete_armed = None
            self._refresh()

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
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
                Label("Scheduler", classes="field-label"),
                Checkbox("Scheduler enabled (runs daily routines while the app is open)", id="settings-scheduler"),
                Label("Quiet hours for scheduled activities", classes="field-label"),
                Horizontal(
                    Checkbox("Enabled", id="settings-quiet-enabled"),
                    Input(placeholder="start 22:00", id="settings-quiet-start", classes="small-input"),
                    Input(placeholder="end 08:00", id="settings-quiet-end", classes="small-input"),
                    classes="search-row",
                ),
                LabeledInput("Daily API budget (tokens, 0 = unlimited)", input_id="settings-budget"),
                Label("Tool & filesystem permissions", classes="field-label"),
                Horizontal(
                    *[self._permission(name) for name in PERMISSIONS],
                    classes="permission-grid",
                ),
                Static("", id="settings-status", classes="muted"),
            ),
            Horizontal(
                Button("Save", id="settings-save", variant="primary"),
                Button("Close", id="settings-close"),
                classes="button-row",
            ),
            classes="dialog wide",
        )

    @staticmethod
    def _permission(name: str) -> Vertical:
        options = [("Allow", "allow"), ("Ask", "ask"), ("Deny", "deny")]
        return Vertical(
            Label(name, classes="permission-label"),
            Select(options, id=f"permission-{name}", classes="permission-select"),
            classes="permission-cell",
        )

    def on_mount(self) -> None:
        config = self.ctx.config
        self.query_one("#settings-paths", Static).update(
            _text(f"Config: {self.ctx.config_file}\nData:   {self.ctx.db.path.parent}", "dim")
        )
        self.query_one("#settings-scheduler", Checkbox).value = config.scheduler.enabled
        quiet = config.scheduler.default_quiet_hours
        self.query_one("#settings-quiet-enabled", Checkbox).value = quiet.enabled
        self.query_one("#settings-quiet-start", Input).value = quiet.start
        self.query_one("#settings-quiet-end", Input).value = quiet.end
        self.query_one("#settings-budget", Input).value = str(config.scheduler.daily_api_budget)
        for name in PERMISSIONS:
            decision = config.security.permissions.get(name, "deny")
            self.query_one(f"#permission-{name}", Select).value = decision  # type: ignore[arg-type]

    def _save(self) -> None:
        config = self.ctx.config
        try:
            budget = int(self.query_one("#settings-budget", Input).value.strip() or "0")
            if budget < 0:
                raise ValueError("budget cannot be negative")
        except ValueError as exc:
            self.query_one("#settings-status", Static).update(_text(f"Invalid value: {exc}", "red"))
            return
        config.scheduler.enabled = self.query_one("#settings-scheduler", Checkbox).value
        quiet = config.scheduler.default_quiet_hours
        quiet.enabled = self.query_one("#settings-quiet-enabled", Checkbox).value
        quiet.start = self.query_one("#settings-quiet-start", Input).value.strip() or quiet.start
        quiet.end = self.query_one("#settings-quiet-end", Input).value.strip() or quiet.end
        config.scheduler.daily_api_budget = budget
        permissions = dict(config.security.permissions)
        for name in PERMISSIONS:
            permissions[name] = str(self.query_one(f"#permission-{name}", Select).value)
        config.security.permissions = permissions
        self.ctx.save()
        self.query_one("#settings-status", Static).update(_text("Settings saved.", "green"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-save":
            self._save()
        elif event.button.id == "settings-close":
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------
HELP_TEXT = """\
Global actions
  Ctrl+P   Providers & models      Ctrl+K   Characters
  Ctrl+T   Tasks                   Ctrl+M   Memory
  Ctrl+N   New conversation        Ctrl+L   Clear chat view
  Ctrl+E   Switch model            Ctrl+Y   Model parameters
  Ctrl+S   Settings                Ctrl+R   Toggle agent activity
  Ctrl+O   Toggle navigation       ?        Keyboard help
  Ctrl+C   Quit

Chat
  Enter        send the message
  Shift+Enter  insert a new line
  F5 or Ctrl+Enter   alternate send (Ctrl+Enter never sends by itself)
  Up / Down    move through the conversation, PageUp/PageDown scroll

Forms & dialogs
  Tab / Shift+Tab   move between fields      Enter   confirm a highlighted choice
  Escape            close the current screen/back

Overviews and schedules run automatically while the app stays open.
"""


class HelpScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "close", "Close"), Binding("?", "close", "Close")]

    compose_title = "Keyboard shortcuts"

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Keyboard shortcuts", classes="dialog-title"),
            Static(HELP_TEXT, classes="help-body"),
            Horizontal(
                Button("Close", id="help-close", variant="primary"),
                classes="button-row",
            ),
            classes="dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "help-close":
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)
