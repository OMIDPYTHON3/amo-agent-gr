"""Reusable TUI widgets for amo-agent-gr.

Contains the chat input with correct keyboard handling, a permission prompt,
confirmation dialog, labelled form fields, a searchable list, a simple
key/value editor and a reusable model-parameters form.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Iterable

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, ListItem, ListView, Static, TextArea

from amo_agent.providers.params import ModelParams


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
class ChatInput(TextArea):
    """Multiline chat input with sensible Termux-friendly key handling.

    * ``Enter``   -> send immediately.
    * ``Shift+Enter`` -> insert a newline.
    * ``Ctrl+Enter``  -> insert a newline (never a send shortcut).
    * ``F5``      -> alternate send (handled by the app).
    Empty or whitespace-only messages are ignored by the subscriber.
    """

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("id", "chat-input")
        kwargs.setdefault("placeholder", "Write a message...")
        kwargs.setdefault("tab_behavior", "focus")
        super().__init__(**kwargs)

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            self.post_message(self.Submitted(self.text))
            return
        if event.key in ("shift+enter", "ctrl+enter"):
            # Insert a line break at the cursor instead of navigating.
            event.prevent_default()
            event.stop()
            start, end = self.selection
            self.replace("\n", start, end)
            return
        await super()._on_key(event)


# ---------------------------------------------------------------------------
# Permission + confirmation dialogs
# ---------------------------------------------------------------------------
class PermissionScreen(ModalScreen[bool]):
    """Ask the user to approve a tool permission request."""

    BINDINGS = [
        Binding("a", "allow", "Allow"),
        Binding("d", "deny", "Deny"),
        Binding("escape", "deny", "Deny"),
    ]

    def __init__(self, permission: str, tool: str, detail: str = "") -> None:
        super().__init__()
        self.permission = permission
        self.tool = tool
        self.detail = detail

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Permission required", classes="dialog-title"),
            Static(f"Tool: [bold]{self.tool or 'unknown'}[/bold]"),
            Static(f"Permission: [bold]{self.permission}[/bold]"),
            Static(self.detail or "This action needs your approval.", classes="muted"),
            Horizontal(
                Button("Allow (A)", id="allow", variant="primary"),
                Button("Deny (D)", id="deny", variant="error"),
                classes="button-row",
            ),
            classes="dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "allow")

    def action_allow(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "no", "No"), Binding("y", "yes", "Yes")]

    def __init__(self, question: str, *, note: str = "") -> None:
        super().__init__()
        self.question = question
        self.note = note

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Confirm", classes="dialog-title"),
            Static(self.question),
            Static(self.note, classes="muted") if self.note else Static("", classes="muted"),
            Horizontal(
                Button("Yes (Y)", id="yes", variant="error"),
                Button("No (N)", id="no", variant="primary"),
                classes="button-row",
            ),
            classes="dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)


# ---------------------------------------------------------------------------
# Form helpers
# ---------------------------------------------------------------------------
class LabeledInput(Vertical):
    """A labelled input with an optional hint line and inline error support."""

    def __init__(self, label: str, *args, hint: str = "", input_id: str | None = None, **kwargs) -> None:
        super().__init__()
        self.label_text = label
        self.hint_text = hint
        self.input_id = input_id
        self.input_args = args
        self.input_kwargs = kwargs
        if input_id:
            self.input_kwargs["id"] = input_id

    def compose(self) -> ComposeResult:
        yield Label(self.label_text, classes="field-label")
        yield Input(*self.input_args, **self.input_kwargs)
        if self.hint_text:
            yield Static(self.hint_text, classes="field-hint")

    def set_error(self, message: str) -> None:
        label = self.query_one(Label)
        label.update(f"{self.label_text}  [bold red]✗ {message}[/bold red]")
        input_widget = self.query_one(Input)
        input_widget.classes = "input-error"

    def clear_error(self) -> None:
        label = self.query_one(Label)
        label.update(self.label_text)
        input_widget = self.query_one(Input)
        input_widget.classes = ""


def _coerce(value: str, kind: str, name: str, bounds: tuple[float | None, float | None] | None) -> Any:
    value = value.strip()
    if not value:
        return None
    if kind == "int":
        try:
            number = int(value)
        except ValueError:
            raise ValueError(f"{name} must be a whole number")
    elif kind in ("float",):
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{name} must be a number")
    else:
        return value
    if bounds:
        low, high = bounds
        if low is not None and number < low:
            raise ValueError(f"{name} must be at least {low}")
        if high is not None and number > high:
            raise ValueError(f"{name} must be at most {high}")
    return number


# Canonical, editable model parameters with their input types and ranges.
PARAM_FIELDS: list[tuple[str, str, str, tuple[float | None, float | None] | None]] = [
    ("temperature", "float", "Temperature", (0, 2)),
    ("top_p", "float", "Top P", (0, 1)),
    ("top_k", "int", "Top K", (1, None)),
    ("max_tokens", "int", "Max tokens", (1, None)),
    ("max_completion_tokens", "int", "Max completion tokens", (1, None)),
    ("frequency_penalty", "float", "Frequency penalty", (-2, 2)),
    ("presence_penalty", "float", "Presence penalty", (-2, 2)),
    ("repetition_penalty", "float", "Repetition penalty", (0, 3)),
    ("min_p", "float", "Min P", (0, 1)),
    ("typical_p", "float", "Typical P", (0, 1)),
    ("seed", "int", "Seed", None),
]


class ParamsForm(Vertical):
    """A visual form for ModelParams: numeric inputs + stop + advanced JSON.

    Everything is optional. ``to_params()`` validates ranges and raises
    ``ValueError`` with a readable message. ``set_supported()`` annotates
    fields the active provider does not support.
    """

    def __init__(self, *args, compact: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.compact = compact
        self._supported: set[str] | None = None

    def compose(self) -> ComposeResult:
        for key, kind, label, bounds in PARAM_FIELDS:
            hint = "optional"
            if bounds and bounds[0] is not None and bounds[1] is not None:
                hint = f"optional · {bounds[0]}–{bounds[1]}"
            elif bounds and bounds[0] is not None:
                hint = f"optional · ≥ {bounds[0]}"
            elif bounds and bounds[1] is not None:
                hint = f"optional · ≤ {bounds[1]}"
            yield LabeledInput(label, placeholder="(unset)", hint=hint, input_id=f"param-{key}")
        yield LabeledInput(
            "Stop sequences",
            placeholder="comma-separated, e.g. User:, END",
            hint="optional · one or more stop sequences",
            input_id="param-stop",
        )
        if not self.compact:
            yield LabeledInput(
                "Reasoning effort",
                placeholder="low / medium / high",
                hint="optional · reasoning budget hint where supported",
                input_id="param-reasoning_effort",
            )
            yield LabeledInput(
                "Response format",
                placeholder='{"type": "json_object"}',
                hint="optional · structured output (JSON)",
                input_id="param-response_format",
            )
            yield Static("Advanced custom parameters", classes="section-title small")
            yield KeyValueEditor(
                id="param-extras",
                key_label="Name",
                value_label="Value (JSON)",
                value_kind="json",
            )
        yield Static("", id="param-status", classes="muted")

    # -- capabilities --------------------------------------------------
    def _field_label(self, key: str) -> Label | None:
        """The Label captioned above the input for *key*, if mounted."""
        try:
            field = self.query_one(f"#param-{key}", Input)
        except Exception:  # noqa: BLE001 - field not mounted in this mode
            return None
        container = field.parent
        if container is None:
            return None
        try:
            return container.query_one(Label)
        except Exception:  # noqa: BLE001 - no label above bare input
            return None

    @property
    def _param_keys(self) -> list[str]:
        """All editable param ids incl. the stop-sequence field."""
        return [key for key, *_ in PARAM_FIELDS] + ["stop"]

    def set_supported(self, supported: set[str] | None) -> None:
        """Annotate fields the active provider does not support."""
        self._supported = supported
        unsupported: list[str] = []
        for key in self._param_keys:
            label = dict((name, label) for name, _k, label, _b in PARAM_FIELDS).get(
                key, "Stop sequences" if key == "stop" else key
            )
            name = "stop" if key == "stop" else key
            supported_now = supported is None or name in supported
            label_widget = self._field_label(key)
            if label_widget is not None:
                label_widget.update(label if supported_now else f"{label}  ⚠ not supported by this provider")
                if not supported_now:
                    unsupported.append(label)
            elif not supported_now:
                unsupported.append(label)
        status = self.query_one("#param-status", Static)
        if unsupported:
            status.update(f"⚠ Provider does not support: {', '.join(unsupported)}. Saved values will be omitted with a warning.")
        else:
            status.update("")

    # -- load / save ---------------------------------------------------
    def from_params(self, params: ModelParams | None) -> None:
        payload = (params or ModelParams()).to_payload()
        stop = payload.get("stop")
        if stop:
            self.query_one("#param-stop", Input).value = ", ".join(stop) if isinstance(stop, list) else str(stop)
        for key, kind, _label, _bounds in PARAM_FIELDS:
            value = payload.get(key)
            if value is None:
                continue
            widget = self.query_one(f"#param-{key}", Input)
            widget.value = str(value)
        if not self.compact:
            reasoning = payload.get("reasoning_effort")
            if reasoning is not None:
                self.query_one("#param-reasoning_effort", Input).value = str(reasoning)
            response_format = payload.get("response_format")
            if response_format is not None:
                self.query_one("#param-response_format", Input).value = json.dumps(response_format)
            extras = {key: value for key, value in payload.items() if key not in {name for name, *_ in PARAM_FIELDS} and key != "stop"}
            extras.pop("reasoning_effort", None)
            extras.pop("response_format", None)
            self.query_one("#param-extras", KeyValueEditor).set_rows(extras)

    def to_params(self) -> ModelParams:
        data: dict[str, Any] = {}
        raw_stop = self.query_one("#param-stop", Input).value.strip()
        if raw_stop:
            data["stop"] = [part.strip() for part in raw_stop.split(",") if part.strip()]
        for key, kind, label, bounds in PARAM_FIELDS:
            widget = self.query_one(f"#param-{key}", Input)
            result = _coerce(widget.value, kind, label, bounds)
            if result is not None:
                data[key] = result
        if not self.compact:
            reasoning = self.query_one("#param-reasoning_effort", Input).value.strip()
            if reasoning:
                data["reasoning_effort"] = reasoning
            response_format = self.query_one("#param-response_format", Input).value.strip()
            if response_format:
                try:
                    parsed = json.loads(response_format)
                except ValueError as exc:
                    raise ValueError(f"Response format is not valid JSON: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError("Response format must be a JSON object")
                data["response_format"] = parsed
            for key, value in self.query_one("#param-extras", KeyValueEditor).rows():
                name = key.strip()
                if not name:
                    continue
                if isinstance(value, str):
                    trimmed = value.strip()
                    if not trimmed:
                        continue
                    try:
                        value = json.loads(trimmed)
                    except ValueError:
                        # not JSON -> treat as a plain string
                        pass
                data[name] = value
        return ModelParams.from_payload(data)

    def reset(self) -> None:
        for key, _kind, _label, _bounds in PARAM_FIELDS:
            if key == "stop":
                self.query_one("#param-stop", Input).value = ""
            else:
                self.query_one(f"#param-{key}", Input).value = ""
        if not self.compact:
            self.query_one("#param-reasoning_effort", Input).value = ""
            self.query_one("#param-response_format", Input).value = ""
            self.query_one("#param-extras", KeyValueEditor).clear()
        self.query_one("#param-status", Static).update("")
        for key, *_ in PARAM_FIELDS:
            label_widget = self._field_label(key)
            if label_widget is not None:
                label_widget.update(
                    next(label for _k, _kind, label, _bounds in PARAM_FIELDS if _k == key)
                )


# ---------------------------------------------------------------------------
# Key/value editor
# ---------------------------------------------------------------------------
class KVRow(Horizontal):
    """One key/value row inside a KeyValueEditor."""

    def __init__(self, key: str, value: str, editor: "KeyValueEditor", *, key_label: str, value_label: str, value_kind: str = "text") -> None:
        super().__init__(classes="kv-row")
        self.editor = editor
        self.key_label = key_label
        self.value_label = value_label
        self.value_kind = value_kind
        self._key = key
        self._value = value

    def compose(self) -> ComposeResult:
        yield Input(value=self._key, placeholder=self.key_label, classes="kv-key")
        yield Input(value=self._value, placeholder=self.value_label, classes="kv-value")
        yield Button("✕", classes="kv-del", variant="error")


class KeyValueEditor(Vertical):
    """Editable list of key/value pairs with add/remove buttons.

    ``set_rows`` fills the editor from a dict; ``rows`` returns the current
    pairs (key, value-string). For JSON values, the caller validates.
    """

    def __init__(self, *, key_label: str = "Key", value_label: str = "Value", value_kind: str = "text", max_rows: int = 40, **kwargs) -> None:
        super().__init__(**kwargs)
        self.key_label = key_label
        self.value_label = value_label
        self.value_kind = value_kind
        self.max_rows = max_rows
        self._initial: list[tuple[str, str]] = []

    def compose(self) -> ComposeResult:
        for key, value in self._initial:
            yield KVRow(key, value, self, key_label=self.key_label, value_label=self.value_label, value_kind=self.value_kind)
        yield Button("+ Add", id="kv-add", classes="kv-add")

    def set_rows(self, values: dict[str, Any] | None) -> None:
        self._initial = []
        for key, value in (values or {}).items():
            if isinstance(value, dict):
                encoded = json.dumps(value)
            elif isinstance(value, list):
                encoded = json.dumps(value)
            else:
                encoded = str(value)
            self._initial.append((str(key), encoded))
        self.mount_all([KVRow(k, v, self, key_label=self.key_label, value_label=self.value_label, value_kind=self.value_kind) for k, v in self._initial])

    def clear(self) -> None:
        for row in list(self.query(KVRow)):
            asyncio.create_task(row.remove())
        self._initial = []

    def rows(self) -> list[tuple[str, str]]:
        output: list[tuple[str, str]] = []
        for row in self.query(KVRow):
            inputs = row.query(Input)
            if len(inputs) >= 2:
                output.append((inputs[0].value, inputs[1].value))
        return output

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "kv-add":
            if len(self.query(KVRow)) >= self.max_rows:
                return
            await self.mount(KVRow("", "", self, key_label=self.key_label, value_label=self.value_label, value_kind=self.value_kind), before=self.query_one("#kv-add", Button))
            return
        row = event.button.find_ancestor(KVRow)
        if row is not None:
            await row.remove()


# ---------------------------------------------------------------------------
# Searchable list
# ---------------------------------------------------------------------------
class FilterableList(Vertical):
    """Input + ListView; type to filter the list items."""

    def __init__(self, *, items: Iterable[str] = (), id: str | None = None, list_id: str | None = None, placeholder: str = "Search...") -> None:
        super().__init__(id=id)
        self._all = list(items)
        self._placeholder = placeholder
        self._list_id = list_id or f"{id}-list" if id else "filterable-list"

    def compose(self) -> ComposeResult:
        yield Input(placeholder=self._placeholder, id=f"{self._list_id}-query", classes="filter-query")
        yield ListView(id=self._list_id, classes="filter-list")

    def set_items(self, items: Iterable[str]) -> None:
        self._all = list(items)
        self._apply_query("")

    def _apply_query(self, query: str) -> None:
        view = self.query_one(f"#{self._list_id}", ListView)
        view.clear()
        lowered = query.lower()
        for index, item in enumerate(self._all):
            if lowered and lowered not in item.lower():
                continue
            # No ids on the items: clear() removes children asynchronously,
            # so re-using ids across renders would cause duplicate-id errors.
            view.append(ListItem(Label(item)))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == f"{self._list_id}-query":
            self._apply_query(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == f"{self._list_id}-query":
            self._apply_query(event.value)

    @property
    def list_view(self) -> ListView:
        return self.query_one(f"#{self._list_id}", ListView)

    @property
    def query_text(self) -> str:
        """Current text inside the search box."""
        return self.query_one(f"#{self._list_id}-query", Input).value

    def selected_text(self) -> str | None:
        index = self.list_view.index
        if index is None or index < 0 or index >= len(self._all):
            return None
        return self._all[index]


# ---------------------------------------------------------------------------
# Chat display (per-message blocks)
# ---------------------------------------------------------------------------
# (name style, body style) per message kind.
MESSAGE_KIND_STYLES: dict[str, tuple[str, str]] = {
    "user": ("bold green", "#7ee787"),
    "assistant": ("bold #56d4dd", "#c9d1d9"),
    "tool": ("bold magenta", "magenta dim"),
    "error": ("bold red", "red"),
    "thinking": ("dim italic", "dim italic"),
    "system": ("italic", "italic #8b949e"),
}


class MessageBlock(Static):
    """A single chat message rendered as its own block."""

    def __init__(self, kind: str, heading: str, content: str) -> None:
        super().__init__(markup=False)
        self.kind = kind
        self.heading = heading
        self.add_class("msg", f"msg-{kind}")
        self.update(self.render_text(content))

    def render_text(self, content: str) -> Text:
        name_style, body_style = MESSAGE_KIND_STYLES.get(self.kind, ("dim", "dim"))
        text = Text()
        if self.heading:
            text.append(f"{self.heading}\n", style=name_style)
        if content:
            text.append(content, style=body_style)
        return text

    def set_content(self, content: str) -> None:
        self.update(self.render_text(content))


class ChatLog(VerticalScroll):
    """Scrolling list of chat message blocks with streaming support.

    Each message is its own ``MessageBlock`` with a distinct CSS class
    (``.msg-user``, ``.msg-assistant``, ``.msg-tool``, ``.msg-error``,
    ``.msg-thinking``, ``.msg-system``) so the conversation reads as distinct
    blocks rather than a flat log. ``begin_stream``/``stream``/``end_stream``
    render streaming tokens into the most recent assistant block.
    """

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("id", "chat-log")
        super().__init__(**kwargs)
        self._stream_block: MessageBlock | None = None
        self._stream_content = ""

    def _append(self, kind: str, name: str, content: str) -> MessageBlock:
        block = MessageBlock(kind, name, content)
        self.mount(block)
        self.scroll_end(animate=False)
        return block

    def system(self, message: str) -> None:
        self._append("system", "", message)

    def error(self, message: str) -> None:
        self._append("error", "error", message)

    def user(self, name: str, content: str) -> None:
        self._append("user", name, content)

    def assistant(self, name: str, content: str) -> None:
        self._append("assistant", name, content)

    def tool(self, name: str, content: str) -> None:
        self._append("tool", f"tool · {name or '?'}", (content or "")[:2000])

    def thinking(self, name: str, content: str) -> None:
        stripped = (content or "").strip()
        if stripped:
            self._append("thinking", f"{name} · thinking", stripped[:2000])

    def begin_stream(self, name: str) -> None:
        self._stream_content = ""
        self._stream_block = self._append("assistant", name, "")
        if self._stream_block is not None:
            self._stream_block.add_class("streaming")

    def stream(self, delta: str) -> None:
        if self._stream_block is None:
            return
        self._stream_content += delta
        self._stream_block.set_content(self._stream_content)
        self.scroll_end(animate=False)

    def end_stream(self) -> None:
        if self._stream_block is not None:
            self._stream_block.remove_class("streaming")
        self._stream_block = None
        self._stream_content = ""

    def clear(self) -> None:
        for child in list(self.query(MessageBlock)):
            child.remove()
        self._stream_block = None
        self._stream_content = ""
