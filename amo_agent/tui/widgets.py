"""Reusable TUI widgets."""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static, TextArea


class ChatInput(TextArea):
    """Multiline input. Enter inserts a newline; Ctrl+Enter is handled by the app."""

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("id", "chat-input")
        super().__init__(**kwargs)

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "ctrl+enter":
            event.prevent_default()
            event.stop()
            self.post_message(self.Submitted(self.text))
            return
        await super()._on_key(event)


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
                Button("Allow", id="allow", variant="primary"),
                Button("Deny", id="deny", variant="error"),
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
    BINDINGS = [Binding("escape", "no", "No")]

    def __init__(self, question: str) -> None:
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Confirm", classes="dialog-title"),
            Static(self.question),
            Horizontal(
                Button("Yes", id="yes", variant="error"),
                Button("No", id="no", variant="primary"),
                classes="button-row",
            ),
            classes="dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_no(self) -> None:
        self.dismiss(False)
