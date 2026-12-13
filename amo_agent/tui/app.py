"""OpenCode-inspired terminal UI for amo-agent-gr (Textual).

The chat pane is the main view: per-message blocks (user / assistant /
tool / error / thinking / system), streaming into the last assistant block,
a status bar showing the active provider and model, and a fixed multi-line
input at the bottom with Enter = send / Shift+Enter = newline.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Callable

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, Label, ListItem, ListView, RichLog, Static

from amo_agent.app import AppContext
from amo_agent.tui.screens import (
    CharacterScreen,
    ConversationScreen,
    HelpScreen,
    MemoryScreen,
    ModelParamsScreen,
    ModelScreen,
    ProviderScreen,
    SettingsScreen,
    TaskScreen,
)
from amo_agent.tui.widgets import ChatInput, ChatLog, PermissionScreen

CSS = """
Screen { background: #0d1117; color: #c9d1d9; }
Header { background: #11161d; color: #7ee787; }
Footer { background: #11161d; }
#main-row { height: 1fr; }
.pane { border: round #232a33; padding: 0 1; height: 1fr; }
#sidebar-pane { width: 26; }
#activity-pane { width: 34; }
#chat-pane { width: 1fr; }
.pane-title { text-style: bold; color: #7ee787; height: 1; padding: 0 0 0 0; }
.section-title { color: #56d4dd; text-style: bold; height: 1; margin-top: 1; }
.section-title.small { margin-top: 0; height: auto; }
#sidebar { height: auto; max-height: 14; background: transparent; }
#sidebar-status { color: #8b949e; margin-top: 1; height: auto; }
#key-help { color: #8b949e; height: auto; margin-top: 1; }
#chat-status { height: 1; color: #8b949e; padding: 0 1; background: #11161d; }
#chat-log { height: 1fr; background: #0d1117; }
.msg { padding: 0 1 0 1; margin: 0 0 0 0; }
.msg-user { background: #161b22; }
.msg-assistant { background: #141820; }
.msg-tool { color: #d2a8ff; padding-left: 3; }
.msg-error { background: #2d1517; color: #ff7b72; padding-left: 3; }
.msg-thinking { color: #8b949e; padding-left: 3; }
.msg-system { color: #8b949e; padding-left: 3; }
.msg-user .msg-body, .msg-assistant .msg-body, .msg-tool .msg-body { color: #c9d1d9; }
#chat-input { height: 6; border: round #30363d; background: #11161d; }
#chat-input:focus { border: round #56d4dd; }
#input-help { height: 1; color: #8b949e; }
#activity-log { height: 1fr; background: #0d1117; border: none; }
.hidden { display: none; }
ListItem { padding: 0 1; background: transparent; }
ListItem.--highlight { background: #1f6feb; color: #ffffff; }

/* ---- dialogs & forms ---- */
ModalScreen { align: center middle; background: #0d1117; }
.dialog { background: #11161d; border: round #56d4dd; padding: 1 2; width: 70; height: auto; }
.dialog.wide { width: 95%; height: 92%; }
.dialog-title { text-style: bold; color: #7ee787; height: 1; }
.dialog-split { height: 1fr; }
.dialog-col { width: 1fr; height: 100%; padding: 0 1; }
.dialog-col.grow { width: 2fr; }
.field-label { color: #8b949e; height: 1; margin-top: 1; }
.field-hint { color: #6e7681; height: auto; }
.button-row { height: auto; margin-top: 1; }
.button-row Button { margin-right: 1; }
.muted { color: #8b949e; }
.search-row { height: auto; }
.small-input { width: 24; margin-right: 1; }
.grow { width: 1fr; }
.command-input { width: 1fr; }
.dialog Input, .dialog TextArea { width: 1fr; }
.select-field { width: 100%; }
.short-editor { height: 5; border: round #30363d; }
.tall-list { height: 1fr; }
.compact { width: 1fr; }
.small-button { width: auto; }
#provider-status, #character-status, #settings-status, #memory-status, #conversation-status,
#wizard-status, #model-status, #params-status, #param-status { margin-top: 1; height: auto; }
#task-detail, #memory-detail, #conversation-detail { height: 100%; background: #0d1117; border: none; }
.filter-list { height: 1fr; }
#provider-pane, #model-pane, #character-pane, #memory-pane, #conversation-pane { height: 1fr; }
.kv-row { height: auto; }
.kv-key { width: 25%; margin-right: 1; }
.kv-value { width: 1fr; margin-right: 1; }
.kv-del { width: 8; }
.kv-add { width: auto; margin-top: 1; }
.help-body { height: auto; width: 100%; color: #c9d1d9; }
.trait-col { width: 1fr; }
.permission-grid { height: auto; }
.permission-cell { width: 96; }
.permission-label { color: #8b949e; height: 1; }
.permission-select { width: 100%; }
.input-error { border: round #f85149; }
"""

NAV_ITEMS = [
    ("chat", "Chat"),
    ("characters", "Characters"),
    ("conversations", "Conversations"),
    ("tasks", "Tasks"),
    ("scheduler", "Scheduler"),
    ("memory", "Memory"),
    ("providers", "Providers"),
    ("plugins", "Plugins"),
]


class AmoTUI(App[None]):
    TITLE = "amo-agent-gr"
    SUB_TITLE = "multi-character companion agent"
    ENABLE_COMMAND_PALETTE = False
    CSS = CSS
    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit", priority=True, show=False),
        Binding("ctrl+enter", "send", "Send", priority=True, show=False),
        Binding("f5", "send", "Send", priority=True, show=False),
        Binding("ctrl+p", "providers", "Providers"),
        Binding("ctrl+n", "new_conversation", "New chat"),
        Binding("ctrl+t", "tasks", "Tasks"),
        Binding("ctrl+s", "settings", "Settings"),
        Binding("ctrl+m", "memory", "Memory"),
        Binding("ctrl+l", "clear_view", "Clear"),
        Binding("ctrl+k", "characters", "Characters"),
        Binding("ctrl+r", "activity", "Activity"),
        Binding("ctrl+o", "toggle_sidebar", "Navigation"),
        # The next three are priority so they fire even while the chat text
        # area is focused (TextArea/Input would otherwise swallow ctrl+e/y/u).
        Binding("ctrl+e", "model", "Switch model", priority=True),
        Binding("ctrl+y", "params", "Model params", priority=True),
        Binding("ctrl+u", "conversations", "Conversations", priority=True),
        Binding("question_mark", "help", "Help"),
        Binding("f2", "characters", "Characters", show=False),
        Binding("f3", "memory", "Memory", show=False),
        Binding("f4", "tasks", "Tasks", show=False),
    ]

    def __init__(self, config_file: Path | None = None) -> None:
        super().__init__()
        self.config_file = config_file
        self.context: AppContext | None = None
        self.conversation: Any = None
        self._unsubscribers: list[Callable[[], None]] = []
        self._activity_started: float | None = None
        self._activity_tokens = 0
        self._closed = False
        self._startup_error: str | None = None
        self._sending = False

    # -- layout --------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main-row"):
            with Vertical(id="sidebar-pane", classes="pane"):
                yield Static("NAVIGATION", classes="section-title")
                with ListView(id="sidebar"):
                    for key, label in NAV_ITEMS:
                        yield ListItem(Label(label), id=f"nav-{key}")
                yield Static("", id="sidebar-status", markup=False)
                yield Static(
                    "Enter send · Shift+Enter newline\n"
                    "Ctrl+E model · Ctrl+Y params · Ctrl+P providers\n"
                    "Ctrl+K charts · Ctrl+T tasks · Ctrl+M memory\n"
                    "Ctrl+S settings · Ctrl+N new · Ctrl+R activity\n"
                    "Ctrl+O nav · ? help · Ctrl+C quit",
                    id="key-help",
                )
            with Vertical(id="chat-pane", classes="pane"):
                yield Static("", id="chat-title", classes="pane-title", markup=False)
                yield Static("", id="chat-status", markup=False)
                yield ChatLog(id="chat-log")
                yield ChatInput(id="chat-input", placeholder="Write a message...")
                yield Static(
                    "Enter = send · Shift+Enter = newline · F5/Ctrl+Enter = send · Ctrl+E = model",
                    id="input-help",
                )
            with Vertical(id="activity-pane", classes="pane"):
                yield Static("AGENT ACTIVITY", classes="section-title")
                yield Static("Idle", id="activity-status", markup=False)
                yield Static("objective: -", id="activity-objective", markup=False)
                yield Static("step: -", id="activity-step", markup=False)
                yield Static("tool: -", id="activity-tool", markup=False)
                yield Static("tokens: 0", id="activity-tokens", markup=False)
                yield Static("duration: -", id="activity-duration", markup=False)
                yield Static("RECENT EVENTS", classes="section-title")
                yield RichLog(id="activity-log", markup=False)
        yield Footer()

    # -- lifecycle -----------------------------------------------------
    async def on_mount(self) -> None:
        self.query_one("#chat-input", ChatInput).focus()
        self.set_interval(1.0, self._tick_duration)
        try:
            self.context = await AppContext.create(self.config_file)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self._startup_error = str(exc)
            self._write_system(f"Startup error: {exc}")
            return
        self.context.set_approver(self._approve_permission)
        self._subscribe_events()
        self.reload_chat()
        self._refresh_sidebar_status()
        if self.size.width < 76:
            self.query_one("#sidebar-pane").add_class("hidden")
        if self.size.width < 110:
            self.query_one("#activity-pane").add_class("hidden")

    async def on_unmount(self) -> None:
        await self._cleanup()

    async def _cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        for unsubscribe in self._unsubscribers:
            try:
                unsubscribe()
            except Exception:  # noqa: BLE001
                pass
        self._unsubscribers.clear()
        if self.context is not None:
            await self.context.close()

    # -- permissions ---------------------------------------------------
    async def _approve_permission(self, permission: str, tool: str, detail: str) -> bool:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()

        def resolved(result: bool | None) -> None:
            if not future.done():
                future.set_result(bool(result))

        self.push_screen(PermissionScreen(permission, tool, detail), resolved)
        try:
            return await asyncio.wait_for(future, timeout=300)
        except TimeoutError:
            return False

    # -- events --------------------------------------------------------
    def _subscribe_events(self) -> None:
        if not self.context:
            return
        pairs = [
            ("task_started", self._on_task_started),
            ("task_step", self._on_task_step),
            ("task_finished", self._on_task_finished),
            ("tool_started", self._on_tool_started),
            ("tool_finished", self._on_tool_finished),
        ]
        for event, handler in pairs:
            self._unsubscribers.append(self.context.events.subscribe(event, handler))

    def _on_task_started(self, task_id: str = "", character: str = "", objective: str = "", **_: Any) -> None:
        self._activity_started = time.monotonic()
        self._activity_tokens = 0
        self._set_activity(status=f"Task running ({character})", objective=objective, step="planning", tool="-")
        self._update_meters()
        self._write_activity(f"task {task_id[:8]} started: {objective[:100]}")

    def _on_task_step(
        self,
        task_id: str = "",
        kind: str = "",
        content: str | None = None,
        tool: str | None = None,
        ok: bool | None = None,
        tokens: int = 0,
        **_: Any,
    ) -> None:
        self._activity_tokens += tokens or 0
        if tool:
            self._set_activity(tool=f"{tool}" + ("" if ok is None else f" ({'ok' if ok else 'failed'})"))
        if content:
            self._set_activity(step=f"{kind}: {content[:160]}")
        self._update_meters()
        self._write_activity(f"{kind:<10} {tool or ''} {(content or '')[:120]}")

    def _on_task_finished(self, task_id: str = "", status: str = "", tokens: int = 0, **_: Any) -> None:
        self._set_activity(status=f"Task {status}", step="-")
        self._update_meters()
        self._write_activity(f"task {task_id[:8]} finished: {status} ({tokens} tokens)")

    def _on_tool_started(self, tool: str = "", **_: Any) -> None:
        self._set_activity(tool=f"running {tool}")

    def _on_tool_finished(self, tool: str = "", ok: bool = True, duration: float = 0.0, **_: Any) -> None:
        self._set_activity(tool=f"{tool} {'ok' if ok else 'failed'} ({duration:.2f}s)")
        self._write_activity(f"tool {tool} {'ok' if ok else 'failed'} in {duration:.2f}s")

    def _set_activity(self, **values: str) -> None:
        mapping = {
            "status": "#activity-status",
            "objective": "#activity-objective",
            "step": "#activity-step",
            "tool": "#activity-tool",
        }
        for key, value in values.items():
            selector = mapping.get(key)
            if selector:
                prefix = f"{key}: " if key in ("objective", "step", "tool") else ""
                self.query_one(selector, Static).update(Text(prefix + str(value)))

    def _update_meters(self) -> None:
        self.query_one("#activity-tokens", Static).update(Text(f"tokens: {self._activity_tokens}"))
        self._tick_duration()

    def _tick_duration(self) -> None:
        if self._activity_started is None:
            return
        elapsed = time.monotonic() - self._activity_started
        self.query_one("#activity-duration", Static).update(Text(f"duration: {elapsed:.0f}s"))

    def _write_activity(self, message: str) -> None:
        log = self.query_one("#activity-log", RichLog)
        log.write(Text(message[:300], style="dim"))

    # -- chat ----------------------------------------------------------
    def _provider_model_label(self) -> str:
        """Current provider -> model, honouring per-character overrides."""
        if not self.context:
            return "no provider"
        config = self.context.config
        provider_name = config.active_provider
        provider = config.providers.get(provider_name) if provider_name else None
        if not provider:
            return "no provider"
        character = self.context.character
        model = character.model_override or provider.model
        label = provider_name
        if character.provider_override and character.provider_override in config.providers:
            label = f"{character.provider_override} → {provider_name}"
        if not model:
            return f"{label} · no model selected"
        parts = [f"{label} · {model}"]
        if provider.streaming:
            parts.append("stream")
        if provider.tool_calling:
            parts.append("tools")
        return " · ".join(parts)

    def _refresh_status(self) -> None:
        self.query_one("#chat-status", Static).update(Text(self._provider_model_label(), style="dim"))

    def reload_chat(self) -> None:
        if not self.context:
            return
        character = self.context.character
        if self.conversation is None or self.conversation.character_id != character.id:
            self.conversation = self.context.conversation_for(character)
        conversation = self.conversation
        self._update_title(character.name, conversation.id, conversation.title)
        self._refresh_status()
        log = self.query_one("#chat-log", ChatLog)
        log.clear()
        if self._sending:
            log.system("(reply in progress…)")
        records = self.context.conversations.messages(conversation.id, character.id, limit=40)
        provider_name = self.context.config.active_provider
        if not records:
            guide = f"Provider: {provider_name or 'none — press Ctrl+P to configure'} · Ctrl+E to pick a model."
            log.system(f"New conversation with {character.name}. {guide}")
        for record in records:
            if record.role == "user":
                log.user("You", record.content or "")
            elif record.role == "assistant":
                log.assistant(character.name, record.content or "")
            elif record.role == "tool" and record.content:
                log.tool(record.name or "", record.content or "")

    def _update_title(self, character: str, conversation_id: str, title: str) -> None:
        text = f"{character} · {title} · {conversation_id[:8]}"
        self.query_one("#chat-title", Static).update(Text(text, style="bold #7ee787"))

    def _write_system(self, message: str) -> None:
        self.query_one("#chat-log", ChatLog).system(message)

    def _refresh_sidebar_status(self) -> None:
        if not self.context:
            return
        tasks = self.context.tasks.stats(self.context.character.id)
        jobs = len(self.context.scheduler.list_jobs(character_id=self.context.character.id))
        plugins = len(self.context.plugins.loaded)
        status = (
            f"character: {self.context.character.name}\n"
            f"tasks: {sum(tasks.values())}  jobs: {jobs}\n"
            f"plugins: {plugins}  tools: {len(self.context.tools.names())}"
        )
        self.query_one("#sidebar-status", Static).update(Text(status))

    def _try_send(self, text: str) -> bool:
        """Start a send; returns True when a worker was launched."""
        text = text.strip()
        if not text:
            return False
        if not self._ensure_context():
            return False
        assert self.context is not None
        if not self.context.provider_ready:
            self.notify("No LLM provider configured. Press Ctrl+P to add one.", severity="warning")
            return False
        if self._sending:
            self.notify("Still working on the previous reply.", severity="warning")
            return False
        self._sending = True
        self.run_worker(self._send(text), group="chat")
        return True

    async def _send(self, text: str) -> None:
        try:
            assert self.context is not None
            character = self.context.character
            if self.conversation is None or self.conversation.character_id != character.id:
                self.conversation = self.context.conversation_for(character)
            conversation = self.conversation
            log = self.query_one("#chat-log", ChatLog)
            log.user("You", text)
            self._activity_started = time.monotonic()
            self._set_activity(status=f"Chatting with {character.name}", objective=text[:200], step="waiting", tool="-")
            log.begin_stream(character.name)
            try:
                response = await self.context.chat.send(
                    character, conversation, text, on_delta=self._on_delta
                )
            except Exception as exc:  # noqa: BLE001 - shown to the user
                log.end_stream()
                log.error(f"{exc}")
                self._set_activity(status="Error", step=str(exc)[:200])
                self.notify(str(exc), severity="error")
                return
            finally:
                log.end_stream()
            if response.thinking:
                log.thinking(character.name, response.thinking)
            if not (response.text or response.thinking):
                log.system("(empty response)")
            self._activity_tokens += response.usage.total_tokens
            self._update_meters()
            self._set_activity(status="Idle", step="reply complete")
            refreshed = self.context.conversations.get(conversation.id, character.id)
            if refreshed:
                self.conversation = refreshed
                self._update_title(character.name, refreshed.id, refreshed.title)
            self._refresh_status()
            self._refresh_sidebar_status()
        finally:
            self._sending = False

    def _on_delta(self, delta: str) -> None:
        self.query_one("#chat-log", ChatLog).stream(delta)

    # -- actions -------------------------------------------------------
    def action_send(self) -> None:
        from textual.screen import ModalScreen

        if isinstance(self.screen, ModalScreen):
            return
        try:
            widget = self.query_one("#chat-input", ChatInput)
        except Exception:  # noqa: BLE001
            return
        if self._try_send(widget.text):
            widget.load_text("")

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        if self._try_send(event.text):
            self.query_one("#chat-input", ChatInput).load_text("")

    def action_quit(self) -> None:
        self.exit()

    def action_providers(self) -> None:
        if self._ensure_context():
            self.push_screen(ProviderScreen())

    def action_characters(self) -> None:
        if self._ensure_context():
            self.push_screen(CharacterScreen())

    def action_tasks(self) -> None:
        if self._ensure_context():
            self.push_screen(TaskScreen())

    def action_memory(self) -> None:
        if self._ensure_context():
            self.push_screen(MemoryScreen())

    def action_settings(self) -> None:
        if self._ensure_context():
            self.push_screen(SettingsScreen())

    def action_conversations(self) -> None:
        if self._ensure_context():
            self.push_screen(ConversationScreen())

    def action_model(self) -> None:
        if not self._ensure_context():
            return
        assert self.context is not None
        provider_name = self.context.config.active_provider
        if not provider_name:
            self.notify("No active provider. Press Ctrl+P to add and activate one.", severity="warning")
            return
        self.push_screen(ModelScreen(provider_name, character=self.context.character))

    def action_params(self) -> None:
        if not self._ensure_context():
            return
        assert self.context is not None
        provider_name = self.context.config.active_provider
        if not provider_name:
            self.notify("No active provider. Press Ctrl+P to add and activate one.", severity="warning")
            return
        self.push_screen(ModelParamsScreen(provider_name))

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_toggle_sidebar(self) -> None:
        self.query_one("#sidebar-pane").toggle_class("hidden")

    def action_activity(self) -> None:
        self.query_one("#activity-pane").toggle_class("hidden")

    def action_clear_view(self) -> None:
        self.query_one("#chat-log", ChatLog).clear()

    def action_new_conversation(self) -> None:
        if not self.context:
            return
        self.conversation = self.context.conversation_for(self.context.character, new=True)
        self.reload_chat()
        self._refresh_sidebar_status()
        self.notify("New conversation started.")

    def open_conversation(self, conversation_id: str) -> None:
        if not self.context:
            return
        conversation = self.context.conversations.get(conversation_id, self.context.character.id)
        if conversation is None:
            self.notify("Conversation not found.", severity="error")
            return
        self.conversation = conversation
        self.reload_chat()

    def _ensure_context(self) -> bool:
        if self.context is None:
            self.notify(self._startup_error or "Application is not ready.", severity="error")
            return False
        return True

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != "sidebar":
            return
        key = (event.item.id or "").removeprefix("nav-")
        if key == "chat":
            self.query_one("#chat-input", ChatInput).focus()
        elif key == "characters":
            self.action_characters()
        elif key == "providers":
            self.action_providers()
        elif key == "tasks":
            self.action_tasks()
        elif key == "memory":
            self.action_memory()
        elif key == "settings":
            self.action_settings()
        elif key == "conversations":
            self.action_conversations()
        elif key == "scheduler":
            if self.context:
                info = self.context.scheduler.describe()
                self.notify(f"Scheduler: {info['jobs']} jobs, {info['enabled']} enabled, {info['timezone']}")
        elif key == "plugins":
            if self.context:
                count = len(self.context.plugins.list_plugins())
                self.notify(f"{count} plugin(s) discovered. Use the CLI to enable/disable.")


def run_tui(config_file: Path | None = None) -> int:
    app = AmoTUI(config_file)
    app.run()
    return 0
