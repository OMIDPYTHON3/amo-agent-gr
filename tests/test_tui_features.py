"""Tests for the redesigned TUI widgets and chat input behaviours."""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Input

from amo_agent.tui.widgets import ChatInput, ChatLog, MessageBlock, ParamsForm


class ChatProbe(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.submitted: list[str] = []

    def compose(self) -> ComposeResult:
        yield ChatInput(id="probe-input")

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        text = event.text.strip()
        if text:
            self.submitted.append(text)


class ParamsProbe(App[None]):
    def compose(self) -> ComposeResult:
        yield ParamsForm(id="probe-form")


class LogProbe(App[None]):
    def compose(self) -> ComposeResult:
        yield ChatLog(id="probe-log")


async def test_chat_input_enter_sends():
    app = ChatProbe()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("h", "i")
        await pilot.press("enter")
        await pilot.pause()
        assert app.submitted == ["hi"]
        # Input keeps its text — the host decides whether to clear it.
        assert app.query_one("#probe-input", ChatInput).text == "hi"


async def test_chat_input_shift_enter_newline_and_empty_send_ignored():
    app = ChatProbe()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.press("shift+enter")
        await pilot.press("b")
        await pilot.pause()
        assert app.query_one("#probe-input", ChatInput).text == "a\nb"
        # Whitespace-only input on Enter does not emit a message.
        app.query_one("#probe-input", ChatInput).load_text("   ")
        await pilot.press("enter")
        await pilot.pause()
        assert app.submitted == []


async def test_char_log_blocks_and_streaming():
    probe = LogProbe()
    async with probe.run_test() as pilot:
        await pilot.pause()
        log = probe.query_one("#probe-log", ChatLog)
        log.user("You", "hello")
        log.assistant("Ava", "hi")
        log.tool("search", "results")
        log.error("boom")
        log.thinking("Ava", "hmm")
        log.begin_stream("Ava")
        log.stream("part1 ")
        log.stream("part2")
        log.end_stream()
        await pilot.pause()
        blocks = list(probe.query(MessageBlock))
        kinds = [block.kind for block in blocks]
        assert kinds == ["user", "assistant", "tool", "error", "thinking", "assistant"]
        # The streamed assistant block accumulated both deltas.
        assert "part1 part2" in blocks[-1].content.plain
        # Streaming class was stripped once the stream finished.
        assert "streaming" not in blocks[-1].classes
        log.clear()
        await pilot.pause()
        assert len(list(probe.query(MessageBlock))) == 0


def _input(probe: App[None], key: str) -> Input:
    return probe.query_one(f"#{key}", Input)


async def test_params_form_round_trip_and_validation():
    probe = ParamsProbe()
    async with probe.run_test() as pilot:
        await pilot.pause()
        form = probe.query_one("#probe-form", ParamsForm)
        _input(probe, "param-temperature").value = "1.2"
        _input(probe, "param-top_p").value = "0.5"
        _input(probe, "param-max_tokens").value = "2048"
        _input(probe, "param-seed").value = "42"
        _input(probe, "param-stop").value = "You:, END"
        _input(probe, "param-reasoning_effort").value = "low"
        _input(probe, "param-response_format").value = '{"type":"json_object"}'
        payload = form.to_params().to_payload()
        assert payload["temperature"] == 1.2
        assert payload["top_p"] == 0.5
        assert payload["max_tokens"] == 2048
        assert payload["seed"] == 42
        assert payload["stop"] == ["You:", "END"]
        assert payload["reasoning_effort"] == "low"
        assert payload["response_format"] == {"type": "json_object"}
        # Values are restored from an existing ModelParams.
        form.from_params(form.to_params())
        assert _input(probe, "param-temperature").value == "1.2"
        assert _input(probe, "param-stop").value == "You:, END"


async def test_params_form_range_validation_and_reset():
    probe = ParamsProbe()
    async with probe.run_test() as pilot:
        await pilot.pause()
        form = probe.query_one("#probe-form", ParamsForm)
        _input(probe, "param-temperature").value = "9"
        with pytest.raises(ValueError):
            form.to_params()
        form.reset()
        assert _input(probe, "param-temperature").value == ""
        assert form.to_params() is not None


def test_stream_chunk_carries_thinking():
    from amo_agent.providers.base import StreamChunk

    chunk = StreamChunk(delta="answer", thinking="reasoning", done=True)
    assert chunk.thinking == "reasoning"
    assert chunk.delta == "answer"


# ---------------------------------------------------------------------------
# Full-screen interaction tests (provider wizard, model switcher, params)
# ---------------------------------------------------------------------------
async def test_provider_wizard_creates_provider(tmp_path, monkeypatch):
    from textual.widgets import Input

    from amo_agent.tui.app import AmoTUI
    from amo_agent.tui.screens import ProviderScreen, ProviderWizardScreen

    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    app = AmoTUI(config_file)
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app.push_screen(ProviderScreen())
        await pilot.pause()
        assert isinstance(app.screen, ProviderScreen)
        await pilot.click("#provider-new")
        await pilot.pause()
        await pilot.pause()
        assert isinstance(app.screen, ProviderWizardScreen)
        wizard = app.screen
        wizard._choose_type("openai")
        wizard.query_one("#wizard-name", Input).value = "test-openai"
        wizard.query_one("#wizard-base", Input).value = "https://api.openai.com/v1"
        await pilot.click("#wizard-create")
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()
        created = app.context.config.providers.get("test-openai")
        assert created is not None
        assert created.type == "openai"
        assert app.context.config.active_provider == "test-openai"


async def test_chat_model_switcher_applies_model(tmp_path, monkeypatch):
    from amo_agent.core.config import ProviderConfig
    from amo_agent.tui.app import AmoTUI
    from amo_agent.tui.screens import ModelScreen
    from textual.widgets import Input

    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    app = AmoTUI(config_file)
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        provider = ProviderConfig(
            name="main",
            type="openai",
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-4o-mini",
            enabled=True,
        )
        app.context.config.providers["main"] = provider
        app.context.config.active_provider = "main"
        app.context.save()
        await pilot.press("ctrl+e")
        await pilot.pause()
        await pilot.pause()
        assert isinstance(app.screen, ModelScreen)
        app.screen.query_one("#model-manual", Input).value = "gpt-4o"
        app.screen._apply("gpt-4o")
        await pilot.pause()
        await pilot.pause()
        # The chat model switcher applies to the active character by default.
        assert app.context.character.model_override == "gpt-4o"


async def test_chat_model_params_save_visually(tmp_path, monkeypatch):
    from amo_agent.core.config import ProviderConfig
    from amo_agent.tui.app import AmoTUI
    from amo_agent.tui.screens import ModelParamsScreen
    from textual.widgets import Input

    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    app = AmoTUI(config_file)
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        provider = ProviderConfig(
            name="main",
            type="openai",
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-4o-mini",
            enabled=True,
        )
        app.context.config.providers["main"] = provider
        app.context.config.active_provider = "main"
        app.context.save()
        await pilot.press("ctrl+y")
        await pilot.pause()
        await pilot.pause()
        assert isinstance(app.screen, ModelParamsScreen)
        app.screen.query_one("#param-temperature", Input).value = "1.1"
        app.screen.query_one("#param-top_p", Input).value = "0.9"
        await pilot.click("#params-save")
        await pilot.pause()
        await pilot.pause()
        saved = app.context.config.providers["main"].params
        assert saved is not None
        assert saved.temperature == 1.1
        assert saved.top_p == 0.9
