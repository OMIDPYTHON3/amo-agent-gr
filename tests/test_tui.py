from __future__ import annotations

from amo_agent.tui.app import AmoTUI
from amo_agent.tui.screens import ProviderScreen


async def test_tui_starts_and_opens_provider_screen(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    app = AmoTUI(config_file)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.context is not None
        assert app.query_one("#chat-input")
        assert app.query_one("#chat-log")
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, ProviderScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ProviderScreen)


async def test_tui_character_screen_and_new_conversation(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    app = AmoTUI(config_file)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        assert app.screen.__class__.__name__ == "CharacterScreen"
        await pilot.press("escape")
        await pilot.pause()
        before = app.context.character.id
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert app.context.character.id == before


async def test_tui_conversation_screen(tmp_path, monkeypatch):
    from amo_agent.tui.screens import ConversationScreen

    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    app = AmoTUI(config_file)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.push_screen(ConversationScreen())
        await pilot.pause()
        assert isinstance(app.screen, ConversationScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ConversationScreen)
