from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

from amo_agent.core.config import (
    NotificationConfig,
    NtfyConfig,
    QuietHours,
    TelegramConfig,
)
from amo_agent.core.timeutils import in_quiet_hours
from amo_agent.notifications.notifier import NotificationManager


def test_quiet_hours_overnight():
    quiet = QuietHours(enabled=True, start="22:00", end="08:00", timezone="UTC")
    assert in_quiet_hours(quiet, datetime(2026, 1, 1, 23, 0, tzinfo=ZoneInfo("UTC")))
    assert in_quiet_hours(quiet, datetime(2026, 1, 1, 7, 0, tzinfo=ZoneInfo("UTC")))
    assert not in_quiet_hours(quiet, datetime(2026, 1, 1, 12, 0, tzinfo=ZoneInfo("UTC")))
    daytime = QuietHours(enabled=True, start="09:00", end="17:00", timezone="UTC")
    assert in_quiet_hours(daytime, datetime(2026, 1, 1, 10, 0, tzinfo=ZoneInfo("UTC")))
    assert not in_quiet_hours(daytime, datetime(2026, 1, 1, 18, 0, tzinfo=ZoneInfo("UTC")))
    assert not in_quiet_hours(QuietHours(enabled=False), datetime.now())


async def test_ntfy_and_telegram_delivery():
    captured = []

    def handler(request: httpx.Request):
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": request.content.decode(),
            }
        )
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    config = NotificationConfig(
        ntfy=NtfyConfig(enabled=True, server_url="https://ntfy.test", topic="my-topic", token="tok"),
        telegram=TelegramConfig(enabled=True, bot_token="123:abc", chat_id="42"),
        quiet_hours=QuietHours(enabled=False),
    )
    manager = NotificationManager(config, http=client)
    results = await manager.send("Hello", "World", event="character_activity", force=True)
    assert {result.channel for result in results} == {"ntfy", "telegram"}
    assert all(result.status == "sent" for result in results)
    ntfy = next(item for item in captured if item["url"] == "https://ntfy.test/my-topic")
    assert ntfy["headers"]["title"] == "Hello"
    assert ntfy["headers"]["authorization"] == "Bearer tok"
    assert ntfy["body"] == "World"
    telegram = next(item for item in captured if "sendMessage" in item["url"])
    payload = json.loads(telegram["body"])
    assert payload["chat_id"] == "42"
    assert "Hello" in payload["text"] and "World" in payload["text"]
    await manager.aclose()


async def test_quiet_hours_suppress_notification():
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    config = NotificationConfig(
        ntfy=NtfyConfig(enabled=True, topic="t"),
        quiet_hours=QuietHours(enabled=True, start="00:00", end="23:59"),
    )
    manager = NotificationManager(config, http=client)
    assert await manager.send("x", "y", force=False) == []
    assert calls == []
    forced = await manager.send("x", "y", force=True)
    assert forced and calls
    await manager.aclose()


async def test_character_event_preferences(character):
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    config = NotificationConfig(
        ntfy=NtfyConfig(enabled=True, topic="t"),
        quiet_hours=QuietHours(enabled=False),
    )
    character.notification_preferences.events = ["research"]
    manager = NotificationManager(config, http=client)
    assert await manager.send("x", "y", character=character, event="task_completed") == []
    assert calls == []
    sent = await manager.send("x", "y", character=character, event="research")
    assert sent and calls
    await manager.aclose()


async def test_redaction_and_no_channels():
    captured = []

    def handler(request: httpx.Request):
        captured.append(request.content.decode())
        return httpx.Response(200)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    config = NotificationConfig(
        ntfy=NtfyConfig(enabled=True, topic="t"),
        quiet_hours=QuietHours(enabled=False),
    )
    manager = NotificationManager(config, http=client)
    await manager.send("key", "my token is sk-abcdefghijklmnop", force=True)
    assert "abcdefghijklmnop" not in captured[0]
    await manager.aclose()

    empty = NotificationManager(NotificationConfig(), http=client)
    assert await empty.send("x", "y", force=True) == []
    await empty.aclose()


async def test_ntfy_utf8_title_is_header_safe():
    captured = {}

    def handler(request: httpx.Request):
        captured["headers"] = dict(request.headers)
        captured["body"] = request.content.decode("utf-8")
        return httpx.Response(200)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    config = NotificationConfig(
        ntfy=NtfyConfig(enabled=True, topic="t"),
        quiet_hours=QuietHours(enabled=False),
    )
    manager = NotificationManager(config, http=client)
    results = await manager.send("سلام", "خبر تازه", force=True)
    assert results[0].status == "sent"
    # Header values stay latin-1 encodable; the original UTF-8 title moves into the body.
    captured["headers"]["title"].encode("latin-1")
    assert "سلام" in captured["body"]
    assert "خبر تازه" in captured["body"]
    await manager.aclose()
