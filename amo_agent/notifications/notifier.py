"""ntfy and Telegram notifications with quiet hours and redaction."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx

from amo_agent.core.config import NotificationConfig, QuietHours, resolve_secret
from amo_agent.core.logging import get_logger, redact
from amo_agent.core.timeutils import in_quiet_hours
from amo_agent.core.utils import truncate

log = get_logger("notifications")


@dataclass
class NotificationResult:
    channel: str
    status: str  # sent | skipped | error
    detail: str = ""


class NotificationChannel:
    name = "channel"

    async def send(self, title: str, message: str, *, priority: str = "default", tags: list[str] | None = None) -> NotificationResult:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class NtfyChannel(NotificationChannel):
    name = "ntfy"

    @staticmethod
    def _header(value: str) -> str:
        """HTTP headers must be latin-1; keep the original text in the body."""
        return str(value).replace("\n", " ").encode("latin-1", "replace").decode("latin-1")

    def __init__(self, config: NotificationConfig, *, http: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._http = http
        self._owns_http = http is None

    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=20)
        return self._http

    async def send(self, title: str, message: str, *, priority: str = "default", tags: list[str] | None = None) -> NotificationResult:
        cfg = self.config.ntfy
        topic = cfg.topic.strip()
        if not cfg.enabled or not topic:
            return NotificationResult(self.name, "skipped", "ntfy is not configured")
        safe_title = self._header(title)
        headers = {
            "Title": safe_title,
            "Priority": self._header(priority or cfg.priority),
            "Tags": self._header(",".join(tags or cfg.tags)),
        }
        token = resolve_secret(cfg.token)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = message if safe_title == title else f"{title}\n\n{message}"
        url = f"{cfg.server_url.rstrip('/')}/{topic}"
        try:
            response = await self.http().post(url, content=body.encode("utf-8"), headers=headers)
        except httpx.HTTPError as exc:
            return NotificationResult(self.name, "error", redact(exc))
        if response.status_code >= 400:
            return NotificationResult(self.name, "error", f"HTTP {response.status_code}")
        return NotificationResult(self.name, "sent")

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None


class TelegramChannel(NotificationChannel):
    name = "telegram"

    def __init__(self, config: NotificationConfig, *, http: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._http = http
        self._owns_http = http is None

    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=20)
        return self._http

    async def send(self, title: str, message: str, *, priority: str = "default", tags: list[str] | None = None) -> NotificationResult:
        cfg = self.config.telegram
        token = resolve_secret(cfg.bot_token)
        if not cfg.enabled or not token or not cfg.chat_id:
            return NotificationResult(self.name, "skipped", "Telegram is not configured")
        text = f"{title}\n\n{message}" if message else title
        try:
            response = await self.http().post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": cfg.chat_id, "text": truncate(text, 4000), "disable_web_page_preview": True},
            )
        except httpx.HTTPError as exc:
            return NotificationResult(self.name, "error", redact(exc))
        if response.status_code >= 400:
            return NotificationResult(self.name, "error", f"HTTP {response.status_code}")
        return NotificationResult(self.name, "sent")

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None


class NotificationManager:
    def __init__(self, config: NotificationConfig, *, http: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self.channels: list[NotificationChannel] = []
        if config.ntfy.enabled:
            self.channels.append(NtfyChannel(config, http=http))
        if config.telegram.enabled:
            self.channels.append(TelegramChannel(config, http=http))

    def _quiet_hours(self, character: Any) -> QuietHours:
        if character is not None and getattr(character, "notification_preferences", None):
            return character.notification_preferences.quiet_hours
        return self.config.quiet_hours

    def _allowed(self, character: Any, event: str) -> bool:
        if event not in self.config.events:
            return False
        if character is not None and getattr(character, "notification_preferences", None):
            prefs = character.notification_preferences
            if not prefs.enabled or event not in prefs.events:
                return False
        return True

    async def send(
        self,
        title: str,
        message: str,
        *,
        character: Any = None,
        event: str = "character_activity",
        priority: str = "default",
        tags: list[str] | None = None,
        force: bool = False,
    ) -> list[NotificationResult]:
        if not force and not self._allowed(character, event):
            return []
        quiet = self._quiet_hours(character)
        if not force and in_quiet_hours(quiet):
            return []
        if not self.channels:
            return []
        safe_title = redact(truncate(title, 120))
        safe_message = redact(truncate(message, 1500))
        results = await asyncio.gather(
            *(channel.send(safe_title, safe_message, priority=priority, tags=tags) for channel in self.channels),
            return_exceptions=True,
        )
        output: list[NotificationResult] = []
        for channel, result in zip(self.channels, results):
            if isinstance(result, Exception):
                output.append(NotificationResult(channel.name, "error", redact(result)))
            else:
                output.append(result)
        for result in output:
            if result.status == "error":
                log.warning("Notification via %s failed: %s", result.channel, result.detail)
        return output

    async def test(self, *, http: httpx.AsyncClient | None = None) -> list[NotificationResult]:
        return await self.send(
            "amo-agent-gr test",
            "Notifications are working.",
            event="character_activity",
            force=True,
        )

    async def aclose(self) -> None:
        for channel in self.channels:
            await channel.aclose()
