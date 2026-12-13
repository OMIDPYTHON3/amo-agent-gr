"""Tiny async event bus used to surface agent activity in the TUI/CLI."""

from __future__ import annotations

import inspect
from collections import defaultdict
from typing import Any, Awaitable, Callable

Handler = Callable[..., Any | Awaitable[Any]]


class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, event: str, handler: Handler) -> Callable[[], None]:
        self._subscribers[event].append(handler)
        return lambda: self.unsubscribe(event, handler)

    def unsubscribe(self, event: str, handler: Handler) -> None:
        if handler in self._subscribers.get(event, []):
            self._subscribers[event].remove(handler)

    async def emit(self, event: str, **payload: Any) -> None:
        for handler in list(self._subscribers.get(event, [])):
            result = handler(**payload)
            if inspect.isawaitable(result):
                await result

    def emit_soon(self, loop: Any, event: str, **payload: Any) -> None:
        """Schedule an emit from sync code running inside an event loop."""
        loop.create_task(self.emit(event, **payload))
