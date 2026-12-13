"""Tool registry: validation, permissions, timeouts and output limits."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from amo_agent.core.config import SecurityConfig
from amo_agent.core.errors import PermissionDenied
from amo_agent.core.events import EventBus
from amo_agent.core.logging import get_logger, redact
from amo_agent.core.utils import truncate
from amo_agent.security.permissions import PermissionManager
from amo_agent.tools.base import Tool, ToolContext, ToolResult, validate_arguments

log = get_logger("tools")


class ToolRegistry:
    def __init__(
        self,
        security: SecurityConfig | None = None,
        events: EventBus | None = None,
    ) -> None:
        self.security = security or SecurityConfig()
        self.events = events
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        if tool.name in self._tools and not replace:
            raise ValueError(f"Tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def tools(self, *, enabled_only: bool = True) -> list[Tool]:
        values = list(self._tools.values())
        if enabled_only:
            values = [tool for tool in values if tool.enabled]
        allowlist = self.security.tool_allowlist
        if allowlist is not None:
            values = [tool for tool in values if tool.name in allowlist]
        return sorted(values, key=lambda tool: tool.name)

    def specs(self) -> list[Any]:
        return [tool.spec() for tool in self.tools()]

    def names(self) -> list[str]:
        return [tool.name for tool in self.tools()]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        context: ToolContext,
        *,
        timeout: float | None = None,
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None or not tool.enabled:
            return ToolResult.failure(f"Unknown or disabled tool {name!r}")
        if self.security.tool_allowlist is not None and name not in self.security.tool_allowlist:
            return ToolResult.failure(f"Tool {name!r} is not in the allowlist")
        errors = validate_arguments(tool.parameters, arguments)
        if errors:
            return ToolResult.failure("Invalid arguments: " + "; ".join(errors))

        permissions = context.permissions
        if permissions is None:
            permissions = PermissionManager(self.security, audit=None)
        started = time.monotonic()
        if self.events:
            await self.events.emit("tool_started", tool=name, arguments=arguments)
        try:
            await permissions.require(tool.permission, name)
            limit = timeout or tool.timeout or self.security.max_tool_seconds
            result = await asyncio.wait_for(tool.run(arguments, context), timeout=limit)
            if not isinstance(result, ToolResult):
                result = ToolResult.success(str(result))
        except PermissionDenied as exc:
            result = ToolResult.failure(str(exc))
        except TimeoutError:
            result = ToolResult.failure(f"Tool {name!r} timed out after {limit:.0f}s")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced to the agent, not raised
            log.warning("Tool %s failed: %s", name, redact(exc))
            result = ToolResult.failure(f"Tool {name!r} failed: {redact(exc)}")

        if result.ok:
            result.output = truncate(
                result.output or "", self.security.max_tool_output_chars, "\n...[tool output truncated]"
            )
        duration = round(time.monotonic() - started, 3)
        result.metadata.setdefault("duration_seconds", duration)
        if self.events:
            await self.events.emit(
                "tool_finished",
                tool=name,
                ok=result.ok,
                duration=duration,
                error=result.error,
            )
        return result
