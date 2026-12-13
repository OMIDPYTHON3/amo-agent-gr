"""Public plugin API.

A plugin is a Python module that exposes either a module-level ``PLUGIN``
instance or a ``Plugin`` subclass. Plugins receive a small configuration dict
and may contribute tools. Every tool call still passes through the permission
manager; plugins never get implicit filesystem or shell access.

Example plugin module::

    from amo_agent.plugins.api import Plugin, PluginMetadata
    from amo_agent.tools.base import FunctionTool, ToolResult

    async def shout(arguments, context):
        return ToolResult.success(str(arguments["text"]).upper())

    class ShoutPlugin(Plugin):
        metadata = PluginMetadata(
            name="shout", version="1.0.0", description="Uppercase text",
            permissions=["local"],
        )
        def tools(self):
            return [FunctionTool(
                "shout", "Uppercase text",
                {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                shout, permission="local", source="plugin:shout",
            )]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from amo_agent.tools.base import Tool


@dataclass
class PluginMetadata:
    name: str
    version: str = "0.1.0"
    description: str = ""
    author: str = ""
    permissions: list[str] = field(default_factory=list)
    homepage: str = ""


class Plugin:
    """Base class for amo-agent-gr plugins."""

    metadata: PluginMetadata = PluginMetadata(name="unnamed")

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}

    def tools(self) -> list[Tool]:
        return []

    async def on_load(self) -> None:
        return None

    async def on_unload(self) -> None:
        return None
