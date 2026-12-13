"""Example plugin: word statistics.

Copy to ``$AMO_DATA_DIR/plugins/word_stats.py`` (usually
``~/.local/share/amo-agent-gr/plugins/``) and enable it with:

    amo-agent-gr plugin list
    amo-agent-gr plugin enable word-stats
"""

from __future__ import annotations

from amo_agent.plugins.api import Plugin, PluginMetadata
from amo_agent.tools.base import FunctionTool, ToolResult


async def word_count(arguments, context):
    text = str(arguments.get("text", ""))
    words = text.split()
    characters = len(text)
    unique = len({word.strip(".,!?;:").lower() for word in words if word.strip(".,!?;:")})
    return ToolResult.success(f"words={len(words)} unique={unique} characters={characters}")


class WordStatsPlugin(Plugin):
    metadata = PluginMetadata(
        name="word-stats",
        version="1.0.0",
        description="Count words, unique words and characters.",
        author="amo-agent-gr example",
        permissions=["local"],
    )

    def tools(self):
        return [
            FunctionTool(
                name="word_count",
                description="Count words, unique words and characters in a text.",
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                handler=word_count,
                permission="local",
                source="plugin:word-stats",
            )
        ]


PLUGIN = WordStatsPlugin()
