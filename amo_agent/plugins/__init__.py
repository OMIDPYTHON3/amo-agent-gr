"""Extensible plugin system."""

from amo_agent.plugins.api import Plugin, PluginMetadata
from amo_agent.plugins.manager import LoadedPlugin, PluginManager

__all__ = ["LoadedPlugin", "Plugin", "PluginManager", "PluginMetadata"]
