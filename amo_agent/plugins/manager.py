"""Plugin discovery, loading and lifecycle management."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from amo_agent.core.config import PERMISSIONS, PluginConfig
from amo_agent.core.logging import get_logger
from amo_agent.core.paths import plugins_dir
from amo_agent.core.utils import safe_json_loads
from amo_agent.plugins.api import Plugin, PluginMetadata
from amo_agent.storage.db import Database
from amo_agent.tools.registry import ToolRegistry

log = get_logger("plugins")


@dataclass
class LoadedPlugin:
    name: str
    metadata: PluginMetadata
    plugin: Plugin
    module_name: str
    path: str
    tools: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.metadata.version,
            "description": self.metadata.description,
            "author": self.metadata.author,
            "permissions": self.metadata.permissions,
            "tools": self.tools,
            "path": self.path,
            "error": self.error,
        }


class PluginManager:
    def __init__(
        self,
        config: PluginConfig,
        registry: ToolRegistry,
        *,
        db: Database | None = None,
        extra_paths: list[Path] | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.db = db
        self.extra_paths = extra_paths or []
        self.loaded: dict[str, LoadedPlugin] = {}
        self.errors: dict[str, str] = {}

    # -- state ---------------------------------------------------------
    def _settings(self, name: str) -> dict[str, Any]:
        settings = dict(self.config.settings.get(name) or {})
        if self.db is not None:
            row = self.db.query_one("SELECT config FROM plugin_state WHERE name=?", (name,))
            if row:
                settings.update(safe_json_loads(row["config"], {}))
        return settings

    def is_enabled(self, name: str) -> bool:
        if not self.config.enabled or name in self.config.disabled:
            return False
        if self.db is not None:
            row = self.db.query_one("SELECT enabled FROM plugin_state WHERE name=?", (name,))
            if row is not None:
                return bool(row["enabled"])
        return True

    def set_enabled(self, name: str, enabled: bool) -> None:
        if self.db is not None:
            self.db.execute(
                "INSERT INTO plugin_state(name, enabled, config) VALUES(?,?,?)"
                " ON CONFLICT(name) DO UPDATE SET enabled=excluded.enabled",
                (name, int(enabled), "{}"),
            )
        if enabled and name in self.config.disabled:
            self.config.disabled.remove(name)
        elif not enabled and name not in self.config.disabled:
            self.config.disabled.append(name)

    # -- discovery -----------------------------------------------------
    def search_paths(self) -> list[Path]:
        paths = [Path(item).expanduser() for item in self.config.paths]
        paths.extend(Path(item).expanduser() for item in self.extra_paths)
        paths.append(plugins_dir())
        seen: list[Path] = []
        for path in paths:
            if path not in seen and path.exists():
                seen.append(path)
        return seen

    def discover(self) -> list[LoadedPlugin]:
        for path in self.search_paths():
            if path.is_file() and path.suffix == ".py":
                self._load_file(path)
            elif path.is_dir():
                for file in sorted(path.glob("*.py")):
                    if not file.name.startswith("_"):
                        self._load_file(file)
        return list(self.loaded.values())

    def _load_file(self, path: Path) -> LoadedPlugin | None:
        if not path.exists():
            return None
        module_name = "amo_plugin_" + hashlib.sha1(str(path).encode()).hexdigest()[:10]
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001 - a broken plugin must not crash the app
            self.errors[str(path)] = str(exc)
            log.warning("Plugin %s failed to import: %s", path, exc)
            return None
        candidate = getattr(module, "PLUGIN", None)
        plugin: Plugin | None = candidate if isinstance(candidate, Plugin) else None
        if plugin is None:
            classes = [
                value
                for _, value in inspect.getmembers(module, inspect.isclass)
                if issubclass(value, Plugin) and value is not Plugin and value.__module__ == module.__name__
            ]
            if classes:
                try:
                    plugin = classes[0](self._settings(classes[0].metadata.name))
                except Exception as exc:  # noqa: BLE001
                    self.errors[str(path)] = str(exc)
                    return None
        if plugin is None:
            log.debug("No plugin found in %s", path)
            return None
        metadata = plugin.metadata
        if not metadata.name or not metadata.name.replace("-", "").replace("_", "").isalnum():
            self.errors[str(path)] = f"invalid plugin name {metadata.name!r}"
            return None
        if metadata.name in self.loaded:
            return self.loaded[metadata.name]
        invalid = [permission for permission in metadata.permissions if permission not in PERMISSIONS]
        if invalid:
            self.errors[str(path)] = f"unknown permissions: {', '.join(invalid)}"
            return None
        entry = LoadedPlugin(
            name=metadata.name,
            metadata=metadata,
            plugin=plugin,
            module_name=module_name,
            path=str(path),
        )
        self.loaded[metadata.name] = entry
        if not self.is_enabled(metadata.name):
            log.info("Plugin %s discovered but disabled", metadata.name)
            return entry
        try:
            for tool in plugin.tools():
                if tool.permission not in metadata.permissions:
                    entry.error = f"tool {tool.name!r} uses undeclared permission {tool.permission!r}"
                    log.warning(entry.error)
                    continue
                if self.registry.get(tool.name) is not None:
                    entry.error = f"tool name {tool.name!r} already registered"
                    log.warning(entry.error)
                    continue
                tool.source = f"plugin:{metadata.name}"
                self.registry.register(tool)
                entry.tools.append(tool.name)
        except Exception as exc:  # noqa: BLE001
            entry.error = str(exc)
            log.warning("Plugin %s tool registration failed: %s", metadata.name, exc)
        return entry

    def load(self) -> list[LoadedPlugin]:
        return self.discover()

    def unload(self, name: str) -> bool:
        entry = self.loaded.pop(name, None)
        if not entry:
            return False
        for tool_name in entry.tools:
            self.registry.unregister(tool_name)
        entry.tools.clear()
        return True

    def reload(self, name: str) -> LoadedPlugin | None:
        entry = self.loaded.get(name)
        if not entry:
            return None
        path = Path(entry.path)
        self.unload(name)
        return self._load_file(path)

    def list_plugins(self) -> list[dict[str, Any]]:
        items = [entry.to_dict() for entry in self.loaded.values()]
        for path, error in self.errors.items():
            items.append({"name": Path(path).stem, "path": path, "error": error, "tools": []})
        return sorted(items, key=lambda item: item["name"])
