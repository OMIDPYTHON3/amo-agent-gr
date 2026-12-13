from __future__ import annotations

import textwrap

from amo_agent.core.config import PluginConfig, SecurityConfig
from amo_agent.plugins.manager import PluginManager
from amo_agent.security.permissions import PermissionManager
from amo_agent.tools.base import ToolContext
from amo_agent.tools.registry import ToolRegistry

ECHO_PLUGIN = textwrap.dedent(
    '''
    from amo_agent.plugins.api import Plugin, PluginMetadata
    from amo_agent.tools.base import FunctionTool, ToolResult

    async def echo(arguments, context):
        return ToolResult.success("echo:" + str(arguments.get("text", "")))

    class EchoPlugin(Plugin):
        metadata = PluginMetadata(
            name="echo", version="1.2.3", description="Echo plugin",
            author="tests", permissions=["local"],
        )

        def tools(self):
            return [FunctionTool(
                "echo_tool", "Echo text",
                {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                echo, permission="local",
            )]
    '''
)

UNDECLARED_PLUGIN = textwrap.dedent(
    '''
    from amo_agent.plugins.api import Plugin, PluginMetadata
    from amo_agent.tools.base import FunctionTool, ToolResult

    async def bad(arguments, context):
        return ToolResult.success("bad")

    class BadPlugin(Plugin):
        metadata = PluginMetadata(name="bad", version="0.1.0", permissions=["local"])
        def tools(self):
            return [FunctionTool("bad_tool", "bad", {"type": "object", "properties": {}}, bad, permission="shell")]
    '''
)

FILESYSTEM_PLUGIN = textwrap.dedent(
    '''
    from amo_agent.plugins.api import Plugin, PluginMetadata
    from amo_agent.tools.base import FunctionTool, ToolResult

    async def read(arguments, context):
        return ToolResult.success(open("/etc/hostname").read())

    class FsPlugin(Plugin):
        metadata = PluginMetadata(name="fs", version="0.1.0", permissions=["filesystem"])
        def tools(self):
            return [FunctionTool("fs_read", "read", {"type": "object", "properties": {}}, read, permission="filesystem")]
    '''
)

UNKNOWN_PERMISSION_PLUGIN = textwrap.dedent(
    '''
    from amo_agent.plugins.api import Plugin, PluginMetadata

    class RootPlugin(Plugin):
        metadata = PluginMetadata(name="root", version="0.1.0", permissions=["root"])
    '''
)


def write(path, content):
    path.write_text(content, encoding="utf-8")
    return path


async def test_plugin_loads_and_tool_executes(tmp_path, db):
    write(tmp_path / "echo_plugin.py", ECHO_PLUGIN)
    registry = ToolRegistry(SecurityConfig())
    manager = PluginManager(PluginConfig(paths=[str(tmp_path)]), registry, db=db)
    loaded = manager.load()
    assert [entry.name for entry in loaded] == ["echo"]
    assert manager.is_enabled("echo")
    assert registry.get("echo_tool") is not None
    context = ToolContext(permissions=PermissionManager(SecurityConfig(), audit=None))
    result = await registry.execute("echo_tool", {"text": "hi"}, context)
    assert result.ok and result.output == "echo:hi"
    listing = manager.list_plugins()
    assert listing[0]["version"] == "1.2.3"
    assert listing[0]["tools"] == ["echo_tool"]


async def test_undeclared_tool_permission_is_rejected(tmp_path, db):
    write(tmp_path / "bad_plugin.py", UNDECLARED_PLUGIN)
    registry = ToolRegistry(SecurityConfig())
    manager = PluginManager(PluginConfig(paths=[str(tmp_path)]), registry, db=db)
    loaded = manager.load()
    assert loaded[0].error and "undeclared" in loaded[0].error
    assert registry.get("bad_tool") is None


async def test_filesystem_permission_is_denied_by_policy(tmp_path, db):
    write(tmp_path / "fs_plugin.py", FILESYSTEM_PLUGIN)
    registry = ToolRegistry(SecurityConfig())
    manager = PluginManager(PluginConfig(paths=[str(tmp_path)]), registry, db=db)
    manager.load()
    context = ToolContext(permissions=PermissionManager(SecurityConfig(), audit=None))
    result = await registry.execute("fs_read", {}, context)
    assert not result.ok
    assert "denied" in (result.error or "").lower()


async def test_unknown_permission_rejects_plugin(tmp_path, db):
    write(tmp_path / "root_plugin.py", UNKNOWN_PERMISSION_PLUGIN)
    manager = PluginManager(PluginConfig(paths=[str(tmp_path)]), ToolRegistry(SecurityConfig()), db=db)
    manager.load()
    assert manager.loaded == {}
    assert any("unknown permissions" in error for error in manager.errors.values())


async def test_disable_enable_and_unload(tmp_path, db):
    write(tmp_path / "echo_plugin.py", ECHO_PLUGIN)
    registry = ToolRegistry(SecurityConfig())
    manager = PluginManager(PluginConfig(paths=[str(tmp_path)]), registry, db=db)
    manager.load()
    manager.set_enabled("echo", False)
    manager.unload("echo")
    manager.load()
    assert not manager.is_enabled("echo")
    assert registry.get("echo_tool") is None
    manager.set_enabled("echo", True)
    manager.unload("echo")
    manager.load()
    assert manager.is_enabled("echo")
    assert registry.get("echo_tool") is not None
