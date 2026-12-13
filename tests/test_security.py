from __future__ import annotations

import asyncio

import pytest

from amo_agent.core.config import DEFAULT_PERMISSIONS, SecurityConfig
from amo_agent.core.errors import PermissionDenied
from amo_agent.security.permissions import AuditLog, PermissionManager
from amo_agent.tools.base import FunctionTool, ToolContext, ToolResult, validate_arguments
from amo_agent.tools.builtin import build_builtin_tools, safe_eval
from amo_agent.tools.registry import ToolRegistry


def security(**overrides):
    data = {"permissions": dict(DEFAULT_PERMISSIONS)}
    data.update(overrides)
    return SecurityConfig(**data)


async def test_permission_modes(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    approvals: list[tuple[str, str]] = []

    async def approver(permission: str, tool: str, detail: str) -> bool:
        approvals.append((permission, tool))
        return True

    manager = PermissionManager(security(**{"permissions": {**DEFAULT_PERMISSIONS, "memory.write": "ask"}}), audit, approver)
    await manager.require("web.read", "web_reader")
    with pytest.raises(PermissionDenied):
        await manager.require("shell", "shell_tool")
    await manager.require("memory.write", "memory_write")
    assert approvals == [("memory.write", "memory_write")]
    lines = audit.tail()
    assert any(item["decision"] == "allow" for item in lines)
    assert any(item["decision"] == "deny" for item in lines)


async def test_ask_without_approver_is_denied():
    manager = PermissionManager(security(**{"permissions": {**DEFAULT_PERMISSIONS, "scheduler": "ask"}}), audit=None)
    with pytest.raises(PermissionDenied):
        await manager.require("scheduler", "scheduler_tool")


async def test_approver_can_deny():
    async def approver(permission: str, tool: str, detail: str) -> bool:
        return False

    manager = PermissionManager(security(**{"permissions": {**DEFAULT_PERMISSIONS, "memory.write": "ask"}}), audit=None, approver=approver)
    with pytest.raises(PermissionDenied):
        await manager.require("memory.write", "memory_write")


async def test_tool_allowlist():
    manager = PermissionManager(security(tool_allowlist=["web_reader"]), audit=None)
    await manager.require("web.read", "web_reader")
    with pytest.raises(PermissionDenied):
        await manager.require("web.read", "web_search")


def test_audit_log_redacts_secrets(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    audit.record(
        action="test",
        permission="web.read",
        tool="t",
        decision="allow",
        detail="api key sk-abcdefghijklmnop",
    )
    raw = (tmp_path / "audit.jsonl").read_text()
    assert "abcdefghijklmnop" not in raw
    assert mode_is_private(tmp_path / "audit.jsonl")


def mode_is_private(path) -> bool:
    return (path.stat().st_mode & 0o777) == 0o600


def test_argument_validation():
    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 2},
            "count": {"type": "integer", "minimum": 1, "maximum": 5},
            "mode": {"type": "string", "enum": ["a", "b"]},
        },
        "required": ["text"],
        "additionalProperties": False,
    }
    assert validate_arguments(schema, {"text": "ok", "count": 3, "mode": "a"}) == []
    assert validate_arguments(schema, {}) == ["missing required argument 'text'"]
    assert any("count" in error for error in validate_arguments(schema, {"text": "ok", "count": 9}))
    assert any("mode" in error for error in validate_arguments(schema, {"text": "ok", "mode": "z"}))
    assert any("unexpected" in error for error in validate_arguments(schema, {"text": "ok", "nope": 1}))


def test_calculator_is_safe():
    assert safe_eval("2 + 2 * 3") == 8
    assert round(safe_eval("sqrt(16) + pi"), 5) == round(4 + 3.141592653589793, 5)
    for expression in ("__import__('os').system('id')", "open('/etc/passwd')", "9**9**9", "1/0"):
        with pytest.raises((ValueError, ZeroDivisionError, SyntaxError)):
            safe_eval(expression)


async def test_registry_permissions_allowlist_and_timeout():
    registry = ToolRegistry(security(max_tool_seconds=1))
    for tool in build_builtin_tools():
        registry.register(tool)
    context = ToolContext(permissions=PermissionManager(security(), audit=None))
    result = await registry.execute("calculator", {"expression": "6*7"}, context)
    assert result.ok and "42" in result.output

    async def slow(arguments, ctx):
        await asyncio.sleep(0.5)
        return ToolResult.success("late")

    async def shell_like(arguments, ctx):
        return ToolResult.success("should not run")

    registry.register(FunctionTool("slow", "slow tool", {"type": "object", "properties": {}}, slow))
    registry.register(
        FunctionTool(
            "shell_like",
            "pretend shell",
            {"type": "object", "properties": {}},
            shell_like,
            permission="shell",
        )
    )
    timed = await registry.execute("slow", {}, context, timeout=0.05)
    assert not timed.ok and "timed out" in (timed.error or "")
    denied = await registry.execute("shell_like", {}, context)
    assert not denied.ok and "denied" in (denied.error or "").lower()

    restricted = ToolRegistry(security(tool_allowlist=["calculator"]))
    for tool in build_builtin_tools():
        restricted.register(tool)
    blocked = await restricted.execute("clock", {}, context)
    assert not blocked.ok and "allowlist" in (blocked.error or "")
