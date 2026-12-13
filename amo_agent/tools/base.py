"""Tool interface and JSON-schema argument validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from amo_agent.providers.base import ToolSpec

_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def validate_arguments(schema: dict[str, Any], arguments: Any) -> list[str]:
    """Validate a small, useful subset of JSON Schema."""
    errors: list[str] = []
    if not isinstance(arguments, dict):
        return ["arguments must be an object"]
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    for name in required:
        if name not in arguments:
            errors.append(f"missing required argument {name!r}")
    for name, value in arguments.items():
        spec = properties.get(name)
        if not spec:
            if schema.get("additionalProperties") is False:
                errors.append(f"unexpected argument {name!r}")
            continue
        expected = spec.get("type")
        if expected:
            python_type = _TYPE_MAP.get(expected)
            if python_type and (not isinstance(value, python_type) or isinstance(value, bool) and expected != "boolean"):
                errors.append(f"argument {name!r} must be {expected}")
                continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"argument {name!r} must be one of {spec['enum']}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                errors.append(f"argument {name!r} must be >= {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                errors.append(f"argument {name!r} must be <= {spec['maximum']}")
        if expected == "string" and isinstance(value, str):
            if "minLength" in spec and len(value) < spec["minLength"]:
                errors.append(f"argument {name!r} is too short")
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                errors.append(f"argument {name!r} is too long")
    return errors


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def observation(self) -> str:
        if self.ok:
            return self.output
        return f"ERROR: {self.error or self.output or 'tool failed'}"

    @classmethod
    def success(cls, output: str, **metadata: Any) -> "ToolResult":
        return cls(ok=True, output=output, metadata=metadata)

    @classmethod
    def failure(cls, error: str) -> "ToolResult":
        return cls(ok=False, error=error)


@dataclass
class ToolContext:
    """Everything a tool may use. Nothing else is exposed to tools/plugins."""

    character: Any = None
    memory: Any = None
    notifier: Any = None
    scheduler: Any = None
    search: Any = None
    browser: Any = None
    permissions: Any = None
    events: Any = None
    extras: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    name: str = "tool"
    description: str = ""
    parameters: dict[str, Any] = {"type": "object", "properties": {}}
    permission: str = "web.read"
    timeout: float | None = None
    enabled: bool = True
    source: str = "builtin"

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    @abstractmethod
    async def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        ...


class FunctionTool(Tool):
    """Convenience wrapper for simple async functions."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Any,
        *,
        permission: str = "web.read",
        timeout: float | None = None,
        source: str = "builtin",
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler
        self.permission = permission
        self.timeout = timeout
        self.source = source

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        result = await self.handler(arguments, context)
        if isinstance(result, ToolResult):
            return result
        return ToolResult.success(str(result))
