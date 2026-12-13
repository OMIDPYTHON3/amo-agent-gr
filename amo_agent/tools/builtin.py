"""Built-in tools: clock, calculator, memory, notifications, scheduler, web."""

from __future__ import annotations

import ast
import math
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from amo_agent.core.utils import truncate
from amo_agent.memory.store import CATEGORIES
from amo_agent.tools.base import FunctionTool, Tool, ToolContext, ToolResult


# --------------------------------------------------------------------------
# Calculator
# --------------------------------------------------------------------------
_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}
_ALLOWED_UNARY = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
}
_ALLOWED_NAMES = {"pi": math.pi, "e": math.e, "tau": math.tau}


def safe_eval(expression: str) -> float | int:
    if len(expression) > 300:
        raise ValueError("expression is too long")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1_000_000):
                raise ValueError("exponent is too large")
            result = _ALLOWED_BINOPS[type(node.op)](left, right)
            if isinstance(result, complex) or abs(result) > 1e100:
                raise ValueError("result is too large")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return _ALLOWED_UNARY[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            args = [evaluate(arg) for arg in node.args]
            if node.keywords:
                raise ValueError("keyword arguments are not supported")
            return _ALLOWED_FUNCS[node.func.id](*args)
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return evaluate(tree)


async def _calculator(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    expression = str(arguments.get("expression") or "").strip()
    try:
        value = safe_eval(expression)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        return ToolResult.failure(f"Invalid expression: {exc}")
    if isinstance(value, float):
        formatted = f"{value:.12g}"
    else:
        formatted = str(value)
    return ToolResult.success(f"{expression} = {formatted}")


# --------------------------------------------------------------------------
# Clock
# --------------------------------------------------------------------------
async def _clock(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    timezone = arguments.get("timezone")
    fmt = arguments.get("format")
    try:
        now = datetime.now(ZoneInfo(timezone)) if timezone else datetime.now().astimezone()
    except ZoneInfoNotFoundError:
        return ToolResult.failure(f"Unknown timezone {timezone!r}")
    if fmt:
        try:
            return ToolResult.success(now.strftime(fmt))
        except ValueError as exc:
            return ToolResult.failure(f"Invalid format: {exc}")
    return ToolResult.success(now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)"))


# --------------------------------------------------------------------------
# Memory
# --------------------------------------------------------------------------
async def _memory_search(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    if context.memory is None or context.character is None:
        return ToolResult.failure("Memory is not available in this context")
    query = str(arguments.get("query") or "")
    limit = int(arguments.get("limit") or 8)
    category = arguments.get("category")
    results = context.memory.search(context.character.id, query, limit=limit)
    if category:
        results = [item for item in results if item["category"] == category]
    if not results:
        return ToolResult.success("No matching memories.")
    lines = [
        f"- [{item['category']}] {item['content']} (importance {item['importance']:.2f}, score {item.get('score', 0):.2f})"
        for item in results
    ]
    return ToolResult.success("\n".join(lines), count=len(results))


async def _memory_write(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    if context.memory is None or context.character is None:
        return ToolResult.failure("Memory is not available in this context")
    content = str(arguments.get("content") or "").strip()
    if len(content) < 3:
        return ToolResult.failure("Memory content is too short")
    category = str(arguments.get("category") or "episodic")
    if category not in CATEGORIES:
        return ToolResult.failure(f"Unknown memory category {category!r}")
    importance = float(arguments.get("importance") or 0.6)
    memory_id = context.memory.add(
        context.character.id,
        content,
        category,
        importance=importance,
        source="agent_tool",
        metadata={"tool": "memory_write"},
    )
    if not memory_id:
        return ToolResult.failure("Memory was not stored")
    return ToolResult.success(f"Stored memory {memory_id} in category {category}.", memory_id=memory_id)


# --------------------------------------------------------------------------
# Notifications / scheduler
# --------------------------------------------------------------------------
async def _notify(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    if context.notifier is None:
        return ToolResult.failure("Notifications are not configured")
    title = str(arguments.get("title") or "amo-agent-gr")
    message = str(arguments.get("message") or "")
    priority = str(arguments.get("priority") or "default")
    tags = arguments.get("tags") or []
    results = await context.notifier.send(
        title,
        message,
        character=context.character,
        event="character_activity",
        priority=priority,
        tags=tags if isinstance(tags, list) else [],
    )
    if not results:
        return ToolResult.failure("No notification channel is enabled or allowed right now")
    summary = ", ".join(f"{item.channel}:{item.status}" for item in results)
    return ToolResult.success(f"Notification sent ({summary})", results=[item.__dict__ for item in results])


async def _scheduler_info(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    if context.scheduler is None:
        return ToolResult.failure("Scheduler is not available")
    action = str(arguments.get("action") or "list")
    if action != "list":
        return ToolResult.failure(f"Unsupported scheduler action {action!r}")
    jobs = context.scheduler.list_jobs(character_id=context.character.id if context.character else None)
    if not jobs:
        return ToolResult.success("No scheduled activities for this character.")
    lines = [
        f"- {job['name']} [{job['activity']}] cron={job['schedule']} enabled={bool(job['enabled'])}"
        f" next_run={job.get('next_run') or 'unknown'}"
        for job in jobs
    ]
    return ToolResult.success("\n".join(lines), count=len(lines))


# --------------------------------------------------------------------------
# Web
# --------------------------------------------------------------------------
async def _web_search(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    if context.search is None:
        return ToolResult.failure("No web search provider is configured")
    query = str(arguments.get("query") or "").strip()
    if not query:
        return ToolResult.failure("query is required")
    limit = int(arguments.get("max_results") or 5)
    results = await context.search.search(query, max_results=limit, character_id=context.character.id if context.character else None)
    if not results:
        return ToolResult.success("No results found.")
    lines = []
    for index, item in enumerate(results, 1):
        lines.append(f"{index}. {item.title}\n   {item.url}\n   {truncate(item.snippet, 300, '...')}")
    return ToolResult.success("\n".join(lines), count=len(results))


async def _web_reader(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    if context.browser is None:
        return ToolResult.failure("Web reader is not available")
    url = str(arguments.get("url") or "").strip()
    page = await context.browser.fetch(url)
    text = truncate(page.text, int(arguments.get("max_chars") or 8000), "\n...[page truncated]")
    links = "\n".join(f"- {link.text[:80]}: {link.url}" for link in page.links[:15])
    output = f"# {page.title or '(untitled)'}\nURL: {page.url}\n\n{text}"
    if links:
        output += f"\n\nLinks:\n{links}"
    return ToolResult.success(output, title=page.title, url=page.url)


async def _browser(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    automation = context.extras.get("browser_automation")
    if automation is None:
        return ToolResult.failure("Browser automation is not available")
    url = str(arguments.get("url") or "").strip()
    action = str(arguments.get("action") or "read")
    if action == "read":
        page = await automation.read(url)
        return ToolResult.success(f"# {page.title}\n{page.url}\n\n{truncate(page.text, 8000, '...[truncated]')}")
    if action == "links":
        page = await automation.read(url)
        return ToolResult.success("\n".join(f"- {link.text[:80]}: {link.url}" for link in page.links[:30]))
    return ToolResult.failure(f"Unsupported browser action {action!r}")


def build_builtin_tools() -> list[Tool]:
    return [
        FunctionTool(
            "clock",
            "Current date and time, optionally in a timezone (IANA name) or custom strftime format.",
            {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "IANA timezone, e.g. Asia/Tehran"},
                    "format": {"type": "string", "description": "Optional strftime format"},
                },
            },
            _clock,
            permission="local",
        ),
        FunctionTool(
            "calculator",
            "Evaluate a basic arithmetic expression safely (no code execution).",
            {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            _calculator,
            permission="local",
        ),
        FunctionTool(
            "memory_search",
            "Search this character's private long-term memories.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                },
                "required": ["query"],
            },
            _memory_search,
            permission="memory.read",
        ),
        FunctionTool(
            "memory_write",
            "Store a durable fact or preference in this character's private memory.",
            {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "minLength": 3},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "importance": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["content"],
            },
            _memory_write,
            permission="memory.write",
        ),
        FunctionTool(
            "notify",
            "Send a notification through the configured ntfy/Telegram channels.",
            {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "message": {"type": "string"},
                    "priority": {"type": "string", "enum": ["min", "low", "default", "high", "max"]},
                    "tags": {"type": "array"},
                },
                "required": ["title", "message"],
            },
            _notify,
            permission="notification",
        ),
        FunctionTool(
            "scheduler",
            "Inspect scheduled activities and their next run times.",
            {
                "type": "object",
                "properties": {"action": {"type": "string", "enum": ["list"]}},
            },
            _scheduler_info,
            permission="scheduler",
        ),
        FunctionTool(
            "web_search",
            "Search the public web using the configured search provider.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
            },
            _web_search,
            permission="web.search",
        ),
        FunctionTool(
            "web_reader",
            "Fetch a public webpage and extract readable text and links.",
            {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "minimum": 500, "maximum": 20000},
                },
                "required": ["url"],
            },
            _web_reader,
            permission="web.read",
        ),
        FunctionTool(
            "browser",
            "Optional browser automation (Playwright). Read a page or list its links when installed.",
            {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "action": {"type": "string", "enum": ["read", "links"]},
                },
                "required": ["url"],
            },
            _browser,
            permission="browser",
        ),
    ]
