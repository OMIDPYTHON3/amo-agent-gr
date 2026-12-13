from __future__ import annotations

from amo_agent.agents.engine import AgentRuntime
from amo_agent.agents.task import TaskStatus
from amo_agent.core.config import AppConfig, DEFAULT_PERMISSIONS, SecurityConfig
from amo_agent.providers.base import CompletionResult, ToolCall, Usage
from amo_agent.providers.mock import MockProvider, mock_config
from amo_agent.scheduler.usage import UsageTracker
from amo_agent.security.permissions import PermissionManager
from amo_agent.tools.base import ToolContext
from amo_agent.tools.builtin import build_builtin_tools
from amo_agent.tools.registry import ToolRegistry


class ProviderManagerStub:
    def __init__(self, config, provider):
        self.config = config
        self.provider = provider

    def get(self, name=None):
        return self.provider


def build_runtime(db, characters, conversations, tasks, memory, personality, provider, *, permissions=None):
    config = AppConfig(active_provider="mock", providers={"mock": mock_config()})
    manager = ProviderManagerStub(config, provider)
    security = SecurityConfig(permissions={**DEFAULT_PERMISSIONS, "local": "allow", **(permissions or {})})
    registry = ToolRegistry(security)
    for tool in build_builtin_tools():
        registry.register(tool)
    context = ToolContext(permissions=PermissionManager(security, audit=None))
    return AgentRuntime(
        providers=manager,
        characters=characters,
        conversations=conversations,
        tasks=tasks,
        memory=memory,
        tools=registry,
        personality=personality,
        usage=UsageTracker(db),
        tool_context=context,
    )


async def test_agent_executes_multistep_task_with_tool(db, character, conversation, tasks, memory, personality, characters, conversations):
    provider = MockProvider(
        responses=[
            "1. Calculate 6*7 with the calculator.\n2. Report the answer.",
            CompletionResult(
                content="",
                tool_calls=[ToolCall(id="call_1", name="calculator", arguments={"expression": "6*7"})],
                usage=Usage(5, 5, 10),
            ),
            "The answer is 42.",
        ]
    )
    runtime = build_runtime(db, characters, conversations, tasks, memory, personality, provider)
    task = tasks.create(character.id, "Calculate 6*7 and explain.", conversation_id=conversation.id, max_iterations=5)
    final = await runtime.execute(task.id)
    assert final.status == TaskStatus.completed
    assert final.result == "The answer is 42."
    assert final.plan
    kinds = [step.kind for step in final.steps]
    assert "plan" in kinds and "tool" in kinds and "assistant" in kinds
    assert final.tokens_used >= 25
    usage = UsageTracker(db).usage(character.id, "agent")
    assert usage["tokens"] >= 25
    # Final answer is appended to the conversation; tool transcript stays in the task.
    messages = conversations.messages(conversation.id, character.id)
    assert messages[-1].role == "assistant"
    assert messages[-1].content == "The answer is 42."


async def test_agent_iteration_budget_stops_runaway_loop(db, character, tasks, memory, personality, characters, conversations):
    loop_call = CompletionResult(
        content="",
        tool_calls=[ToolCall(id="call_x", name="calculator", arguments={"expression": "1+1"})],
        usage=Usage(2, 2, 4),
    )
    provider = MockProvider(responses=["plan"], default_response=loop_call)
    runtime = build_runtime(db, characters, conversations, tasks, memory, personality, provider)
    task = tasks.create(character.id, "Loop forever", max_iterations=3, token_budget=10_000)
    final = await runtime.execute(task.id)
    assert final.status == TaskStatus.failed
    assert "Budget exceeded" in (final.error or "")
    assert final.iterations <= 3


async def test_agent_token_budget(db, character, tasks, memory, personality, characters, conversations):
    provider = MockProvider(default_response="x" * 100)
    runtime = build_runtime(db, characters, conversations, tasks, memory, personality, provider)
    task = tasks.create(character.id, "Short budget", max_iterations=5, token_budget=5)
    final = await runtime.execute(task.id)
    assert final.status == TaskStatus.failed
    assert "token budget" in (final.error or "").lower()


async def test_task_pause_resume_cancel_and_recovery(tasks, character):
    task = tasks.create(character.id, "Persisted objective", max_iterations=3)
    task.status = TaskStatus.running
    tasks.save(task)
    assert tasks.recover()[0].status == TaskStatus.paused
    assert tasks.pause(task.id) is False  # paused already
    assert tasks.resume(task.id)
    assert tasks.get(task.id).status == TaskStatus.pending
    task = tasks.get(task.id)
    task.status = TaskStatus.running
    tasks.save(task)
    assert tasks.cancel(task.id)
    assert tasks.get(task.id).status == TaskStatus.cancelled


async def test_cancelled_task_cannot_resume(tasks, character):
    task = tasks.create(character.id, "Cancel me")
    tasks.cancel(task.id)
    assert tasks.resume(task.id) is False
