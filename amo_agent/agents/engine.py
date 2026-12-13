"""Autonomous agent runtime.

A task goes through: retrieve memory -> plan -> act with tools -> observe ->
evaluate -> persist -> finish. Hard limits (iterations, tokens, wall time via
provider timeouts, repeated-call detection) prevent runaway loops.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Any

from amo_agent.agents.character import Character, CharacterManager
from amo_agent.agents.conversation import ConversationManager
from amo_agent.agents.task import AgentTask, TaskManager, TaskStatus, TaskStep, deserialize_messages, serialize_message, serialize_messages
from amo_agent.core.errors import AuthenticationError, BudgetExceeded, ProviderError, TaskCancelled
from amo_agent.core.events import EventBus
from amo_agent.core.logging import get_logger, redact
from amo_agent.core.utils import json_dumps, truncate, utcnow_iso
from amo_agent.memory.store import MemoryStore
from amo_agent.providers.base import ChatMessage, CompletionRequest, CompletionResult, Usage
from amo_agent.providers.registry import ProviderManager
from amo_agent.scheduler.usage import UsageTracker
from amo_agent.tools.base import ToolContext
from amo_agent.tools.registry import ToolRegistry

log = get_logger("agent")


class AgentRuntime:
    def __init__(
        self,
        *,
        providers: ProviderManager,
        characters: CharacterManager,
        conversations: ConversationManager,
        tasks: TaskManager,
        memory: MemoryStore,
        tools: ToolRegistry,
        personality: PersonalityEngine,
        usage: UsageTracker | None = None,
        notifier: Any = None,
        events: EventBus | None = None,
        tool_context: ToolContext | None = None,
        max_concurrent: int = 2,
    ) -> None:
        self.providers = providers
        self.characters = characters
        self.conversations = conversations
        self.tasks = tasks
        self.memory = memory
        self.tools = tools
        self.personality = personality
        self.usage = usage
        self.notifier = notifier
        self.events = events
        self.tool_context = tool_context or ToolContext()
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._running: dict[str, asyncio.Task[AgentTask]] = {}
        self._gates: dict[str, asyncio.Event] = {}
        self._cancels: dict[str, asyncio.Event] = {}

    # -- public control ------------------------------------------------
    def is_running(self, task_id: str) -> bool:
        task = self._running.get(task_id)
        return bool(task and not task.done())

    def start(self, task: AgentTask) -> asyncio.Task[AgentTask]:
        if self.is_running(task.id):
            return self._running[task.id]
        self._gates[task.id] = asyncio.Event()
        self._gates[task.id].set()
        self._cancels[task.id] = asyncio.Event()
        async_task = asyncio.create_task(self._run(task.id))
        self._running[task.id] = async_task
        async_task.add_done_callback(lambda _: self._running.pop(task.id, None))
        return async_task

    async def execute(self, task_id: str) -> AgentTask:
        running = self._running.get(task_id)
        if running:
            return await running
        return await self._run(task_id)

    def pause(self, task_id: str) -> bool:
        changed = self.tasks.pause(task_id)
        if task_id in self._gates:
            self._gates[task_id].clear()
        return changed

    def resume(self, task_id: str) -> bool:
        changed = self.tasks.resume(task_id)
        if task_id in self._gates:
            self._gates[task_id].set()
        return changed

    def cancel(self, task_id: str) -> bool:
        if task_id in self._cancels:
            self._cancels[task_id].set()
        if task_id in self._gates:
            self._gates[task_id].set()
        return self.tasks.cancel(task_id)

    async def stop_all(self) -> None:
        for task_id in list(self._running):
            if task_id in self._cancels:
                self._cancels[task_id].set()
            if task_id in self._gates:
                self._gates[task_id].set()
        if self._running:
            await asyncio.gather(*self._running.values(), return_exceptions=True)
        self._running.clear()

    # -- internals -----------------------------------------------------
    async def _emit(self, event: str, **payload: Any) -> None:
        if self.events:
            await self.events.emit(event, **payload)

    def _provider_for(self, character: Character):
        name = character.provider_override or self.providers.config.active_provider
        provider = self.providers.get(name)
        model = character.model_override or provider.config.model
        if not model:
            raise ProviderError(f"No model configured for provider {provider.name!r}")
        params = self.providers.config.effective_params(
            provider.config.name, model=model, character_params=character.params_override
        )
        return provider, model, params

    async def _checkpoint(self, task: AgentTask, gate: asyncio.Event, cancel: asyncio.Event) -> None:
        if cancel.is_set():
            raise TaskCancelled("cancelled by user")
        if not gate.is_set():
            self.tasks.set_status(task, TaskStatus.paused)
            gate_task = asyncio.create_task(gate.wait())
            cancel_task = asyncio.create_task(cancel.wait())
            try:
                await asyncio.wait({gate_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in (gate_task, cancel_task):
                    waiter.cancel()
            if cancel.is_set():
                raise TaskCancelled("cancelled by user")
            self.tasks.set_status(task, TaskStatus.running)
        if cancel.is_set():
            raise TaskCancelled("cancelled by user")

    def _account(self, task: AgentTask, usage: Usage) -> None:
        if not usage.total_tokens:
            return
        task.tokens_used += usage.total_tokens
        if self.usage is not None:
            self.usage.record(task.character_id, "agent", tokens=usage.total_tokens)

    def _step(self, task: AgentTask, kind: str, **kwargs: Any) -> None:
        step = TaskStep(index=len(task.steps) + 1, kind=kind, **kwargs)
        self.tasks.append_step(task, step)

    async def _complete_with_retry(self, provider: Any, request: CompletionRequest) -> CompletionResult:
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                return await provider.complete(request)
            except AuthenticationError:
                raise
            except ProviderError as exc:
                last_error = exc
                if attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
        raise last_error or ProviderError("provider failed")

    async def _run(self, task_id: str) -> AgentTask:
        task = self.tasks.get(task_id)
        if task is None:
            raise KeyError(f"Unknown task {task_id}")
        gate = self._gates.setdefault(task_id, asyncio.Event())
        gate.set()
        cancel = self._cancels.setdefault(task_id, asyncio.Event())
        character = self.characters.get(task.character_id)
        if character is None:
            self.tasks.set_status(task, TaskStatus.failed, error="Character no longer exists")
            return task
        started = time.monotonic()
        try:
            async with self._semaphore:
                task = self.tasks.set_status(task, TaskStatus.running)
                task.started_at = task.started_at or utcnow_iso()
                self.tasks.save(task)
                await self._emit(
                    "task_started", task_id=task.id, character=character.name, objective=truncate(task.objective, 200)
                )
                await self._loop(task, character, gate, cancel)
        except TaskCancelled:
            task = self.tasks.get(task_id) or task
            self.tasks.set_status(task, TaskStatus.cancelled, error="cancelled by user")
            await self._emit("task_finished", task_id=task.id, status="cancelled", tokens=task.tokens_used)
        except BudgetExceeded as exc:
            task = self.tasks.get(task_id) or task
            self.tasks.set_status(task, TaskStatus.failed, error=f"Budget exceeded: {exc}")
            await self._emit("task_finished", task_id=task.id, status="failed", tokens=task.tokens_used)
        except Exception as exc:  # noqa: BLE001 - persisted as task failure
            log.exception("Task %s failed: %s", task_id, exc)
            task = self.tasks.get(task_id) or task
            self.tasks.set_status(task, TaskStatus.failed, error=redact(exc))
            await self._emit("task_finished", task_id=task.id, status="failed", tokens=task.tokens_used)
        finally:
            self._gates.pop(task_id, None)
            self._cancels.pop(task_id, None)
        final = self.tasks.get(task_id)
        if final is not None and self.notifier is not None and final.status in (
            TaskStatus.completed,
            TaskStatus.failed,
        ):
            event = "task_completed" if final.status == TaskStatus.completed else "error"
            title = f"{character.name}: task {'complete' if final.status == TaskStatus.completed else 'failed'}"
            await self.notifier.send(
                title,
                "Open amo-agent-gr for details." if final.status == TaskStatus.completed else "An autonomous task failed; open the app for details.",
                character=character,
                event=event,
            )
        log.info("Task %s finished in %.2fs", task_id, time.monotonic() - started)
        return final or task

    async def _loop(
        self,
        task: AgentTask,
        character: Character,
        gate: asyncio.Event,
        cancel: asyncio.Event,
    ) -> None:
        provider, model, params = self._provider_for(character)
        tools_enabled = character.behavior.allow_tools
        tool_specs = self.tools.specs() if tools_enabled else []
        memory_context = self.memory.prompt_context(character.id, task.objective, limit=6)
        system = character.system_prompt_text()
        system += (
            "\n\nYou are executing an autonomous task. Work step by step. Use tools when they help, "
            "observe their results, and stop when the objective is done. Never invent tool results."
        )
        if memory_context:
            system += f"\n\n{memory_context}"
        if not task.messages:
            task.messages = serialize_messages(
                [ChatMessage(role="system", content=system), ChatMessage(role="user", content=task.objective)]
            )
            self.tasks.save(task)

        if not task.plan:
            plan_request = CompletionRequest(
                messages=deserialize_messages(task.messages)
                + [
                    ChatMessage(
                        role="user",
                        content="Before acting, write a short plan (max 5 steps) for this objective. Be concrete.",
                    )
                ],
                model=model,
                params=params,
            )
            plan_result = await self._complete_with_retry(provider, plan_request)
            self._account(task, plan_result.usage)
            task.plan = truncate(plan_result.content.strip(), 2000)
            task.messages.append(
                serialize_message(ChatMessage(role="assistant", content=f"Plan:\n{task.plan}"))
            )
            self._step(task, "plan", content=task.plan, tokens=plan_result.usage.total_tokens)
            await self._emit("task_step", task_id=task.id, kind="plan", content=truncate(task.plan, 300))

        repeats: dict[str, int] = {}
        while True:
            await self._checkpoint(task, gate, cancel)
            if task.iterations >= task.max_iterations:
                raise BudgetExceeded(f"maximum iterations ({task.max_iterations}) reached")
            if task.tokens_used >= task.token_budget:
                raise BudgetExceeded(f"token budget ({task.token_budget}) reached")
            request = CompletionRequest(
                messages=deserialize_messages(task.messages),
                model=model,
                params=params,
                tools=tool_specs,
            )
            result = await self._complete_with_retry(provider, request)
            task.iterations += 1
            self._account(task, result.usage)
            assistant = ChatMessage(role="assistant", content=result.content or None, tool_calls=result.tool_calls)
            task.messages.append(serialize_message(assistant))
            self._step(
                task,
                "assistant",
                content=truncate(result.content or "", 2000),
                tokens=result.usage.total_tokens,
            )
            await self._emit(
                "task_step",
                task_id=task.id,
                kind="assistant",
                content=truncate(result.content or "", 300),
                tokens=result.usage.total_tokens,
            )
            if not result.tool_calls:
                task.result = result.content
                self.tasks.set_status(task, TaskStatus.completed, result=result.content)
                if task.conversation_id:
                    conversation = self.conversations.get(task.conversation_id, task.character_id)
                    if conversation:
                        self.conversations.append(
                            conversation.id,
                            task.character_id,
                            ChatMessage(role="assistant", content=result.content or ""),
                        )
                await self._emit(
                    "task_finished", task_id=task.id, status="completed", tokens=task.tokens_used
                )
                return

            context = replace(self.tool_context, character=character)
            for call in result.tool_calls:
                await self._checkpoint(task, gate, cancel)
                signature = json_dumps({"name": call.name, "args": call.arguments})
                repeats[signature] = repeats.get(signature, 0) + 1
                if repeats[signature] > 3:
                    raise BudgetExceeded("the agent repeated the same tool call too many times")
                tool_result = await self.tools.execute(call.name, call.arguments, context)
                observation = tool_result.observation()
                task.messages.append(
                    serialize_message(
                        ChatMessage(
                            role="tool",
                            content=observation,
                            name=call.name,
                            tool_call_id=call.id,
                        )
                    )
                )
                self._step(
                    task,
                    "tool",
                    tool=call.name,
                    arguments=call.arguments,
                    result=truncate(observation, 2000),
                    ok=tool_result.ok,
                )
                await self._emit(
                    "task_step",
                    task_id=task.id,
                    kind="tool",
                    tool=call.name,
                    ok=tool_result.ok,
                    content=truncate(observation, 200),
                )
            if repeats.get(signature, 0) >= 2:
                task.messages.append(
                    serialize_message(
                        ChatMessage(
                            role="user",
                            content=(
                                "You repeated the same tool call with identical arguments. "
                                "Choose a different approach or finish with your best answer."
                            ),
                        )
                    )
                )
            self.tasks.save(task)
