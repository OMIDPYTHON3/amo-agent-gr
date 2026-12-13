"""Interactive chat with a character: personality adaptation, memory, tools."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Awaitable, Callable

from amo_agent.agents.character import Character, CharacterManager
from amo_agent.agents.conversation import Conversation, ConversationManager
from amo_agent.core.config import AppConfig
from amo_agent.core.events import EventBus
from amo_agent.memory.extraction import extract_memories, summarize_messages
from amo_agent.memory.store import MemoryStore
from amo_agent.personality.engine import PersonalityEngine, infer_emotional_state, infer_signals
from amo_agent.providers.base import ChatMessage, CompletionRequest, CompletionResult, Usage
from amo_agent.providers.registry import ProviderManager
from amo_agent.scheduler.usage import UsageTracker
from amo_agent.tools.base import ToolContext
from amo_agent.tools.registry import ToolRegistry

DeltaCallback = Callable[[str], Awaitable[None] | None]


@dataclass
class ChatResponse:
    text: str
    usage: Usage
    tool_rounds: int = 0
    thinking: str = ""


class ChatService:
    def __init__(
        self,
        *,
        providers: ProviderManager,
        config: AppConfig,
        characters: CharacterManager,
        conversations: ConversationManager,
        memory: MemoryStore,
        personality: PersonalityEngine,
        tools: ToolRegistry,
        tool_context: ToolContext | None = None,
        usage: UsageTracker | None = None,
        events: EventBus | None = None,
    ) -> None:
        self.providers = providers
        self.config = config
        self.characters = characters
        self.conversations = conversations
        self.memory = memory
        self.personality = personality
        self.tools = tools
        self.tool_context = tool_context or ToolContext()
        self.usage = usage
        self.events = events

    # -- helpers -------------------------------------------------------
    def _provider_for(self, character: Character):
        name = character.provider_override or self.config.active_provider
        provider = self.providers.get(name)
        model = character.model_override or provider.config.model
        if not model:
            from amo_agent.core.errors import ProviderError

            raise ProviderError(f"No model configured for provider {provider.name!r}")
        params = self.config.effective_params(
            provider.config.name, model=model, character_params=character.params_override
        )
        return provider, model, params

    def _system_prompt(self, character: Character, user_text: str) -> str:
        state = infer_emotional_state(user_text, hour=datetime.now().hour)
        parts = [
            character.system_prompt_text(),
            state.as_prompt(),
            f"Current local time: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}.",
        ]
        memory_context = self.memory.prompt_context(character.id, user_text, limit=6)
        if memory_context:
            parts.append(memory_context)
        parts.append(
            "Reply in the character's voice. Be honest about being an AI. Use tools only when they help; "
            "never fabricate tool results."
        )
        return "\n\n".join(parts)

    async def _learn(self, character: Character, text: str) -> None:
        if character.behavior.auto_adapt_personality and character.personality.auto_adapt:
            signals = infer_signals(text)
            if not signals.is_empty():
                result = self.personality.adapt(
                    character.id,
                    character.personality,
                    signals,
                    reason=f"chat experience: {text[:60]}",
                )
                if result.changes:
                    character.personality = result.profile
                    self.characters.update(character)
        for extracted in extract_memories(text):
            self.memory.add(
                character.id,
                extracted.content,
                extracted.category,
                importance=extracted.importance,
                source="chat_user",
            )

    async def _maybe_summarize(self, character: Character, conversation: Conversation) -> None:
        count = self.conversations.count_messages(conversation.id, character.id)
        if count and count % 12 == 0:
            recent = self.conversations.messages(conversation.id, character.id, limit=12)
            summary = summarize_messages([message.to_chat_message() for message in recent])
            if summary:
                self.memory.add(
                    character.id,
                    f"Conversation summary: {summary}",
                    "conversation",
                    importance=0.4,
                    source="summarizer",
                    metadata={"conversation_id": conversation.id},
                )

    async def _complete(
        self,
        provider: Any,
        request: CompletionRequest,
        on_delta: DeltaCallback | None,
    ) -> CompletionResult:
        if on_delta is not None and provider.capabilities.streaming:
            request.stream = True
            content: list[str] = []
            thinking = ""
            calls = []
            usage = Usage()
            async for chunk in provider.stream(request):
                if chunk.delta:
                    content.append(chunk.delta)
                    emitted = on_delta(chunk.delta)
                    if inspect.isawaitable(emitted):
                        await emitted
                if chunk.thinking:
                    thinking = chunk.thinking
                if chunk.tool_calls:
                    calls = chunk.tool_calls
                if chunk.usage:
                    usage = chunk.usage
            return CompletionResult(
                content="".join(content), tool_calls=calls, usage=usage, thinking=thinking
            )
        result = await provider.complete(request)
        if on_delta is not None and result.content:
            emitted = on_delta(result.content)
            if inspect.isawaitable(emitted):
                await emitted
        return result

    # -- public API ----------------------------------------------------
    async def send(
        self,
        character: Character,
        conversation: Conversation,
        text: str,
        *,
        on_delta: DeltaCallback | None = None,
        allow_tools: bool = True,
    ) -> ChatResponse:
        if not text.strip():
            raise ValueError("Message cannot be empty")
        user_message = ChatMessage(role="user", content=text.strip())
        self.conversations.append(conversation.id, character.id, user_message)
        await self._learn(character, text)
        provider, model, params = self._provider_for(character)
        system = self._system_prompt(character, text)
        history = self.conversations.context_window(conversation.id, character.id, max_tokens=6000)
        messages: list[ChatMessage] = [ChatMessage(role="system", content=system), *history]
        tool_specs = self.tools.specs() if allow_tools and character.behavior.allow_tools else []
        max_rounds = character.behavior.max_tool_rounds if tool_specs else 0
        total_usage = Usage()
        tool_rounds = 0
        final_text = ""
        final_thinking = ""

        for round_index in range(max_rounds + 1):
            use_tools = tool_specs if round_index < max_rounds else []
            request = CompletionRequest(
                messages=list(messages),
                model=model,
                params=params,
                tools=use_tools,
            )
            result = await self._complete(provider, request, on_delta)
            total_usage = total_usage + result.usage
            if self.usage is not None:
                self.usage.record(character.id, "chat", tokens=result.usage.total_tokens)
            if result.tool_calls and round_index < max_rounds:
                tool_rounds += 1
                assistant = ChatMessage(
                    role="assistant", content=result.content or None, tool_calls=result.tool_calls
                )
                messages.append(assistant)
                self.conversations.append(conversation.id, character.id, assistant)
                context = replace(self.tool_context, character=character)
                for call in result.tool_calls:
                    tool_result = await self.tools.execute(call.name, call.arguments, context)
                    observation = tool_result.observation()
                    tool_message = ChatMessage(
                        role="tool", content=observation, name=call.name, tool_call_id=call.id
                    )
                    messages.append(tool_message)
                    self.conversations.append(conversation.id, character.id, tool_message)
                continue
            final_text = result.content
            final_thinking = result.thinking
            if final_text:
                self.conversations.append(
                    conversation.id, character.id, ChatMessage(role="assistant", content=final_text)
                )
            break

        await self._maybe_summarize(character, conversation)
        return ChatResponse(text=final_text, usage=total_usage, tool_rounds=tool_rounds, thinking=final_thinking)