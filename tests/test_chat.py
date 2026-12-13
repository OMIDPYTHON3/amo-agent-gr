from __future__ import annotations

from amo_agent.agents.chat import ChatService
from amo_agent.agents.character import Character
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


def build_chat(db, characters, conversations, memory, personality, provider, *, permissions=None):
    config = AppConfig(active_provider="mock", providers={"mock": mock_config()})
    manager = ProviderManagerStub(config, provider)
    security = SecurityConfig(
        permissions={**DEFAULT_PERMISSIONS, "local": "allow", "memory.write": "allow", **(permissions or {})}
    )
    registry = ToolRegistry(security)
    for tool in build_builtin_tools():
        registry.register(tool)
    return ChatService(
        providers=manager,
        config=config,
        characters=characters,
        conversations=conversations,
        memory=memory,
        personality=personality,
        tools=registry,
        tool_context=ToolContext(permissions=PermissionManager(security, audit=None)),
        usage=UsageTracker(db),
    )


async def test_chat_roundtrip_memory_and_personality(db, character, conversation, characters, conversations, memory, personality):
    provider = MockProvider(default_response="That sounds lovely.")
    chat = build_chat(db, characters, conversations, memory, personality, provider)
    response = await chat.send(character, conversation, "I love astronomy and I prefer warm replies.")
    assert response.text == "That sounds lovely."
    records = conversations.messages(conversation.id, character.id)
    assert [record.role for record in records] == ["user", "assistant"]
    memories = memory.list(character.id)
    assert any("astronomy" in item["content"] for item in memories)
    assert any(item["category"] == "preference" for item in memories)
    assert personality.history(character.id), "explicit preference should version a personality change"
    assert UsageTracker(db).usage(character.id, "chat")["tokens"] > 0


async def test_chat_executes_tool_round(db, character, conversation, characters, conversations, memory, personality):
    provider = MockProvider(
        responses=[
            CompletionResult(
                content="",
                tool_calls=[ToolCall(id="call_1", name="calculator", arguments={"expression": "2+2"})],
                usage=Usage(4, 4, 8),
            ),
            "It is 4.",
        ]
    )
    chat = build_chat(db, characters, conversations, memory, personality, provider)
    response = await chat.send(character, conversation, "What is 2+2? Use the calculator.")
    assert response.text == "It is 4."
    assert response.tool_rounds == 1
    roles = [record.role for record in conversations.messages(conversation.id, character.id)]
    assert "tool" in roles
    tool_record = next(record for record in conversations.messages(conversation.id, character.id) if record.role == "tool")
    assert tool_record.name == "calculator"
    assert "4" in (tool_record.content or "")


async def test_chat_streaming_callback(db, character, conversation, characters, conversations, memory, personality):
    provider = MockProvider(default_response="Streaming words arrive one by one.")
    chat = build_chat(db, characters, conversations, memory, personality, provider)
    deltas = []

    def on_delta(delta: str) -> None:
        deltas.append(delta)

    response = await chat.send(character, conversation, "Stream please", on_delta=on_delta)
    assert deltas
    assert "".join(deltas) == response.text
    assert len(deltas) > 1


async def test_character_model_override_is_used(db, character, conversation, characters, conversations, memory, personality):
    character.model_override = "custom-model"
    provider = MockProvider(default_response="ok")
    chat = build_chat(db, characters, conversations, memory, personality, provider)
    await chat.send(character, conversation, "hello")
    assert provider.requests[0].model == "custom-model"


async def test_tool_permission_denied_is_reported_to_model(db, character, conversation, characters, conversations, memory, personality):
    provider = MockProvider(
        responses=[
            CompletionResult(
                content="",
                tool_calls=[ToolCall(id="call_1", name="memory_write", arguments={"content": "secret fact"})],
                usage=Usage(2, 2, 4),
            ),
            "I could not save that.",
        ]
    )
    chat = build_chat(db, characters, conversations, memory, personality, provider, permissions={"memory.write": "deny"})
    response = await chat.send(character, conversation, "remember this")
    assert response.text == "I could not save that."
    tool_record = next(record for record in conversations.messages(conversation.id, character.id) if record.role == "tool")
    assert "denied" in (tool_record.content or "").lower()
    assert not any("secret fact" in item["content"] for item in memory.list(character.id))


async def test_chat_memory_isolated_per_character(db, character, conversations, characters, memory, personality):
    other = characters.create(Character(name="Other", age=30))
    provider = MockProvider(default_response="noted")
    chat = build_chat(db, characters, conversations, memory, personality, provider)
    first_conversation = conversations.create(character.id)
    second_conversation = conversations.create(other.id)
    await chat.send(character, first_conversation, "My favorite color is teal.")
    await chat.send(other, second_conversation, "My favorite color is crimson.")
    first_contents = " ".join(item["content"] for item in memory.list(character.id))
    second_contents = " ".join(item["content"] for item in memory.list(other.id))
    assert "teal" in first_contents and "crimson" not in first_contents
    assert "crimson" in second_contents and "teal" not in second_contents
