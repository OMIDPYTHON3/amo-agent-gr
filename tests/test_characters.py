from __future__ import annotations

import pytest
from pydantic import ValidationError

from amo_agent.agents.character import Character, RoutineEntry
from amo_agent.agents.conversation import ConversationManager
from amo_agent.providers.base import ChatMessage


def test_character_crud_and_duplicate(characters):
    character = Character(name="Nika", age=29, interests=["books"])
    characters.create(character)
    assert characters.get(character.id).name == "Nika"
    character.name = "Nika 2"
    characters.update(character)
    assert characters.get(character.id).name == "Nika 2"
    copy = characters.duplicate(character.id, "Nika copy")
    assert copy.id != character.id
    assert copy.name == "Nika copy"
    assert len(characters.list()) == 2
    assert characters.delete(copy.id)
    assert len(characters.list()) == 1


def test_characters_must_be_adults():
    with pytest.raises(ValidationError):
        Character(name="Too young", age=21)
    assert Character(name="Fine", age=22).age == 22


def test_active_character_switching(characters):
    first = characters.create(Character(name="One", age=25))
    second = characters.create(Character(name="Two", age=26))
    characters.set_active(first.id)
    assert characters.active().id == first.id
    characters.set_active(second.id)
    assert characters.active().id == second.id
    assert sum(1 for character in characters.list() if character.active) == 1


def test_character_export_import_roundtrip(characters):
    original = characters.create(Character(name="Export Me", age=33, interests=["chess"]))
    payload = characters.export(original.id)
    imported = characters.import_profile(payload)
    assert imported.id != original.id
    assert imported.name == "Export Me (imported)"
    assert imported.interests == ["chess"]


def test_memory_isolation_between_characters(memory, characters):
    first = characters.create(Character(name="A", age=24))
    second = characters.create(Character(name="B", age=25))
    memory.add(first.id, "A's private secret about the ocean", "user")
    memory.add(second.id, "B's private secret about mountains", "user")
    first_items = memory.list(first.id)
    second_items = memory.list(second.id)
    assert len(first_items) == 1 and "ocean" in first_items[0]["content"]
    assert len(second_items) == 1 and "mountains" in second_items[0]["content"]
    assert all("mountains" not in item["content"] for item in memory.list(first.id))
    results = memory.search(first.id, "mountains")
    assert results == []
    # Cross-character deletion is impossible.
    assert memory.delete(first.id, second_items[0]["id"]) is False


def test_conversation_isolation(conversations, characters):
    first = characters.create(Character(name="A", age=24))
    second = characters.create(Character(name="B", age=25))
    conversation = conversations.create(first.id)
    conversations.append(conversation.id, first.id, ChatMessage(role="user", content="hello A"))
    assert conversations.get(conversation.id, second.id) is None
    with pytest.raises(KeyError):
        conversations.append(conversation.id, second.id, ChatMessage(role="user", content="intruder"))
    assert conversations.messages(conversation.id, first.id)[0].content == "hello A"


def test_conversation_title_and_context(conversations, characters):
    character = characters.create(Character(name="A", age=24))
    conversation = conversations.create(character.id)
    conversations.append(conversation.id, character.id, ChatMessage(role="user", content="A very long first message " * 5))
    refreshed = conversations.get(conversation.id)
    assert refreshed.title.startswith("A very long first message")
    history = conversations.history(conversation.id, character.id)
    assert history[0].role == "user"


def test_routine_cron_generation():
    routine = RoutineEntry(name="Morning", activity="morning_greeting", time="09:05", days_of_week=["mon", "wed"])
    assert routine.cron() == "5 9 * * mon,wed"
    assert RoutineEntry(name="Daily", activity="check_in", time="07:30").cron() == "30 7 * * *"
    with pytest.raises(ValidationError):
        RoutineEntry(name="Bad", activity="check_in", time="25:00")


def test_system_prompt_includes_core_identity(characters):
    character = Character(name="Sara", age=31, interests=["poetry"], communication_style="gentle")
    prompt = character.system_prompt_text()
    assert "Sara" in prompt
    assert "31-year-old" in prompt
    assert "poetry" in prompt
    assert "not a human" in prompt
    assert "fictional" in prompt.lower()
