from __future__ import annotations

import pytest

from amo_agent.agents.character import Character, CharacterManager
from amo_agent.agents.conversation import ConversationManager
from amo_agent.agents.task import TaskManager
from amo_agent.memory.store import MemoryStore
from amo_agent.personality.engine import PersonalityEngine
from amo_agent.storage.db import Database


@pytest.fixture()
def db(tmp_path):
    database = Database(tmp_path / "test.db")
    database.initialize()
    return database


@pytest.fixture()
def characters(db):
    return CharacterManager(db)


@pytest.fixture()
def character(characters):
    created = Character(name="Tara", age=27, interests=["astronomy", "music"])
    characters.create(created)
    characters.set_active(created.id)
    return created


@pytest.fixture()
def conversations(db):
    return ConversationManager(db)


@pytest.fixture()
def tasks(db):
    return TaskManager(db)


@pytest.fixture()
def memory(db):
    return MemoryStore(db)


@pytest.fixture()
def personality(db):
    return PersonalityEngine(db)


@pytest.fixture()
def conversation(conversations, character):
    return conversations.create(character.id, "Test conversation")
