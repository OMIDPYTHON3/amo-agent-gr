from __future__ import annotations

from amo_agent.memory.embeddings import HashingEmbedding, cosine_similarity
from amo_agent.memory.extraction import extract_memories, summarize_messages
from amo_agent.memory.store import MemoryStore
from amo_agent.providers.base import ChatMessage
from amo_agent.agents.character import Character


def test_add_list_get(memory, character):
    memory_id = memory.add(character.id, "The user loves dark roast coffee", "preference", importance=0.9)
    assert memory_id
    item = memory.get(character.id, memory_id)
    assert item["category"] == "preference"
    assert item["importance"] >= 0.9
    assert len(memory.list(character.id)) == 1
    stats = memory.stats(character.id)
    assert stats["preference"] == 1


def test_exact_duplicate_is_merged(memory, character):
    first = memory.add(character.id, "User likes tea", "preference")
    second = memory.add(character.id, "  User   likes tea ", "preference")
    assert first == second
    assert len(memory.list(character.id)) == 1


def test_near_duplicate_is_merged(memory, character):
    first = memory.add(character.id, "I love astronomy and stargazing", "interest")
    second = memory.add(character.id, "I love astronomy and stargazing!", "interest")
    assert first == second
    assert len(memory.list(character.id)) == 1


def test_search_ranks_relevant_memory(memory, character):
    memory.add(character.id, "The user is learning to cook Persian rice", "interest")
    memory.add(character.id, "The user loves astronomy and telescope photos", "interest")
    memory.add(character.id, "The user works as a nurse", "user")
    results = memory.search(character.id, "astronomy telescope", limit=3)
    assert results
    assert "astronomy" in results[0]["content"]
    assert results[0]["score"] >= results[-1]["score"]


def test_search_category_filter(memory, character):
    memory.add(character.id, "Coffee preference: dark roast", "preference")
    memory.add(character.id, "Coffee shop near the office", "event")
    results = memory.search(character.id, "coffee", categories=["event"])
    assert all(item["category"] == "event" for item in results)


def test_update_and_delete(memory, character):
    memory_id = memory.add(character.id, "Likes green tea", "preference")
    assert memory.update(character.id, memory_id, content="Likes jasmine tea", importance=0.8)
    assert "jasmine" in memory.get(character.id, memory_id)["content"]
    assert memory.delete(character.id, memory_id)
    assert memory.get(character.id, memory_id) is None
    assert memory.delete(character.id, memory_id) is False


def test_export_import(memory, characters):
    first = characters.create(Character(name="A", age=24))
    second = characters.create(Character(name="B", age=25))
    memory.add(first.id, "Exported fact one", "user", importance=0.7)
    memory.add(first.id, "Exported fact two", "event", importance=0.4)
    items = memory.export(first.id)
    assert len(items) == 2
    count = memory.import_items(second.id, items)
    assert count == 2
    assert len(memory.list(second.id)) == 2


def test_embeddings_are_deterministic():
    embedder = HashingEmbedding(dimensions=64)
    first = embedder.embed("astronomy and telescopes")
    second = embedder.embed("astronomy and telescopes")
    different = embedder.embed("cooking rice")
    assert first == second
    assert len(first) == 64
    assert cosine_similarity(first, second) > cosine_similarity(first, different)


def test_memory_with_embeddings(tmp_path):
    from amo_agent.storage.db import Database

    db = Database(tmp_path / "emb.db")
    db.initialize()
    from amo_agent.agents.character import Character, CharacterManager

    manager = CharacterManager(db)
    character = manager.create(Character(name="Emb", age=30))
    store = MemoryStore(db, embedding_provider=HashingEmbedding(128))
    store.add(character.id, "The user enjoys jazz music", "interest")
    store.add(character.id, "The user is a pilot", "user")
    results = store.search(character.id, "jazz")
    assert results and "jazz" in results[0]["content"]


def test_extraction_rules():
    text = (
        "I love dark roast coffee. My name is Sam and I live in Tehran. "
        "Remember that I have a cat called Miso. What should I cook tonight?"
    )
    extracted = extract_memories(text)
    categories = {item.category for item in extracted}
    assert "preference" in categories
    assert "user" in categories
    assert "event" in categories
    assert all(not item.content.endswith("?") for item in extracted)


def test_summarize_messages():
    messages = [
        ChatMessage(role="user", content="We talked about telescopes"),
        ChatMessage(role="assistant", content="Yes, and you wanted to see Saturn"),
        ChatMessage(role="tool", content="ignored tool output"),
    ]
    summary = summarize_messages(messages)
    assert "telescopes" in summary
    assert "Saturn" in summary
    assert "ignored" not in summary
