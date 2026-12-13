"""Persistent, character-isolated memory store.

Every query is scoped by ``character_id``. Retrieval combines SQLite FTS5
ranking with importance, recency, access frequency and optional embedding
similarity. Near-duplicates are merged instead of duplicated.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from typing import Any

from amo_agent.core.utils import (
    content_hash,
    json_dumps,
    new_id,
    normalize_whitespace,
    safe_json_loads,
    truncate,
    utcnow_iso,
)
from amo_agent.memory.embeddings import (
    EmbeddingProvider,
    cosine_similarity,
    pack_embedding,
    unpack_embedding,
)
from amo_agent.storage.db import Database

CATEGORIES = (
    "conversation",
    "user",
    "character",
    "episodic",
    "shared",
    "relationship",
    "interest",
    "event",
    "preference",
    "task",
)

CATEGORY_WEIGHTS = {
    "preference": 0.75,
    "relationship": 0.8,
    "user": 0.75,
    "shared": 0.7,
    "event": 0.7,
    "interest": 0.6,
    "character": 0.6,
    "episodic": 0.6,
    "task": 0.5,
    "conversation": 0.4,
}

_WORD = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


def token_set(text: str) -> set[str]:
    return {token.lower() for token in _WORD.findall(text or "")}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def score_importance(content: str, category: str) -> float:
    score = CATEGORY_WEIGHTS.get(category, 0.5)
    lowered = content.lower()
    if any(word in lowered for word in ("remember", "important", "always", "never", "birthday", "name is")):
        score += 0.15
    if any(word in lowered for word in ("love", "hate", "prefer", "favorite", "favourite")):
        score += 0.1
    if len(content) > 200:
        score += 0.05
    return max(0.05, min(1.0, score))


class MemoryStore:
    def __init__(self, db: Database, embedding_provider: EmbeddingProvider | None = None) -> None:
        self.db = db
        self.embedding_provider = embedding_provider

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _row(row: Any) -> dict[str, Any]:
        data = dict(row)
        data["metadata"] = safe_json_loads(data.get("metadata"), {})
        data.pop("embedding", None)
        return data

    def _embed(self, text: str) -> bytes | None:
        if self.embedding_provider is None:
            return None
        return pack_embedding(self.embedding_provider.embed(text))

    # -- writes --------------------------------------------------------
    def add(
        self,
        character_id: str,
        content: str,
        category: str = "user",
        *,
        importance: float | None = None,
        summary: str | None = None,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        content = normalize_whitespace(content)
        if len(content) < 3:
            return None
        if category not in CATEGORIES:
            category = "episodic"
        importance = max(0.0, min(1.0, importance if importance is not None else score_importance(content, category)))
        digest = content_hash(category, content)
        existing = self.db.query_one(
            "SELECT * FROM memories WHERE character_id=? AND content_hash=?", (character_id, digest)
        )
        if existing:
            self.db.execute(
                "UPDATE memories SET importance=min(1.0, importance+0.05), updated_at=?, access_count=access_count+1"
                " WHERE id=? AND character_id=?",
                (utcnow_iso(), existing["id"], character_id),
            )
            return existing["id"]

        # Near-duplicate detection within the same category.
        recent = self.db.query(
            "SELECT id, content, importance FROM memories WHERE character_id=? AND category=?"
            " ORDER BY updated_at DESC LIMIT 30",
            (character_id, category),
        )
        new_tokens = token_set(content)
        for row in recent:
            if jaccard(new_tokens, token_set(row["content"])) >= 0.82:
                merged = content if len(content) > len(row["content"]) else row["content"]
                merged_digest = content_hash(category, merged)
                merged_embedding = self._embed(merged) if self.embedding_provider else None
                try:
                    self.db.execute(
                        "UPDATE memories SET content=?, summary=coalesce(?, summary), importance=min(1.0, ?+0.05),"
                        " content_hash=?, embedding=coalesce(?, embedding), updated_at=?, access_count=access_count+1"
                        " WHERE id=? AND character_id=?",
                        (
                            merged,
                            summary,
                            max(importance, row["importance"]),
                            merged_digest,
                            merged_embedding,
                            utcnow_iso(),
                            row["id"],
                            character_id,
                        ),
                    )
                except sqlite3.IntegrityError:
                    pass
                return row["id"]

        memory_id = new_id("mem")
        now = utcnow_iso()
        try:
            self.db.execute(
                "INSERT INTO memories(id, character_id, category, content, summary, importance, source, metadata,"
                " content_hash, embedding, created_at, updated_at, last_accessed, access_count)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                (
                    memory_id,
                    character_id,
                    category,
                    content,
                    summary,
                    importance,
                    source,
                    json_dumps(metadata or {}),
                    digest,
                    self._embed(content),
                    now,
                    now,
                    now,
                ),
            )
        except sqlite3.IntegrityError:
            existing = self.db.query_one(
                "SELECT id FROM memories WHERE character_id=? AND content_hash=?", (character_id, digest)
            )
            return existing["id"] if existing else None
        return memory_id

    def update(
        self,
        character_id: str,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        importance: float | None = None,
        summary: str | None = None,
    ) -> bool:
        row = self.db.query_one("SELECT * FROM memories WHERE id=? AND character_id=?", (memory_id, character_id))
        if not row:
            return False
        new_content = normalize_whitespace(content) if content is not None else row["content"]
        new_category = category or row["category"]
        digest = content_hash(new_category, new_content)
        embedding = self._embed(new_content) if self.embedding_provider else row["embedding"]
        try:
            self.db.execute(
                "UPDATE memories SET content=?, category=?, importance=?, summary=?, content_hash=?, embedding=?,"
                " updated_at=? WHERE id=? AND character_id=?",
                (
                    new_content,
                    new_category,
                    max(0.0, min(1.0, importance if importance is not None else row["importance"])),
                    summary if summary is not None else row["summary"],
                    digest,
                    embedding,
                    utcnow_iso(),
                    memory_id,
                    character_id,
                ),
            )
        except sqlite3.IntegrityError:
            return False
        return True

    def delete(self, character_id: str, memory_id: str) -> bool:
        return self.db.execute(
            "DELETE FROM memories WHERE id=? AND character_id=?", (memory_id, character_id)
        ) > 0

    def delete_all(self, character_id: str) -> int:
        return self.db.execute("DELETE FROM memories WHERE character_id=?", (character_id,))

    # -- reads ---------------------------------------------------------
    def get(self, character_id: str, memory_id: str) -> dict[str, Any] | None:
        row = self.db.query_one("SELECT * FROM memories WHERE id=? AND character_id=?", (memory_id, character_id))
        return self._row(row) if row else None

    def list(
        self,
        character_id: str,
        *,
        category: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if category:
            rows = self.db.query(
                "SELECT * FROM memories WHERE character_id=? AND category=? ORDER BY importance DESC, updated_at DESC"
                " LIMIT ? OFFSET ?",
                (character_id, category, limit, offset),
            )
        else:
            rows = self.db.query(
                "SELECT * FROM memories WHERE character_id=? ORDER BY importance DESC, updated_at DESC LIMIT ? OFFSET ?",
                (character_id, limit, offset),
            )
        return [self._row(row) for row in rows]

    def stats(self, character_id: str) -> dict[str, int]:
        rows = self.db.query(
            "SELECT category, count(*) AS n FROM memories WHERE character_id=? GROUP BY category", (character_id,)
        )
        return {row["category"]: row["n"] for row in rows}

    def _fts_query(self, query: str) -> str:
        tokens = [token for token in _WORD.findall(query) if len(token) > 1][:12]
        if not tokens:
            return ""
        return " OR ".join(f'"{token}"' for token in tokens)

    def search(
        self,
        character_id: str,
        query: str,
        *,
        limit: int = 8,
        categories: list[str] | None = None,
        touch: bool = True,
    ) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return self.list(character_id, limit=limit)
        candidates: dict[str, dict[str, Any]] = {}
        fts_query = self._fts_query(query)
        if self.db.fts_enabled and fts_query:
            try:
                rows = self.db.query(
                    "SELECT m.*, bm25(memories_fts) AS rank FROM memories_fts f"
                    " JOIN memories m ON m.rowid=f.rowid"
                    " WHERE memories_fts MATCH ? AND m.character_id=? ORDER BY rank LIMIT ?",
                    (fts_query, character_id, max(limit * 4, 20)),
                )
                for row in rows:
                    item = self._row(row)
                    item["_rank"] = float(row["rank"] or 0.0)
                    candidates[item["id"]] = item
            except Exception:
                candidates.clear()
        if not candidates:
            tokens = [token for token in _WORD.findall(query)][:8] or [query]
            clauses = " OR ".join("content LIKE ?" for _ in tokens)
            params: list[Any] = [character_id] + [f"%{token}%" for token in tokens]
            rows = self.db.query(
                f"SELECT * FROM memories WHERE character_id=? AND ({clauses}) ORDER BY importance DESC LIMIT ?",
                (*params, max(limit * 4, 20)),
            )
            for row in rows:
                item = self._row(row)
                item["_rank"] = 0.0
                candidates[item["id"]] = item

        query_tokens = token_set(query)
        query_embedding = self.embedding_provider.embed(query) if self.embedding_provider else []
        now = datetime.now(UTC)
        scored: list[dict[str, Any]] = []
        for item in candidates.values():
            if categories and item["category"] not in categories:
                continue
            lexical = jaccard(query_tokens, token_set(item["content"]))
            fts_score = 1.0 / (1.0 + max(0.0, item.get("_rank", 0.0)))
            importance = float(item.get("importance") or 0.5)
            try:
                updated = datetime.fromisoformat(item["updated_at"])
                if updated.tzinfo is None:
                    updated = updated.replace(tzinfo=UTC)
                age_days = max(0.0, (now - updated).total_seconds() / 86400)
            except (ValueError, TypeError):
                age_days = 30.0
            recency = 1.0 / (1.0 + age_days / 30.0)
            access = min(1.0, float(item.get("access_count") or 0) / 10.0)
            embedding_score = 0.0
            if query_embedding:
                row = self.db.query_one("SELECT embedding FROM memories WHERE id=?", (item["id"],))
                embedding_score = cosine_similarity(query_embedding, unpack_embedding(row["embedding"] if row else None))
            score = (
                0.30 * lexical
                + 0.20 * fts_score
                + 0.20 * importance
                + 0.10 * recency
                + 0.05 * access
                + 0.15 * embedding_score
            )
            item["score"] = round(score, 4)
            item.pop("_rank", None)
            scored.append(item)
        scored.sort(key=lambda item: item["score"], reverse=True)
        results = scored[:limit]
        if touch and results:
            now_iso = utcnow_iso()
            for item in results:
                self.db.execute(
                    "UPDATE memories SET last_accessed=?, access_count=access_count+1 WHERE id=? AND character_id=?",
                    (now_iso, item["id"], character_id),
                )
        return results

    def prompt_context(self, character_id: str, query: str, *, limit: int = 8, max_chars: int = 3000) -> str:
        memories = self.search(character_id, query, limit=limit)
        if not memories:
            return ""
        lines = ["Relevant long-term memories (private to this character):"]
        used = 0
        for memory in memories:
            line = f"- [{memory['category']}] {truncate(memory['content'], 400, '...')}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        return "\n".join(lines)

    # -- import / export ----------------------------------------------
    def export(self, character_id: str) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT id, character_id, category, content, summary, importance, source, metadata, created_at, updated_at"
            " FROM memories WHERE character_id=? ORDER BY created_at",
            (character_id,),
        )
        return [self._row(row) for row in rows]

    def import_items(self, character_id: str, items: list[dict[str, Any]]) -> int:
        imported = 0
        for item in items:
            content = item.get("content")
            if not content:
                continue
            result = self.add(
                character_id,
                str(content),
                category=str(item.get("category") or "episodic"),
                importance=float(item.get("importance") or 0.5),
                summary=item.get("summary"),
                source=item.get("source") or "import",
                metadata=item.get("metadata") if isinstance(item.get("metadata"), dict) else {},
            )
            if result:
                imported += 1
        return imported
