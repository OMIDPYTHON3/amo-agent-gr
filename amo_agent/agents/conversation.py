"""Conversation persistence and context assembly."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from amo_agent.core.utils import estimate_tokens, json_dumps, new_id, safe_json_loads, utcnow_iso
from amo_agent.providers.base import ChatMessage, ToolCall
from amo_agent.storage.db import Database


class Conversation(BaseModel):
    id: str = Field(default_factory=lambda: new_id("conv"))
    character_id: str
    title: str = "New conversation"
    archived: bool = False
    created_at: str = Field(default_factory=utcnow_iso)
    updated_at: str = Field(default_factory=utcnow_iso)


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    character_id: str
    role: str
    content: str | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_call_id: str | None = None
    token_count: int = 0
    created_at: str

    def to_chat_message(self) -> ChatMessage:
        calls = []
        for item in self.tool_calls:
            function = item.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    import json

                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {"_raw": arguments}
            calls.append(
                ToolCall(
                    id=item.get("id") or "call_0",
                    name=function.get("name") or item.get("name") or "unknown",
                    arguments=arguments or {},
                )
            )
        return ChatMessage(
            role=self.role,
            content=self.content,
            name=self.name,
            tool_calls=calls,
            tool_call_id=self.tool_call_id,
        )


class ConversationManager:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _conversation(row: Any) -> Conversation:
        return Conversation(
            id=row["id"],
            character_id=row["character_id"],
            title=row["title"],
            archived=bool(row["archived"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _message(row: Any) -> MessageRecord:
        return MessageRecord(
            id=row["id"],
            conversation_id=row["conversation_id"],
            character_id=row["character_id"],
            role=row["role"],
            content=row["content"],
            name=row["name"],
            tool_calls=safe_json_loads(row["tool_calls"], []),
            tool_call_id=row["tool_call_id"],
            token_count=row["token_count"],
            created_at=row["created_at"],
        )

    def create(self, character_id: str, title: str = "New conversation") -> Conversation:
        conversation = Conversation(character_id=character_id, title=title)
        self.db.execute(
            "INSERT INTO conversations(id, character_id, title, archived, created_at, updated_at) VALUES(?,?,?,?,?,?)",
            (
                conversation.id,
                conversation.character_id,
                conversation.title,
                int(conversation.archived),
                conversation.created_at,
                conversation.updated_at,
            ),
        )
        return conversation

    def get(self, conversation_id: str, character_id: str | None = None) -> Conversation | None:
        if character_id:
            row = self.db.query_one(
                "SELECT * FROM conversations WHERE id=? AND character_id=?", (conversation_id, character_id)
            )
        else:
            row = self.db.query_one("SELECT * FROM conversations WHERE id=?", (conversation_id,))
        return self._conversation(row) if row else None

    def list(self, character_id: str, *, include_archived: bool = False, limit: int = 50) -> list[Conversation]:
        sql = "SELECT * FROM conversations WHERE character_id=?"
        if not include_archived:
            sql += " AND archived=0"
        sql += " ORDER BY updated_at DESC LIMIT ?"
        return [self._conversation(row) for row in self.db.query(sql, (character_id, limit))]

    def latest(self, character_id: str) -> Conversation | None:
        conversations = self.list(character_id, limit=1)
        return conversations[0] if conversations else None

    def get_or_create(self, character_id: str) -> Conversation:
        return self.latest(character_id) or self.create(character_id)

    def rename(self, conversation_id: str, title: str, character_id: str | None = None) -> bool:
        if character_id:
            return self.db.execute(
                "UPDATE conversations SET title=?, updated_at=? WHERE id=? AND character_id=?",
                (title, utcnow_iso(), conversation_id, character_id),
            ) > 0
        return self.db.execute(
            "UPDATE conversations SET title=?, updated_at=? WHERE id=?", (title, utcnow_iso(), conversation_id)
        ) > 0

    def archive(self, conversation_id: str, character_id: str | None = None) -> bool:
        if character_id:
            return self.db.execute(
                "UPDATE conversations SET archived=1, updated_at=? WHERE id=? AND character_id=?",
                (utcnow_iso(), conversation_id, character_id),
            ) > 0
        return self.db.execute(
            "UPDATE conversations SET archived=1, updated_at=? WHERE id=?", (utcnow_iso(), conversation_id)
        ) > 0

    def delete(self, conversation_id: str, character_id: str | None = None) -> bool:
        if character_id:
            return self.db.execute(
                "DELETE FROM conversations WHERE id=? AND character_id=?", (conversation_id, character_id)
            ) > 0
        return self.db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)) > 0

    def append(self, conversation_id: str, character_id: str, message: ChatMessage) -> MessageRecord:
        conversation = self.get(conversation_id, character_id)
        if not conversation:
            raise KeyError("Conversation does not belong to this character")
        record = MessageRecord(
            id=new_id("msg"),
            conversation_id=conversation_id,
            character_id=character_id,
            role=message.role,
            content=message.content,
            name=message.name,
            tool_calls=[
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json_dumps(call.arguments)},
                }
                for call in message.tool_calls
            ],
            tool_call_id=message.tool_call_id,
            token_count=estimate_tokens(message.content or ""),
            created_at=utcnow_iso(),
        )
        self.db.execute(
            "INSERT INTO messages(id, conversation_id, character_id, role, content, name, tool_calls, tool_call_id,"
            " token_count, created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                record.id,
                record.conversation_id,
                record.character_id,
                record.role,
                record.content,
                record.name,
                json_dumps(record.tool_calls) if record.tool_calls else None,
                record.tool_call_id,
                record.token_count,
                record.created_at,
            ),
        )
        title = conversation.title
        if title == "New conversation" and message.role == "user" and message.content:
            title = message.content.strip().splitlines()[0][:60]
        self.db.execute(
            "UPDATE conversations SET updated_at=?, title=? WHERE id=?",
            (utcnow_iso(), title, conversation_id),
        )
        return record

    def messages(self, conversation_id: str, character_id: str, *, limit: int = 200) -> list[MessageRecord]:
        rows = self.db.query(
            "SELECT * FROM messages WHERE conversation_id=? AND character_id=? ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (conversation_id, character_id, limit),
        )
        return [self._message(row) for row in reversed(rows)]

    def history(self, conversation_id: str, character_id: str, *, limit: int = 200) -> list[ChatMessage]:
        return [message.to_chat_message() for message in self.messages(conversation_id, character_id, limit=limit)]

    def count_messages(self, conversation_id: str, character_id: str) -> int:
        return int(
            self.db.scalar(
                "SELECT count(*) FROM messages WHERE conversation_id=? AND character_id=?",
                (conversation_id, character_id),
                default=0,
            )
        )

    def context_window(
        self, conversation_id: str, character_id: str, *, max_tokens: int = 6000, limit: int = 100
    ) -> list[ChatMessage]:
        records = self.messages(conversation_id, character_id, limit=limit)
        selected: list[ChatMessage] = []
        used = 0
        for record in reversed(records):
            message = record.to_chat_message()
            cost = record.token_count or estimate_tokens(record.content or "")
            if selected and used + cost > max_tokens:
                break
            selected.append(message)
            used += cost
        return list(reversed(selected))

    def clear(self, conversation_id: str, character_id: str) -> int:
        return self.db.execute(
            "DELETE FROM messages WHERE conversation_id=? AND character_id=?", (conversation_id, character_id)
        )
