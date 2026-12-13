"""Persistent agent tasks: state, steps, recovery."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from amo_agent.core.utils import json_dumps, new_id, safe_json_loads, utcnow_iso
from amo_agent.providers.base import ChatMessage, ToolCall
from amo_agent.storage.db import Database


class TaskStatus(StrEnum):
    pending = "pending"
    planning = "planning"
    running = "running"
    paused = "paused"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (TaskStatus.completed, TaskStatus.failed, TaskStatus.cancelled)


class TaskStep(BaseModel):
    index: int
    kind: str  # plan | assistant | tool | observation | error | status
    content: str = ""
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str | None = None
    ok: bool | None = None
    tokens: int = 0
    created_at: str = Field(default_factory=utcnow_iso)


class AgentTask(BaseModel):
    id: str = Field(default_factory=lambda: new_id("task"))
    character_id: str
    conversation_id: str | None = None
    objective: str
    status: TaskStatus = TaskStatus.pending
    plan: str | None = None
    steps: list[TaskStep] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    result: str | None = None
    error: str | None = None
    iterations: int = 0
    tokens_used: int = 0
    max_iterations: int = 8
    token_budget: int = 20_000
    created_at: str = Field(default_factory=utcnow_iso)
    updated_at: str = Field(default_factory=utcnow_iso)
    started_at: str | None = None
    finished_at: str | None = None


def serialize_message(message: ChatMessage) -> dict[str, Any]:
    return {
        "role": message.role,
        "content": message.content,
        "name": message.name,
        "tool_call_id": message.tool_call_id,
        "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": call.arguments, "raw_arguments": call.raw_arguments}
            for call in message.tool_calls
        ],
    }


def deserialize_message(data: dict[str, Any]) -> ChatMessage:
    return ChatMessage(
        role=data.get("role") or "user",
        content=data.get("content"),
        name=data.get("name"),
        tool_call_id=data.get("tool_call_id"),
        tool_calls=[
            ToolCall(
                id=call.get("id") or "call_0",
                name=call.get("name") or "unknown",
                arguments=call.get("arguments") or {},
                raw_arguments=call.get("raw_arguments"),
            )
            for call in data.get("tool_calls") or []
        ],
    )


def serialize_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    return [serialize_message(message) for message in messages]


def deserialize_messages(data: list[dict[str, Any]]) -> list[ChatMessage]:
    return [deserialize_message(item) for item in data or []]


class TaskManager:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _task(row: Any) -> AgentTask:
        return AgentTask(
            id=row["id"],
            character_id=row["character_id"],
            conversation_id=row["conversation_id"],
            objective=row["objective"],
            status=TaskStatus(row["status"]),
            plan=row["plan"],
            steps=[TaskStep.model_validate(item) for item in safe_json_loads(row["steps"], [])],
            messages=safe_json_loads(row["messages"], []),
            result=row["result"],
            error=row["error"],
            iterations=row["iterations"],
            tokens_used=row["tokens_used"],
            max_iterations=row["max_iterations"] or 8,
            token_budget=row["token_budget"] or 20_000,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    def create(
        self,
        character_id: str,
        objective: str,
        *,
        conversation_id: str | None = None,
        max_iterations: int = 8,
        token_budget: int = 20_000,
    ) -> AgentTask:
        task = AgentTask(
            character_id=character_id,
            objective=objective,
            conversation_id=conversation_id,
            max_iterations=max_iterations,
            token_budget=token_budget,
        )
        self.db.execute(
            "INSERT INTO tasks(id, character_id, conversation_id, objective, status, plan, steps, messages, result,"
            " error, iterations, tokens_used, max_iterations, token_budget, created_at, updated_at, started_at,"
            " finished_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                task.id,
                task.character_id,
                task.conversation_id,
                task.objective,
                task.status.value,
                task.plan,
                json_dumps([]),
                json_dumps([]),
                None,
                None,
                0,
                0,
                task.max_iterations,
                task.token_budget,
                task.created_at,
                task.updated_at,
                None,
                None,
            ),
        )
        return task

    def get(self, task_id: str, character_id: str | None = None) -> AgentTask | None:
        if character_id:
            row = self.db.query_one("SELECT * FROM tasks WHERE id=? AND character_id=?", (task_id, character_id))
        else:
            row = self.db.query_one("SELECT * FROM tasks WHERE id=?", (task_id,))
        return self._task(row) if row else None

    def list(
        self,
        *,
        character_id: str | None = None,
        status: TaskStatus | None = None,
        limit: int = 100,
    ) -> list[AgentTask]:
        clauses, params = [], []
        if character_id:
            clauses.append("character_id=?")
            params.append(character_id)
        if status:
            clauses.append("status=?")
            params.append(status.value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.query(
            f"SELECT * FROM tasks{where} ORDER BY created_at DESC LIMIT ?", (*params, limit)
        )
        return [self._task(row) for row in rows]

    def save(self, task: AgentTask) -> AgentTask:
        task.updated_at = utcnow_iso()
        self.db.execute(
            "UPDATE tasks SET status=?, plan=?, steps=?, messages=?, result=?, error=?, iterations=?, tokens_used=?,"
            " max_iterations=?, token_budget=?, updated_at=?, started_at=?, finished_at=? WHERE id=?",
            (
                task.status.value,
                task.plan,
                json_dumps([step.model_dump(mode="json") for step in task.steps]),
                json_dumps(task.messages),
                task.result,
                task.error,
                task.iterations,
                task.tokens_used,
                task.max_iterations,
                task.token_budget,
                task.updated_at,
                task.started_at,
                task.finished_at,
                task.id,
            ),
        )
        return task

    def append_step(self, task: AgentTask, step: TaskStep) -> AgentTask:
        task.steps.append(step)
        return self.save(task)

    def set_status(
        self,
        task: AgentTask,
        status: TaskStatus,
        *,
        result: str | None = None,
        error: str | None = None,
    ) -> AgentTask:
        task.status = status
        if result is not None:
            task.result = result
        if error is not None:
            task.error = error
        if status == TaskStatus.running and not task.started_at:
            task.started_at = utcnow_iso()
        if status.terminal:
            task.finished_at = utcnow_iso()
        return self.save(task)

    def pause(self, task_id: str) -> bool:
        return self.db.execute(
            "UPDATE tasks SET status='paused', updated_at=? WHERE id=? AND status IN ('pending','planning','running')",
            (utcnow_iso(), task_id),
        ) > 0

    def resume(self, task_id: str) -> bool:
        return self.db.execute(
            "UPDATE tasks SET status='pending', error=NULL, updated_at=? WHERE id=? AND status='paused'",
            (utcnow_iso(), task_id),
        ) > 0

    def cancel(self, task_id: str) -> bool:
        return self.db.execute(
            "UPDATE tasks SET status='cancelled', finished_at=?, updated_at=? WHERE id=?"
            " AND status IN ('pending','planning','running','paused')",
            (utcnow_iso(), utcnow_iso(), task_id),
        ) > 0

    def delete(self, task_id: str) -> bool:
        return self.db.execute("DELETE FROM tasks WHERE id=?", (task_id,)) > 0

    def recover(self) -> list[AgentTask]:
        """Mark interrupted tasks as paused so they can be inspected/resumed."""
        rows = self.db.query("SELECT * FROM tasks WHERE status IN ('planning','running')")
        recovered = []
        for row in rows:
            task = self._task(row)
            task.status = TaskStatus.paused
            previous = (task.error or "").strip()
            task.error = f"{previous} [recovered after restart]".strip()
            self.save(task)
            recovered.append(task)
        return recovered

    def stats(self, character_id: str | None = None) -> dict[str, int]:
        if character_id:
            rows = self.db.query(
                "SELECT status, count(*) AS n FROM tasks WHERE character_id=? GROUP BY status", (character_id,)
            )
        else:
            rows = self.db.query("SELECT status, count(*) AS n FROM tasks GROUP BY status")
        return {row["status"]: row["n"] for row in rows}
