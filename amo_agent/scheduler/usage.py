"""Per-character daily API usage tracking for budgets."""

from __future__ import annotations

from datetime import date

from amo_agent.core.utils import utcnow_iso
from amo_agent.storage.db import Database


class UsageTracker:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def today() -> str:
        return date.today().isoformat()

    def record(self, character_id: str, kind: str, *, tokens: int = 0, count: int = 1) -> None:
        self.db.execute(
            "INSERT INTO usage_counters(day, character_id, kind, count, tokens) VALUES(?,?,?,?,?)"
            " ON CONFLICT(day, character_id, kind) DO UPDATE SET"
            " count=usage_counters.count+excluded.count, tokens=usage_counters.tokens+excluded.tokens",
            (self.today(), character_id, kind, count, tokens),
        )

    def usage(self, character_id: str, kind: str | None = None) -> dict[str, int]:
        if kind:
            row = self.db.query_one(
                "SELECT count, tokens FROM usage_counters WHERE day=? AND character_id=? AND kind=?",
                (self.today(), character_id, kind),
            )
            return {"count": int(row["count"]), "tokens": int(row["tokens"])} if row else {"count": 0, "tokens": 0}
        row = self.db.query_one(
            "SELECT coalesce(sum(count),0) AS count, coalesce(sum(tokens),0) AS tokens FROM usage_counters"
            " WHERE day=? AND character_id=?",
            (self.today(), character_id),
        )
        return {"count": int(row["count"]), "tokens": int(row["tokens"])}

    def within_budget(self, character_id: str, budget: int) -> bool:
        """A budget <= 0 means no cap; positive budgets are enforced."""
        if budget <= 0:
            return True
        return self.usage(character_id)["tokens"] < budget
