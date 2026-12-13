"""Restricted-by-default permission manager with an append-only audit log.

Policy comes from ``SecurityConfig.permissions`` (allow / ask / deny). Tools
never receive filesystem or shell access unless the policy explicitly allows
it, and an "ask" decision without an approver is treated as deny.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from amo_agent.core.config import SecurityConfig
from amo_agent.core.errors import PermissionDenied
from amo_agent.core.logging import get_logger, redact
from amo_agent.core.paths import data_dir
from amo_agent.core.utils import json_dumps, utcnow_iso

log = get_logger("security")

Approver = Callable[[str, str, str], Awaitable[bool]]


class AuditLog:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (data_dir() / "audit.jsonl")

    def record(
        self,
        *,
        action: str,
        permission: str,
        tool: str | None,
        decision: str,
        detail: str = "",
    ) -> None:
        entry = {
            "timestamp": utcnow_iso(),
            "action": action,
            "permission": permission,
            "tool": tool,
            "decision": decision,
            "detail": redact(detail)[:500],
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json_dumps(entry) + "\n")
            self.path.chmod(0o600)
        except OSError as exc:
            log.warning("Could not write audit log: %s", exc)

    def tail(self, limit: int = 50) -> list[dict]:
        if not self.path.exists():
            return []
        import json

        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
        entries = []
        for line in lines:
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
        return entries


@dataclass
class PermissionManager:
    config: SecurityConfig
    audit: AuditLog | None = field(default_factory=AuditLog)
    approver: Approver | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    async def require(
        self,
        permission: str,
        tool: str | None = None,
        *,
        detail: str = "",
    ) -> None:
        if self.config.tool_allowlist is not None and tool and tool not in self.config.tool_allowlist:
            if self.audit:
                self.audit.record(
                    action="tool_call",
                    permission=permission,
                    tool=tool,
                    decision="deny",
                    detail="tool not in allowlist",
                )
            raise PermissionDenied(permission, tool)
        decision = self.config.decision(permission)
        if decision == "allow":
            if self.audit:
                self.audit.record(action="tool_call", permission=permission, tool=tool, decision="allow")
            return
        if decision == "ask" and self.approver is not None:
            async with self._lock:
                approved = await self.approver(permission, tool or "", detail)
            if self.audit:
                self.audit.record(
                    action="tool_call",
                    permission=permission,
                    tool=tool,
                    decision="allow" if approved else "deny",
                    detail="user approved" if approved else "user denied",
                )
            if approved:
                return
            raise PermissionDenied(permission, tool)
        if self.audit:
            self.audit.record(
                action="tool_call",
                permission=permission,
                tool=tool,
                decision="deny",
                detail="no approver available" if decision == "ask" else "policy deny",
            )
        raise PermissionDenied(permission, tool)

    def decision(self, permission: str) -> str:
        return self.config.decision(permission)

    def describe(self) -> dict[str, str]:
        from amo_agent.core.config import PERMISSIONS

        return {permission: self.config.decision(permission) for permission in PERMISSIONS}
