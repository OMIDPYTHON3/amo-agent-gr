"""Persistent activity scheduler built on APScheduler.

Routines are defined on characters and synchronised into ``scheduled_jobs``.
Only enabled jobs are loaded into APScheduler. Jobs persist their last/next run
times, respect quiet hours and daily budgets, limit concurrency, and missed
runs within a grace window are executed once after restart.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from amo_agent.core.config import QuietHours, SchedulerConfig
from amo_agent.core.logging import get_logger
from amo_agent.core.timeutils import in_quiet_hours, timezone_for
from amo_agent.core.utils import json_dumps, new_id, safe_json_loads, utcnow_iso
from amo_agent.scheduler.usage import UsageTracker
from amo_agent.storage.db import Database

log = get_logger("scheduler")

ActivityCallback = Callable[["ScheduledJob"], Awaitable[None]]


@dataclass
class ScheduledJob:
    id: str
    character_id: str
    name: str
    activity: str
    schedule: str
    timezone: str | None = None
    enabled: bool = True
    quiet_hours: dict[str, Any] | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    last_run: str | None = None
    next_run: str | None = None
    created_at: str = ""
    updated_at: str = ""

    @classmethod
    def from_row(cls, row: Any) -> "ScheduledJob":
        return cls(
            id=row["id"],
            character_id=row["character_id"],
            name=row["name"],
            activity=row["activity"],
            schedule=row["schedule"],
            timezone=row["timezone"],
            enabled=bool(row["enabled"]),
            quiet_hours=safe_json_loads(row["quiet_hours"], None),
            payload=safe_json_loads(row["payload"], {}),
            last_run=row["last_run"],
            next_run=row["next_run"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "character_id": self.character_id,
            "name": self.name,
            "activity": self.activity,
            "schedule": self.schedule,
            "timezone": self.timezone,
            "enabled": self.enabled,
            "quiet_hours": self.quiet_hours,
            "payload": self.payload,
            "last_run": self.last_run,
            "next_run": self.next_run,
        }


class SchedulerService:
    def __init__(
        self,
        db: Database,
        config: SchedulerConfig,
        *,
        on_activity: ActivityCallback | None = None,
        notifier: Any = None,
        usage: UsageTracker | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.on_activity = on_activity
        self.notifier = notifier
        self.usage = usage or UsageTracker(db)
        self.tz = timezone_for(config.timezone)
        self._scheduler: AsyncIOScheduler | None = None
        self._started = False
        self._semaphore: asyncio.Semaphore | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

    @property
    def started(self) -> bool:
        return self._started

    # -- job persistence ----------------------------------------------
    def get_job(self, job_id: str) -> ScheduledJob | None:
        row = self.db.query_one("SELECT * FROM scheduled_jobs WHERE id=?", (job_id,))
        return ScheduledJob.from_row(row) if row else None

    def list_jobs(self, *, character_id: str | None = None, enabled_only: bool = False) -> list[ScheduledJob]:
        clauses, params = [], []
        if character_id:
            clauses.append("character_id=?")
            params.append(character_id)
        if enabled_only:
            clauses.append("enabled=1")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.query(f"SELECT * FROM scheduled_jobs{where} ORDER BY created_at", params)
        return [ScheduledJob.from_row(row) for row in rows]

    def add_job(
        self,
        character_id: str,
        name: str,
        activity: str,
        schedule: str,
        *,
        timezone: str | None = None,
        quiet_hours: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        enabled: bool = True,
    ) -> ScheduledJob:
        try:
            CronTrigger.from_crontab(schedule, timezone=timezone_for(timezone or self.config.timezone))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid cron schedule {schedule!r}: {exc}") from exc
        now = utcnow_iso()
        job = ScheduledJob(
            id=new_id("job"),
            character_id=character_id,
            name=name,
            activity=activity,
            schedule=schedule,
            timezone=timezone,
            enabled=enabled,
            quiet_hours=quiet_hours,
            payload=payload or {},
            created_at=now,
            updated_at=now,
        )
        self.db.execute(
            "INSERT INTO scheduled_jobs(id, character_id, name, activity, schedule, timezone, enabled, quiet_hours,"
            " payload, last_run, next_run, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                job.id,
                job.character_id,
                job.name,
                job.activity,
                job.schedule,
                job.timezone,
                int(job.enabled),
                json_dumps(job.quiet_hours) if job.quiet_hours is not None else None,
                json_dumps(job.payload),
                None,
                None,
                job.created_at,
                job.updated_at,
            ),
        )
        if self._started:
            self._schedule(job)
        return job

    def remove_job(self, job_id: str) -> bool:
        if self._scheduler:
            try:
                self._scheduler.remove_job(job_id)
            except Exception:  # noqa: BLE001 - job may not be scheduled
                pass
        return self.db.execute("DELETE FROM scheduled_jobs WHERE id=?", (job_id,)) > 0

    def set_enabled(self, job_id: str, enabled: bool) -> bool:
        changed = self.db.execute(
            "UPDATE scheduled_jobs SET enabled=?, updated_at=? WHERE id=?",
            (int(enabled), utcnow_iso(), job_id),
        ) > 0
        job = self.get_job(job_id)
        if changed and job and self._started:
            self._schedule(job)
        return changed

    def sync_character(self, character: Any) -> int:
        """Mirror a character's daily routine into scheduled_jobs."""
        prefix = f"routine_{character.id}_"
        existing = {job.id: job for job in self.list_jobs(character_id=character.id) if job.id.startswith(prefix)}
        keep: set[str] = set()
        quiet = character.notification_preferences.quiet_hours.model_dump(mode="json")
        for routine in character.daily_routine:
            job_id = f"{prefix}{routine.id}"
            keep.add(job_id)
            schedule = routine.cron()
            payload = {"routine_id": routine.id, "prompt": routine.prompt}
            now = utcnow_iso()
            if job_id in existing:
                self.db.execute(
                    "UPDATE scheduled_jobs SET name=?, activity=?, schedule=?, timezone=?, enabled=?, quiet_hours=?,"
                    " payload=?, updated_at=? WHERE id=?",
                    (
                        routine.name,
                        routine.activity,
                        schedule,
                        routine.timezone,
                        int(routine.enabled),
                        json_dumps(quiet),
                        json_dumps(payload),
                        now,
                        job_id,
                    ),
                )
            else:
                self.db.execute(
                    "INSERT INTO scheduled_jobs(id, character_id, name, activity, schedule, timezone, enabled,"
                    " quiet_hours, payload, last_run, next_run, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        job_id,
                        character.id,
                        routine.name,
                        routine.activity,
                        schedule,
                        routine.timezone,
                        int(routine.enabled),
                        json_dumps(quiet),
                        json_dumps(payload),
                        None,
                        None,
                        now,
                        now,
                    ),
                )
        for stale in set(existing) - keep:
            self.remove_job(stale)
        if self._started:
            for job_id in keep:
                job = self.get_job(job_id)
                if job:
                    self._schedule(job)
        return len(keep)

    # -- runtime -------------------------------------------------------
    def _schedule(self, job: ScheduledJob) -> None:
        if not self._scheduler:
            return
        try:
            self._scheduler.remove_job(job.id)
        except Exception:  # noqa: BLE001
            pass
        if not job.enabled:
            self.db.execute("UPDATE scheduled_jobs SET next_run=NULL WHERE id=?", (job.id,))
            return
        trigger = CronTrigger.from_crontab(job.schedule, timezone=timezone_for(job.timezone or self.config.timezone))
        aps_job = self._scheduler.add_job(
            self._execute_job,
            trigger=trigger,
            args=[job.id],
            id=job.id,
            replace_existing=True,
            coalesce=True,
            max_instances=1,
            misfire_grace_time=120,
        )
        next_run = aps_job.next_run_time.isoformat() if aps_job.next_run_time else None
        self.db.execute("UPDATE scheduled_jobs SET next_run=? WHERE id=?", (next_run, job.id))

    async def start(self) -> None:
        if self._started:
            return
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent_tasks)
        self._scheduler = AsyncIOScheduler(timezone=self.tz)
        self._scheduler.start()
        self._started = True
        jobs = self.list_jobs()
        now = datetime.now(self.tz)
        for job in jobs:
            missed = False
            if job.next_run:
                try:
                    due = datetime.fromisoformat(job.next_run)
                    if due.tzinfo is None:
                        due = due.replace(tzinfo=self.tz)
                    delta = (now - due).total_seconds()
                    missed = job.enabled and 0 < delta <= self.config.missed_task_grace_minutes * 60
                except ValueError:
                    missed = False
            self._schedule(job)
            if missed:
                log.info("Running missed activity %s once", job.name)
                self._track(asyncio.create_task(self._execute_job(job.id)))

    def _track(self, task: asyncio.Task[Any]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _next_run_for(self, job_id: str) -> str | None:
        if not self._scheduler:
            return None
        aps_job = self._scheduler.get_job(job_id)
        if aps_job and aps_job.next_run_time:
            return aps_job.next_run_time.isoformat()
        return None

    async def _execute_job(self, job_id: str, *, force: bool = False) -> None:
        job = self.get_job(job_id)
        if not job or not job.enabled and not force:
            return
        quiet = QuietHours.model_validate(job.quiet_hours) if job.quiet_hours else self.config.default_quiet_hours
        if not force and in_quiet_hours(quiet):
            log.info("Skipping %s during quiet hours", job.name)
            self.db.execute("UPDATE scheduled_jobs SET next_run=? WHERE id=?", (self._next_run_for(job_id), job_id))
            return
        if not force and not self.usage.within_budget(job.character_id, self.config.daily_api_budget):
            log.warning("Daily API budget reached for %s; skipping %s", job.character_id, job.name)
            return
        semaphore = self._semaphore or asyncio.Semaphore(self.config.max_concurrent_tasks)
        self._semaphore = semaphore
        async with semaphore:
            try:
                if self.on_activity is not None:
                    await self.on_activity(job)
            except Exception as exc:  # noqa: BLE001
                log.exception("Scheduled activity %s failed: %s", job.name, exc)
                if self.notifier is not None:
                    await self.notifier.send(
                        "Scheduled activity failed",
                        f"{job.name} could not run.",
                        event="error",
                    )
            finally:
                self.db.execute(
                    "UPDATE scheduled_jobs SET last_run=?, next_run=?, updated_at=? WHERE id=?",
                    (utcnow_iso(), self._next_run_for(job_id), utcnow_iso(), job_id),
                )

    async def run_now(self, job_id: str, *, force: bool = True) -> None:
        await self._execute_job(job_id, force=force)

    async def stop(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
        self._started = False

    def describe(self) -> dict[str, Any]:
        jobs = self.list_jobs()
        return {
            "started": self._started,
            "timezone": str(self.tz),
            "jobs": len(jobs),
            "enabled": sum(1 for job in jobs if job.enabled),
            "max_concurrent": self.config.max_concurrent_tasks,
            "daily_api_budget": self.config.daily_api_budget,
        }
