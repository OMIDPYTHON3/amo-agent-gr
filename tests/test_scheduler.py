from __future__ import annotations

from amo_agent.agents.character import RoutineEntry
from amo_agent.core.config import SchedulerConfig
from amo_agent.scheduler.activities import build_activity_prompt
from amo_agent.scheduler.service import SchedulerService
from amo_agent.scheduler.usage import UsageTracker


async def test_routine_sync_and_cron(db, character):
    calls = []

    async def on_activity(job):
        calls.append(job)

    service = SchedulerService(db, SchedulerConfig(enabled=True), on_activity=on_activity)
    character.daily_routine = [
        RoutineEntry(name="Morning", activity="morning_greeting", time="08:30"),
        RoutineEntry(name="Study", activity="research_interest", time="15:00", days_of_week=["mon", "fri"]),
    ]
    count = service.sync_character(character)
    assert count == 2
    jobs = service.list_jobs(character_id=character.id)
    assert len(jobs) == 2
    schedules = {job.name: job.schedule for job in jobs}
    assert schedules["Morning"] == "30 8 * * *"
    assert schedules["Study"] == "0 15 * * mon,fri"
    # Removing a routine removes the job.
    character.daily_routine = character.daily_routine[:1]
    service.sync_character(character)
    assert len(service.list_jobs(character_id=character.id)) == 1


async def test_quiet_hours_skip_and_force(db, character):
    calls = []

    async def on_activity(job):
        calls.append(job)

    service = SchedulerService(db, SchedulerConfig(enabled=True), on_activity=on_activity)
    job = service.add_job(
        character.id,
        "Quiet job",
        "check_in",
        "0 9 * * *",
        quiet_hours={"enabled": True, "start": "00:00", "end": "23:59"},
    )
    await service.run_now(job.id, force=False)
    assert calls == []
    await service.run_now(job.id, force=True)
    assert len(calls) == 1


async def test_daily_budget_blocks_activity(db, character):
    calls = []

    async def on_activity(job):
        calls.append(job)

    usage = UsageTracker(db)
    service = SchedulerService(db, SchedulerConfig(enabled=True, daily_api_budget=100), on_activity=on_activity, usage=usage)
    job = service.add_job(
        character.id,
        "Budget job",
        "check_in",
        "0 9 * * *",
        quiet_hours={"enabled": False},
    )
    usage.record(character.id, "agent", tokens=500)
    await service.run_now(job.id, force=False)
    assert calls == []
    await service.run_now(job.id, force=True)
    assert len(calls) == 1


async def test_scheduler_start_stop_persists_next_run(db, character):
    service = SchedulerService(db, SchedulerConfig(enabled=True, timezone="UTC"))
    job = service.add_job(character.id, "Every minute", "check_in", "* * * * *")
    await service.start()
    try:
        refreshed = service.get_job(job.id)
        assert refreshed.next_run is not None
        assert service.describe()["started"] is True
    finally:
        await service.stop()
    assert service.describe()["started"] is False


def test_activity_prompt_mentions_character(character):
    prompt = build_activity_prompt("research_interest", character, memory_context="memory here")
    assert character.name in prompt
    assert "astronomy" in prompt
    assert "memory here" in prompt
    custom = build_activity_prompt("custom", character, extra="Write a tiny poem")
    assert "Write a tiny poem" in custom
