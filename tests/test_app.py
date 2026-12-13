from __future__ import annotations

from amo_agent.agents.task import TaskStatus
from amo_agent.app import AppContext


async def test_app_context_lifecycle_in_isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    context = await AppContext.create(config_file)
    try:
        assert context.db.path == tmp_path / "data" / "amo.db"
        assert context.character.name
        assert context.config_file == config_file
        assert config_file.exists()
        conversation = context.conversation_for(context.character)
        assert conversation.character_id == context.character.id
        assert context.provider_ready is False
        assert context.tools.get("calculator") is not None
        assert context.scheduler.started is False
    finally:
        await context.close()


async def test_tasks_recovered_after_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    config_file = tmp_path / "config" / "config.json"
    first = await AppContext.create(config_file)
    try:
        task = first.tasks.create(first.character.id, "Interrupted objective")
        task.status = TaskStatus.running
        first.tasks.save(task)
        task_id = task.id
    finally:
        await first.close()
    second = await AppContext.create(config_file)
    try:
        recovered = second.tasks.get(task_id)
        assert recovered is not None
        assert recovered.status == TaskStatus.paused
        assert "recovered" in (recovered.error or "")
    finally:
        await second.close()


async def test_scheduler_can_start_and_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("AMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMO_CONFIG_DIR", str(tmp_path / "config"))
    context = await AppContext.create(tmp_path / "config" / "config.json")
    try:
        await context.start_scheduler()
        assert context.scheduler.started is True
        assert len(context.scheduler.list_jobs()) >= 1  # default character routines
    finally:
        await context.close()
