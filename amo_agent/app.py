"""Application context: wires every subsystem together.

Both the TUI and the CLI build one ``AppContext``. Runtime data lives in the
configured data directory, never in the source tree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from amo_agent.agents.chat import ChatService
from amo_agent.agents.character import Character, CharacterManager
from amo_agent.agents.conversation import Conversation, ConversationManager
from amo_agent.agents.engine import AgentRuntime
from amo_agent.agents.task import AgentTask, TaskManager
from amo_agent.browser.fetcher import WebFetcher
from amo_agent.browser.playwright_backend import BrowserAutomation
from amo_agent.browser.search import SearchManager
from amo_agent.core.config import AppConfig, ProviderConfig, load_config, save_config
from amo_agent.core.errors import ConfigError
from amo_agent.core.events import EventBus
from amo_agent.core.logging import get_logger, setup_logging
from amo_agent.core.paths import config_path, ensure_runtime_dirs
from amo_agent.memory.store import MemoryStore
from amo_agent.notifications.notifier import NotificationManager
from amo_agent.personality.engine import PersonalityEngine
from amo_agent.plugins.manager import PluginManager
from amo_agent.providers.registry import ProviderManager
from amo_agent.scheduler.activities import build_activity_prompt
from amo_agent.scheduler.service import ScheduledJob, SchedulerService
from amo_agent.scheduler.usage import UsageTracker
from amo_agent.security.permissions import Approver, AuditLog, PermissionManager
from amo_agent.storage.db import Database
from amo_agent.tools.base import ToolContext
from amo_agent.tools.builtin import build_builtin_tools
from amo_agent.tools.registry import ToolRegistry

log = get_logger("app")


class AppContext:
    def __init__(self, config: AppConfig, *, config_file: Path) -> None:
        self.config = config
        self.config_file = config_file
        self.approver: Approver | None = None

    # -- construction --------------------------------------------------
    @classmethod
    async def create(cls, config_file: Path | None = None) -> "AppContext":
        ensure_runtime_dirs()
        setup_logging()
        config = load_config(config_file)
        context = cls(config, config_file=Path(config_file) if config_file else config_path())
        context.db = Database()
        context.db.initialize()
        context.events = EventBus()
        context.characters = CharacterManager(context.db)
        context.conversations = ConversationManager(context.db)
        context.tasks = TaskManager(context.db)
        context.memory = MemoryStore(context.db)
        context.personality = PersonalityEngine(context.db)
        context.usage = UsageTracker(context.db)
        context.notifier = NotificationManager(config.notifications)
        context.search = SearchManager(config.search, db=context.db)
        context.fetcher = WebFetcher(config.search)
        context.browser_automation = BrowserAutomation()
        context.audit = AuditLog()
        context.permissions = PermissionManager(
            config.security,
            audit=context.audit,
            approver=context._approve,
        )
        context.tools = ToolRegistry(config.security, events=context.events)
        for tool in build_builtin_tools():
            context.tools.register(tool)
        context.plugins = PluginManager(config.plugins, context.tools, db=context.db)
        context.plugins.load()
        context.scheduler = SchedulerService(
            context.db,
            config.scheduler,
            on_activity=context._handle_scheduled_activity,
            notifier=context.notifier,
            usage=context.usage,
        )
        context.tool_context = ToolContext(
            memory=context.memory,
            notifier=context.notifier,
            scheduler=context.scheduler,
            search=context.search,
            browser=context.fetcher,
            permissions=context.permissions,
            events=context.events,
            extras={"browser_automation": context.browser_automation, "app": context},
        )
        context.providers = ProviderManager(config)
        context.runtime = AgentRuntime(
            providers=context.providers,
            characters=context.characters,
            conversations=context.conversations,
            tasks=context.tasks,
            memory=context.memory,
            tools=context.tools,
            personality=context.personality,
            usage=context.usage,
            notifier=context.notifier,
            events=context.events,
            tool_context=context.tool_context,
            max_concurrent=config.scheduler.max_concurrent_tasks,
        )
        context.chat = ChatService(
            providers=context.providers,
            config=config,
            characters=context.characters,
            conversations=context.conversations,
            memory=context.memory,
            personality=context.personality,
            tools=context.tools,
            tool_context=context.tool_context,
            usage=context.usage,
            events=context.events,
        )
        context.character = context.characters.ensure_default()
        if not config.active_character or context.characters.get(config.active_character) is None:
            config.active_character = context.character.id
            save_config(config, context.config_file)
        else:
            context.character = context.characters.get(config.active_character) or context.character
        context.characters.set_active(context.character.id)
        recovered = context.tasks.recover()
        if recovered:
            log.info("Recovered %d interrupted task(s) as paused", len(recovered))
        return context

    # -- permissions ---------------------------------------------------
    async def _approve(self, permission: str, tool: str, detail: str) -> bool:
        if self.approver is None:
            return False
        return await self.approver(permission, tool, detail)

    def set_approver(self, approver: Approver | None) -> None:
        self.approver = approver

    # -- persistence ---------------------------------------------------
    def save(self) -> Path:
        return save_config(self.config, self.config_file)

    def select_character(self, identifier: str) -> Character:
        character = self.resolve_character(identifier)
        self.character = character
        self.config.active_character = character.id
        self.characters.set_active(character.id)
        self.save()
        return character

    def resolve_character(self, identifier: str | None = None) -> Character:
        if not identifier:
            if self.config.active_character:
                found = self.characters.get(self.config.active_character)
                if found:
                    return found
            active = self.characters.active()
            if active:
                return active
            return self.characters.ensure_default()
        found = self.characters.get(identifier) or self.characters.get_by_name(identifier)
        if found is None:
            raise ConfigError(f"Unknown character {identifier!r}")
        return found

    def conversation_for(self, character: Character, *, new: bool = False) -> Conversation:
        if new:
            return self.conversations.create(character.id)
        return self.conversations.get_or_create(character.id)

    def provider_config(self, name: str | None = None) -> ProviderConfig:
        return self.config.provider(name)

    @property
    def provider_ready(self) -> bool:
        return bool(self.config.active_provider and self.config.active_provider in self.config.providers)

    def require_provider(self) -> ProviderConfig:
        if not self.provider_ready:
            raise ConfigError(
                "No LLM provider configured. Run: amo-agent-gr provider add --name openai --type openai "
                "--model gpt-4o-mini --api-key env:OPENAI_API_KEY"
            )
        return self.provider_config()

    # -- scheduler -----------------------------------------------------
    async def start_scheduler(self) -> None:
        if not self.config.scheduler.enabled:
            return
        for character in self.characters.list():
            self.scheduler.sync_character(character)
        await self.scheduler.start()

    async def _handle_scheduled_activity(self, job: ScheduledJob) -> None:
        character = self.characters.get(job.character_id)
        if character is None:
            return
        memory_context = self.memory.prompt_context(character.id, job.activity, limit=5)
        prompt = build_activity_prompt(
            job.activity,
            character,
            extra=job.payload.get("prompt"),
            memory_context=memory_context,
        )
        conversation = self.conversations.get_or_create(character.id)
        task = self.tasks.create(
            character.id,
            prompt,
            conversation_id=conversation.id,
            max_iterations=6,
            token_budget=8000,
        )
        final = await self.runtime.execute(task.id)
        if final.status.value == "completed":
            await self.notifier.send(
                f"{character.name}: {job.name}",
                "A scheduled activity finished. Open amo-agent-gr to see it.",
                character=character,
                event="scheduled_conversation",
            )

    # -- shutdown ------------------------------------------------------
    async def close(self) -> None:
        try:
            await self.scheduler.stop()
        finally:
            try:
                await self.runtime.stop_all()
            finally:
                await self.providers.close()
                await self.notifier.aclose()
                await self.search.aclose()
                await self.fetcher.aclose()
                await self.browser_automation.stop()

    def describe(self) -> dict[str, Any]:
        return {
            "config": str(self.config_file),
            "database": str(self.db.path),
            "character": self.character.name if getattr(self, "character", None) else None,
            "provider": self.config.active_provider,
            "plugins": len(self.plugins.loaded),
            "scheduler": self.scheduler.describe(),
        }
