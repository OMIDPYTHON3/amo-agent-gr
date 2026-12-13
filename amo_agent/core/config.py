"""Application configuration models and persistence.

The configuration is a single JSON file (0600) holding provider profiles,
model presets, security policy, notifications, scheduler settings and UI
preferences. Secrets may be stored directly or referenced from the
environment as ``env:VARIABLE_NAME`` / ``${VARIABLE_NAME}``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from amo_agent.core.errors import ConfigError
from amo_agent.core.paths import atomic_write_secure, config_path
from amo_agent.core.params import ModelParams

PERMISSIONS = (
    "local",
    "web.search",
    "web.read",
    "browser",
    "memory.read",
    "memory.write",
    "notification",
    "scheduler",
    "filesystem",
    "shell",
    "code.exec",
    "external.messaging",
)

DEFAULT_PERMISSIONS: dict[str, str] = {
    "local": "allow",
    "web.search": "allow",
    "web.read": "allow",
    "browser": "allow",
    "memory.read": "allow",
    "memory.write": "ask",
    "notification": "ask",
    "scheduler": "ask",
    "filesystem": "deny",
    "shell": "deny",
    "code.exec": "deny",
    "external.messaging": "deny",
}


def mask_secret(value: str | None) -> str:
    if not value:
        return ""
    if value.startswith(("env:", "${")):
        return value
    return value[:4] + "*" * 8 if len(value) > 4 else "*" * 8


def resolve_secret(value: str | None) -> str | None:
    """Resolve ``env:NAME`` and ``${NAME}`` references, otherwise return as-is."""
    if not value:
        return value
    if value.startswith("env:"):
        return os.environ.get(value[4:].strip())
    if value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1].strip())
    return value


class AuthConfig(BaseModel):
    type: Literal["none", "bearer", "header", "query", "basic"] = "bearer"
    header: str = "Authorization"
    prefix: str = "Bearer "
    query_param: str = "key"
    username: str | None = None


class ProviderConfig(BaseModel):
    """A named model-provider profile."""

    model_config = ConfigDict(extra="allow")

    name: str
    type: Literal[
        "openai",
        "anthropic",
        "gemini",
        "openrouter",
        "ollama",
        "openai_compatible",
        "custom",
    ] = "openai_compatible"
    enabled: bool = True
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    models: list[str] = Field(default_factory=list)
    api_path: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    timeout: float = Field(default=120.0, gt=0, le=600)
    streaming: bool = True
    tool_calling: bool = True
    model_discovery: bool = True
    verify_ssl: bool = True
    params: ModelParams = Field(default_factory=ModelParams)
    model_params: dict[str, ModelParams] = Field(default_factory=dict)
    preset: str | None = None
    supported_params: list[str] | None = None
    request_extra: dict[str, Any] = Field(default_factory=dict)
    response_mapping: dict[str, str] = Field(default_factory=dict)
    request_template: dict[str, Any] | None = None
    message_format: Literal["openai", "anthropic", "plain"] = "openai"
    models_path: str | None = None
    http_method: str = "POST"
    notes: str = ""

    def resolved_api_key(self) -> str | None:
        return resolve_secret(self.api_key)

    def public_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data["api_key"] = mask_secret(self.api_key)
        data["headers"] = {k: ("*" * 8 if _looks_secret(k) else v) for k, v in self.headers.items()}
        return data


def _looks_secret(key: str) -> bool:
    lowered = key.lower()
    return any(word in lowered for word in ("key", "token", "secret", "auth", "password", "cookie"))


class NtfyConfig(BaseModel):
    enabled: bool = False
    server_url: str = "https://ntfy.sh"
    topic: str = ""
    token: str | None = None
    priority: str = "default"
    tags: list[str] = Field(default_factory=lambda: ["robot"])


class TelegramConfig(BaseModel):
    enabled: bool = False
    bot_token: str | None = None
    chat_id: str | None = None


class QuietHours(BaseModel):
    enabled: bool = True
    start: str = "22:00"
    end: str = "08:00"
    timezone: str | None = None  # None => local timezone


class NotificationConfig(BaseModel):
    ntfy: NtfyConfig = Field(default_factory=NtfyConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    quiet_hours: QuietHours = Field(default_factory=QuietHours)
    events: list[str] = Field(
        default_factory=lambda: [
            "task_completed",
            "research",
            "scheduled_conversation",
            "error",
            "daily_summary",
            "character_activity",
        ]
    )
    include_content: bool = False


class SearchConfig(BaseModel):
    provider: str | None = None  # brave | tavily | custom
    api_key: str | None = None
    max_results: int = Field(default=5, ge=1, le=20)
    timeout: float = 20.0
    user_agent: str = "amo-agent-gr/0.1 (+https://github.com/OMIDPYTHON3/amo-agent-gr)"
    max_page_bytes: int = 2_000_000
    custom: dict[str, Any] = Field(default_factory=dict)


class SecurityConfig(BaseModel):
    permissions: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_PERMISSIONS))
    tool_allowlist: list[str] | None = None
    max_tool_seconds: float = 60.0
    max_tool_output_chars: int = 20_000
    audit_log: bool = True

    @field_validator("permissions")
    @classmethod
    def _validate_permissions(cls, value: dict[str, str]) -> dict[str, str]:
        for key, decision in value.items():
            if key not in PERMISSIONS:
                raise ValueError(f"unknown permission {key!r}")
            if decision not in {"allow", "ask", "deny"}:
                raise ValueError(f"permission {key!r} must be allow/ask/deny")
        return value

    def decision(self, permission: str) -> str:
        return self.permissions.get(permission, "deny")


class SchedulerConfig(BaseModel):
    enabled: bool = True
    timezone: str | None = None  # None => system local timezone
    max_concurrent_tasks: int = Field(default=2, ge=1, le=8)
    daily_api_budget: int = Field(default=200_000, ge=0)
    missed_task_grace_minutes: int = Field(default=180, ge=0)
    default_quiet_hours: QuietHours = Field(default_factory=QuietHours)


class PluginConfig(BaseModel):
    enabled: bool = True
    paths: list[str] = Field(default_factory=list)
    disabled: list[str] = Field(default_factory=list)
    settings: dict[str, dict[str, Any]] = Field(default_factory=dict)


class UIConfig(BaseModel):
    theme: str = "opencode-dark"
    stream: bool = True
    show_token_usage: bool = True
    history_limit: int = 40


class AppConfig(BaseModel):
    """Root configuration object."""

    model_config = ConfigDict(extra="allow")

    version: int = 1
    active_character: str | None = None
    active_provider: str | None = None
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    presets: dict[str, ModelParams] = Field(default_factory=dict)
    search: SearchConfig = Field(default_factory=SearchConfig)
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    plugins: PluginConfig = Field(default_factory=PluginConfig)
    ui: UIConfig = Field(default_factory=UIConfig)

    def provider(self, name: str | None = None) -> ProviderConfig:
        key = name or self.active_provider
        if not key:
            raise ConfigError("No provider selected. Add one with: amo-agent-gr provider add ...")
        if key not in self.providers:
            raise ConfigError(f"Unknown provider {key!r}")
        provider = self.providers[key]
        if not provider.enabled:
            raise ConfigError(f"Provider {key!r} is disabled")
        return provider

    def effective_params(
        self,
        provider_name: str | None = None,
        *,
        model: str | None = None,
        preset: str | None = None,
        character_params: ModelParams | None = None,
    ) -> ModelParams:
        provider = self.provider(provider_name)
        params = ModelParams()
        chosen_preset = preset if preset is not None else provider.preset
        if chosen_preset and chosen_preset in self.presets:
            params = params.merged(self.presets[chosen_preset])
        params = params.merged(provider.params)
        target_model = model or provider.model
        if target_model and target_model in provider.model_params:
            params = params.merged(provider.model_params[target_model])
        if character_params is not None:
            params = params.merged(character_params)
        return params

    def public_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        for name, provider in self.providers.items():
            data["providers"][name] = provider.public_dict()
        ntfy = data.get("notifications", {}).get("ntfy", {})
        if ntfy.get("token"):
            ntfy["token"] = mask_secret(ntfy["token"])
        telegram = data.get("notifications", {}).get("telegram", {})
        if telegram.get("bot_token"):
            telegram["bot_token"] = mask_secret(telegram["bot_token"])
        if data.get("search", {}).get("api_key"):
            data["search"]["api_key"] = mask_secret(data["search"]["api_key"])
        return data


def load_dotenv(path: Path | None = None) -> None:
    """Load simple KEY=VALUE lines without overriding real environment variables."""
    candidate = path or Path.cwd() / ".env"
    if not candidate.exists():
        return
    try:
        lines = candidate.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: Path | None = None, *, load_env: bool = True) -> AppConfig:
    if load_env:
        load_dotenv()
    target = Path(path) if path else config_path()
    if not target.exists():
        return AppConfig()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read configuration {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration {target} must contain a JSON object")
    raw.setdefault("version", 1)
    return AppConfig.model_validate(raw)


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    target = Path(path) if path else config_path()
    payload = config.model_dump(mode="json", exclude_none=False)
    atomic_write_secure(target, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return target
