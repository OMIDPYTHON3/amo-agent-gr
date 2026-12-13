"""Provider registry and runtime switching."""

from __future__ import annotations

from typing import Any

from amo_agent.core.config import AppConfig, ProviderConfig
from amo_agent.core.errors import ConfigError
from amo_agent.providers.anthropic import AnthropicProvider
from amo_agent.providers.base import BaseProvider, ConnectionTest
from amo_agent.providers.custom import CustomHTTPProvider
from amo_agent.providers.gemini import GeminiProvider
from amo_agent.providers.openai_compat import (
    GenericOpenAIProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenRouterProvider,
)

PROVIDER_CLASSES: dict[str, type[BaseProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
    "openrouter": OpenRouterProvider,
    "ollama": OllamaProvider,
    "openai_compatible": GenericOpenAIProvider,
    "custom": CustomHTTPProvider,
}

PROVIDER_TYPES = tuple(PROVIDER_CLASSES)


def register_provider(type_name: str, provider_class: type[BaseProvider]) -> None:
    PROVIDER_CLASSES[type_name] = provider_class


def create_provider(config: ProviderConfig, **kwargs: Any) -> BaseProvider:
    provider_class = PROVIDER_CLASSES.get(config.type)
    if provider_class is None:
        raise ConfigError(f"Unknown provider type {config.type!r}. Available: {', '.join(PROVIDER_TYPES)}")
    return provider_class(config, **kwargs)


class ProviderManager:
    """Creates and caches provider instances for the running process."""

    def __init__(self, config: AppConfig, **kwargs: Any) -> None:
        self.config = config
        self._kwargs = kwargs
        self._instances: dict[str, BaseProvider] = {}

    def names(self) -> list[str]:
        return list(self.config.providers)

    def get(self, name: str | None = None) -> BaseProvider:
        provider_config = self.config.provider(name)
        key = provider_config.name
        if key not in self._instances:
            self._instances[key] = create_provider(provider_config, **self._kwargs)
        return self._instances[key]

    def active_name(self) -> str | None:
        return self.config.active_provider

    def switch(self, name: str) -> None:
        if name not in self.config.providers:
            raise ConfigError(f"Unknown provider {name!r}")
        self.config.active_provider = name
        self.config.providers[name].enabled = True

    def add(self, provider: ProviderConfig, *, activate: bool = False) -> None:
        self.config.providers[provider.name] = provider
        if activate or not self.config.active_provider:
            self.config.active_provider = provider.name

    def remove(self, name: str) -> None:
        self.config.providers.pop(name, None)
        self._instances.pop(name, None)
        if self.config.active_provider == name:
            self.config.active_provider = next(iter(self.config.providers), None)

    async def invalidate(self, name: str | None = None) -> None:
        """Drop cached instances so edited configuration takes effect."""
        if name is None:
            await self.close()
            return
        provider = self._instances.pop(name, None)
        if provider is not None:
            await provider.aclose()

    async def test(self, name: str | None = None) -> ConnectionTest:
        provider = self.get(name)
        return await provider.test_connection()

    async def list_models(self, name: str | None = None) -> list[str]:
        provider = self.get(name)
        return await provider.list_models()

    async def close(self) -> None:
        for provider in self._instances.values():
            await provider.aclose()
        self._instances.clear()
