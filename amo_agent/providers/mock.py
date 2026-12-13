"""Deterministic in-process provider used by the test suite.

No network, no API keys. Responses can be scripted as strings, CompletionResult
objects, exceptions, or callables receiving the request.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Callable

from amo_agent.core.config import ProviderConfig
from amo_agent.providers.base import (
    BaseProvider,
    CompletionRequest,
    CompletionResult,
    ProviderCapabilities,
    StreamChunk,
    Usage,
)

Scripted = str | CompletionResult | Exception | Callable[[CompletionRequest], Any]


def mock_config(name: str = "mock", model: str = "mock-1") -> ProviderConfig:
    return ProviderConfig(name=name, type="openai_compatible", model=model, base_url="http://mock.local/v1")


class MockProvider(BaseProvider):
    type_name = "mock"
    default_base_url = "http://mock.local/v1"
    default_capabilities = ProviderCapabilities(
        supported_params=None, streaming=True, tool_calling=True, model_listing=True
    )

    def __init__(
        self,
        config: ProviderConfig | None = None,
        responses: list[Scripted] | None = None,
        *,
        default_response: Scripted = "Hello from the mock provider.",
    ) -> None:
        super().__init__(config or mock_config())
        self.responses = list(responses or [])
        self.default_response = default_response
        self.requests: list[CompletionRequest] = []

    def _next(self, request: CompletionRequest) -> CompletionResult:
        item = self.responses.pop(0) if self.responses else self.default_response
        if callable(item) and not isinstance(item, Exception):
            item = item(request)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return CompletionResult(content=item, usage=Usage(10, 5, 15))
        return item

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        self.requests.append(request)
        return self._next(request)

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        result = self._next(request)
        words = result.content.split(" ")
        for index, word in enumerate(words):
            suffix = " " if index < len(words) - 1 else ""
            yield StreamChunk(delta=word + suffix)
        yield StreamChunk(
            tool_calls=result.tool_calls,
            usage=result.usage,
            finish_reason=result.finish_reason,
            done=True,
        )

    async def list_models(self) -> list[str]:
        return ["mock-1", "mock-tools"]
