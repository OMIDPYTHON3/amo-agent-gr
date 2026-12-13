"""OpenAI-style chat completions provider.

Covers OpenAI itself, OpenRouter, Ollama's OpenAI-compatible endpoint and any
generic OpenAI-compatible server.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from amo_agent.core.errors import ProviderError
from amo_agent.core.utils import deep_merge
from amo_agent.providers.base import (
    BaseProvider,
    CompletionRequest,
    CompletionResult,
    ConnectionTest,
    ProviderCapabilities,
    StreamChunk,
    Usage,
    estimate_usage,
    normalize_content,
    parse_openai_tool_calls,
    parse_tool_arguments,
)

OPENAI_PARAMS = {
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "stop",
    "reasoning_effort",
    "response_format",
}

OLLAMA_PARAMS = {
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "seed",
    "stop",
    "min_p",
    "typical_p",
}


class OpenAICompatibleProvider(BaseProvider):
    type_name = "openai_compatible"
    default_base_url = "http://127.0.0.1:8080/v1"
    default_api_path = "/chat/completions"
    default_capabilities = ProviderCapabilities(
        supported_params=None, streaming=True, tool_calling=True, model_listing=True
    )

    def build_payload(self, request: CompletionRequest, *, stream: bool) -> tuple[dict[str, Any], list[str]]:
        params, warnings = self.prepare_params(request.params)
        payload: dict[str, Any] = {
            "model": self.model(request.model),
            "messages": [message.to_openai() for message in request.messages],
            **params,
        }
        if request.tools and self.capabilities.tool_calling:
            payload["tools"] = [tool.openai() for tool in request.tools]
            payload.setdefault("tool_choice", "auto")
        if stream:
            payload["stream"] = True
        if self.config.request_extra:
            payload = deep_merge(payload, self.config.request_extra)
        if request.extra:
            payload = deep_merge(payload, request.extra)
        return payload, warnings

    def _parse_response(self, data: dict[str, Any], warnings: list[str]) -> CompletionResult:
        if "error" in data and not data.get("choices"):
            error = data.get("error")
            message = error.get("message") if isinstance(error, dict) else str(error)
            raise ProviderError(f"{self.name}: {message}", provider=self.name)
        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        content = normalize_content(message.get("content"))
        calls = parse_openai_tool_calls(message.get("tool_calls"))
        thinking = normalize_content(message.get("reasoning_content") or message.get("reasoning"))
        usage = Usage.from_openai(data.get("usage"))
        if usage.total_tokens == 0:
            tool_text = "".join(json.dumps(call.arguments, ensure_ascii=False) for call in calls)
            usage = estimate_usage(request.messages, content + tool_text)
        return CompletionResult(
            content=content,
            tool_calls=calls,
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            thinking=thinking,
            raw=data,
            warnings=warnings,
        )

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        payload, warnings = self.build_payload(request, stream=False)
        response = await self._request(
            "POST",
            self.endpoint(),
            headers=self.auth_headers(),
            params=self.query_auth(),
            json=payload,
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid JSON response", provider=self.name) from exc
        return self._parse_response(data, warnings)

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        payload, _warnings = self.build_payload(request, stream=True)
        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage: Usage | None = None
        text_parts: list[str] = []
        thinking_parts: list[str] = []

        async with self.http().stream(
            "POST",
            self.endpoint(),
            headers=self.auth_headers(),
            params=self.query_auth(),
            json=payload,
        ) as response:
            if response.status_code >= 400:
                await response.aread()
                self._raise_for_status(response)
            async for line in response.aiter_lines():
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                except ValueError:
                    continue
                if chunk.get("error"):
                    error = chunk["error"]
                    message = error.get("message") if isinstance(error, dict) else str(error)
                    raise ProviderError(f"{self.name}: {message}", provider=self.name)
                if chunk.get("usage"):
                    usage = Usage.from_openai(chunk["usage"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                if not delta and choice.get("message"):
                    delta = choice["message"]
                text = normalize_content(delta.get("content"))
                for key in ("reasoning_content", "reasoning"):
                    reasoning = delta.get(key)
                    if reasoning:
                        thinking_parts.append(normalize_content(reasoning))
                for fragment in delta.get("tool_calls") or []:
                    index = int(fragment.get("index", 0))
                    entry = tool_acc.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    if fragment.get("id"):
                        entry["id"] = fragment["id"]
                    function = fragment.get("function") or {}
                    if function.get("name"):
                        entry["name"] += function["name"]
                    if function.get("arguments"):
                        entry["arguments"] += function["arguments"]
                if text:
                    text_parts.append(text)
                    yield StreamChunk(delta=text, finish_reason=finish_reason)

        from amo_agent.providers.base import ToolCall

        calls = [
            ToolCall(
                id=entry["id"] or f"call_{index}",
                name=entry["name"] or "unknown",
                arguments=parse_tool_arguments(entry["arguments"]),
                raw_arguments=entry["arguments"],
            )
            for index, entry in sorted(tool_acc.items())
            if entry["name"]
        ]
        if usage is None or usage.total_tokens == 0:
            usage = estimate_usage(
                request.messages,
                "".join(text_parts) + "".join(entry["arguments"] for entry in tool_acc.values()),
            )
        thinking = "".join(thinking_parts)
        yield StreamChunk(
            tool_calls=calls, usage=usage, finish_reason=finish_reason, thinking=thinking, done=True
        )

    async def list_models(self) -> list[str]:
        path = self.config.models_path or "/models"
        response = await self._request(
            "GET", self.endpoint(path), headers=self.auth_headers(), params=self.query_auth()
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid model list response", provider=self.name) from exc
        items = data.get("data") if isinstance(data, dict) else data
        if items is None and isinstance(data, dict):
            items = data.get("models")
        models: list[str] = []
        for item in items or []:
            if isinstance(item, str):
                models.append(item)
            elif isinstance(item, dict):
                value = item.get("id") or item.get("name") or item.get("model")
                if value:
                    models.append(str(value))
        return sorted(set(models))

    async def test_connection(self) -> ConnectionTest:
        if self.capabilities.model_listing:
            return await super().test_connection()
        try:
            response = await self.http().get(self.base_url(), headers=self.auth_headers(), timeout=10)
            return ConnectionTest(
                True,
                f"Reached {self.name} (HTTP {response.status_code}); model discovery is disabled",
            )
        except Exception as exc:  # noqa: BLE001 - reported to the user, not raised
            return ConnectionTest(False, f"{self.name}: {exc}")


class OpenAIProvider(OpenAICompatibleProvider):
    type_name = "openai"
    default_base_url = "https://api.openai.com/v1"
    default_capabilities = ProviderCapabilities(
        supported_params=OPENAI_PARAMS, streaming=True, tool_calling=True, model_listing=True
    )


class OpenRouterProvider(OpenAICompatibleProvider):
    type_name = "openrouter"
    default_base_url = "https://openrouter.ai/api/v1"
    default_capabilities = ProviderCapabilities(
        supported_params=None, streaming=True, tool_calling=True, model_listing=True
    )


class OllamaProvider(OpenAICompatibleProvider):
    type_name = "ollama"
    default_base_url = "http://127.0.0.1:11434/v1"
    default_capabilities = ProviderCapabilities(
        supported_params=OLLAMA_PARAMS, streaming=True, tool_calling=True, model_listing=True
    )


class GenericOpenAIProvider(OpenAICompatibleProvider):
    type_name = "openai_compatible"
