"""Fully configurable generic HTTP provider.

This is the escape hatch for APIs that do not follow OpenAI/Anthropic/Gemini
shapes. Request bodies are built from an optional JSON template using the
placeholders ``{{messages}}``, ``{{model}}``, ``{{params}}``, ``{{tools}}`` and
``{{stream}}``. Response fields are read with dotted paths.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from amo_agent.core.errors import ProviderError
from amo_agent.core.utils import deep_get, deep_merge
from amo_agent.providers.base import (
    BaseProvider,
    ChatMessage,
    CompletionRequest,
    CompletionResult,
    ConnectionTest,
    ProviderCapabilities,
    StreamChunk,
    ToolCall,
    Usage,
    estimate_usage,
    normalize_content,
    parse_openai_tool_calls,
)

DEFAULT_MAPPING = {
    "content": "choices.0.message.content",
    "tool_calls": "choices.0.message.tool_calls",
    "prompt_tokens": "usage.prompt_tokens",
    "completion_tokens": "usage.completion_tokens",
    "total_tokens": "usage.total_tokens",
    "models": "data",
}


class CustomHTTPProvider(BaseProvider):
    type_name = "custom"
    default_base_url = "http://127.0.0.1:8000"
    default_api_path = ""
    default_capabilities = ProviderCapabilities(
        supported_params=None, streaming=True, tool_calling=True, model_listing=True
    )

    @property
    def mapping(self) -> dict[str, str]:
        return {**DEFAULT_MAPPING, **self.config.response_mapping}

    def _encode_messages(self, messages: list[ChatMessage]) -> Any:
        if self.config.message_format == "plain":
            return [{"role": message.role, "content": message.content or ""} for message in messages]
        if self.config.message_format == "anthropic":
            encoded = []
            for message in messages:
                data: dict[str, Any] = {"role": message.role, "content": message.content or ""}
                if message.tool_calls:
                    data["tool_calls"] = [call.__dict__ for call in message.tool_calls]
                if message.tool_call_id:
                    data["tool_call_id"] = message.tool_call_id
                encoded.append(data)
            return encoded
        return [message.to_openai() for message in messages]

    def _render(self, node: Any, values: dict[str, Any], used_params: list[bool]) -> Any:
        if isinstance(node, str):
            if node == "{{params}}":
                used_params[0] = True
                return values["params"]
            if node.startswith("{{") and node.endswith("}}") and node[2:-2] in values:
                return values[node[2:-2]]
            rendered = node
            for key in ("model", "stream"):
                rendered = rendered.replace("{{" + key + "}}", str(values[key]))
            return rendered
        if isinstance(node, dict):
            return {key: self._render(value, values, used_params) for key, value in node.items()}
        if isinstance(node, list):
            return [self._render(item, values, used_params) for item in node]
        return node

    def build_payload(self, request: CompletionRequest, *, stream: bool) -> tuple[dict[str, Any], list[str]]:
        params, warnings = self.prepare_params(request.params)
        values = {
            "messages": self._encode_messages(request.messages),
            "model": self.model(request.model),
            "params": params,
            "tools": [tool.openai() for tool in request.tools] if self.capabilities.tool_calling else [],
            "stream": stream,
        }
        used_params = [False]
        if self.config.request_template:
            body = self._render(self.config.request_template, values, used_params)
            if not isinstance(body, dict):
                raise ProviderError(f"{self.name}: request_template must render to an object", provider=self.name)
        else:
            body = {
                "model": values["model"],
                "messages": values["messages"],
                "stream": stream,
            }
            used_params[0] = False
        if not used_params[0]:
            body = {**params, **body}
        body = deep_merge(body, self.config.request_extra)
        body = deep_merge(body, request.extra)
        return body, warnings

    def _parse_response(self, data: Any, warnings: list[str]) -> CompletionResult:
        if not isinstance(data, dict):
            return CompletionResult(content=str(data), warnings=warnings)
        if data.get("error"):
            error = data["error"]
            message = error.get("message") if isinstance(error, dict) else str(error)
            raise ProviderError(f"{self.name}: {message}", provider=self.name)
        mapping = self.mapping
        content = normalize_content(deep_get(data, mapping["content"], ""))
        raw_calls = deep_get(data, mapping.get("tool_calls")) if mapping.get("tool_calls") else None
        calls: list[ToolCall] = []
        if isinstance(raw_calls, list):
            calls = parse_openai_tool_calls(raw_calls)
        prompt = int(deep_get(data, mapping.get("prompt_tokens"), 0) or 0)
        completion = int(deep_get(data, mapping.get("completion_tokens"), 0) or 0)
        total = int(deep_get(data, mapping.get("total_tokens"), prompt + completion) or prompt + completion)
        return CompletionResult(
            content=content,
            tool_calls=calls,
            usage=Usage(prompt, completion, total),
            raw=data if isinstance(data, dict) else {"data": data},
            warnings=warnings,
        )

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        payload, warnings = self.build_payload(request, stream=False)
        method = self.config.http_method.upper()
        response = await self._request(
            method,
            self.endpoint(),
            headers=self.auth_headers(),
            params=self.query_auth(),
            json=payload,
        )
        try:
            data = response.json()
        except ValueError:
            return CompletionResult(
                content=response.text,
                usage=estimate_usage(request.messages, response.text),
                warnings=warnings,
            )
        result = self._parse_response(data, warnings)
        if result.usage.total_tokens == 0:
            tool_text = "".join(json.dumps(call.arguments, ensure_ascii=False) for call in result.tool_calls)
            result.usage = estimate_usage(request.messages, result.content + tool_text)
        return result

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        payload, _warnings = self.build_payload(request, stream=True)
        method = self.config.http_method.upper()
        mapping = self.mapping
        usage: Usage | None = None
        calls: list[ToolCall] = []
        stream_text: list[str] = []
        async with self.http().stream(
            method,
            self.endpoint(),
            headers=self.auth_headers(),
            params=self.query_auth(),
            json=payload,
        ) as response:
            if response.status_code >= 400:
                await response.aread()
                self._raise_for_status(response)
            content_type = response.headers.get("content-type", "")
            if "text/event-stream" in content_type:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        continue
                    delta = deep_get(event, mapping.get("stream_content") or mapping["content"], "")
                    if delta is None:
                        delta = deep_get(event, mapping["content"], "")
                    text = normalize_content(delta)
                    prompt = int(deep_get(event, mapping.get("prompt_tokens"), 0) or 0)
                    completion = int(deep_get(event, mapping.get("completion_tokens"), 0) or 0)
                    if prompt or completion:
                        usage = Usage(prompt, completion, prompt + completion)
                    raw_calls = deep_get(event, mapping.get("tool_calls")) if mapping.get("tool_calls") else None
                    if isinstance(raw_calls, list):
                        calls = parse_openai_tool_calls(raw_calls)
                    if text:
                        stream_text.append(text)
                        yield StreamChunk(delta=text)
            else:
                body = await response.aread()
                try:
                    data = json.loads(body)
                except ValueError:
                    data = body.decode("utf-8", errors="replace")
                result = self._parse_response(data, [])
                if result.usage.total_tokens == 0:
                    result.usage = estimate_usage(request.messages, result.content)
                if result.content:
                    yield StreamChunk(delta=result.content)
                calls = result.tool_calls
                usage = result.usage
        if usage is None or usage.total_tokens == 0:
            tool_text = "".join(json.dumps(call.arguments, ensure_ascii=False) for call in calls)
            usage = estimate_usage(request.messages, "".join(stream_text) + tool_text)
        yield StreamChunk(tool_calls=calls, usage=usage, done=True)

    async def list_models(self) -> list[str]:
        if not self.config.models_path:
            raise ProviderError(
                f"{self.name}: model discovery needs models_path in the provider configuration",
                provider=self.name,
            )
        response = await self._request(
            "GET", self.endpoint(self.config.models_path), headers=self.auth_headers(), params=self.query_auth()
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid model list", provider=self.name) from exc
        items = deep_get(data, self.mapping["models"], data)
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
        if self.config.models_path:
            return await super().test_connection()
        try:
            response = await self.http().get(
                self.base_url(), headers=self.auth_headers(), params=self.query_auth(), timeout=10
            )
            return ConnectionTest(
                True,
                f"Reached {self.name} (HTTP {response.status_code}); set models_path for model discovery",
            )
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            return ConnectionTest(False, f"{self.name}: {exc}")
