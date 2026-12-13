"""Anthropic Messages API provider."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from amo_agent.core.errors import ProviderError
from amo_agent.providers.base import (
    BaseProvider,
    CompletionRequest,
    CompletionResult,
    ConnectionTest,
    ProviderCapabilities,
    StreamChunk,
    ToolCall,
    Usage,
    normalize_content,
)

ANTHROPIC_PARAMS = {"temperature", "top_p", "top_k", "max_tokens", "stop"}


class AnthropicProvider(BaseProvider):
    type_name = "anthropic"
    default_base_url = "https://api.anthropic.com"
    default_api_path = "/v1/messages"
    default_capabilities = ProviderCapabilities(
        supported_params=ANTHROPIC_PARAMS, streaming=True, tool_calling=True, model_listing=True
    )

    def auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        key = self.api_key()
        auth = self.config.auth
        if key:
            if auth.type == "header" and auth.header not in ("Authorization", ""):
                headers[auth.header] = key
            else:
                headers["x-api-key"] = key
        headers.update(self.config.headers)
        return headers

    def _encode_messages(self, request: CompletionRequest) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []
        for message in request.messages:
            if message.role == "system":
                if message.content:
                    system_parts.append(message.content)
                continue
            if message.role == "tool":
                block = {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": message.tool_call_id or "unknown",
                            "content": message.content or "",
                        }
                    ],
                }
                messages.append(block)
                continue
            if message.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                for call in message.tool_calls:
                    blocks.append(
                        {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                messages.append({"role": "assistant", "content": blocks})
                continue
            messages.append({"role": "user", "content": message.content or ""})

        # Anthropic requires alternating roles; merge consecutive user messages.
        merged: list[dict[str, Any]] = []
        for message in messages:
            if merged and merged[-1]["role"] == message["role"] == "user":
                previous = merged[-1]["content"]
                current = message["content"]
                if isinstance(previous, str) and isinstance(current, str):
                    merged[-1]["content"] = f"{previous}\n\n{current}"
                    continue
                prev_blocks = previous if isinstance(previous, list) else [{"type": "text", "text": previous}]
                curr_blocks = current if isinstance(current, list) else [{"type": "text", "text": current}]
                merged[-1]["content"] = prev_blocks + curr_blocks
            else:
                merged.append(message)
        return ("\n\n".join(system_parts) if system_parts else None), merged

    def build_payload(self, request: CompletionRequest, *, stream: bool) -> tuple[dict[str, Any], list[str]]:
        params, warnings = self.prepare_params(request.params)
        system, messages = self._encode_messages(request)
        payload: dict[str, Any] = {
            "model": self.model(request.model),
            "max_tokens": params.pop("max_tokens", 1024),
            "messages": messages,
            **params,
        }
        if params.get("stop"):
            payload["stop_sequences"] = payload.pop("stop")
        if system:
            payload["system"] = system
        if request.tools and self.capabilities.tool_calling:
            payload["tools"] = [tool.anthropic() for tool in request.tools]
        if stream:
            payload["stream"] = True
        if self.config.request_extra:
            payload.update(self.config.request_extra)
        if request.extra:
            payload.update(request.extra)
        return payload, warnings

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        payload, warnings = self.build_payload(request, stream=False)
        response = await self._request("POST", self.endpoint(), headers=self.auth_headers(), json=payload)
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid JSON response", provider=self.name) from exc
        if data.get("error"):
            error = data["error"]
            raise ProviderError(
                f"{self.name}: {error.get('message') if isinstance(error, dict) else error}",
                provider=self.name,
            )
        blocks = data.get("content") or []
        text = "".join(
            block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text"
        )
        calls = [
            ToolCall(
                id=block.get("id") or f"call_{index}",
                name=block.get("name") or "unknown",
                arguments=block.get("input") or {},
            )
            for index, block in enumerate(blocks)
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        usage_data = data.get("usage") or {}
        prompt = int(usage_data.get("input_tokens") or 0)
        completion = int(usage_data.get("output_tokens") or 0)
        return CompletionResult(
            content=text,
            tool_calls=calls,
            usage=Usage(prompt, completion, prompt + completion),
            finish_reason=data.get("stop_reason"),
            raw=data,
            warnings=warnings,
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        payload, _warnings = self.build_payload(request, stream=True)
        tool_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        prompt_tokens = 0
        output_tokens = 0
        async with self.http().stream(
            "POST", self.endpoint(), headers=self.auth_headers(), json=payload
        ) as response:
            if response.status_code >= 400:
                await response.aread()
                self._raise_for_status(response)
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
                kind = event.get("type")
                if kind == "error":
                    error = event.get("error") or {}
                    raise ProviderError(
                        f"{self.name}: {error.get('message', 'stream error')}", provider=self.name
                    )
                if kind == "message_start":
                    usage = (event.get("message") or {}).get("usage") or {}
                    prompt_tokens = int(usage.get("input_tokens") or 0)
                elif kind == "content_block_start":
                    block = event.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        tool_acc[int(event.get("index", 0))] = {
                            "id": block.get("id") or "",
                            "name": block.get("name") or "",
                            "json": "",
                        }
                elif kind == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield StreamChunk(delta=delta["text"])
                    elif delta.get("type") == "input_json_delta":
                        index = int(event.get("index", 0))
                        entry = tool_acc.setdefault(index, {"id": "", "name": "", "json": ""})
                        entry["json"] += delta.get("partial_json") or ""
                elif kind == "message_delta":
                    delta = event.get("delta") or {}
                    finish_reason = delta.get("stop_reason") or finish_reason
                    usage = event.get("usage") or {}
                    output_tokens = int(usage.get("output_tokens") or output_tokens)
                elif kind == "message_stop":
                    break
        calls = []
        for entry in tool_acc.values():
            try:
                args = json.loads(entry["json"]) if entry["json"] else {}
            except ValueError:
                args = {"_raw": entry["json"]}
            if entry["name"]:
                calls.append(ToolCall(id=entry["id"] or "call_0", name=entry["name"], arguments=args))
        usage = Usage(prompt_tokens, output_tokens, prompt_tokens + output_tokens)
        yield StreamChunk(tool_calls=calls, usage=usage, finish_reason=finish_reason, done=True)

    async def list_models(self) -> list[str]:
        path = self.config.models_path or "/v1/models"
        response = await self._request("GET", self.endpoint(path), headers=self.auth_headers())
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid model list", provider=self.name) from exc
        items = data.get("data") if isinstance(data, dict) else data
        return sorted(
            str(item.get("id"))
            for item in items or []
            if isinstance(item, dict) and item.get("id")
        )

    async def test_connection(self) -> ConnectionTest:
        try:
            models = await self.list_models()
            return ConnectionTest(True, f"Connected to {self.name} ({len(models)} models)", models)
        except ProviderError as exc:
            return ConnectionTest(False, str(exc))
