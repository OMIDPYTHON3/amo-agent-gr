"""Google Gemini (generateContent) provider."""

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

GEMINI_PARAMS = {
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "response_format",
}


class GeminiProvider(BaseProvider):
    type_name = "gemini"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"
    default_api_path = ""
    default_capabilities = ProviderCapabilities(
        supported_params=GEMINI_PARAMS, streaming=True, tool_calling=True, model_listing=True
    )

    def auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        key = self.api_key()
        if key and self.config.auth.type == "header":
            headers[self.config.auth.header] = key
        headers.update(self.config.headers)
        return headers

    def query_auth(self) -> dict[str, str]:
        key = self.api_key()
        if not key or self.config.auth.type in ("none", "header"):
            return {}
        return {"key": key}

    def _url(self, model: str, stream: bool) -> str:
        clean = model.removeprefix("models/")
        action = "streamGenerateContent" if stream else "generateContent"
        path = self.config.api_path
        if path:
            path = path.format(model=clean, action=action) if "{" in path else path
        else:
            path = f"/models/{clean}:{action}"
        return f"{self.base_url()}{path}"

    def _encode_contents(self, request: CompletionRequest) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in request.messages:
            if message.role == "system":
                if message.content:
                    system_parts.append(message.content)
                continue
            role = "model" if message.role == "assistant" else "user"
            parts: list[dict[str, Any]] = []
            if message.role == "tool":
                parts.append(
                    {
                        "functionResponse": {
                            "name": message.name or "tool",
                            "response": {"result": message.content or ""},
                        }
                    }
                )
            else:
                if message.content:
                    parts.append({"text": message.content})
                for call in message.tool_calls:
                    parts.append({"functionCall": {"name": call.name, "args": call.arguments}})
            if not parts:
                continue
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        system = {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
        return system, contents

    def build_payload(self, request: CompletionRequest) -> tuple[dict[str, Any], list[str]]:
        params, warnings = self.prepare_params(request.params)
        system, contents = self._encode_contents(request)
        generation: dict[str, Any] = {}
        mapping = {
            "temperature": "temperature",
            "top_p": "topP",
            "top_k": "topK",
            "max_tokens": "maxOutputTokens",
            "max_completion_tokens": "maxOutputTokens",
            "stop": "stopSequences",
            "seed": "seed",
            "frequency_penalty": "frequencyPenalty",
            "presence_penalty": "presencePenalty",
        }
        for key, target in mapping.items():
            if key in params:
                generation[target] = params[key]
        response_format = params.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") in ("json_object", "json_schema"):
            generation["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {"contents": contents}
        if generation:
            payload["generationConfig"] = generation
        if system:
            payload["systemInstruction"] = system
        if request.tools and self.capabilities.tool_calling:
            payload["tools"] = [{"functionDeclarations": [tool.gemini() for tool in request.tools]}]
        if self.config.request_extra:
            payload.update(self.config.request_extra)
        if request.extra:
            payload.update(request.extra)
        return payload, warnings

    def _parse_candidates(self, data: dict[str, Any]) -> tuple[str, list[ToolCall], dict[str, Any]]:
        if data.get("error"):
            error = data["error"]
            raise ProviderError(
                f"{self.name}: {error.get('message') if isinstance(error, dict) else error}",
                provider=self.name,
            )
        candidates = data.get("candidates") or []
        if not candidates:
            return "", [], {}
        candidate = candidates[0]
        parts = ((candidate.get("content") or {}).get("parts")) or []
        texts: list[str] = []
        calls: list[ToolCall] = []
        for index, part in enumerate(parts):
            if "text" in part:
                texts.append(normalize_content(part["text"]))
            if "functionCall" in part:
                function = part["functionCall"] or {}
                calls.append(
                    ToolCall(
                        id=function.get("id") or f"call_{index}",
                        name=function.get("name") or "unknown",
                        arguments=function.get("args") or {},
                    )
                )
        return "".join(texts), calls, candidate

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        payload, warnings = self.build_payload(request)
        response = await self._request(
            "POST",
            self._url(self.model(request.model), False),
            headers=self.auth_headers(),
            params=self.query_auth(),
            json=payload,
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid JSON response", provider=self.name) from exc
        text, calls, candidate = self._parse_candidates(data)
        usage_data = data.get("usageMetadata") or {}
        prompt = int(usage_data.get("promptTokenCount") or 0)
        completion = int(usage_data.get("candidatesTokenCount") or 0)
        total = int(usage_data.get("totalTokenCount") or prompt + completion)
        return CompletionResult(
            content=text,
            tool_calls=calls,
            usage=Usage(prompt, completion, total),
            finish_reason=candidate.get("finishReason"),
            raw=data,
            warnings=warnings,
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        payload, _warnings = self.build_payload(request)
        params = {**self.query_auth(), "alt": "sse"}
        collected_calls: list[ToolCall] = []
        usage: Usage | None = None
        finish_reason: str | None = None
        async with self.http().stream(
            "POST",
            self._url(self.model(request.model), True),
            headers=self.auth_headers(),
            params=params,
            json=payload,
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
                    chunk = json.loads(raw)
                except ValueError:
                    continue
                text, calls, candidate = self._parse_candidates(chunk)
                collected_calls.extend(calls)
                finish_reason = candidate.get("finishReason") or finish_reason
                usage_data = chunk.get("usageMetadata") or {}
                if usage_data:
                    prompt = int(usage_data.get("promptTokenCount") or 0)
                    completion = int(usage_data.get("candidatesTokenCount") or 0)
                    usage = Usage(prompt, completion, int(usage_data.get("totalTokenCount") or prompt + completion))
                if text:
                    yield StreamChunk(delta=text, finish_reason=finish_reason)
        yield StreamChunk(tool_calls=collected_calls, usage=usage, finish_reason=finish_reason, done=True)

    async def list_models(self) -> list[str]:
        response = await self._request(
            "GET", f"{self.base_url()}/models", headers=self.auth_headers(), params=self.query_auth()
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid model list", provider=self.name) from exc
        models = []
        for item in data.get("models") or []:
            name = item.get("name") if isinstance(item, dict) else None
            if name:
                models.append(str(name).removeprefix("models/"))
        return sorted(set(models))

    async def test_connection(self) -> ConnectionTest:
        try:
            models = await self.list_models()
            return ConnectionTest(True, f"Connected to {self.name} ({len(models)} models)", models)
        except ProviderError as exc:
            return ConnectionTest(False, str(exc))
