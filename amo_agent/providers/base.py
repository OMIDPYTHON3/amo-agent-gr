"""Provider abstraction shared by every LLM backend.

The goal is honest behaviour: parameters a provider does not support are
filtered out *with warnings*, never silently dropped, and every request can be
inspected before it is sent.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

from amo_agent.core.config import ProviderConfig
from amo_agent.core.errors import AuthenticationError, ProviderError, RateLimitError
from amo_agent.core.logging import get_logger, redact
from amo_agent.core.utils import estimate_tokens
from amo_agent.providers.params import ModelParams

log = get_logger("providers")


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = None


@dataclass(slots=True)
class ChatMessage:
    role: str  # system | user | assistant | tool
    content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None

    def to_openai(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            data["content"] = self.content
        elif self.role == "assistant" and self.tool_calls:
            data["content"] = None
        if self.name:
            data["name"] = self.name
        if self.tool_calls:
            data["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                }
                for call in self.tool_calls
            ]
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        return data

    def text(self) -> str:
        return self.content or ""


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]

    def openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    def anthropic(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}

    def gemini(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.total_tokens + other.total_tokens,
        )

    @classmethod
    def from_openai(cls, data: dict[str, Any] | None) -> "Usage":
        data = data or {}
        prompt = int(data.get("prompt_tokens") or 0)
        completion = int(data.get("completion_tokens") or 0)
        total = int(data.get("total_tokens") or prompt + completion)
        return cls(prompt, completion, total)

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class CompletionRequest:
    messages: list[ChatMessage]
    model: str
    params: ModelParams = field(default_factory=ModelParams)
    tools: list[ToolSpec] = field(default_factory=list)
    stream: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompletionResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    thinking: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class StreamChunk:
    delta: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None
    finish_reason: str | None = None
    thinking: str = ""
    done: bool = False


@dataclass
class ConnectionTest:
    ok: bool
    message: str
    models: list[str] = field(default_factory=list)


@dataclass
class ProviderCapabilities:
    supported_params: set[str] | None = None  # None => pass everything through
    streaming: bool = True
    tool_calling: bool = True
    model_listing: bool = True

    def supports_param(self, name: str) -> bool:
        return self.supported_params is None or name in self.supported_params


def parse_tool_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {"value": value}
    except ValueError:
        return {"_raw": raw}


def normalize_content(value: Any) -> str:
    """Normalise provider content (str, list of parts, None) to plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "".join(parts)
    return str(value)


def parse_openai_tool_calls(data: Any) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for index, item in enumerate(data or []):
        if not isinstance(item, dict):
            continue
        function = item.get("function") or {}
        raw = function.get("arguments")
        if not isinstance(raw, str):
            raw = json.dumps(raw or {})
        calls.append(
            ToolCall(
                id=item.get("id") or f"call_{index}",
                name=function.get("name") or "unknown",
                arguments=parse_tool_arguments(raw),
                raw_arguments=raw,
            )
        )
    return calls


def estimate_usage(messages: list[ChatMessage], completion_text: str) -> Usage:
    """Best-effort accounting when a provider omits token usage."""
    prompt = sum(estimate_tokens(message.content or "") + 4 for message in messages)
    completion = estimate_tokens(completion_text)
    return Usage(prompt, completion, prompt + completion)


class BaseProvider(ABC):
    type_name = "base"
    default_base_url = ""
    default_api_path = ""
    default_capabilities = ProviderCapabilities()

    def __init__(
        self,
        config: ProviderConfig,
        *,
        http: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._http = http
        self._transport = transport
        self._owns_http = http is None

    # -- configuration -------------------------------------------------
    @property
    def name(self) -> str:
        return self.config.name

    def base_url(self) -> str:
        return (self.config.base_url or self.default_base_url).rstrip("/")

    def api_path(self) -> str:
        return self.config.api_path or self.default_api_path

    def endpoint(self, path: str | None = None) -> str:
        return f"{self.base_url()}{(path if path is not None else self.api_path())}"

    def model(self, requested: str | None = None) -> str:
        model = requested or self.config.model
        if not model:
            raise ProviderError(f"No model configured for provider {self.name!r}")
        return model

    def api_key(self) -> str | None:
        return self.config.resolved_api_key()

    def auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        key = self.api_key()
        auth = self.config.auth
        if key and auth.type == "bearer":
            headers[auth.header] = f"{auth.prefix}{key}"
        elif key and auth.type == "header":
            headers[auth.header] = key
        elif key and auth.type == "basic":
            import base64

            user = auth.username or "user"
            headers["Authorization"] = "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()
        headers.update({k: v for k, v in self.config.headers.items()})
        return headers

    def query_auth(self) -> dict[str, str]:
        key = self.api_key()
        if key and self.config.auth.type == "query":
            return {self.config.auth.query_param: key}
        return {}

    @property
    def capabilities(self) -> ProviderCapabilities:
        caps = self.default_capabilities
        supported = caps.supported_params
        if self.config.supported_params is not None:
            supported = None if "*" in self.config.supported_params else set(self.config.supported_params)
        return ProviderCapabilities(
            supported_params=supported,
            streaming=caps.streaming and self.config.streaming,
            tool_calling=caps.tool_calling and self.config.tool_calling,
            model_listing=caps.model_listing and self.config.model_discovery,
        )

    # -- HTTP ----------------------------------------------------------
    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(self.config.timeout),
                transport=self._transport,
                follow_redirects=True,
                verify=self.config.verify_ssl,
            )
        return self._http

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            response = await self.http().request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name}: network error: {exc}", provider=self.name) from exc
        self._raise_for_status(response)
        return response

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        body = redact(response.text[:800])
        status = response.status_code
        message = f"{self.name}: HTTP {status}: {body}"
        if status in (401, 403):
            raise AuthenticationError(message, status_code=status, provider=self.name)
        if status == 429:
            raise RateLimitError(message, status_code=status, provider=self.name)
        raise ProviderError(message, status_code=status, provider=self.name)

    # -- parameters ----------------------------------------------------
    def prepare_params(self, params: ModelParams) -> tuple[dict[str, Any], list[str]]:
        caps = self.capabilities
        payload = params.to_payload()
        supported: dict[str, Any] = {}
        warnings: list[str] = []
        for key, value in payload.items():
            if caps.supports_param(key):
                supported[key] = value
            else:
                warnings.append(f"Parameter {key!r} is not supported by provider {self.name!r}; omitted")
        for warning in warnings:
            log.warning(warning)
        return supported, warnings

    def effective_request_config(self, request: CompletionRequest) -> dict[str, Any]:
        params, warnings = self.prepare_params(request.params)
        return {
            "provider": self.name,
            "type": self.type_name,
            "endpoint": self.endpoint(),
            "model": request.model,
            "stream": request.stream,
            "parameters": params,
            "dropped_parameters": warnings,
            "tools": [tool.name for tool in request.tools],
        }

    # -- API -----------------------------------------------------------
    @abstractmethod
    async def complete(self, request: CompletionRequest) -> CompletionResult:
        ...

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        result = await self.complete(request)
        yield StreamChunk(
            delta=result.content,
            tool_calls=result.tool_calls,
            usage=result.usage,
            finish_reason=result.finish_reason,
            done=True,
        )

    async def list_models(self) -> list[str]:
        raise ProviderError(f"Model discovery is not supported by provider {self.name!r}")

    async def test_connection(self) -> ConnectionTest:
        try:
            models = await self.list_models()
            return ConnectionTest(True, f"Connected to {self.name} ({len(models)} models)", models)
        except ProviderError as exc:
            return ConnectionTest(False, str(exc))
