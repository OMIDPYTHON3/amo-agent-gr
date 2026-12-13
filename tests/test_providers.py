from __future__ import annotations

import json

import httpx
import pytest

from amo_agent.core.config import AppConfig, ProviderConfig
from amo_agent.providers.anthropic import AnthropicProvider
from amo_agent.providers.base import ChatMessage, CompletionRequest, ToolSpec
from amo_agent.providers.custom import CustomHTTPProvider
from amo_agent.providers.gemini import GeminiProvider
from amo_agent.providers.openai_compat import OpenAIProvider
from amo_agent.providers.params import ModelParams
from amo_agent.providers.registry import ProviderManager


def transport(handler):
    return httpx.MockTransport(handler)


def openai_response(content="Hello!", tool_calls=None, usage=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    }


def make_openai(handler, **config):
    client = httpx.AsyncClient(transport=transport(handler))
    provider_config = ProviderConfig(name="test-openai", type="openai", api_key="sk-test-key", model="gpt-test", **config)
    return OpenAIProvider(provider_config, http=client)


async def test_openai_request_headers_and_payload():
    captured = {}

    def handler(request: httpx.Request):
        captured["headers"] = request.headers
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=openai_response())

    provider = make_openai(handler)
    result = await provider.complete(
        CompletionRequest(
            messages=[ChatMessage(role="user", content="Hi")],
            model="gpt-test",
            params=ModelParams(temperature=0.4, max_tokens=100),
        )
    )
    assert result.content == "Hello!"
    assert result.usage.total_tokens == 14
    assert captured["headers"]["authorization"] == "Bearer sk-test-key"
    assert captured["body"]["temperature"] == 0.4
    assert captured["body"]["max_tokens"] == 100
    assert captured["body"]["messages"][0]["content"] == "Hi"


async def test_unsupported_parameters_are_reported_not_silently_dropped():
    captured = {}

    def handler(request: httpx.Request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=openai_response())

    provider = make_openai(handler)
    result = await provider.complete(
        CompletionRequest(
            messages=[ChatMessage(role="user", content="Hi")],
            model="gpt-test",
            params=ModelParams(temperature=0.2, top_k=5, min_p=0.1),
        )
    )
    assert "top_k" not in captured["body"]
    assert "min_p" not in captured["body"]
    assert any("top_k" in warning for warning in result.warnings)
    assert any("min_p" in warning for warning in result.warnings)


async def test_openai_tool_call_parsing():
    def handler(request: httpx.Request):
        return httpx.Response(
            200,
            json=openai_response(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'},
                    }
                ],
            ),
        )

    provider = make_openai(handler)
    result = await provider.complete(
        CompletionRequest(
            messages=[ChatMessage(role="user", content="calculate")],
            model="gpt-test",
            tools=[
                ToolSpec(
                    name="calculator",
                    description="calc",
                    parameters={"type": "object", "properties": {"expression": {"type": "string"}}},
                )
            ],
        )
    )
    assert result.tool_calls[0].name == "calculator"
    assert result.tool_calls[0].arguments == {"expression": "2+2"}


async def test_openai_streaming():
    sse = (
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request):
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    provider = make_openai(handler)
    chunks = [chunk async for chunk in provider.stream(CompletionRequest(
        messages=[ChatMessage(role="user", content="Hi")], model="gpt-test"
    ))]
    text = "".join(chunk.delta for chunk in chunks)
    assert text == "Hello"
    assert chunks[-1].done
    assert chunks[-1].usage.total_tokens == 5


async def test_openai_streaming_tool_calls_are_accumulated():
    sse = (
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"calc","arguments":"{\\"expr"}}]}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ession\\": \\"1+1\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request):
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    provider = make_openai(handler)
    chunks = [chunk async for chunk in provider.stream(CompletionRequest(
        messages=[ChatMessage(role="user", content="Hi")], model="gpt-test"
    ))]
    assert chunks[-1].tool_calls[0].name == "calc"
    assert chunks[-1].tool_calls[0].arguments == {"expression": "1+1"}


async def test_anthropic_payload_and_auth():
    captured = {}

    def handler(request: httpx.Request):
        captured["headers"] = request.headers
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "hi from claude"}],
                "usage": {"input_tokens": 7, "output_tokens": 3},
                "stop_reason": "end_turn",
            },
        )

    client = httpx.AsyncClient(transport=transport(handler))
    config = ProviderConfig(name="claude", type="anthropic", api_key="sk-ant-test", model="claude-test")
    provider = AnthropicProvider(config, http=client)
    result = await provider.complete(
        CompletionRequest(
            messages=[ChatMessage(role="system", content="be nice"), ChatMessage(role="user", content="hello")],
            model="claude-test",
            params=ModelParams(top_p=0.8, frequency_penalty=1.0),
        )
    )
    assert result.content == "hi from claude"
    assert result.usage.total_tokens == 10
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["body"]["system"] == "be nice"
    assert captured["body"]["top_p"] == 0.8
    assert captured["body"]["max_tokens"] == 1024
    assert "frequency_penalty" not in captured["body"]
    assert any("frequency_penalty" in warning for warning in result.warnings)


async def test_gemini_payload_mapping_and_auth():
    captured = {}

    def handler(request: httpx.Request):
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gemini says hi"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6},
            },
        )

    client = httpx.AsyncClient(transport=transport(handler))
    config = ProviderConfig(name="gem", type="gemini", api_key="g-key", model="gemini-test")
    provider = GeminiProvider(config, http=client)
    result = await provider.complete(
        CompletionRequest(
            messages=[ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="hello")],
            model="gemini-test",
            params=ModelParams(top_p=0.7, max_tokens=64),
        )
    )
    assert result.content == "gemini says hi"
    assert "key=g-key" in captured["url"]
    assert ":generateContent" in captured["url"]
    assert captured["body"]["generationConfig"]["topP"] == 0.7
    assert captured["body"]["generationConfig"]["maxOutputTokens"] == 64
    assert captured["body"]["systemInstruction"]["parts"][0]["text"] == "be brief"


async def test_custom_provider_template_and_mapping():
    captured = {}

    def handler(request: httpx.Request):
        captured["body"] = json.loads(request.content)
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"output": {"text": "custom hi"}, "meta": {"tokens": 9}})

    client = httpx.AsyncClient(transport=transport(handler))
    config = ProviderConfig(
        name="my-api",
        type="custom",
        base_url="https://api.example.test",
        api_path="/v1/generate",
        api_key="secret-key",
        model="my-model",
        request_template={"input": "{{messages}}", "model": "{{model}}", "settings": "{{params}}"},
        response_mapping={
            "content": "output.text",
            "prompt_tokens": "meta.tokens",
            "completion_tokens": "meta.tokens",
            "total_tokens": "meta.tokens",
        },
    )
    provider = CustomHTTPProvider(config, http=client)
    result = await provider.complete(
        CompletionRequest(
            messages=[ChatMessage(role="user", content="hello")],
            model="my-model",
            params=ModelParams(temperature=0.3),
        )
    )
    assert result.content == "custom hi"
    assert result.usage.total_tokens == 9
    assert captured["url"].endswith("/v1/generate")
    assert captured["body"]["model"] == "my-model"
    assert captured["body"]["settings"]["temperature"] == 0.3
    assert captured["body"]["input"][0]["content"] == "hello"


async def test_provider_switching():
    config = AppConfig(
        active_provider="a",
        providers={
            "a": ProviderConfig(name="a", type="openai_compatible", base_url="http://a.test/v1", model="m1"),
            "b": ProviderConfig(name="b", type="openai_compatible", base_url="http://b.test/v1", model="m2"),
        },
    )
    manager = ProviderManager(config)
    assert manager.active_name() == "a"
    manager.switch("b")
    assert manager.active_name() == "b"
    assert manager.get().name == "b"
    await manager.close()
