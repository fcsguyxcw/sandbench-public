"""模型客户端：响应转消息、finish_reason 映射、错误作为数据、请求体格式。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from projectb.llm import ChatCompletionsClient, ModelConfig, convert_messages, map_stop_reason, parse_usage
from projectb.types import (
    AgentTool,
    AssistantMessage,
    Context,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("stop", ("stop", None)),
        ("end", ("stop", None)),
        (None, ("stop", None)),
        ("length", ("length", None)),
        ("tool_calls", ("toolUse", None)),
        ("function_call", ("toolUse", None)),
        ("content_filter", ("error", "Provider finish_reason: content_filter")),
        ("network_error", ("error", "Provider finish_reason: network_error")),
        ("insufficient_system_resource", ("error", "Provider finish_reason: insufficient_system_resource")),
    ],
)
def test_map_stop_reason(raw: str | None, expected: tuple[str, str | None]) -> None:
    assert map_stop_reason(raw) == expected


def test_parse_usage_deepseek_cache_fields() -> None:
    usage = parse_usage(
        {
            "prompt_tokens": 1000,
            "prompt_cache_hit_tokens": 800,
            "prompt_cache_miss_tokens": 200,
            "completion_tokens": 50,
            "completion_tokens_details": {"reasoning_tokens": 30},
        }
    )
    assert (usage.input, usage.cache_read, usage.output, usage.reasoning, usage.total_tokens) == (200, 800, 50, 30, 1050)


def _noop_tool() -> AgentTool:
    async def execute(_id: str, _args: dict[str, Any]) -> ToolResult:
        return ToolResult(content=[])

    return AgentTool(
        name="bash",
        description="run",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        execute=execute,
    )


def _client(handler) -> ChatCompletionsClient:
    config = ModelConfig(base_url="https://example.test", api_key="k", model="m")
    return ChatCompletionsClient(config, transport=httpx.MockTransport(handler))


def _complete(handler) -> tuple[AssistantMessage, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return handler(request)

    async def go() -> AssistantMessage:
        client = _client(record)
        try:
            context = Context(system_prompt="sys", messages=[UserMessage(content="hi")], tools=[_noop_tool()])
            return await client.complete(context)
        finally:
            await client.aclose()

    return asyncio.run(go()), requests


def test_response_becomes_assistant_message_with_thinking_text_and_tool_calls() -> None:
    body = {
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "let me look",
                    "content": "Checking.",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}},
                        {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command": '}},
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    message, requests = _complete(lambda r: httpx.Response(200, json=body))
    assert message.stop_reason == "toolUse"
    assert message.raw_stop_reason == "tool_calls"
    assert [type(c) for c in message.content] == [ThinkingContent, TextContent, ToolCall, ToolCall]
    ok, broken = message.tool_calls()
    assert ok.arguments == {"command": "ls"} and ok.arguments_error is None
    assert broken.arguments == {} and broken.arguments_error.startswith("arguments are not valid JSON")
    assert message.usage.total_tokens == 15
    assert message.duration_ms is not None

    sent = requests[0]
    assert sent["stream"] is False
    assert sent["thinking"] == {"type": "enabled"} and sent["reasoning_effort"] == "high"
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["tools"][0]["function"]["name"] == "bash"


def test_http_error_becomes_error_message_not_exception() -> None:
    message, _ = _complete(lambda r: httpx.Response(429, text='{"error":"rate limited"}'))
    assert message.stop_reason == "error"
    assert message.error_message == '429 {"error":"rate limited"}'


def test_network_error_becomes_error_message_not_exception() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    message, _ = _complete(fail)
    assert message.stop_reason == "error"
    assert message.error_message == "Network error: ConnectError: connection refused"


def test_content_filter_becomes_error() -> None:
    body = {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
    message, _ = _complete(lambda r: httpx.Response(200, json=body))
    assert message.stop_reason == "error"
    assert message.error_message == "Provider finish_reason: content_filter"


def test_convert_messages_replays_reasoning_content_and_tool_results() -> None:
    messages = [
        UserMessage(content="fix it"),
        AssistantMessage(
            content=[ThinkingContent(thinking="hmm"), ToolCall(id="c1", name="bash", arguments={"command": "ls"})],
            stop_reason="toolUse",
        ),
        ToolResultMessage(tool_call_id="c1", tool_name="bash", content=[TextContent(text="")], is_error=False),
        # 没有 thinking 的 assistant 消息也必须带 reasoning_content（DeepSeek 否则 400）
        AssistantMessage(content=[TextContent(text="done")], stop_reason="stop"),
        # 报错的空回复不发
        AssistantMessage(content=[], stop_reason="error", error_message="x"),
    ]
    params = convert_messages("", messages)
    assert params == [
        {"role": "user", "content": "fix it"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "hmm",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "(no tool output)"},
        {"role": "assistant", "content": "done", "reasoning_content": ""},
    ]
