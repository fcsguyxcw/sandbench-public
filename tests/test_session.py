"""会话层的自动重试：哪些错误重试、退避、计数何时清零、放弃后留下什么。用按脚本返回预设回复的假模型。"""

from __future__ import annotations

import asyncio
from typing import Any

from projectb.loop import LoopConfig
from projectb.session import is_retryable, run_session
from projectb.types import AgentTool, AssistantMessage, Context, TextContent, ToolCall, ToolResult, UserMessage

# v1 里真实出现过的两种 provider 错误（docs/RESULTS.md 的失败归类、内部实验记录 12-04 的轨迹审核）。
V1_500 = (
    '500 {"error":{"message":"Internal Server Error (request_id: da2a984a-53d4-4d8c-a094-6d8d5dd0e80a)",'
    '"type":"internal_error","param":null,"code":"internal_error"}}'
)
V1_DISCONNECT = "Network error: ReadError: "


def err(text: str) -> AssistantMessage:
    return AssistantMessage(content=[], stop_reason="error", error_message=text)


def done(text: str = "done") -> AssistantMessage:
    return AssistantMessage(content=[TextContent(text=text)], stop_reason="stop")


def call(id: str) -> AssistantMessage:
    return AssistantMessage(content=[ToolCall(id=id, name="noop", arguments={})], stop_reason="toolUse")


async def _noop(_id: str, _args: dict[str, Any]) -> ToolResult:
    return ToolResult(content=[TextContent(text="ok")])


def run(replies: list[AssistantMessage]) -> tuple[Context, list[dict], list[float]]:
    pending = list(replies)

    async def model(_context: Context) -> AssistantMessage:
        assert pending, "model called more times than scripted"
        return pending.pop(0)

    context = Context(
        system_prompt="",
        messages=[],
        tools=[AgentTool(name="noop", description="", parameters={"type": "object", "properties": {}}, execute=_noop)],
    )
    events: list[dict] = []
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    asyncio.run(run_session([UserMessage(content="go")], context, LoopConfig(stream_fn=model), events.append, sleep))
    assert not pending, "model was called fewer times than scripted"
    return context, events, slept


def test_errors_seen_in_v1_are_retryable() -> None:
    assert is_retryable(err(V1_500))
    assert is_retryable(err(V1_DISCONNECT))


def test_client_errors_and_quota_are_not_retryable() -> None:
    assert not is_retryable(err('400 {"error":{"message":"invalid tool_call_id"}}'))
    assert not is_retryable(err('429 {"error":{"code":"insufficient_quota"}}'))
    assert not is_retryable(done())


def test_transient_errors_are_retried_with_backoff_and_hidden_from_the_model() -> None:
    context, events, slept = run([err(V1_500), err(V1_DISCONNECT), done()])

    assert slept == [2.0, 4.0]
    assert [e["attempt"] for e in events if e["type"] == "retry"] == [1, 2]
    # 出错的回复不留在上下文里，模型下一次看到的对话和没出错时一样
    assert [type(m).__name__ for m in context.messages] == ["UserMessage", "AssistantMessage"]
    assert context.messages[-1].stop_reason == "stop"


def test_gives_up_after_three_consecutive_retries_and_keeps_the_error() -> None:
    context, events, slept = run([err(V1_500)] * 4)

    assert slept == [2.0, 4.0, 8.0]
    assert context.messages[-1].error_message == V1_500
    assert events[-1] == {"type": "retry_end", "success": False, "attempt": 3, "error": V1_500}


def test_non_retryable_error_ends_the_run_immediately() -> None:
    context, events, slept = run([err("400 bad request")])

    assert slept == []
    assert context.messages[-1].error_message == "400 bad request"
    assert not [e for e in events if e["type"].startswith("retry")]


def test_a_successful_reply_resets_the_retry_budget() -> None:
    # 第 1 轮成功调用工具，之后断开 3 次又恢复，再成功一轮后又断开 3 次：两段各有完整的 3 次额度
    replies = [call("a"), err(V1_DISCONNECT), err(V1_DISCONNECT), err(V1_DISCONNECT), call("b")]
    replies += [err(V1_DISCONNECT), err(V1_DISCONNECT), err(V1_DISCONNECT), done()]
    context, events, slept = run(replies)

    assert slept == [2.0, 4.0, 8.0, 2.0, 4.0, 8.0]
    assert context.messages[-1].stop_reason == "stop"


def test_failures_after_an_earlier_success_still_give_up() -> None:
    # 回归：只要上下文里有过成功回复就清零的话，这里会无限重试
    context, _, slept = run([call("a")] + [err(V1_500)] * 4)

    assert slept == [2.0, 4.0, 8.0]
    assert context.messages[-1].error_message == V1_500


def test_client_error_whose_body_mentions_a_server_status_is_not_retried() -> None:
    # 回归：状态码的正则扫整条错误文案，400 的响应体里出现 500 / 429 / timeout 也会被当成可重试
    assert not is_retryable(err('400 {"error":{"message":"max_tokens must be <= 500"}}'))
    assert not is_retryable(err('400 {"error":{"message":"request timeout parameter is invalid"}}'))
    assert is_retryable(err('429 {"error":{"message":"Rate limit reached"}}'))
    assert is_retryable(err('408 {"error":"Request Timeout"}'))


def test_successful_retry_is_closed_with_a_retry_end_event() -> None:
    _, events, _ = run([err(V1_500), done()])
    assert [e["type"] for e in events if e["type"].startswith("retry")] == ["retry", "retry_end"]
    assert [e for e in events if e["type"] == "retry_end"] == [{"type": "retry_end", "success": True, "attempt": 1}]
