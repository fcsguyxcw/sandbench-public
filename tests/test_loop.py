"""loop 的停止条件、tool_call 与结果的配对、length 处理。用按脚本返回预设回复的假模型。"""

from __future__ import annotations

import asyncio
from typing import Any

from projectb.loop import LoopConfig, TurnResult, run_agent_loop
from projectb.types import (
    AgentTool,
    AssistantMessage,
    Context,
    TextContent,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)

ECHO_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "times": {"type": "number"}},
    "required": ["text"],
}


class ScriptedModel:
    """按顺序返回预设的回复；记录每次被调用时上下文里有多少条消息。"""

    def __init__(self, replies: list[AssistantMessage]):
        self.replies = list(replies)
        self.calls: list[int] = []

    async def __call__(self, context: Context) -> AssistantMessage:
        self.calls.append(len(context.messages))
        if not self.replies:
            raise AssertionError("model called more times than scripted")
        return self.replies.pop(0)


def text(t: str, stop: str = "stop") -> AssistantMessage:
    return AssistantMessage(content=[TextContent(text=t)], stop_reason=stop)  # type: ignore[arg-type]


def calls(*tool_calls: ToolCall, stop: str = "toolUse") -> AssistantMessage:
    return AssistantMessage(content=list(tool_calls), stop_reason=stop)  # type: ignore[arg-type]


def tc(id: str, name: str = "echo", **arguments: Any) -> ToolCall:
    return ToolCall(id=id, name=name, arguments=arguments)


def make_tools(executed: list[dict[str, Any]], *, terminate: bool = False) -> list[AgentTool]:
    async def echo(_id: str, args: dict[str, Any]) -> ToolResult:
        executed.append(args)
        return ToolResult(content=[TextContent(text=args["text"])], terminate=terminate)

    async def boom(_id: str, args: dict[str, Any]) -> ToolResult:
        raise RuntimeError("disk on fire")

    return [
        AgentTool(name="echo", description="echo", parameters=ECHO_SCHEMA, execute=echo),
        AgentTool(name="boom", description="boom", parameters={"type": "object", "properties": {}}, execute=boom),
    ]


def run(model: ScriptedModel, tools: list[AgentTool], finish_turn=None) -> tuple[Context, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    context = Context(system_prompt="sys", messages=[], tools=tools)
    config = LoopConfig(stream_fn=model, finish_turn=finish_turn)
    asyncio.run(run_agent_loop([UserMessage(content="go")], context, config, events.append))
    return context, events


def tool_results(context: Context) -> list[ToolResultMessage]:
    return [m for m in context.messages if isinstance(m, ToolResultMessage)]


def assert_every_call_has_one_result(context: Context) -> None:
    call_ids = [c.id for m in context.messages if isinstance(m, AssistantMessage) for c in m.tool_calls()]
    result_ids = [r.tool_call_id for r in tool_results(context)]
    assert result_ids == call_ids


# ---- 停止条件 ----


def test_stops_when_reply_has_no_tool_calls() -> None:
    model = ScriptedModel([text("done")])
    context, events = run(model, make_tools([]))
    assert len(model.calls) == 1
    assert [m.role for m in context.messages] == ["user", "assistant"]
    assert events[-1]["type"] == "agent_end"


def test_stop_reason_stop_does_not_end_the_loop_if_there_are_tool_calls() -> None:
    """“模型说完了”不等于停止：stop_reason 是 stop，但带了工具调用，照样执行并再请求一次。"""
    executed: list[dict[str, Any]] = []
    model = ScriptedModel([calls(tc("1", text="a"), stop="stop"), text("done")])
    context, _ = run(model, make_tools(executed))
    assert executed == [{"text": "a"}]
    assert len(model.calls) == 2


def test_keeps_going_while_there_are_tool_calls() -> None:
    executed: list[dict[str, Any]] = []
    model = ScriptedModel([calls(tc("1", text="a")), calls(tc("2", text="b")), text("done")])
    context, _ = run(model, make_tools(executed))
    assert executed == [{"text": "a"}, {"text": "b"}]
    # 第二次请求时上下文 = user + assistant + toolResult
    assert model.calls == [1, 3, 5]
    assert [m.role for m in context.messages] == [
        "user", "assistant", "toolResult", "assistant", "toolResult", "assistant",
    ]


def test_provider_error_ends_immediately() -> None:
    error = AssistantMessage(content=[], stop_reason="error", error_message="503 overloaded")
    model = ScriptedModel([calls(tc("1", text="a")), error])
    context, events = run(model, make_tools([]))
    assert context.messages[-1] is error
    assert events[-1]["type"] == "agent_end"
    assert len(model.calls) == 2


def test_error_reply_with_tool_calls_does_not_execute_them() -> None:
    executed: list[dict[str, Any]] = []
    broken = AssistantMessage(content=[tc("1", text="a")], stop_reason="error", error_message="boom")
    model = ScriptedModel([broken])
    context, _ = run(model, make_tools(executed))
    assert executed == []
    assert tool_results(context) == []


def test_finish_turn_end_stops_the_loop() -> None:
    """最大步数靠 finish_turn 钩子实现。"""
    turns: list[TurnResult] = []

    async def finish_turn(turn: TurnResult):
        turns.append(turn)
        return "end" if len(turns) >= 2 else None

    model = ScriptedModel([calls(tc("1", text="a")), calls(tc("2", text="b")), calls(tc("3", text="c"))])
    context, events = run(model, make_tools([]), finish_turn)
    assert len(model.calls) == 2
    assert len(turns) == 2
    # 停下时最后一批工具结果已经在上下文里，配对完整
    assert_every_call_has_one_result(context)
    assert events[-1]["type"] == "agent_end"


def test_stops_when_every_tool_result_requests_terminate() -> None:
    model = ScriptedModel([calls(tc("1", text="a"), tc("2", text="b"))])
    context, _ = run(model, make_tools([], terminate=True))
    assert len(model.calls) == 1
    assert_every_call_has_one_result(context)


# ---- 每个 tool_call 都有一条结果 ----


def test_every_tool_call_gets_exactly_one_result_in_order() -> None:
    executed: list[dict[str, Any]] = []
    model = ScriptedModel(
        [
            calls(
                tc("a", text="first"),
                tc("b", name="no_such_tool"),
                tc("c"),  # 缺 required 参数
                tc("d", name="boom"),  # 工具抛异常
                ToolCall(id="e", name="echo", arguments={}, arguments_error="arguments are not valid JSON"),
                tc("f", text="last"),
            ),
            text("done"),
        ]
    )
    context, _ = run(model, make_tools(executed))
    assert_every_call_has_one_result(context)
    results = {r.tool_call_id: r for r in tool_results(context)}
    assert [r.is_error for r in tool_results(context)] == [False, True, True, True, True, False]
    assert results["b"].content[0].text == "Tool no_such_tool not found"
    assert results["c"].content[0].text.startswith('Validation failed for tool "echo":\n  - text: missing')
    assert results["d"].content[0].text == "disk on fire"
    assert results["e"].content[0].text == 'Invalid arguments for tool "echo": arguments are not valid JSON'
    # 出错的调用不影响后面的调用执行
    assert executed == [{"text": "first"}, {"text": "last"}]


def test_arguments_are_coerced_before_execution_but_transcript_keeps_original() -> None:
    executed: list[dict[str, Any]] = []
    call = tc("1", text="a", times="3")
    model = ScriptedModel([calls(call), text("done")])
    run(model, make_tools(executed))
    assert executed == [{"text": "a", "times": 3}]
    assert call.arguments == {"text": "a", "times": "3"}


# ---- length 截断 ----


def test_length_stop_fails_all_tool_calls_without_executing_and_continues() -> None:
    executed: list[dict[str, Any]] = []
    model = ScriptedModel([calls(tc("1", text="a"), tc("2", text="b"), stop="length"), text("done")])
    context, _ = run(model, make_tools(executed))
    assert executed == []
    assert_every_call_has_one_result(context)
    results = tool_results(context)
    assert all(r.is_error for r in results)
    assert results[0].content[0].text == (
        'Tool call "echo" was not executed: the response hit the output token limit, '
        "so its arguments may be truncated. Re-issue the tool call with complete arguments."
    )
    # 不停下，让模型重发
    assert len(model.calls) == 2


def test_length_stop_without_tool_calls_ends() -> None:
    model = ScriptedModel([text("partial answer", stop="length")])
    context, _ = run(model, make_tools([]))
    assert len(model.calls) == 1


# ---- 事件流 ----


def test_event_sequence() -> None:
    model = ScriptedModel([calls(tc("1", text="a")), text("done")])
    _, events = run(model, make_tools([]))
    assert [e["type"] for e in events] == [
        "agent_start",
        "turn_start",
        "message_start", "message_end",  # user
        "message_start", "message_end",  # assistant
        "tool_execution_start", "tool_execution_end",
        "message_start", "message_end",  # toolResult
        "turn_end",
        "turn_start",
        "message_start", "message_end",  # assistant
        "turn_end",
        "agent_end",
    ]
    end = next(e for e in events if e["type"] == "tool_execution_end")
    assert end["is_error"] is False and isinstance(end["duration_ms"], int)


def test_after_tool_call_can_replace_content_and_errors_become_results() -> None:
    from projectb.loop import AfterToolCall

    seen: list[tuple[str, bool]] = []

    async def hook(call: AfterToolCall) -> list[TextContent] | None:
        seen.append((call.tool_call.name, call.is_error))
        if call.tool_call.name == "echo":
            return [TextContent(text=call.result.content[0].text + " +footer")]
        return None

    model = ScriptedModel([calls(tc("a", text="hi"), tc("b", name="boom")), text("done")])
    events: list[dict[str, Any]] = []
    context = Context(system_prompt="sys", messages=[], tools=make_tools([]))
    asyncio.run(run_agent_loop([UserMessage(content="go")], context, LoopConfig(stream_fn=model, after_tool_call=hook), events.append))
    results = tool_results(context)
    assert [r.content[0].text for r in results] == ["hi +footer", "disk on fire"]
    assert seen == [("echo", False), ("boom", True)]  # 工具抛错的结果也过钩子（照 pi）


def test_after_tool_call_failure_turns_the_result_into_an_error() -> None:
    async def hook(_call: Any) -> None:
        raise RuntimeError("status check failed")

    model = ScriptedModel([calls(tc("a", text="hi")), text("done")])
    context = Context(system_prompt="sys", messages=[], tools=make_tools([]))
    asyncio.run(run_agent_loop([UserMessage(content="go")], context, LoopConfig(stream_fn=model, after_tool_call=hook), lambda _e: None))
    [result] = tool_results(context)
    assert result.is_error and result.content[0].text == "status check failed"
